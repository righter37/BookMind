"""
RAG 自动评估框架
- 对所有已索引书籍自动生成/复用问题（每本 50 个）
- 对比 FAISS / BM25 / Hybrid-RRF 三种检索方式
- 分析书籍长度、分块数与召回率的关系
- 所有运行结果记录到 eval_logs/

用法：venv\Scripts\python eval_framework.py
"""

import os, json, pickle, time, hashlib, logging
import numpy as np
from pathlib import Path
from datetime import datetime
from rank_bm25 import BM25Okapi
import faiss
import httpx
import sys
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / "learn-claude-code-main" / ".env", override=True)

from anthropic import Anthropic
from tools.rag import _embed, _index_paths, INDEX_DIR, BOOKS_DIR, _get_reranker, RERANK_FETCH_K

# ── 配置 ──────────────────────────────────────────────
TOP_KS      = [1, 3, 5]
RRF_K       = 60
SAMPLE_N    = 50          # 每本书生成问题数
MIN_CHUNK_LEN = 50        # 太短的 chunk 跳过
LOG_DIR     = Path(__file__).parent / "eval_logs"
LOG_DIR.mkdir(exist_ok=True)

client = Anthropic(
    base_url=os.getenv("ANTHROPIC_BASE_URL"),
    http_client=httpx.Client(trust_env=False, timeout=httpx.Timeout(90.0, connect=10.0)),
)
MODEL = os.environ["MODEL_ID"]

# ── 日志 ──────────────────────────────────────────────
run_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = LOG_DIR / f"run_{run_id}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger(__name__)


# ── 工具函数 ──────────────────────────────────────────
def tokenize(text: str) -> list:
    return list(text)


def book_meta(book_name: str, chunks: list) -> dict:
    """收集书籍元数据"""
    _, chunks_path = _index_paths(book_name)
    # 尝试从 books/ 找原始文件
    size_kb = 0
    for ext in (".epub", ".pdf", ".txt", ".docx", ".md"):
        p = BOOKS_DIR / f"{book_name}{ext}"
        if p.exists():
            size_kb = p.stat().st_size // 1024
            break

    total_chars = sum(len(c) for c in chunks)
    return {
        "book_name":      book_name,
        "chunk_count":    len(chunks),
        "size_kb":        size_kb,
        "total_chars":    total_chars,
        "avg_chunk_len":  round(total_chars / len(chunks)) if chunks else 0,
    }


def generate_hyde_doc(question: str) -> str:
    """为一个问题生成假设答案文档"""
    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=200,
                messages=[{"role": "user", "content":
                    f"请写一段约100字的中文段落，内容是对以下问题的可能回答。只输出段落本身。\n\n问题：{question}"}],
            )
            return resp.content[0].text.strip()
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                time.sleep(15 * (attempt + 1))
            else:
                return question  # fallback：退化为原始问题
    return question


def generate_question(chunk: str) -> str:
    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=150,
                messages=[{"role": "user", "content":
                    f"根据以下段落，生成一个简短的问题，答案必须能从段落中找到。"
                    f"只输出问题本身，不要任何解释。\n\n{chunk[:400]}"}],
            )
            return resp.content[0].text.strip()
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                wait = 15 * (attempt + 1)
                log.info(f"  [限流] 等待 {wait}s...")
                time.sleep(wait)
            else:
                return ""
    return ""


def load_or_generate_questions(book_name: str, chunks: list, n: int = SAMPLE_N) -> list:
    """复用已有测试集，否则重新生成"""
    cache_file = LOG_DIR / f"questions_{hashlib.md5(book_name.encode()).hexdigest()[:8]}.json"

    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("book") == book_name and len(cached.get("test_set", [])) >= min(n, 20):
            log.info(f"  复用缓存问题：{len(cached['test_set'])} 个")
            return cached["test_set"]

    import random
    valid_ids = [i for i, c in enumerate(chunks) if len(c.strip()) >= MIN_CHUNK_LEN]
    sample_ids = random.sample(valid_ids, min(n, len(valid_ids)))

    test_set = []
    for i, chunk_id in enumerate(sample_ids):
        log.info(f"  [{i+1}/{len(sample_ids)}] 生成问题...")
        q = generate_question(chunks[chunk_id])
        if q:
            test_set.append({"question": q, "ground_truth_id": chunk_id})
        time.sleep(0.8)

    cache_file.write_text(
        json.dumps({"book": book_name, "test_set": test_set}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    log.info(f"  生成完成，共 {len(test_set)} 个有效问题")
    return test_set


def evaluate_book(book_name: str, chunks: list, index, test_set: list, reranker=None,
                  rerank_fetch_k: int = RERANK_FETCH_K, hyde_vecs: dict = None) -> dict:
    """对一本书跑 faiss/bm25/hybrid/rerank/hyde/hyde+rerank，返回 Recall@k"""
    bm25    = BM25Okapi([tokenize(c) for c in chunks])
    max_k   = min(max(TOP_KS) * 4, len(chunks))
    fetch_k = min(rerank_fetch_k, len(chunks))

    has_rerank = reranker is not None
    has_hyde   = hyde_vecs is not None
    methods = ["faiss", "bm25", "hybrid"]
    if has_rerank:  methods.append("rerank")
    if has_hyde:    methods.append("hyde")
    if has_hyde and has_rerank: methods.append("hyde+rerank")
    hits = {m: {k: 0 for k in TOP_KS} for m in methods}

    per_item = []
    all_rr_pairs, rr_slices = [], []
    all_hyde_rr_pairs, hyde_rr_slices = [], []

    for item in test_set:
        q, gt = item["question"], item["ground_truth_id"]

        # 标准 FAISS
        q_vec = _embed([q]); faiss.normalize_L2(q_vec)
        _, fi = index.search(q_vec, max_k); faiss_ids = list(fi[0])

        # BM25
        bm25_scores = bm25.get_scores(tokenize(q))
        bm25_ids = list(np.argsort(bm25_scores)[::-1][:max_k])

        # Hybrid RRF
        sc = {}
        for r, d in enumerate(faiss_ids): sc[d] = sc.get(d, 0.0) + 1/(RRF_K+r+1)
        for r, d in enumerate(bm25_ids):  sc[d] = sc.get(d, 0.0) + 1/(RRF_K+r+1)
        hybrid_ids = sorted(sc, key=sc.__getitem__, reverse=True)[:max_k]

        row_data = {"q": q, "gt": gt, "faiss": faiss_ids, "bm25": bm25_ids, "hybrid": hybrid_ids}

        # HyDE FAISS + BM25 RRF
        if has_hyde:
            h_vec = hyde_vecs[q].copy(); faiss.normalize_L2(h_vec)
            _, hfi = index.search(h_vec, max_k); hyde_faiss_ids = list(hfi[0])
            hsc = {}
            for r, d in enumerate(hyde_faiss_ids): hsc[d] = hsc.get(d, 0.0) + 1/(RRF_K+r+1)
            for r, d in enumerate(bm25_ids):       hsc[d] = hsc.get(d, 0.0) + 1/(RRF_K+r+1)
            hyde_hybrid_ids = sorted(hsc, key=hsc.__getitem__, reverse=True)[:max_k]
            row_data["hyde"] = hyde_hybrid_ids

        per_item.append(row_data)

        # 攒 rerank pairs
        if has_rerank:
            cand = hybrid_ids[:fetch_k]; s = len(all_rr_pairs)
            all_rr_pairs.extend((q, chunks[d]) for d in cand)
            rr_slices.append((cand, s, s+len(cand)))
        if has_hyde and has_rerank:
            cand = hyde_hybrid_ids[:fetch_k]; s = len(all_hyde_rr_pairs)
            all_hyde_rr_pairs.extend((q, chunks[d]) for d in cand)
            hyde_rr_slices.append((cand, s, s+len(cand)))

    # 批量 rerank
    all_rr_scores      = reranker.predict(all_rr_pairs,      batch_size=64, show_progress_bar=False) if has_rerank and all_rr_pairs else []
    all_hyde_rr_scores = reranker.predict(all_hyde_rr_pairs, batch_size=64, show_progress_bar=False) if has_hyde and has_rerank and all_hyde_rr_pairs else []

    details = []
    for i, item in enumerate(per_item):
        row = {"question": item["q"], "gt": item["gt"]}
        if has_rerank:
            cand, s, e = rr_slices[i]
            rerank_ids = [d for _, d in sorted(zip(all_rr_scores[s:e], cand), key=lambda x: x[0], reverse=True)]
        if has_hyde and has_rerank:
            cand, s, e = hyde_rr_slices[i]
            hyde_rerank_ids = [d for _, d in sorted(zip(all_hyde_rr_scores[s:e], cand), key=lambda x: x[0], reverse=True)]

        for k in TOP_KS:
            for m in ["faiss", "bm25", "hybrid"]:
                hit = item["gt"] in item[m][:k]; hits[m][k] += hit; row[f"{m}@{k}"] = hit
            if has_rerank:
                hit = item["gt"] in rerank_ids[:k]; hits["rerank"][k] += hit; row[f"rerank@{k}"] = hit
            if has_hyde:
                hit = item["gt"] in item["hyde"][:k]; hits["hyde"][k] += hit; row[f"hyde@{k}"] = hit
            if has_hyde and has_rerank:
                hit = item["gt"] in hyde_rerank_ids[:k]; hits["hyde+rerank"][k] += hit; row[f"hyde+rerank@{k}"] = hit
        details.append(row)

    n = len(test_set)
    return {m: {f"Recall@{k}": round(hits[m][k]/n, 4) for k in TOP_KS} for m in methods}, details


# ── 分析 ──────────────────────────────────────────────
def analyze(all_data: list):
    """分析书籍长度、分块数与召回率的关系"""
    if len(all_data) < 2:
        log.info("\n[分析] 至少需要 2 本书才能做相关性分析")
        return

    log.info("\n" + "=" * 55)
    log.info("相关性分析（书籍属性 vs Hybrid Recall@5）")
    log.info("=" * 55)

    attrs = ["chunk_count", "size_kb", "total_chars", "avg_chunk_len"]
    recalls = [d["results"]["hybrid"]["Recall@5"] for d in all_data]

    for attr in attrs:
        vals = [d["meta"][attr] for d in all_data]
        if len(set(vals)) < 2:
            continue
        corr = np.corrcoef(vals, recalls)[0, 1]
        direction = "正相关↑" if corr > 0.2 else ("负相关↓" if corr < -0.2 else "无明显相关")
        log.info(f"  {attr:<18} r={corr:+.3f}  {direction}")

    log.info("\n各书明细：")
    has_rerank = all("rerank" in d["results"] for d in all_data)
    best_method = "rerank" if has_rerank else "hybrid"
    log.info(f"  {'书名':<20} {'chunks':>6} {'KB':>6} {f'Recall@5({best_method})':>18}")
    log.info("  " + "-" * 58)
    for d in sorted(all_data, key=lambda x: x["results"][best_method]["Recall@5"], reverse=True):
        name = d["meta"]["book_name"][:18]
        r5 = d["results"][best_method]["Recall@5"]
        rr_delta = ""
        if has_rerank:
            delta = r5 - d["results"]["hybrid"]["Recall@5"]
            rr_delta = f"  ({'+' if delta>=0 else ''}{delta:.1%} vs hybrid)"
        log.info(
            f"  {name:<20} {d['meta']['chunk_count']:>6} "
            f"{d['meta']['size_kb']:>6} "
            f"{r5:>17.1%}{rr_delta}"
        )


# ── 主流程 ────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="快速模式：20题/书，fetch_k=10，约7分钟")
    parser.add_argument("--hyde", action="store_true",
                        help="启用 HyDE 评测（每题多一次 LLM 调用）")
    parser.add_argument("--books", nargs="*",
                        help="只评测指定书名（模糊匹配），不指定则评测全部")
    args = parser.parse_args()

    quick_n     = 20
    quick_fetch = 10

    # 读取所有已索引的书
    books_json = INDEX_DIR / "books.json"
    if not books_json.exists():
        log.error("没有找到已索引的书，请先运行 main.py 建立索引")
        return

    with open(books_json, encoding="utf-8") as f:
        book_map = json.load(f)

    # 过滤书目
    if args.books:
        book_map = {k: v for k, v in book_map.items()
                    if any(b in k or k in b for b in args.books)}

    log.info(f"评测书籍: {len(book_map)} 本")
    log.info("预热向量模型...")
    _embed(["预热"])

    reranker = None
    try:
        reranker = _get_reranker()
        log.info("BGE-Reranker 加载成功，将对比 rerank 方法")
    except Exception as e:
        log.warning(f"BGE-Reranker 加载失败（{e}），跳过 rerank 评测")

    if args.hyde:
        log.info("HyDE 模式已启用")

    all_data = []

    for book_name in book_map:
        log.info(f"\n{'='*55}")
        log.info(f"书籍：《{book_name}》")

        idx_path, chunks_path = _index_paths(book_name)
        if not idx_path.exists():
            log.warning("  索引文件不存在，跳过")
            continue

        index = faiss.read_index(str(idx_path))
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)

        meta     = book_meta(book_name, chunks)
        log.info(f"  chunks={meta['chunk_count']}  "
                 f"size={meta['size_kb']}KB  "
                 f"avg_len={meta['avg_chunk_len']}字/chunk")

        gen_n = quick_n if args.quick else SAMPLE_N
        test_set = load_or_generate_questions(book_name, chunks, n=gen_n)
        if not test_set:
            log.warning("  无有效问题，跳过")
            continue

        # 生成 HyDE 向量（每题一次 LLM 调用）
        hyde_vecs = None
        if args.hyde:
            log.info(f"  生成 HyDE 向量（{len(test_set)} 次 LLM 调用）...")
            hyde_vecs = {}
            for j, item in enumerate(test_set):
                hypo = generate_hyde_doc(item["question"])
                hyde_vecs[item["question"]] = _embed([hypo])
                if (j + 1) % 5 == 0:
                    log.info(f"    HyDE {j+1}/{len(test_set)}")
                time.sleep(0.3)

        log.info(f"  开始评估（{len(test_set)} 个问题）...")
        results, details = evaluate_book(
            book_name, chunks, index, test_set, reranker,
            rerank_fetch_k=quick_fetch if args.quick else RERANK_FETCH_K,
            hyde_vecs=hyde_vecs,
        )

        # 打印结果
        labels = {"hybrid": "← 混合", "rerank": "← 重排序",
                  "hyde": "← HyDE", "hyde+rerank": "← HyDE+重排"}
        log.info(f"  {'方法':<14}" + "".join(f"  Recall@{k}" for k in TOP_KS))
        for method, r in results.items():
            line = f"  {method:<14}" + "".join(f"  {r[f'Recall@{k}']:>8.1%}" for k in TOP_KS)
            line += f"  {labels.get(method, '')}"
            log.info(line)
        delta = results["hybrid"]["Recall@5"] - results["faiss"]["Recall@5"]
        log.info(f"  混合 vs FAISS  Recall@5: {'+' if delta>=0 else ''}{delta:.1%}")
        if "rerank" in results:
            delta_rr = results["rerank"]["Recall@5"] - results["hybrid"]["Recall@5"]
            log.info(f"  重排 vs 混合  Recall@5: {'+' if delta_rr>=0 else ''}{delta_rr:.1%}")
        if "hyde+rerank" in results:
            delta_hr = results["hyde+rerank"]["Recall@5"] - results["rerank"]["Recall@5"]
            log.info(f"  HyDE+重排 vs 重排  Recall@5: {'+' if delta_hr>=0 else ''}{delta_hr:.1%}")

        # 保存单书详细结果
        book_log = LOG_DIR / f"{book_name}_{run_id}.json"
        book_log.write_text(
            json.dumps({
                "run_id": run_id, "book": book_name,
                "meta": meta, "results": results, "details": details,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        all_data.append({"meta": meta, "results": results})

    # 汇总分析
    analyze(all_data)

    # 汇总 JSON
    summary_path = LOG_DIR / f"summary_{run_id}.json"
    summary_path.write_text(
        json.dumps({
            "run_id": run_id, "books": len(all_data),
            "data": [{
                "book": d["meta"]["book_name"],
                "meta": d["meta"],
                "results": d["results"],
            } for d in all_data]
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    log.info(f"\n汇总已保存：{summary_path}")
    log.info(f"完整日志：{log_file}")


if __name__ == "__main__":
    main()
