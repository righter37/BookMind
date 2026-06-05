"""
Golden set 检索评测运行器（harness 主入口）。
读 eval/golden.jsonl，对每条问题跑 4 种检索，判断 ground_truth chunk_id 是否命中 top-k。
复用 tools/rag.py 的同一套模型（BGE-M3 + BGE-Reranker），保证评测路径与生产一致。

输出：
  - 控制台：按品类汇总 + 总分
  - eval/runs/{timestamp}.json：完整结果（总分 / 分品类 / 分书 / 元信息），供 compare.py 回归对比

用法：
  venv\Scripts\python eval\run_eval.py                  # 跑全部方法
  venv\Scripts\python eval\run_eval.py --methods hybrid rerank
  venv\Scripts\python eval\run_eval.py --neighbor 1     # ground_truth ±1 相邻块也算命中（缓解 overlap 弱标注）
  venv\Scripts\python eval\run_eval.py --note "chunk500-rerank-base"   # 给本次 run 打标签
"""
from __future__ import annotations

import sys
import json
import time
import pickle
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import faiss
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from tools.rag import _embed, _get_reranker, _RERANKER_PATH, RRF_K, RERANK_FETCH_K  # noqa: E402

INDEX_DIR = ROOT / "index"
GOLDEN_FILE = Path(__file__).parent / "golden.jsonl"
RUNS_DIR = Path(__file__).parent / "runs"
TOP_KS = [1, 3, 5]
ALL_METHODS = ["faiss", "bm25", "hybrid", "rerank"]


def load_golden() -> list:
    if not GOLDEN_FILE.exists():
        sys.exit(f"未找到 {GOLDEN_FILE}，请先运行 build_golden.py")
    items = []
    for line in GOLDEN_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def _retrieve_ids(question, index, chunks, bm25, methods, max_k):
    """返回 {method: [ranked chunk_id,...]}，各方法取够 max_k 个"""
    out = {}
    # FAISS
    q_vec = _embed([question])
    faiss.normalize_L2(q_vec)
    _, fi = index.search(q_vec, min(max(max_k, RERANK_FETCH_K), len(chunks)))
    faiss_ids = list(map(int, fi[0]))
    # BM25
    bm25_scores = bm25.get_scores(list(question))
    bm25_ids = list(map(int, np.argsort(bm25_scores)[::-1][:max(max_k, RERANK_FETCH_K)]))

    if "faiss" in methods:
        out["faiss"] = faiss_ids[:max_k]
    if "bm25" in methods:
        out["bm25"] = bm25_ids[:max_k]

    # Hybrid RRF（rerank 也基于它的候选）
    if "hybrid" in methods or "rerank" in methods:
        rrf = defaultdict(float)
        for rank, d in enumerate(faiss_ids):
            rrf[d] += 1 / (RRF_K + rank + 1)
        for rank, d in enumerate(bm25_ids):
            rrf[d] += 1 / (RRF_K + rank + 1)
        hybrid_ids = sorted(rrf, key=lambda x: rrf[x], reverse=True)
        if "hybrid" in methods:
            out["hybrid"] = hybrid_ids[:max_k]
        if "rerank" in methods and _RERANKER_PATH.exists():
            cand_ids = hybrid_ids[:min(RERANK_FETCH_K, len(hybrid_ids))]
            reranker = _get_reranker()
            pairs = [(question, chunks[i]) for i in cand_ids]
            scores = reranker.predict(pairs, batch_size=64, show_progress_bar=False)
            ranked = [cid for _, cid in sorted(zip(scores, cand_ids),
                                               key=lambda x: x[0], reverse=True)]
            out["rerank"] = ranked[:max_k]
    return out


def _hit(gt_id, retrieved_ids, k, neighbor):
    top = retrieved_ids[:k]
    if neighbor == 0:
        return gt_id in top
    return any(abs(gt_id - r) <= neighbor for r in top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    ap.add_argument("--neighbor", type=int, default=0,
                    help="ground_truth ±N 相邻块也算命中，缓解 overlap 弱标注")
    ap.add_argument("--note", type=str, default="", help="本次 run 的标签")
    args = ap.parse_args()

    golden = load_golden()
    by_book = defaultdict(list)
    for it in golden:
        by_book[it["hash"]].append(it)
    print(f"golden set: {len(golden)} 题 / {len(by_book)} 本书")
    print(f"方法: {args.methods}  neighbor 容差: ±{args.neighbor}\n")

    _embed(["预热"])  # 提前加载模型

    max_k = max(TOP_KS)
    # hits[method][k] 累加；cat_hits[category][method][k]；book_results
    hits = {m: {k: 0 for k in TOP_KS} for m in args.methods}
    cat_hits = defaultdict(lambda: {m: {k: 0 for k in TOP_KS} for m in args.methods})
    cat_total = defaultdict(int)
    book_results = {}
    n_total = 0

    for hash_id, items in by_book.items():
        idx_path = INDEX_DIR / f"{hash_id}.faiss"
        chunks_path = INDEX_DIR / f"{hash_id}.chunks.pkl"
        if not idx_path.exists():
            print(f"[skip] 索引缺失 {hash_id}")
            continue
        index = faiss.read_index(str(idx_path))
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        bm25 = BM25Okapi([list(c) for c in chunks])

        book_name = items[0]["book"]
        category = items[0]["category"]
        b_hits = {m: {k: 0 for k in TOP_KS} for m in args.methods}

        for it in items:
            gt = it["chunk_id"]
            ranked = _retrieve_ids(it["question"], index, chunks, bm25, args.methods, max_k)
            for m in args.methods:
                for k in TOP_KS:
                    if _hit(gt, ranked.get(m, []), k, args.neighbor):
                        hits[m][k] += 1
                        cat_hits[category][m][k] += 1
                        b_hits[m][k] += 1
            n_total += 1
            cat_total[category] += 1

        nb = len(items)
        book_results[book_name] = {
            "category": category, "n": nb,
            "results": {m: {f"Recall@{k}": round(b_hits[m][k] / nb, 4) for k in TOP_KS}
                        for m in args.methods},
        }
        print(f"  {book_name[:22]:<24} n={nb}  " +
              "  ".join(f"{m}@5={b_hits[m][5]/nb:.0%}" for m in args.methods))

    # ── 汇总 ──
    def fmt_block(title, h, n):
        print(f"\n{title}（{n} 题）")
        print(f"  {'方法':<8}" + "".join(f"  R@{k}" for k in TOP_KS))
        for m in args.methods:
            print(f"  {m:<8}" + "".join(f"  {h[m][k]/n:.0%}" for k in TOP_KS))

    print("\n" + "=" * 50)
    print("分品类")
    print("=" * 50)
    for cat in sorted(cat_total, key=lambda c: -cat_total[c]):
        fmt_block(f"[{cat}]", cat_hits[cat], cat_total[cat])

    print("\n" + "=" * 50)
    fmt_block("总分", hits, n_total)
    print("=" * 50)

    # ── 落盘 ──
    RUNS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = {
        "run_id": ts,
        "note": args.note,
        "methods": args.methods,
        "neighbor": args.neighbor,
        "n_total": n_total,
        "n_books": len(book_results),
        "overall": {m: {f"Recall@{k}": round(hits[m][k] / n_total, 4) for k in TOP_KS}
                    for m in args.methods},
        "by_category": {cat: {m: {f"Recall@{k}": round(cat_hits[cat][m][k] / cat_total[cat], 4)
                                  for k in TOP_KS} for m in args.methods}
                        for cat in cat_total},
        "by_book": book_results,
    }
    out = RUNS_DIR / f"{ts}.json"
    out.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nrun 已存档：{out}")
    print(f"回归对比：venv\\Scripts\\python eval\\compare.py")


if __name__ == "__main__":
    main()
