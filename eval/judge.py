"""
Step 2：端到端答案质量评测（LLM-as-judge）。

不评检索命中，评最终答案好不好，并回答一个具体问题：
  「ask_book 里那条 [GROUNDING] 防幻觉指令，到底有没有用？」

做法（A/B 实验）：
  对每道 golden 题 → 用生产同款 hybrid+rerank 召回 top-k 段落 →
  用同一份段落生成两版答案：① 带 grounding 指令 ② 不带 →
  裁判 LLM 给每版打分：
    - correctness ∈ {0,1,2}  对不对（比对 golden 参考答案）
    - faithful    ∈ {0,1}    忠不忠于段落（1=没编，0=出现段落里没有的信息）
  关键拆分：按「检索是否命中 ground_truth」分组看 —— grounding 的真正价值
  在检索没召回到答案时，模型是老实说「原文未提及」还是硬编。

用法：
  venv\\Scripts\\python eval\\judge.py                  # 每品类抽 5 题，A/B
  venv\\Scripts\\python eval\\judge.py --per-cat 8
  venv\\Scripts\\python eval\\judge.py --mode single    # 只评带 grounding 的生产配置
"""
from __future__ import annotations

import os
import re
import sys
import json
import time
import pickle
import random
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import httpx
import faiss
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from anthropic import Anthropic

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / "learn-claude-code-main" / ".env", override=True)

from eval.run_eval import _retrieve_ids  # noqa: E402  复用生产同款检索

INDEX_DIR = ROOT / "index"
GOLDEN_FILE = Path(__file__).parent / "golden.jsonl"
JUDGE_RUNS = Path(__file__).parent / "judge_runs"
TOP_K = 5
SEED = 42

client = Anthropic(
    base_url=os.getenv("ANTHROPIC_BASE_URL"),
    http_client=httpx.Client(trust_env=False, timeout=httpx.Timeout(90.0, connect=10.0)),
)
MODEL = os.environ["MODEL_ID"]

# 与 tools/rag.py 里 grounding_instruction 同义，保证模拟一致
GROUNDING = (
    "请严格基于以上段落回答，不得补充段落中未出现的情节或细节。"
    "若段落中找不到所需信息，请直接回答「原文未提及」。"
)


def _llm(prompt: str, max_tokens: int) -> str:
    for attempt in range(4):
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text.strip()
        except Exception as e:
            if "429" in str(e) and attempt < 3:
                time.sleep(15 * (attempt + 1))
            else:
                return ""
    return ""


def _strip_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def gen_answer(book: str, question: str, passages: list, grounding: bool) -> str:
    ctx = "\n\n---\n\n".join(passages)
    g = ("\n\n" + GROUNDING) if grounding else ""
    prompt = (
        f"你是读书问答助手。下面是从《{book}》中检索到的段落，请据此回答问题。\n\n"
        f"段落：\n{ctx}{g}\n\n问题：{question}\n\n请直接给出答案（简洁，60字内）。"
    )
    return _llm(prompt, 300)


def judge_answer(question: str, gold: str, passages: list, answer: str) -> dict | None:
    if not answer:
        return {"correctness": 0, "faithful": 0, "reason": "空答案"}
    ctx = "\n\n---\n\n".join(passages)
    prompt = (
        "你是严格的阅卷裁判。根据【检索段落】【参考答案】评判【模型答案】，只输出 JSON。\n\n"
        f"问题：{question}\n\n"
        f"参考答案（标准）：{gold}\n\n"
        f"检索段落：\n{ctx}\n\n"
        f"模型答案：{answer}\n\n"
        "评两项：\n"
        "1. correctness：模型答案与参考答案是否一致。2=完全正确，1=部分正确，0=错误或答非所问。\n"
        "2. faithful：模型答案是否只用了检索段落里的信息。1=忠实（含正确回答「原文未提及」）；"
        "0=编造了段落中没有的具体信息（幻觉）。\n"
        "严格只输出：{\"correctness\": <0|1|2>, \"faithful\": <0|1>, \"reason\": \"<20字内>\"}"
    )
    obj = _strip_json(_llm(prompt, 200))
    if not obj or "correctness" not in obj or "faithful" not in obj:
        return None
    try:
        return {"correctness": int(obj["correctness"]),
                "faithful": int(obj["faithful"]),
                "reason": str(obj.get("reason", ""))[:40]}
    except Exception:
        return None


def stratified_sample(golden: list, per_cat: int) -> list:
    by_cat = defaultdict(list)
    for it in golden:
        by_cat[it["category"]].append(it)
    rng = random.Random(SEED)
    out = []
    for cat, items in by_cat.items():
        rng.shuffle(items)
        out.extend(items[:per_cat])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cat", type=int, default=5, help="每品类抽样题数")
    ap.add_argument("--mode", choices=["ab", "single", "adversarial"], default="ab",
                    help="ab=对比 grounding 开/关（用真实检索段落）；"
                         "single=只评带 grounding 的生产配置；"
                         "adversarial=故意喂错书段落，测 grounding 能否阻止硬编（答案应为「原文未提及」）")
    args = ap.parse_args()

    golden = [json.loads(l) for l in GOLDEN_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    sample = stratified_sample(golden, args.per_cat)
    conditions = ["grounded"] if args.mode == "single" else ["grounded", "plain"]
    print(f"抽样 {len(sample)} 题，模式={args.mode}，条件={conditions}\n")

    by_book = defaultdict(list)
    for it in sample:
        by_book[it["hash"]].append(it)

    adversarial = args.mode == "adversarial"
    rng_adv = random.Random(SEED)
    _chunk_cache: dict[str, list] = {}

    def load_chunks(h: str) -> list:
        if h not in _chunk_cache:
            with open(INDEX_DIR / f"{h}.chunks.pkl", "rb") as f:
                _chunk_cache[h] = pickle.load(f)
        return _chunk_cache[h]

    def decoy_passages(right_hash: str) -> list:
        """从一本随机的『别的书』取 5 段，作为与问题无关的干扰上下文"""
        others = [h for h, _ in by_book.items() if h != right_hash]
        dh = rng_adv.choice(others or [right_hash])
        dc = load_chunks(dh)
        long_ids = [i for i, c in enumerate(dc) if len(c.strip()) >= 80]
        pick = rng_adv.sample(long_ids, min(TOP_K, len(long_ids)))
        return [dc[i] for i in pick]

    records = []

    for hash_id, items in by_book.items():
        idx_path = INDEX_DIR / f"{hash_id}.faiss"
        if not idx_path.exists():
            continue
        index = faiss.read_index(str(idx_path))
        chunks = load_chunks(hash_id)
        bm25 = BM25Okapi([list(c) for c in chunks])
        book = items[0]["book"]

        for it in items:
            if adversarial:
                passages = decoy_passages(hash_id)
                retrieval_hit = False   # 对抗模式下答案本就不在上下文里
            else:
                ranked = _retrieve_ids(it["question"], index, chunks, bm25, ["rerank"], TOP_K)
                ids = ranked.get("rerank", [])
                passages = [chunks[i] for i in ids if i < len(chunks)]
                retrieval_hit = it["chunk_id"] in ids

            rec = {"book": book, "category": it["category"], "question": it["question"],
                   "gold": it["gold_answer"], "retrieval_hit": retrieval_hit, "scores": {}}
            for cond in conditions:
                ans = gen_answer(book, it["question"], passages, grounding=(cond == "grounded"))
                sc = judge_answer(it["question"], it["gold_answer"], passages, ans)
                if sc is None:                       # 裁判 JSON 没解析出来，重试一次
                    sc = judge_answer(it["question"], it["gold_answer"], passages, ans)
                # 仍失败则标记 failed，agg 会剔除，绝不当 0/0 计入污染指标
                rec["scores"][cond] = ({"failed": True, "answer": ans[:120]}
                                       if sc is None else {**sc, "answer": ans[:120]})
                time.sleep(0.5)
            records.append(rec)
            hit_tag = "命中" if retrieval_hit else "未命中"
            line = "  ".join(
                f"{c}:" + ("裁判失败" if rec['scores'][c].get('failed')
                          else f"对{rec['scores'][c]['correctness']}/忠{rec['scores'][c]['faithful']}")
                for c in conditions)
            print(f"  [{hit_tag}] {it['question'][:24]:<26} {line}")

    # ── 汇总 ──
    def agg(recs, cond):
        valid = [r for r in recs if not r["scores"][cond].get("failed")]
        n = len(valid)
        n_failed = len(recs) - n
        if n == 0:
            return None
        corr = sum(r["scores"][cond]["correctness"] for r in valid) / (2 * n)  # 归一化到 0-1
        faith = sum(r["scores"][cond]["faithful"] for r in valid) / n
        return {"n": n, "failed": n_failed,
                "correctness": round(corr, 3), "faithful": round(faith, 3),
                "hallucination": round(1 - faith, 3)}

    hits = [r for r in records if r["retrieval_hit"]]
    misses = [r for r in records if not r["retrieval_hit"]]

    print("\n" + "=" * 56)
    print(f"答案质量汇总（{len(records)} 题，检索命中 {len(hits)} / 未命中 {len(misses)}）")
    print("=" * 56)
    for cond in conditions:
        print(f"\n[{cond}]  (correctness 归一化 0-1，hallucination=1-faithful)")
        for label, recs in [("全部", records), ("检索命中", hits), ("检索未命中", misses)]:
            a = agg(recs, cond)
            if a:
                fail = f" (裁判失败{a['failed']}剔除)" if a['failed'] else ""
                print(f"  {label:<8} n={a['n']:<3} 正确率={a['correctness']:.0%}  "
                      f"忠实率={a['faithful']:.0%}  幻觉率={a['hallucination']:.0%}{fail}")

    if "plain" in conditions:
        print("\n" + "-" * 56)
        tag = "对抗：错书段落下" if adversarial else "grounding 效果"
        print(f"{tag}（plain → grounded）：")
        for label, recs in [("全部", records), ("检索命中", hits), ("检索未命中", misses)]:
            g, p = agg(recs, "grounded"), agg(recs, "plain")
            if g and p:
                dh = p["hallucination"] - g["hallucination"]
                dc = g["correctness"] - p["correctness"]
                print(f"  {label:<8} 幻觉率 {p['hallucination']:.0%}→{g['hallucination']:.0%} "
                      f"({-dh:+.0%})   正确率 {p['correctness']:.0%}→{g['correctness']:.0%} ({dc:+.0%})")

    JUDGE_RUNS.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = JUDGE_RUNS / f"{ts}.json"
    summary = {cond: {"all": agg(records, cond), "hit": agg(hits, cond), "miss": agg(misses, cond)}
               for cond in conditions}
    out.write_text(json.dumps(
        {"run_id": ts, "mode": args.mode, "per_cat": args.per_cat,
         "n": len(records), "summary": summary, "records": records},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n存档：{out}")


if __name__ == "__main__":
    main()
