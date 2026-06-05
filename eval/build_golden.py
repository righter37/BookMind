"""
构建冻结的 golden eval set。
对 golden_books.py 里的每本书：
  - 用固定 seed 采样 N 个 chunk（可复现）
  - 每个 chunk 让 LLM 同时生成「问题 + 参考答案」，二者都必须来自该 chunk
  - 写入 eval/golden.jsonl，一行一条：
      {book, hash, category, chunk_id, question, gold_answer, source_chunk}
问题 → 检索评测的 ground_truth_id 是 chunk_id
参考答案 → 后续 LLM-as-judge 答案质量评测的基准

特性：
  - 带 seed，可复现
  - 断点续跑：已生成的 (hash, chunk_id) 自动跳过
  - 增量落盘：每条立即 append，崩了也不丢进度
  - 429 限流重试

用法：
  venv\Scripts\python eval\build_golden.py                 # 全量，每书 8 题
  venv\Scripts\python eval\build_golden.py --per-book 5    # 每书 5 题
  venv\Scripts\python eval\build_golden.py --only 三体      # 只跑书名含「三体」的
"""
from __future__ import annotations

import os
import re
import sys
import json
import pickle
import random
import time
import argparse
from pathlib import Path

import httpx
from dotenv import load_dotenv
from anthropic import Anthropic

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / "learn-claude-code-main" / ".env", override=True)

from eval.golden_books import GOLDEN_BOOKS  # noqa: E402

INDEX_DIR = ROOT / "index"
GOLDEN_FILE = Path(__file__).parent / "golden.jsonl"
SEED = 42
DEFAULT_PER_BOOK = 8
MIN_CHUNK_LEN = 80   # 太短的 chunk 不出题

client = Anthropic(
    base_url=os.getenv("ANTHROPIC_BASE_URL"),
    http_client=httpx.Client(trust_env=False, timeout=httpx.Timeout(90.0, connect=10.0)),
)
MODEL = os.environ["MODEL_ID"]

GEN_PROMPT = (
    "你在为一本书构建阅读理解评测集。根据下面这段原文，生成一个【问题】和它的【参考答案】。\n"
    "要求：\n"
    "1. 问题简短、具体、客观，答案必须能完全从这段原文中找到，不要问需要全书背景才能答的问题。\n"
    "2. 参考答案要简洁准确，只用原文信息，不超过60字。\n"
    "3. 严格只输出 JSON：{\"question\": \"...\", \"answer\": \"...\"}，不要任何其他文字。\n\n"
    "原文：\n<<<CHUNK>>>"
)


def _strip_json(text: str) -> dict | None:
    """从 LLM 输出里抠出第一个 JSON 对象"""
    text = text.strip()
    # 去掉 ```json ... ``` 围栏
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if "question" in obj and "answer" in obj:
            return {"question": str(obj["question"]).strip(),
                    "answer": str(obj["answer"]).strip()}
    except Exception:
        return None
    return None


def gen_qa(chunk: str) -> dict | None:
    for attempt in range(4):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=400,
                messages=[{"role": "user", "content": GEN_PROMPT.replace("<<<CHUNK>>>", chunk[:600])}],
            )
            return _strip_json(resp.content[0].text)
        except Exception as e:
            if "429" in str(e) and attempt < 3:
                wait = 15 * (attempt + 1)
                print(f"    [限流] 等 {wait}s...", flush=True)
                time.sleep(wait)
            else:
                print(f"    [失败] {str(e)[:80]}", flush=True)
                return None
    return None


def load_done() -> set:
    """已生成的 (hash, chunk_id)，用于断点续跑"""
    done = set()
    if GOLDEN_FILE.exists():
        for line in GOLDEN_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                done.add((d["hash"], d["chunk_id"]))
            except Exception:
                continue
    return done


def append_item(item: dict):
    with open(GOLDEN_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-book", type=int, default=DEFAULT_PER_BOOK)
    ap.add_argument("--only", type=str, default=None, help="只跑书名包含该子串的书")
    args = ap.parse_args()

    done = load_done()
    print(f"已有 {len(done)} 条，断点续跑\n")

    total_new = 0
    for hash_id, name, category in GOLDEN_BOOKS:
        if args.only and args.only not in name:
            continue
        pkl = INDEX_DIR / f"{hash_id}.chunks.pkl"
        if not pkl.exists():
            print(f"[skip]《{name}》：索引不存在 {hash_id}")
            continue
        with open(pkl, "rb") as f:
            chunks = pickle.load(f)

        # 候选 chunk：够长、且不是图片描述/实体摘要这类合成内容
        candidates = [
            i for i, c in enumerate(chunks)
            if len(c.strip()) >= MIN_CHUNK_LEN
            and not c.startswith("[图片描述")
            and not c.startswith("[实体摘要")
        ]
        # 每本书用独立但确定的 seed，保证可复现且不同书不撞同一组下标
        rng = random.Random(f"{SEED}-{hash_id}")
        rng.shuffle(candidates)

        need = args.per_book
        made = sum(1 for cid in candidates if (hash_id, cid) in done)
        print(f"《{name}》[{category}] {len(chunks)}段，已有{made}题，目标{need}题")

        for cid in candidates:
            if made >= need:
                break
            if (hash_id, cid) in done:
                continue
            qa = gen_qa(chunks[cid])
            if not qa or len(qa["question"]) < 4:
                continue
            item = {
                "book": name,
                "hash": hash_id,
                "category": category,
                "chunk_id": cid,
                "question": qa["question"],
                "gold_answer": qa["answer"],
                "source_chunk": chunks[cid][:500],
            }
            append_item(item)
            done.add((hash_id, cid))
            made += 1
            total_new += 1
            print(f"    [{made}/{need}] {qa['question'][:36]}")
            time.sleep(0.6)

    print(f"\n完成，本次新增 {total_new} 条，golden set 见 {GOLDEN_FILE}")


if __name__ == "__main__":
    main()
