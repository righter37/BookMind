"""
扫描 index/ 下已建好的 305 本书，输出每本的 chunk 数 + 清洗后的书名。
用于挑选 golden eval set。
用法：venv\Scripts\python eval\scan_corpus.py
"""
import json
import pickle
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
INDEX_DIR = ROOT / "index"

# 盗版站推广垃圾尾巴的特征片段，命中即从书名里截断
SPAM_MARKERS = [
    "-得道", "得道混顿", "得道混沌", "樊登度书", "喜马拉呀",
    "上百平台", "唯一客服", "威信cn", "cn0734vip", "100T",
]


def clean_name(raw: str) -> str:
    name = raw
    # 截掉第一个垃圾标记及其后所有内容
    for m in SPAM_MARKERS:
        idx = name.find(m)
        if idx != -1:
            name = name[:idx]
    # 去掉开头的序号前缀，如 "01"、"03"、"10"
    name = re.sub(r"^\d{1,2}(?=[一-龥A-Za-z《])", "", name)
    # 去掉结尾的下划线+数字 ID，如 "_2191134"
    name = re.sub(r"_\d{4,}$", "", name)
    # 去掉一些括号促销语后缀（保留正常副标题）
    name = name.strip(" -_")
    return name or raw


def main():
    books = json.loads((INDEX_DIR / "books.json").read_text(encoding="utf-8"))
    rows = []
    for raw_name, hash_id in books.items():
        pkl = INDEX_DIR / f"{hash_id}.chunks.pkl"
        if not pkl.exists():
            continue
        try:
            with open(pkl, "rb") as f:
                chunks = pickle.load(f)
        except Exception:
            continue
        n = len(chunks)
        has_spam = any(m in raw_name for m in SPAM_MARKERS)
        rows.append({
            "clean": clean_name(raw_name),
            "raw": raw_name,
            "hash": hash_id,
            "chunks": n,
            "spam": has_spam,
        })

    rows.sort(key=lambda r: r["chunks"], reverse=True)

    out = INDEX_DIR.parent / "eval" / "corpus_scan.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"共 {len(rows)} 本可用索引")
    print(f"chunk 总数: {sum(r['chunks'] for r in rows):,}")
    print(f"带垃圾尾巴的书名: {sum(r['spam'] for r in rows)} 本")
    print(f"\n最长 10 本:")
    for r in rows[:10]:
        print(f"  {r['chunks']:>5}  {r['clean'][:40]}")
    print(f"\n最短 10 本:")
    for r in rows[-10:]:
        print(f"  {r['chunks']:>5}  {r['clean'][:40]}")
    print(f"\n明细已写入 {out}")


if __name__ == "__main__":
    main()
