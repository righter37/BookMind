"""
回归对比：拿两次 run 比 Recall，退化项标红。
这是「改完 prompt / 检索策略后，跑一遍看指标退没退」的支撑工具。

默认对比 eval/runs/ 下最新的两个 run（baseline=次新，current=最新）。
也可显式指定：
  venv\Scripts\python eval\compare.py 20260605_180000 20260605_190000
  venv\Scripts\python eval\compare.py --threshold 0.02   # 退化超过 2pt 才标红报警
"""
from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path

RUNS_DIR = Path(__file__).parent / "runs"
TOP_KS = [1, 3, 5]

RED = "\033[91m"
GREEN = "\033[92m"
DIM = "\033[2m"
RESET = "\033[0m"


def load_run(run_id: str) -> dict:
    p = RUNS_DIR / f"{run_id}.json"
    if not p.exists():
        sys.exit(f"找不到 run: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def latest_two() -> tuple[str, str]:
    runs = sorted(RUNS_DIR.glob("*.json"))
    if len(runs) < 2:
        sys.exit("runs/ 下不足 2 个 run，无法对比。先多跑几次 run_eval.py")
    return runs[-2].stem, runs[-1].stem


def fmt_delta(base: float, cur: float, threshold: float) -> str:
    d = cur - base
    arrow = "→"
    if d > 1e-9:
        color = GREEN
        sign = "+"
    elif d < -threshold:
        color = RED
        sign = ""
    elif d < -1e-9:
        color = DIM  # 轻微退化，未超阈值
        sign = ""
    else:
        color = DIM
        sign = "±"
    return f"{base:.0%} {arrow} {cur:.0%} {color}({sign}{d:+.0%}){RESET}".replace("++", "+")


def cmp_block(title: str, base_res: dict, cur_res: dict, methods: list, threshold: float):
    print(f"\n{title}")
    for m in methods:
        if m not in base_res or m not in cur_res:
            continue
        parts = []
        for k in TOP_KS:
            key = f"Recall@{k}"
            b = base_res[m].get(key)
            c = cur_res[m].get(key)
            if b is None or c is None:
                continue
            parts.append(f"R@{k} {fmt_delta(b, c, threshold)}")
        print(f"  {m:<8} " + "   ".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="*", help="baseline current；省略则取最新两个")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="退化超过该幅度才标红（默认 0，任何退化都标红）")
    args = ap.parse_args()

    if len(args.run_ids) == 2:
        base_id, cur_id = args.run_ids
    elif len(args.run_ids) == 0:
        base_id, cur_id = latest_two()
    else:
        sys.exit("请给 0 个或 2 个 run_id")

    base = load_run(base_id)
    cur = load_run(cur_id)

    print("=" * 56)
    print(f"baseline: {base_id}  {DIM}{base.get('note','')}{RESET}")
    print(f"current : {cur_id}  {DIM}{cur.get('note','')}{RESET}")
    print(f"标红阈值: 退化 > {args.threshold:.0%}")
    print("=" * 56)

    methods = [m for m in cur["methods"] if m in base["methods"]]

    cmp_block("总分", base["overall"], cur["overall"], methods, args.threshold)

    print("\n" + "-" * 56)
    print("分品类")
    cats = [c for c in cur["by_category"] if c in base["by_category"]]
    for cat in cats:
        cmp_block(f"[{cat}]", base["by_category"][cat], cur["by_category"][cat],
                  methods, args.threshold)

    # ── 退化告警汇总 ──
    regressions = []
    for m in methods:
        for k in TOP_KS:
            key = f"Recall@{k}"
            b = base["overall"][m].get(key)
            c = cur["overall"][m].get(key)
            if b is not None and c is not None and (b - c) > args.threshold:
                regressions.append(f"{m} {key}: {b:.0%} → {c:.0%} ({c-b:+.0%})")

    print("\n" + "=" * 56)
    if regressions:
        print(f"{RED}⚠ 检测到 {len(regressions)} 项总分退化：{RESET}")
        for r in regressions:
            print(f"  {RED}- {r}{RESET}")
        sys.exit(1)   # 非零退出，方便 CI / 脚本里卡门禁
    else:
        print(f"{GREEN}✓ 总分无退化{RESET}")


if __name__ == "__main__":
    main()
