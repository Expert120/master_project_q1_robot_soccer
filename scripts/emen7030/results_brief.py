"""Compact EMEN 7030 results table for a terminal photo.

    python3 scripts/emen7030/results_brief.py

Reads logs/emen7030/results/{course,summary}.csv (written by summarize.py).
Standard library only.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/emen7030/results")


def read(name):
    path = RESULTS / name
    return list(csv.DictReader(path.open())) if path.is_file() else []


def main() -> int:
    course = read("course.csv")
    print("OFFICIAL 40-episode evaluation (score /15 = 10*success + 5*progress)")
    print(f"  {'task':8} {'config':20} {'seed':8} {'success':>8} {'progress':>9} {'score':>6}  events")
    for row in sorted(course, key=lambda r: (r["task"], r["config"], r["train_seed"])):
        events = {k[6:]: v for k, v in row.items() if k.startswith("count_") and v not in ("", None)}
        print(
            f"  {row['task'][:8]:8} {row['config'][:20]:20} {row['train_seed']:8} "
            f"{float(row['success_rate']):8.3f} {float(row['mean_progress']):9.3f} "
            f"{float(row['task_score_out_of_15']):6.2f}  {events}"
        )
    stress = read("summary.csv")
    if stress:
        print("\nPOLE STRESS TEST (mean over training seeds and both courses)")
        groups = defaultdict(list)
        for row in stress:
            groups[(row["config"], row["condition"])].append(row)
        conditions = sorted({row["condition"] for row in stress})
        configs = sorted({row["config"] for row in stress})
        print(f"  {'condition':18} " + " ".join(f"{c[:20]:>20}" for c in configs))
        for condition in conditions:
            cells = []
            for config in configs:
                rows = groups.get((config, condition), [])
                if not rows:
                    cells.append(f"{'-':>20}")
                    continue
                success = statistics.mean(float(r["success_rate"]) for r in rows)
                clearance = [float(r["clearance_mean_m"]) for r in rows if r["clearance_mean_m"] not in ("", "nan")]
                gap = f"{100 * statistics.mean(clearance):.1f}cm" if clearance else "-"
                seeds = len({r["train_seed"] for r in rows})
                cells.append(f"{100 * success:5.0f}% {gap:>7} n{seeds:<2}".rjust(20))
            print(f"  {condition[:18]:18} " + " ".join(cells))
        print("  cell = success rate, mean pole clearance, number of training seeds")
    if not course and not stress:
        print("No results yet in", RESULTS)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
