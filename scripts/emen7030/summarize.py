"""Merge EMEN 7030 stress/acceptance results into one CSV.

    python scripts/emen7030/summarize.py logs/emen7030/results

Writes summary.csv (one row per run x condition x course, from each stress
summary) and episodes.csv (one row per stress episode, for paired tests).
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

TAG = re.compile(r"^(?P<config>.+)-s(?P<seed>\d+)-stress\.json$")


def main(results: Path) -> int:
    summary_rows, episode_rows = [], []
    for path in sorted(results.glob("*-stress.json")):
        match = TAG.match(path.name)
        if not match:
            continue
        config, seed = match["config"], int(match["seed"])
        report = json.loads(path.read_text())
        acceptance_path = results / f"{config}-s{seed}-acceptance.json"
        accepted = (
            json.loads(acceptance_path.read_text()).get("success")
            if acceptance_path.is_file()
            else None
        )
        for row in report["summary"]:
            summary_rows.append(
                {"config": config, "train_seed": seed, "acceptance": accepted, **row}
            )
        for episode in report["episodes"]:
            episode_rows.append(
                {
                    "config": config,
                    "train_seed": seed,
                    "condition": episode["condition"],
                    "case_id": episode["case_id"],
                    "stress_seed": episode["seed"],
                    "success": episode["success"],
                    "fall": episode["fall"],
                    "pole_collision": episode["pole_collision"],
                    "progress": episode["progress"],
                    "min_pole_clearance_m": episode["min_pole_clearance_m"],
                    "root_xy_rmse_m": episode["root_xy_rmse_m"],
                    "pushes": episode["pushes"],
                }
            )
    if not summary_rows:
        print(f"No *-stress.json files in {results}", file=sys.stderr)
        return 1
    for name, rows in (("summary.csv", summary_rows), ("episodes.csv", episode_rows)):
        with open(results / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(summary_rows)} summary rows, {len(episode_rows)} episodes -> {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "logs/emen7030/results")))
