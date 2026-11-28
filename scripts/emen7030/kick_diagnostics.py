"""Summarize how much each kicking run actually changed its policy.

    python3 scripts/emen7030/kick_diagnostics.py            # every run
    python3 scripts/emen7030/kick_diagnostics.py matched    # one config

Reads logs/emen7030/kick/<config>/s<seed>/latest/{metrics.jsonl,baseline.json}
and logs/emen7030/results/kick-*-course.json.  Standard library only.
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path("logs/emen7030")


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    return f"min {min(values):.4g} median {statistics.median(values):.4g} max {max(values):.4g}"


def run_summary(run: Path) -> list[str]:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line]
    lines = [f"  iterations logged: {len(rows)}  (last {rows[-1]['iteration'] if rows else '-'})"]
    stages = collections.Counter(row.get("stage") for row in rows)
    lines.append(f"  stages: {dict(stages)}")
    candidates = [row for row in rows if "trust_passed" in row]
    passed = [row for row in candidates if row["trust_passed"]]
    evaluated = [row for row in rows if "evaluation" in row]
    accepted = [row for row in evaluated if row.get("accepted")]
    lines.append(
        f"  policy candidates: {len(candidates)}  trust passed: {len(passed)}"
        f"  evaluated: {len(evaluated)}  accepted: {len(accepted)}"
    )
    if candidates:
        buckets = collections.Counter(row["iteration"] // 1000 for row in candidates)
        lines.append(
            f"  first candidate at iteration {candidates[0]['iteration']};"
            f" candidates per 1000 iterations: {[buckets.get(k, 0) for k in range(max(buckets) + 1)]}"
        )
    gated = [row for row in rows if row.get("stage") == "awaiting_world_model_validation"]
    if gated:
        limits = {"world_rmse": 0.15, "ball_position_rmse": 0.2, "joint_position_rmse": 0.06,
                  "base_height_rmse": 0.02, "base_orientation_rmse": 0.12, "critic_relative_rmse": 0.35}
        failing = collections.Counter(
            key for row in gated for key, limit in limits.items() if row.get(key, 0) > limit
        )
        lines.append(f"  gate failures while waiting (default limits): {dict(failing)}")
    lines.append(f"  step fraction (passed): {describe([r.get('step_fraction') for r in passed])}")
    lines.append(f"  action delta rms (all): {describe([r.get('action_delta_rms') for r in candidates])}")
    lines.append(f"  actor grad norm: {describe([r.get('actor_grad_norm') for r in candidates])}")
    lines.append(f"  anchor loss: {describe([r.get('anchor_loss') for r in candidates])}")
    if evaluated:
        success = [row["evaluation"]["verified_success_rate"] for row in evaluated]
        falls = [row["evaluation"]["fall_rate"] for row in evaluated]
        lines.append(
            f"  validation success first {success[0]:.2f} last {success[-1]:.2f} max {max(success):.2f}"
            f"  | falls first {falls[0]:.2f} last {falls[-1]:.2f}"
        )
        lines.append(f"  accepted at iterations: {[row['iteration'] for row in accepted][:20]}")
    if rows:
        last = rows[-1]
        lines.append(
            f"  final: actor lr {last.get('actor_learning_rate')}  world_rmse {last.get('world_rmse', 0):.3f}"
            f"  critic_rel_rmse {last.get('critic_relative_rmse', 0):.3f}"
            f"  replay episodes {last.get('training_replay_episodes')}"
        )
        added = sum(row.get("online_successes_added", 0) for row in rows)
        discarded = sum(row.get("online_unsuccessful_discarded", 0) for row in rows)
        lines.append(f"  online episodes: {added} successes added, {discarded} failures discarded")
    baseline = run / "baseline.json"
    if baseline.is_file():
        data = json.loads(baseline.read_text())
        lines.append(
            f"  start-of-run validation ({data.get('start', 'reference')}): success"
            f" {data['verified_success_rate']:.2f} falls {data['fall_rate']:.2f}"
        )
    return lines


def main(argv: list[str]) -> int:
    wanted = set(argv)
    runs = sorted(p for p in ROOT.glob("kick/*/s*/latest") if p.is_dir())
    if not runs:
        print("No kicking runs under", ROOT / "kick")
        return 1
    for run in runs:
        config, seed = run.parts[-3], run.parts[-2]
        if wanted and config not in wanted:
            continue
        print(f"== {config} {seed} ({run.resolve().name})")
        try:
            print("\n".join(run_summary(run)))
        except (OSError, ValueError, KeyError) as exc:
            print(f"  could not read: {exc}")
        course = ROOT / "results" / f"kick-{config}-{seed}-course.json"
        if course.is_file():
            report = json.loads(course.read_text())
            overall = report["overall"]
            print(
                f"  OFFICIAL: success {overall['success_rate']:.3f} progress {overall['mean_progress']:.3f}"
                f" score {report['task_score_out_of_15']:.2f} {overall['event_counts']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
