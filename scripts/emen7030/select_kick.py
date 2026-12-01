"""Pick the final kicking checkpoint on a held-out matched validation suite.

    python scripts/emen7030/select_kick.py                 # every finished kicking run
    python scripts/emen7030/select_kick.py --episodes 60 --workers 8

Each candidate (best.pt of every finished run under logs/emen7030/kick) plays
the same course-style standing starts (q1_soccer.starts.matched_case) with
seeds 9_300_000+ — disjoint from the training validation seeds (9_100_000+),
the online-data seeds (3_000_000+) and the public course-evaluation seeds
(20261103-20261142).  The official course evaluation is never used for the
choice.  Ranking: verified success rate, then fall rate (lower), then mean
post-touch progress.  Writes logs/emen7030/results/kick-selection.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import yaml

SELECTION_SEED = 9_300_000
ROOT = Path("logs/emen7030")


def candidates() -> list[tuple[str, Path]]:
    rows = []
    for marker in sorted(ROOT.glob("kick/*/s*/DONE")):
        run = Path(marker.read_text().strip())
        checkpoint = run / "best.pt"
        if not checkpoint.is_file():
            checkpoint = run / "last.pt"
        if checkpoint.is_file():
            rows.append((f"{marker.parts[-3]}-{marker.parts[-2]}", checkpoint))
    return rows


def load_policy(checkpoint: Path):
    from expert.runtime import ROOT as EXPERT_ROOT
    from q1_soccer.models import VisionPolicy

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())
    policy = VisionPolicy(cfg)
    policy.load_state_dict(saved["actor"], strict=True)
    return policy.eval().requires_grad_(False), saved.get("iteration")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "results/kick-selection.json")
    args = parser.parse_args(argv)
    from q1_soccer.rollout import NativeRollouts
    from q1_soccer.starts import PUBLIC_EVALUATION_SEEDS

    seeds = [SELECTION_SEED + index for index in range(args.episodes)]
    assert not set(seeds) & set(PUBLIC_EVALUATION_SEEDS)
    rollouts = NativeRollouts(args.workers)
    previous = json.loads(args.output.read_text()) if args.output.is_file() else {}
    results = {
        row["tag"]: row for row in previous.get("candidates", [])
        if row.get("seeds") == seeds
    }
    for tag, checkpoint in candidates():
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if tag in results and results[tag]["checkpoint_sha256"] == digest:
            continue
        started = time.monotonic()
        policy, iteration = load_policy(checkpoint)
        summary = rollouts.evaluate(policy, seeds, start="matched")
        results[tag] = dict(
            tag=tag,
            checkpoint=str(checkpoint),
            checkpoint_sha256=digest,
            iteration=iteration,
            **summary,
        )
        print(
            f"{tag:34} success {summary['verified_success_rate']:.3f} falls {summary['fall_rate']:.3f}"
            f" timeouts {summary['timeout_rate']:.3f} ({time.monotonic() - started:.0f} s)",
            flush=True,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"candidates": list(results.values())}, indent=2) + "\n")
    ranked = sorted(
        results.values(),
        key=lambda r: (-r["verified_success_rate"], r["fall_rate"], -r["mean_post_touch_progress"]),
    )
    report = {
        "rule": "max verified success, then min fall rate, then max post-touch progress",
        "selection_seeds": [seeds[0], seeds[-1]],
        "start": "matched (course-style standing starts)",
        "selected": ranked[0]["tag"] if ranked else None,
        "candidates": ranked,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("\nRANKING (held-out matched validation, not the official evaluation)")
    for place, row in enumerate(ranked, 1):
        print(
            f"{place:2}. {row['tag']:34} success {row['verified_success_rate']:.3f}"
            f" falls {row['fall_rate']:.3f} progress {row['mean_post_touch_progress']:.2f}"
        )
    print(f"\nSELECTED: {report['selected']}  -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
