"""Binding comparison of the submitted kicking policy and the ES attempt.

    python scripts/emen7030/compare_final.py --challenger logs/emen7030/es/es-main/best.pt

Both policies play the SAME 600 course-style standing starts with NEW seeds
9_400_000+ (never used for training, validation or the earlier selection).
Rule fixed before the attempt (2026-12-04): the challenger replaces the
submitted policy only if it wins more games AND a two-sided Fisher exact test
gives p < 0.05.  Official course-evaluation scores are not used.
Writes logs/emen7030/results/kick-final-comparison.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_kick import load_policy  # noqa: E402

SUBMITTED = Path("logs/emen7030/kick/matched-lr1e-4/s7030102/q1-robot-supermimic-20261130-223653/best.pt")
SEED = 9_400_000


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, default=SUBMITTED)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--seed", type=int, default=SEED, help="first seed of the comparison block")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("logs/emen7030/results/kick-final-comparison.json"))
    args = parser.parse_args(argv)
    from q1_soccer.rollout import NativeRollouts
    from q1_soccer.starts import PUBLIC_EVALUATION_SEEDS

    seeds = [args.seed + i for i in range(args.episodes)]
    assert not set(seeds) & set(PUBLIC_EVALUATION_SEEDS)
    rollouts = NativeRollouts(args.workers)
    rows = {}
    for role, path in (("incumbent", args.incumbent), ("challenger", args.challenger)):
        policy, iteration = load_policy(path)
        summary = rollouts.evaluate(policy, seeds, start="matched")
        wins = round(summary["verified_success_rate"] * len(seeds))
        rows[role] = dict(checkpoint=str(path), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          iteration=iteration, wins=wins, **summary)
        print(f"{role:10} wins {wins}/{len(seeds)} falls {summary['fall_rate']:.3f} timeouts {summary['timeout_rate']:.3f}", flush=True)
    a, b = rows["incumbent"]["wins"], rows["challenger"]["wins"]
    p = float(fisher_exact([[b, len(seeds) - b], [a, len(seeds) - a]])[1])
    replace = b > a and p < 0.05
    report = dict(rule="challenger replaces incumbent only if more wins and Fisher exact p < 0.05",
                  seeds=[seeds[0], seeds[-1]], fisher_p=p, replace=replace, **rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nFisher p = {p:.4f}")
    print("DECISION:", "REPLACE with the ES policy" if replace else "KEEP the submitted policy", "->", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
