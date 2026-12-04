"""Which foot touches the ball?  Foot-use statistics for the EMEN 7030 report.

    python scripts/emen7030/foot_use.py dataset
        expert successes in shared/supermimic/expert/datasets/q1_bounded_v1
    python scripts/emen7030/foot_use.py policy --checkpoint <best.pt> --name <label> [--episodes 120]
        our policy from course-style standing starts (seeds 9_700_000+, never the
        public evaluation seeds), outcomes split into goal / fall / out / timeout

A touch is a physics substep with real foot-ball contact.  For the dataset the
foot is recovered with forward kinematics: the foot body nearest the ball at
that instant.  For policy rollouts the contacting geom's body names the foot.
Reported per group: share of games touched with left only / right only / both,
touches per foot, the first-touch foot, and whether the first touch used the
foot on the ball's side (ball left or right of the robot's heading).
Writes logs/emen7030/results/foot-use-<name>.json.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import multiprocessing
from pathlib import Path

import numpy as np

SEED = 9_700_000
DATASET = Path("shared/supermimic/expert/datasets/q1_bounded_v1")


def foot_names():
    import yaml
    from expert.runtime import ROOT as EXPERT_ROOT

    cfg = yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())
    return cfg["asset"]["foot_names"]


def side_of_ball(qpos, root, ball):
    """+1 ball left of heading, -1 right (robot frame), from a wxyz root quaternion."""
    w, x, y, z = qpos[root + 3:root + 7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    rel = qpos[ball:ball + 2] - qpos[root:root + 2]
    lateral = -np.sin(yaw) * rel[0] + np.cos(yaw) * rel[1]
    return 1 if lateral > 0 else -1


def label(name, names):
    return "left" if name == names[0] or "left" in name.lower() or name.lower().startswith("l") else "right"


def summarise(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["outcome"]].append(row)
        groups["all"].append(row)
    out = {}
    for key, items in sorted(groups.items()):
        touched = [r for r in items if r["touches"]["left"] + r["touches"]["right"] > 0]
        n = len(items)
        pattern = collections.Counter(
            "both" if r["touches"]["left"] and r["touches"]["right"] else
            "left only" if r["touches"]["left"] else "right only" for r in touched)
        first = collections.Counter(r["first_foot"] for r in touched)
        same_side = [r["first_foot_matches_ball_side"] for r in touched if r["first_foot_matches_ball_side"] is not None]
        out[key] = dict(
            games=n,
            touched_ball=len(touched),
            pattern={k: pattern.get(k, 0) for k in ("left only", "right only", "both")},
            first_touch_foot=dict(first),
            mean_touch_substeps=dict(
                left=float(np.mean([r["touches"]["left"] for r in touched])) if touched else 0.0,
                right=float(np.mean([r["touches"]["right"] for r in touched])) if touched else 0.0),
            first_touch_uses_ball_side_foot=(float(np.mean(same_side)) if same_side else None),
        )
    return out


def dataset_rows(directory: Path):
    import mujoco
    from expert.runtime import ROOT as EXPERT_ROOT

    model = mujoco.MjModel.from_xml_path(str(EXPERT_ROOT / "resources/q1_description/q1_soccer.xml"))
    data = mujoco.MjData(model)
    names = foot_names()
    feet = [model.body(n).id for n in names]
    root = int(model.jnt_qposadr[np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]])
    ball = int(model.jnt_qposadr[model.body("ball").jntadr[0]]) if model.body("ball").jntnum else None
    rows = []
    for line in (directory / "index.jsonl").read_text().splitlines():
        entry = json.loads(line)
        meta = json.loads((directory / f"{entry['episode_id']}.json").read_text())
        with np.load(directory / f"{entry['episode_id']}.npz") as shard:
            qpos, contact = shard["qpos"], shard["foot_ball_contact"]
        if ball is None:
            ball = model.nq - 7
        touches = {"left": 0, "right": 0}
        first_foot, matches = None, None
        for t, step in enumerate(contact):
            if not step.any():
                continue
            data.qpos[:] = qpos[t + 1]
            mujoco.mj_kinematics(model, data)
            ball_xyz = data.qpos[ball:ball + 3]
            near = int(np.argmin([np.linalg.norm(data.xpos[f] - ball_xyz) for f in feet]))
            foot = label(names[near], names)
            touches[foot] += int(step.sum())
            if first_foot is None:
                first_foot = foot
                side = side_of_ball(qpos[t + 1], root, ball)
                matches = (side == 1) == (foot == "left")
        rows.append(dict(episode=entry["episode_id"], split=entry["split"], outcome=meta.get("termination", "?"),
                         touches=touches, first_foot=first_foot, first_foot_matches_ball_side=matches))
    return rows


_POLICY = {}


def _init(state_dict):
    import torch
    import yaml
    from expert.runtime import ROOT as EXPERT_ROOT
    from q1_soccer.models import RuntimePolicy, VisionPolicy

    torch.set_num_threads(1)
    cfg = yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())
    policy = VisionPolicy(cfg)
    policy.load_state_dict(state_dict, strict=True)
    _POLICY["runtime"] = RuntimePolicy(policy.eval().requires_grad_(False))


def _rollout(seed):
    from q1_soccer.starts import make_player

    with contextlib.redirect_stdout(io.StringIO()):
        player, _ = make_player(seed, "matched")
    player.policy = _POLICY["runtime"]
    model, data = player.model, player.data
    names = foot_names()
    foot_bodies = {model.body(n).id: label(n, names) for n in names}
    ball_geom = model.geom("soccer_ball").id
    touches, first_foot, matches = {"left": 0, "right": 0}, None, None
    cause = None
    for _ in range(round(60.0 / model.opt.timestep)):
        cause = player.step(auto_reset=False)
        if cause:
            break
        for c in data.contact[:data.ncon]:
            if c.dist > 0 or ball_geom not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == ball_geom else c.geom1
            body = int(model.geom_bodyid[other])
            while body and body not in foot_bodies:
                body = int(model.body_parentid[body])
            if body in foot_bodies:
                foot = foot_bodies[body]
                touches[foot] += 1
                if first_foot is None:
                    first_foot = foot
                    side = side_of_ball(data.qpos, player.root_addr, player.ball_addr)
                    matches = (side == 1) == (foot == "left")
    return dict(seed=seed, outcome=cause or "timeout", touches=touches, first_foot=first_foot,
                first_foot_matches_ball_side=matches)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("dataset", "policy"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--name", default="policy")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("logs/emen7030/results"))
    args = parser.parse_args(argv)
    if args.mode == "dataset":
        rows, name = dataset_rows(DATASET), "expert-dataset"
    else:
        import torch

        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        seeds = [SEED + i for i in range(args.episodes)]
        with multiprocessing.get_context("spawn").Pool(args.workers, _init, (saved["actor"],)) as pool:
            rows = pool.map(_rollout, seeds)
        name = args.name
    report = dict(source=name, checkpoint=str(args.checkpoint) if args.checkpoint else str(DATASET),
                  summary=summarise(rows), episodes=rows)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"foot-use-{name}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"FOOT USE: {name}")
    for key, s in report["summary"].items():
        print(f"  {key:9} games {s['games']:4}  touched {s['touched_ball']:4}  {s['pattern']}  "
              f"first {s['first_touch_foot']}  ball-side foot first {s['first_touch_uses_ball_side_foot']}")
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
