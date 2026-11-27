"""Robustness stress test for a project-trained pole-weaving checkpoint.

The registered acceptance (``pole_task.acceptance``) runs without physics
randomization, pushes, or sensor noise, so every seed gives an identical
rollout.  This module re-runs the registered courses under a ladder of
increasingly hard conditions and records, per episode:

* success / fall / pole collision / route completion (same definitions as the
  registered evaluation),
* progress: fraction of the reference route reached before termination,
* minimum pole clearance: the smallest signed distance between any robot
  collision geom and any course pole over the episode (MuJoCo
  ``mj_geomDistance``; <= 0 means contact).

It reuses ``run_source_episode`` unchanged; only the environment's push
magnitude is scaled.  Training code is not touched.

Example::

    python -m pole_task.stress --checkpoint logs/q1-pole-weaving/pole-demo.pt \
        --trials 10 --workers 2
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from . import COURSE_ROOT, ROOT


@dataclass(frozen=True)
class Condition:
    name: str
    randomize: bool  # physics/PD/delay/encoder randomization (training ranges)
    observation_noise: bool  # source sensor noise model
    push_scale: float  # multiplier on the training push velocity range; 0 = no pushes


CONDITIONS = (
    Condition("nominal", False, False, 0.0),
    Condition("dr", True, False, 0.0),
    Condition("dr+noise+push0.5", True, True, 0.5),
    Condition("dr+noise+push1.0", True, True, 1.0),
    Condition("dr+noise+push1.5", True, True, 1.5),
    Condition("dr+noise+push2.0", True, True, 2.0),
    Condition("dr+noise+push3.0", True, True, 3.0),
)
DEFAULT_CASES = ("nominal-01", "eval-01")
CLEARANCE_SEARCH_M = 1.0  # distances beyond this are reported as this value


def _make_environment_class():
    from .source_environment import SourcePoleEnvironment

    class ClearanceEnvironment(SourcePoleEnvironment):
        """Source environment that also tracks minimum robot-pole clearance."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            model = self.model
            pole_geoms = sorted(self.pole_ids)
            pole_bodies = {int(model.geom_bodyid[g]) for g in pole_geoms}
            self.robot_geoms = [
                g
                for g in range(model.ngeom)
                if int(model.geom_bodyid[g]) not in pole_bodies
                and int(model.geom_bodyid[g]) != 0
                and (model.geom_contype[g] or model.geom_conaffinity[g])
            ]
            if not self.robot_geoms:
                raise ValueError("No robot collision geoms found for clearance")
            self.pole_geom_list = pole_geoms
            self._fromto = np.zeros(6)
            self.min_clearance = math.inf
            self.push_count = 0

        def reset(self, frame: int = 0):
            state = super().reset(frame)
            self.min_clearance = math.inf
            self.push_count = 0
            return state

        def clearance(self) -> float:
            best = CLEARANCE_SEARCH_M
            for pole in self.pole_geom_list:
                for geom in self.robot_geoms:
                    distance = mujoco.mj_geomDistance(
                        self.model, self.data, pole, geom, CLEARANCE_SEARCH_M, self._fromto
                    )
                    if distance < best:
                        best = distance
            return float(best)

        def step(self, action):
            next_state, transition = super().step(action)
            self.min_clearance = min(self.min_clearance, self.clearance())
            # The source runner ends an episode at the first push (a training
            # replay-segment boundary).  For evaluation the robot must keep
            # walking after a push, so count pushes here and hide the flag.
            if transition["pushed"]:
                self.push_count += 1
                transition = {**transition, "pushed": False}
            return next_state, transition

    return ClearanceEnvironment


_WORKER: dict = {}


def _init_worker(checkpoint: str, device: str, scratch: str) -> None:
    import torch

    torch.set_num_threads(1)
    from .inference import load_pole_actor
    from .source_playback import load_course_bundle

    actor, identity = load_pole_actor(Path(checkpoint), device)
    scratch_dir = Path(scratch)
    robot, motions, cases, config = load_course_bundle(
        COURSE_ROOT / "pole_task/config.json", scratch_dir / "references", device=device,
        include_grading_cases=True,
    )
    _WORKER.update(
        actor=actor,
        identity=identity,
        robot=robot,
        motions=motions,
        cases=cases,
        device=device,
        scratch=scratch_dir,
        env_class=_make_environment_class(),
    )


def _run_job(job: tuple[str, str, int]) -> dict:
    import os

    import torch

    from .source_runtime import run_source_episode

    condition_name, case_id, seed = job
    condition = next(c for c in CONDITIONS if c.name == condition_name)
    w = _WORKER
    case = w["cases"][case_id]
    clip = next(i for i, c in enumerate(w["motions"].cases) if c.case_id == case_id)
    scene = w["scratch"] / f"stress-{os.getpid()}.xml"
    environment = w["env_class"](
        case, scene, w["robot"], seed=seed, randomize=condition.randomize
    )
    environment.randomization = replace(
        environment.randomization,
        push_velocity=tuple(
            (low * condition.push_scale, high * condition.push_scale)
            for low, high in environment.randomization.push_velocity
        ),
    )
    if condition.randomize and condition.push_scale == 0.0:
        # Keep physics randomization but never push.
        environment.randomization = replace(
            environment.randomization, push_interval_seconds=(1e9, 1e9)
        )
    torch.manual_seed(seed)  # observation noise uses the global torch RNG
    started = time.time()
    with torch.no_grad():
        episode = run_source_episode(
            w["actor"],
            w["robot"],
            w["motions"],
            case,
            clip,
            scene,
            start_frame=0,
            seed=seed,
            device=w["device"],
            observation_noise=condition.observation_noise,
            action_noise=0.0,
            randomize=condition.randomize,
            environment=environment,
        )
    result = dict(episode.result)
    pushes = int(environment.push_count)
    causes = [t["terminal_cause"] for t in episode.transitions if t["terminal_cause"]]
    result.update(
        condition=condition.name,
        seed=seed,
        progress=float(episode.frames[-1] + 1) / float(len(case.qpos) - 1)
        if len(episode.frames)
        else 0.0,
        min_pole_clearance_m=float(environment.min_clearance),
        pushes=pushes,
        terminal_cause=causes[-1] if causes else None,
        wall_seconds=round(time.time() - started, 2),
    )
    return result


def summarize(results: list[dict]) -> list[dict]:
    rows = []
    order = [c.name for c in CONDITIONS]
    keys = sorted({(r["condition"], r["case_id"]) for r in results},
                  key=lambda k: (order.index(k[0]), k[1]))
    for condition, case_id in keys:
        group = [r for r in results if r["condition"] == condition and r["case_id"] == case_id]
        clearance = np.asarray([r["min_pole_clearance_m"] for r in group])
        rows.append(
            {
                "condition": condition,
                "case_id": case_id,
                "episodes": len(group),
                "success_rate": float(np.mean([r["success"] for r in group])),
                "fall_rate": float(np.mean([r["fall"] for r in group])),
                "collision_rate": float(np.mean([r["pole_collision"] for r in group])),
                "mean_progress": float(np.mean([r["progress"] for r in group])),
                "clearance_mean_m": float(clearance.mean()),
                "clearance_min_m": float(clearance.min()),
                "rmse_mean_m": float(np.mean([r["root_xy_rmse_m"] for r in group])),
            }
        )
    return rows


def format_table(rows: list[dict]) -> str:
    header = (
        f"{'condition':<18} {'case':<11} {'n':>3} {'success':>8} {'fall':>6} "
        f"{'hit':>6} {'progress':>9} {'clr_mean':>9} {'clr_min':>8} {'rmse':>6}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['condition']:<18} {r['case_id']:<11} {r['episodes']:>3} "
            f"{r['success_rate']:>8.0%} {r['fall_rate']:>6.0%} {r['collision_rate']:>6.0%} "
            f"{r['mean_progress']:>9.0%} {r['clearance_mean_m']:>9.3f} "
            f"{r['clearance_min_m']:>8.3f} {r['rmse_mean_m']:>6.3f}"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--trials", type=int, default=10, help="seeds per condition and case")
    parser.add_argument("--seed", type=int, default=7030000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    parser.add_argument(
        "--conditions", nargs="+", default=[c.name for c in CONDITIONS],
        choices=[c.name for c in CONDITIONS],
    )
    parser.add_argument("--output", type=Path, help="JSON output path")
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output or (
        ROOT / "logs/q1-pole-weaving/stress" / f"{checkpoint.stem}-stress.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.parent / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    jobs = []
    for condition in args.conditions:
        deterministic = condition == "nominal"
        trials = 1 if deterministic else args.trials  # nominal is seed-independent
        for case_id in args.cases:
            for trial in range(trials):
                jobs.append((condition, case_id, args.seed + trial))

    print(f"{len(jobs)} episodes on {args.workers} worker(s)", flush=True)
    started = time.time()
    results = []
    initargs = (str(checkpoint), args.device, str(scratch))
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers, _init_worker, initargs) as pool:
            for index, result in enumerate(pool.imap_unordered(_run_job, jobs), 1):
                results.append(result)
                print(f"[{index}/{len(jobs)}] {result['condition']} {result['case_id']} "
                      f"seed={result['seed']} success={result['success']} "
                      f"clearance={result['min_pole_clearance_m']:.3f}", flush=True)
    else:
        _init_worker(*initargs)
        for index, job in enumerate(jobs, 1):
            result = _run_job(job)
            results.append(result)
            print(f"[{index}/{len(jobs)}] {result['condition']} {result['case_id']} "
                  f"seed={result['seed']} success={result['success']} "
                  f"clearance={result['min_pole_clearance_m']:.3f}", flush=True)

    rows = summarize(results)
    report = {
        "checkpoint": str(checkpoint),
        "seed": args.seed,
        "trials": args.trials,
        "conditions": [c.__dict__ for c in CONDITIONS if c.name in args.conditions],
        "summary": rows,
        "episodes": sorted(results, key=lambda r: (r["condition"], r["case_id"], r["seed"])),
        "wall_seconds": round(time.time() - started, 1),
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print()
    print(format_table(rows))
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
