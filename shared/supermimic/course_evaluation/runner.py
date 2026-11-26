"""Run the Q1 course evaluation protocol for kicking or pole weaving."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .protocol import DEFAULT_EPISODES, evaluation_plan, summarize, write_reports


def _checkpoint_identity(path: Path) -> dict:
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"checkpoint_path": str(path), "checkpoint_sha256": digest}


def kicking_verified_success(cause, touched, post_touch_progress_m, first_touch_s, elapsed_s):
    return bool(
        cause == "goal" and touched and post_touch_progress_m >= 0.10
        and first_touch_s is not None and elapsed_s - first_touch_s >= 1.0
    )


def kicking_progress(touched, effective_kick, verified_success):
    return 1.0 if verified_success else 0.75 if effective_kick else 0.50 if touched else 0.0


def _kicking_episode(player, case, plan_row: dict, *, duration_s: float) -> dict:
    from evaluate_q1 import foot_gap, has_foot_contact, place_case

    randomized = dict(case)
    randomized["seed"] = plan_row["seed"]
    randomized["position_offset_xy_m"] = plan_row["position_offset_xy_m"]
    randomized["yaw_offset_deg"] = plan_row["yaw_offset_deg"]
    place_case(player, randomized)
    foot_bodies = {player.model.body(name).id for name in player.cfg["asset"]["foot_names"]}
    foot_geoms = {
        geom for geom in range(player.model.ngeom)
        if player.model.geom_bodyid[geom] in foot_bodies and player.model.geom_contype[geom]
    }
    ball_geom = player.model.geom("soccer_ball").id
    goal = np.array([7.0, 0.0])
    initial_distance = float(np.linalg.norm(player.data.qpos[player.ball_addr:player.ball_addr + 2] - goal))
    initial_robot_xy = player.data.qpos[player.root_addr:player.root_addr + 2].copy()
    initial_ball_xy = player.data.qpos[player.ball_addr:player.ball_addr + 2].copy()
    reached = False
    touched = False
    first_touch_s = None
    progress_at_touch = 0.0
    max_progress = 0.0
    post_touch_progress = 0.0
    cause = None
    max_steps = round(duration_s / player.model.opt.timestep)
    for physics_step in range(max_steps):
        cause = player.step(auto_reset=False)
        if cause:
            break
        ball_xy = player.data.qpos[player.ball_addr:player.ball_addr + 2]
        progress_now = initial_distance - float(np.linalg.norm(ball_xy - goal))
        max_progress = max(max_progress, progress_now)
        if has_foot_contact(player, foot_geoms, ball_geom) and not touched:
            touched = True
            first_touch_s = (physics_step + 1) * player.model.opt.timestep
            progress_at_touch = progress_now
        if touched:
            post_touch_progress = max(post_touch_progress, progress_now - progress_at_touch)
        if foot_gap(player) < 0.12:
            reached = True
    elapsed_s = player.physics_steps * player.model.opt.timestep
    effective = bool(touched and post_touch_progress >= 0.20)
    verified = kicking_verified_success(
        cause, touched, post_touch_progress, first_touch_s, elapsed_s
    )
    progress = kicking_progress(touched, effective, verified)
    return {
        "task": "kicking",
        "case_id": plan_row["case_id"],
        "split": plan_row["split"],
        "seed": plan_row["seed"],
        "initial_conditions": {
            "base_case": {key: case[key] for key in ("distance", "heading_degrees", "ball_xy")},
            "position_offset_xy_m": plan_row["position_offset_xy_m"],
            "yaw_offset_deg": plan_row["yaw_offset_deg"],
            "robot_xy": initial_robot_xy.tolist(),
            "ball_xy": initial_ball_xy.tolist(),
        },
        "success": verified,
        "verified_success": verified,
        "effective_kick": effective,
        "reached_ball": reached,
        "goal": cause == "goal",
        "fall": cause == "fall",
        "timeout": cause == "timeout" or cause is None,
        "out_of_bounds": cause == "out",
        "terminal_cause": cause or "evaluation_horizon",
        "failure_reason": None if verified else cause or "evaluation_horizon",
        "first_touch_s": first_touch_s,
        "completion_time_s": elapsed_s if verified else None,
        "initial_distance_to_goal_m": initial_distance,
        "max_goal_progress_m": max_progress,
        "post_touch_progress_m": post_touch_progress,
        "progress": progress,
        "steps": player.physics_steps,
    }


def evaluate_kicking(checkpoint: Path, plan: list[dict], *, duration_s: float) -> tuple[list[dict], dict]:
    import torch
    from evaluate_q1 import fixed_cases
    from q1_soccer.play import StudentPlayback

    torch.set_num_threads(2)
    checkpoint = Path(checkpoint).resolve()
    identity = _checkpoint_identity(checkpoint)
    playback = StudentPlayback(checkpoint, reset_mode="default")
    player = playback.player
    base_cases = fixed_cases()
    rows = []
    per_split_index = {"nominal": 0, "held_out": 0}
    for plan_row in plan:
        index = per_split_index[plan_row["split"]] % len(base_cases)
        per_split_index[plan_row["split"]] += 1
        base_case = base_cases[index]
        try:
            row = _kicking_episode(player, base_case, plan_row, duration_s=duration_s)
        except Exception as exc:
            row = {
                "task": "kicking",
                "case_id": plan_row["case_id"],
                "split": plan_row["split"],
                "seed": plan_row["seed"],
                "success": False,
                "progress": 0.0,
                "status": "invalid",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "completion_time_s": None,
                "initial_conditions": {
                    "base_case_index": index,
                    "position_offset_xy_m": plan_row["position_offset_xy_m"],
                    "yaw_offset_deg": plan_row["yaw_offset_deg"],
                },
            }
        row["checkpoint"] = identity
        row["episode"] = plan_row["episode"]
        rows.append(row)
    return rows, identity


def evaluate_pole(checkpoint: Path, plan: list[dict], *, mode: str, device: str, output: Path) -> tuple[list[dict], dict]:
    from pole_task.inference import load_pole_actor
    from pole_task.source_playback import load_course_bundle
    from pole_task.source_runtime import run_source_episode

    actor, identity = load_pole_actor(checkpoint, device)
    output_dir = output.parent / "pole-references"
    robot, motions, cases, config = load_course_bundle(
        Path("courses/pole-weaving/pole_task/config.json"),
        output_dir,
        device=device,
        include_grading_cases=mode == "grading",
    )
    nominal_case = next(case for case in cases.values() if case.case_id == "nominal-01")
    held_out_case = (
        next(case for case in cases.values() if case.split == "held_out")
        if mode == "grading" else nominal_case
    )
    case_by_split = {
        "nominal": nominal_case,
        "held_out": held_out_case,
    }
    clip_by_identity = {case.identity: index for index, case in enumerate(motions.cases)}
    rows = []
    for plan_row in plan:
        case = case_by_split[plan_row["split"]]
        try:
            episode = run_source_episode(
                actor,
                robot,
                motions,
                case,
                clip_by_identity[case.identity],
                output_dir / "course-evaluation.xml",
                start_frame=0,
                seed=plan_row["seed"],
                device=device,
                observation_noise=False,
                action_noise=0.0,
                initial_position_offset_xy_m=tuple(plan_row["position_offset_xy_m"]),
                initial_yaw_offset_deg=plan_row["yaw_offset_deg"],
            )
            result = dict(episode.result)
        except Exception as exc:
            result = {
                "success": False,
                "progress": 0.0,
                "status": "invalid",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "completion_time_s": None,
            }
        success = bool(result["success"])
        result.update({
            "task": "pole-weaving",
            "case_id": plan_row["case_id"],
            "split": plan_row["split"],
            "seed": plan_row["seed"],
            "episode": plan_row["episode"],
            "checkpoint": identity,
            "initial_conditions": {
                "base_case": case.case_id,
                "position_offset_xy_m": plan_row["position_offset_xy_m"],
                "yaw_offset_deg": plan_row["yaw_offset_deg"],
            },
            "progress": float(result.get("progress", 0.0)),
            "completion_time_s": result.get("completion_time_s") if success else None,
            "failure_reason": None if success else result.get("failure_reason") or (
                "pole_collision" if result.get("pole_collision") else
                "fall" if result.get("fall") else "route_incomplete"
            ),
        })
        rows.append(result)
    return rows, identity


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("kicking", "pole-weaving"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("diagnostic", "grading"), default="diagnostic")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--seed-manifest", type=Path)
    parser.add_argument("--position-jitter-m", type=float, default=0.05)
    parser.add_argument("--yaw-jitter-deg", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.mode == "grading" and args.seed_manifest is None:
        parser.error("official grading requires a staff-provided --seed-manifest")
    manifest = json.loads(args.seed_manifest.read_text()) if args.seed_manifest else None
    plan = evaluation_plan(
        task=args.task,
        episodes=args.episodes,
        seed=args.seed,
        mode=args.mode,
        position_jitter_m=args.position_jitter_m,
        yaw_jitter_deg=args.yaw_jitter_deg,
        seed_manifest=manifest,
    )
    if args.task == "kicking":
        rows, checkpoint_identity = evaluate_kicking(args.checkpoint, plan, duration_s=args.duration)
    else:
        rows, checkpoint_identity = evaluate_pole(
            args.checkpoint, plan, mode=args.mode, device=args.device, output=args.output
        )
    result = summarize(rows, task=args.task, mode=args.mode, checkpoint=checkpoint_identity)
    result["config"] = {
        "episodes": args.episodes,
        "seed_start": None if manifest else args.seed,
        "seed_manifest_sha256": hashlib.sha256(args.seed_manifest.read_bytes()).hexdigest() if args.seed_manifest else None,
        "position_jitter_m": args.position_jitter_m,
        "yaw_jitter_deg": args.yaw_jitter_deg,
        "duration_s": args.duration if args.task == "kicking" else None,
    }
    json_path, csv_path = write_reports(result, args.output)
    print(json.dumps({
        "task": args.task,
        "mode": args.mode,
        "task_score_out_of_15": result["task_score_out_of_15"],
        "success_rate": result["overall"]["success_rate"],
        "json": str(json_path),
        "csv": str(csv_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
