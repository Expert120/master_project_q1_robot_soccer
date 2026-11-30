"""Run the Q1 course evaluation protocol for kicking or pole weaving."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from .protocol import (
    DEFAULT_EPISODES,
    DEFAULT_POSITION_JITTER_M,
    DEFAULT_YAW_JITTER_DEG,
    evaluation_plan,
    summarize,
    write_reports,
)

KICKING_DURATION_S = 60.0


def _print_episode_progress(task: str, completed: int, total: int, started_at: float) -> None:
    width = 24
    filled = round(width * completed / total)
    bar = "█" * filled + "░" * (width - filled)
    elapsed = time.monotonic() - started_at
    print(
        f"\r{task} 测评 [{bar}] {completed}/{total}  已用时 {elapsed:.0f}s",
        end="\n" if completed == total else "",
        file=sys.stderr,
        flush=True,
    )


def _checkpoint_identity(path: Path) -> dict:
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"checkpoint_path": str(path), "checkpoint_sha256": digest}


def format_console_report(result: dict, json_path: Path, csv_path: Path) -> str:
    """Format a concise human-readable summary for both course tasks."""
    task = result["task"]
    summary = result["overall"]
    checkpoint_info = result["checkpoint"]
    checkpoint = Path(checkpoint_info.get("checkpoint_path", checkpoint_info.get("policy_entry", "custom policy"))).name
    seeds = [row["seed"] for row in result["episodes"] if row.get("seed") is not None]
    seed_range = f"{min(seeds)}–{max(seeds)}" if seeds else "N/A"
    interval = summary["success_rate_ci95_wilson"]
    interval_text = (
        f"{100 * interval[0]:.1f}%–{100 * interval[1]:.1f}%" if interval else "N/A"
    )
    completion_time = summary["mean_successful_completion_time_s"]
    completion_text = f"{completion_time:.1f} s" if completion_time is not None else "N/A"
    lines = [
        f"Q1 测评报告 · {'踢球' if task == 'kicking' else 'S 型绕杆'}",
        f"策略  {checkpoint}  |  评测回合  {summary['episodes']}  |  固定种子  {seed_range}",
        "",
        "结果",
        f"  成功率       {100 * summary['success_rate']:.1f}% ({summary['successes']}/{summary['episodes']})   Wilson 95% CI: {interval_text}",
        f"  平均进度     {summary['mean_progress']:.2f} / 1.00",
        f"  任务得分     {result['task_score_out_of_15']:.1f} / 15",
        f"  平均完成时间  {completion_text}           成功回合 {summary['successful_completion_time_count']}",
        "",
        "任务指标",
    ]
    counts = summary["event_counts"]
    means = summary["diagnostic_means"]
    if task == "kicking":
        lines.append(
            "  有效踢球  {}/{}   进球 {}/{}   摔倒 {}/{}".format(
                counts.get("effective_kick", 0), summary["episodes"],
                counts.get("goal", 0), summary["episodes"],
                counts.get("fall", 0), summary["episodes"],
            )
        )
        lines.append(
            "  超时      {}/{}   出界 {}/{}".format(
                counts.get("timeout", 0), summary["episodes"],
                counts.get("out_of_bounds", 0), summary["episodes"],
            )
        )
    else:
        lines.append(
            f"  正确通过杆数  {means.get('poles_correctly_passed', 0):.2f} / 3   "
            f"终点误差 {means.get('endpoint_distance_m', 0):.2f} m   "
            f"轨迹 RMSE {means.get('root_xy_rmse_m', 0):.2f} m"
        )
        lines.append(
            "  碰撞 {}/{}   摔倒 {}/{}".format(
                counts.get("pole_collision", 0), summary["episodes"],
                counts.get("fall", 0), summary["episodes"],
            )
        )
    lines.extend(["", "报告文件", f"  JSON  {json_path}", f"  CSV   {csv_path}"])
    return "\n".join(lines)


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


def evaluate_kicking(checkpoint: Path | None, plan: list[dict], *, duration_s: float, custom_policy=None, device="cpu") -> tuple[list[dict], dict]:
    import torch
    from evaluate_q1 import fixed_cases
    from q1_soccer.play import StudentPlayback

    torch.set_num_threads(2)
    if custom_policy is None:
        checkpoint = Path(checkpoint).resolve()
        identity = _checkpoint_identity(checkpoint)
        playback = StudentPlayback(checkpoint, reset_mode="default")
        player = playback.player
    else:
        from expert.control import BoundedSoccerPlayer
        from expert.runtime import ROOT as EXPERT_ROOT
        import yaml

        cfg = yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())
        player = BoundedSoccerPlayer(seed=42, reset_mode="default", policy=torch.nn.Identity())
        class PolicyBridge:
            def __call__(self, observation, history):
                state = {"observation": observation[0].detach().cpu().numpy().copy(), "history": history[0].detach().cpu().numpy().copy()}
                return torch.as_tensor(custom_policy.act(state), dtype=torch.float32).unsqueeze(0)
        player.policy = PolicyBridge()
        identity = custom_policy.identity
    base_cases = fixed_cases()
    rows = []
    started_at = time.monotonic()
    total = len(plan)
    print(f"开始踢球测评，共 {total} 回合。", file=sys.stderr, flush=True)
    for index, plan_row in enumerate(plan):
        base_case = base_cases[index % len(base_cases)]
        try:
            if custom_policy is not None:
                custom_policy.reset(plan_row["seed"])
            row = _kicking_episode(player, base_case, plan_row, duration_s=duration_s)
        except Exception as exc:
            row = {
                "task": "kicking",
                "case_id": plan_row["case_id"],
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
        _print_episode_progress("踢球", index + 1, total, started_at)
    return rows, identity


def evaluate_pole(checkpoint: Path | None, plan: list[dict], *, device: str, output: Path, custom_policy=None) -> tuple[list[dict], dict]:
    import torch
    from pole_task.inference import load_pole_actor
    from pole_task.source_playback import load_course_bundle
    from pole_task.source_runtime import run_source_episode

    if custom_policy is None:
        actor, identity = load_pole_actor(checkpoint, device)
    else:
        actor = None
        identity = custom_policy.identity
    output_dir = output.parent / "pole-references"
    robot, motions, cases, config = load_course_bundle(
        Path("courses/pole-weaving/pole_task/config.json"),
        output_dir,
        device=device,
        include_grading_cases=False,
    )
    case = cases["nominal-01"]
    clip_by_identity = {case.identity: index for index, case in enumerate(motions.cases)}
    rows = []
    started_at = time.monotonic()
    total = len(plan)
    print(f"开始绕杆测评，共 {total} 回合。", file=sys.stderr, flush=True)
    for index, plan_row in enumerate(plan):
        try:
            if custom_policy is not None:
                custom_policy.reset(plan_row["seed"])
                def actor(history, goal):
                    state = {"history": history[0].detach().cpu().numpy().copy(), "goal": goal[0].detach().cpu().numpy().copy()}
                    return torch.as_tensor(custom_policy.act(state), dtype=torch.float32, device=device).unsqueeze(0)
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
        _print_episode_progress("绕杆", index + 1, total, started_at)
    return rows, identity


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("kicking", "pole-weaving"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--policy", help="Student policy factory in module:factory form")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.policy and not args.checkpoint:
        parser.error("--checkpoint is required unless --policy is provided")
    try:
        plan = evaluation_plan(task=args.task, episodes=args.episodes)
    except ValueError as exc:
        parser.error(str(exc))
    from .custom_policy import load_custom_policy
    custom_policy = load_custom_policy(args.policy, args.checkpoint, args.device) if args.policy else None
    if args.task == "kicking":
        rows, checkpoint_identity = evaluate_kicking(args.checkpoint, plan, duration_s=KICKING_DURATION_S, custom_policy=custom_policy, device=args.device)
    else:
        rows, checkpoint_identity = evaluate_pole(
            args.checkpoint, plan, device=args.device, output=args.output, custom_policy=custom_policy
        )
    mode = "self_assessment" if args.episodes == DEFAULT_EPISODES else "diagnostic"
    result = summarize(rows, task=args.task, mode=mode, checkpoint=checkpoint_identity)
    result["config"] = {
        "episodes": args.episodes,
        "position_jitter_m": DEFAULT_POSITION_JITTER_M,
        "yaw_jitter_deg": DEFAULT_YAW_JITTER_DEG,
        "duration_s": KICKING_DURATION_S if args.task == "kicking" else None,
    }
    json_path, csv_path = write_reports(result, args.output)
    print(format_console_report(result, json_path, csv_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
