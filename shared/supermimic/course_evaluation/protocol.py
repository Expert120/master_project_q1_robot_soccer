"""Deterministic episode plans and course-wide report calculations."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

DEFAULT_EPISODES = 40
DEFAULT_POSITION_JITTER_M = 0.05
DEFAULT_YAW_JITTER_DEG = 5.0
PROTOCOL_VERSION = "q1-course-evaluation-v1"


def evaluation_plan(
    *,
    task: str,
    episodes: int = DEFAULT_EPISODES,
    seed: int = 20261103,
    mode: str = "diagnostic",
    position_jitter_m: float = DEFAULT_POSITION_JITTER_M,
    yaw_jitter_deg: float = DEFAULT_YAW_JITTER_DEG,
    seed_manifest: dict | None = None,
) -> list[dict]:
    """Build a reproducible, balanced nominal/held-out episode plan."""
    if episodes <= 0 or episodes % 2:
        raise ValueError("Evaluation episode count must be a positive even number")
    if mode not in {"diagnostic", "grading"}:
        raise ValueError("Evaluation mode must be 'diagnostic' or 'grading'")
    if mode == "grading" and episodes != DEFAULT_EPISODES:
        raise ValueError("Official grading always requires exactly 40 episodes")
    if mode == "grading" and (
        position_jitter_m != DEFAULT_POSITION_JITTER_M
        or yaw_jitter_deg != DEFAULT_YAW_JITTER_DEG
    ):
        raise ValueError("Official grading uses the registered 0.05 m / 5 degree jitter bounds")
    if position_jitter_m < 0 or position_jitter_m > DEFAULT_POSITION_JITTER_M:
        raise ValueError("Position jitter must be between 0 and 0.05 m")
    if yaw_jitter_deg < 0 or yaw_jitter_deg > DEFAULT_YAW_JITTER_DEG:
        raise ValueError("Yaw jitter must be between 0 and 5 degrees")

    if seed_manifest is not None:
        manifest_mode = seed_manifest.get("mode")
        manifest_task = seed_manifest.get("task")
        if manifest_mode != mode or manifest_task != task:
            raise ValueError("Seed manifest task/mode does not match this run")
        rows = seed_manifest.get("episodes", [])
        if len(rows) != episodes:
            raise ValueError("Seed manifest must contain exactly the requested episodes")
        plan = []
        for index, row in enumerate(rows):
            split = row.get("split")
            if split not in {"nominal", "held_out"}:
                raise ValueError(f"Invalid split in seed manifest row {index}")
            plan.append({
                "task": task,
                "episode": index,
                "split": split,
                "case_id": str(row["case_id"]),
                "seed": int(row["seed"]),
                "position_offset_xy_m": [
                    float(value) for value in row.get("position_offset_xy_m", [0.0, 0.0])
                ],
                "yaw_offset_deg": float(row.get("yaw_offset_deg", 0.0)),
            })
    else:
        per_split = episodes // 2
        plan = []
        for split_index, split in enumerate(("nominal", "held_out")):
            for local_index in range(per_split):
                episode_index = split_index * per_split + local_index
                episode_seed = int(seed + episode_index)
                # Keep perturbations small and deterministic from each episode seed.
                import numpy as np

                rng = np.random.default_rng(episode_seed)
                angle = rng.uniform(0.0, 2.0 * math.pi)
                radius = position_jitter_m * math.sqrt(float(rng.random()))
                offset = radius * np.asarray([math.cos(angle), math.sin(angle)])
                yaw_offset = float(rng.uniform(-yaw_jitter_deg, yaw_jitter_deg))
                plan.append({
                    "task": task,
                    "episode": episode_index,
                    "split": split,
                    "case_id": f"{split}-base",
                    "seed": episode_seed,
                    "position_offset_xy_m": [float(offset[0]), float(offset[1])],
                    "yaw_offset_deg": yaw_offset,
                })
    if sum(row["split"] == "nominal" for row in plan) != episodes // 2:
        raise ValueError("Evaluation plan must contain equal nominal and held-out episodes")
    if sum(row["split"] == "held_out" for row in plan) != episodes // 2:
        raise ValueError("Evaluation plan must contain equal nominal and held-out episodes")
    if len({row["seed"] for row in plan}) != episodes:
        raise ValueError("Every planned episode must use a unique seed")
    for row in plan:
        if len(row["position_offset_xy_m"]) != 2 or math.hypot(
            *row["position_offset_xy_m"]
        ) > position_jitter_m:
            raise ValueError("Seed manifest position offset exceeds configured bound")
        if abs(row["yaw_offset_deg"]) > yaw_jitter_deg:
            raise ValueError("Seed manifest yaw offset exceeds configured bound")
    return plan


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    """Return a two-sided 95% Wilson score interval for a binomial rate."""
    if total <= 0:
        return None
    if successes < 0 or successes > total:
        raise ValueError("successes must be between 0 and total")
    rate = successes / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _group_summary(rows: list[dict]) -> dict:
    total = len(rows)
    successes = sum(bool(row.get("success")) for row in rows)
    progress = [float(row.get("progress", 0.0)) for row in rows]
    times = [float(row["completion_time_s"]) for row in rows
             if row.get("success") and row.get("completion_time_s") is not None]
    causes: dict[str, int] = {}
    for row in rows:
        cause = None if row.get("success") else (row.get("failure_reason") or row.get("terminal_cause"))
        if cause:
            causes[str(cause)] = causes.get(str(cause), 0) + 1
    boolean_metrics = (
        "verified_success", "effective_kick", "goal", "fall", "timeout",
        "out_of_bounds", "pole_collision",
    )
    event_counts = {
        key: sum(bool(row.get(key, False)) for row in rows)
        for key in boolean_metrics if any(key in row for row in rows)
    }
    mean_metrics = (
        "poles_correctly_passed", "endpoint_distance_m", "root_xy_rmse_m",
        "post_touch_progress_m", "max_goal_progress_m",
    )
    diagnostic_means = {}
    for key in mean_metrics:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            diagnostic_means[key] = sum(values) / len(values)
    return {
        "episodes": total,
        "successes": successes,
        "success_rate": successes / total if total else 0.0,
        "success_rate_ci95_wilson": wilson_interval(successes, total),
        "mean_progress": sum(progress) / total if total else 0.0,
        "successful_completion_time_count": len(times),
        "mean_successful_completion_time_s": sum(times) / len(times) if times else None,
        "failure_causes": causes,
        "event_counts": event_counts,
        "diagnostic_means": diagnostic_means,
    }


def summarize(rows: Iterable[dict], *, task: str, mode: str, checkpoint: dict) -> dict:
    rows = [dict(row) for row in rows]
    if any(row.get("task") != task for row in rows):
        raise ValueError("Cannot summarize rows from a different task")
    if any(row.get("split") not in {"nominal", "held_out"} for row in rows):
        raise ValueError("Every episode must have nominal or held_out split")
    overall = _group_summary(rows)
    nominal = _group_summary([row for row in rows if row["split"] == "nominal"])
    held_out = _group_summary([row for row in rows if row["split"] == "held_out"])
    score = 10.0 * overall["success_rate"] + 5.0 * overall["mean_progress"]
    return {
        "protocol": PROTOCOL_VERSION,
        "task": task,
        "mode": mode,
        "checkpoint": checkpoint,
        "statistics_method": "Wilson 95% score interval",
        "overall": overall,
        "nominal": nominal,
        "held_out": held_out,
        "task_score_out_of_15": score,
        "episodes": rows,
    }


def write_reports(result: dict, output: Path) -> tuple[Path, Path]:
    """Write a full JSON report and a flat per-episode CSV."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    rows = result.get("episodes", [])
    keys = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    return output, csv_path
