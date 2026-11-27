"""Shared paired-course loading for pole evaluation and headless playback."""

from __future__ import annotations

import json
from pathlib import Path

from . import COURSE_ROOT, ROOT, project_path
from .data import CourseCase, PoleMotions, load_course, write_vendor_motion
from .source import source_robot_xml
from .source_profile import SourcePoleRobot
from .source_training import load_training_cases


def load_course_bundle(
    config_path: Path = COURSE_ROOT / "pole_task/config.json",
    reference_dir: Path | None = None,
    *,
    device: str = "cpu",
    include_grading_cases: bool = False,
) -> tuple[SourcePoleRobot, PoleMotions, dict[str, CourseCase], dict]:
    """Load the registered paired references without any policy weights."""
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    root = ROOT
    manifest_path = project_path(config["manifest"]).resolve()
    source_manifest_path = project_path(config["source_manifest"]).resolve()
    training, evaluation, all_cases = load_training_cases(
        config, manifest_path=manifest_path
    )
    if include_grading_cases:
        for case_id in config.get("grading_case_ids", []):
            if case_id in {case.case_id for case in all_cases}:
                continue
            case = load_course(case_id, manifest_path=manifest_path)
            if case.split != "held_out":
                raise ValueError(f"Grading case {case_id} is not registered as held_out")
            all_cases.append(case)
    robot = SourcePoleRobot(source_robot_xml(source_manifest_path)).to(device)
    reference_dir = Path(reference_dir or root / "logs/q1-pole-weaving/references")
    paths = [
        write_vendor_motion(case, Path(reference_dir) / f"{case.case_id}.npz")
        for case in all_cases
    ]
    motions = PoleMotions(robot, all_cases, paths, device=device)
    motions.prepare()
    cases = {case.case_id: case for case in all_cases}
    return robot, motions, cases, config


__all__ = ["load_course_bundle"]
