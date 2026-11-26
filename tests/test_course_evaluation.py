import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from course_evaluation.protocol import (
    evaluation_plan,
    summarize,
    wilson_interval,
    write_reports,
)
from course_evaluation.runner import kicking_progress, kicking_verified_success
from course_evaluation.runner import evaluate_kicking
from pole_task.source_runtime import _poles_correctly_passed


def test_kicking_adapter_loads_student_checkpoint_without_changing_cwd(tmp_path, monkeypatch):
    checkpoint = tmp_path / "student.pt"
    checkpoint.write_bytes(b"student checkpoint")
    observed = {}

    class FakePlayback:
        def __init__(self, checkpoint_path, **kwargs):
            observed["checkpoint"] = checkpoint_path
            observed["cwd"] = Path.cwd()
            self.player = object()

    monkeypatch.setitem(
        sys.modules, "evaluate_q1", types.SimpleNamespace(fixed_cases=lambda: [])
    )
    monkeypatch.setitem(sys.modules, "q1_soccer.play", types.SimpleNamespace(StudentPlayback=FakePlayback))
    original_cwd = Path.cwd()
    evaluate_kicking(checkpoint, [], duration_s=60.0)

    assert observed["cwd"] == original_cwd
    assert Path(observed["checkpoint"]).is_absolute()
    assert Path.cwd() == original_cwd


def test_default_plan_has_balanced_unique_reproducible_small_perturbations():
    plan = evaluation_plan(task="kicking")
    assert len(plan) == 40
    assert sum(row["split"] == "nominal" for row in plan) == 20
    assert sum(row["split"] == "held_out" for row in plan) == 20
    assert len({row["seed"] for row in plan}) == 40
    assert plan == evaluation_plan(task="kicking")
    assert all(
        row["position_offset_xy_m"][0] ** 2 + row["position_offset_xy_m"][1] ** 2 <= 0.05 ** 2
        for row in plan
    )
    assert all(abs(row["yaw_offset_deg"]) <= 5 for row in plan)


@pytest.mark.parametrize("episodes", [0, -2, 3])
def test_plan_rejects_nonpositive_or_odd_counts(episodes):
    with pytest.raises(ValueError):
        evaluation_plan(task="pole-weaving", episodes=episodes)


def test_grading_requires_fixed_count_and_staff_seed_manifest():
    with pytest.raises(ValueError, match="exactly 40"):
        evaluation_plan(task="kicking", episodes=20, mode="grading")
    manifest = {
        "task": "kicking",
        "mode": "grading",
        "episodes": [
            {
                "case_id": f"case-{index}",
                "split": "nominal" if index < 20 else "held_out",
                "seed": 1000 + index,
                "position_offset_xy_m": [0, 0],
                "yaw_offset_deg": 0,
            }
            for index in range(40)
        ],
    }
    plan = evaluation_plan(task="kicking", mode="grading", seed_manifest=manifest)
    assert len(plan) == 40
    assert plan[-1]["seed"] == 1039


def test_summary_uses_course_score_all_trials_and_wilson_interval(tmp_path):
    rows = [
        {"task": "kicking", "split": "nominal", "success": True, "progress": 1.0,
         "completion_time_s": 4.0, "verified_success": True},
        {"task": "kicking", "split": "held_out", "success": False, "progress": 0.5,
         "completion_time_s": None, "failure_reason": "fall", "fall": True},
    ]
    result = summarize(rows, task="kicking", mode="diagnostic", checkpoint={"id": "cp"})
    assert result["task_score_out_of_15"] == pytest.approx(10 * 0.5 + 5 * 0.75)
    assert result["overall"]["mean_progress"] == pytest.approx(0.75)
    assert result["overall"]["success_rate_ci95_wilson"] == wilson_interval(1, 2)
    assert result["overall"]["successful_completion_time_count"] == 1
    assert result["held_out"]["failure_causes"] == {"fall": 1}
    json_path, csv_path = write_reports(result, tmp_path / "report.json")
    assert json.loads(json_path.read_text())["task"] == "kicking"
    assert csv_path.is_file()


def test_zero_successes_reports_no_completion_time():
    result = summarize(
        [{"task": "pole-weaving", "split": "held_out", "success": False, "progress": 0.0}],
        task="pole-weaving",
        mode="diagnostic",
        checkpoint={},
    )
    assert result["overall"]["successful_completion_time_count"] == 0
    assert result["overall"]["mean_successful_completion_time_s"] is None


def test_kicking_verified_success_and_progress_follow_course_thresholds():
    assert kicking_verified_success("goal", True, 0.10, 1.0, 2.0)
    assert not kicking_verified_success("goal", True, 0.09, 1.0, 2.0)
    assert not kicking_verified_success("goal", True, 0.2, 1.0, 1.99)
    assert not kicking_verified_success("fall", True, 1.0, 1.0, 3.0)
    assert kicking_progress(False, False, False) == 0.0
    assert kicking_progress(True, False, False) == 0.5
    assert kicking_progress(True, True, False) == 0.75
    assert kicking_progress(True, True, True) == 1.0


def test_pole_progress_stops_on_wrong_side_or_out_of_order():
    poles = np.asarray([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    good_path = np.asarray([[-1, 0], [0.1, 0.2], [1.5, 0], [2.1, -0.2], [3.5, 0], [4.1, 0.2]])
    bad_path = np.asarray([[-1, 0], [0.1, -0.2], [2.1, -0.2], [4.1, 0.2]])
    assert _poles_correctly_passed(good_path, poles) == 3
    assert _poles_correctly_passed(bad_path, poles) == 0
