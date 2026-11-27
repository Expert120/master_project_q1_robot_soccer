"""Tests for the opt-in pole-weaving improvements (clearance reward, pole inputs)."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from pole_task import COURSE_ROOT, ROOT
from pole_task.improvements import ImprovementCfg, pole_clearance, pole_clearance_penalty
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import _reference_window, source_nominal_context

CONFIG = COURSE_ROOT / "pole_task/config.json"
WARMUP = COURSE_ROOT / "pole_task/assets/checkpoints/warmup-checkpoint_2000.pt"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return load_course_bundle(CONFIG, tmp_path_factory.mktemp("refs"), device="cpu")


def _reference_states(case) -> torch.Tensor:
    qpos = torch.as_tensor(case.qpos, dtype=torch.float32)
    states = torch.zeros(len(qpos), 79)
    states[:, :29] = qpos
    return states


def _context(robot, case, count: int) -> torch.Tensor:
    poles = torch.as_tensor(case.poles_xy, dtype=torch.float32).unsqueeze(0)
    return source_nominal_context(robot, poles).expand(count, -1)


def test_registered_config_has_no_improvements():
    cfg = ImprovementCfg.from_config(json.loads(CONFIG.read_text()))
    assert cfg == ImprovementCfg()
    assert not cfg.enabled and not cfg.clearance_enabled


def test_unknown_improvement_option_is_rejected():
    with pytest.raises(ValueError, match="Unknown improvements"):
        ImprovementCfg.from_config({"improvements": {"pole_clearence_weight": 1.0}})


@pytest.mark.parametrize("name", ["clearance", "unfreeze", "clearance-unfreeze", "full"])
def test_ablation_configs_differ_only_in_improvements_and_output(name):
    base = json.loads(CONFIG.read_text())
    variant = json.loads((COURSE_ROOT / f"pole_task/configs/{name}.json").read_text())
    assert ImprovementCfg.from_config(variant).enabled
    for key in set(base) | set(variant):
        if key not in ("improvements", "output_root"):
            assert variant.get(key) == base.get(key), key


def test_disabled_penalty_is_exactly_zero(bundle):
    robot, _, cases, _ = bundle
    case = cases["nominal-01"]
    states = _reference_states(case)
    penalty = pole_clearance_penalty(robot, states, _context(robot, case, len(states)), ImprovementCfg())
    assert torch.count_nonzero(penalty) == 0


def test_pole_free_case_has_no_penalty(bundle):
    robot, _, cases, _ = bundle
    case = cases["straight"]
    states = _reference_states(case)
    cfg = ImprovementCfg(pole_clearance_weight=1.0)
    penalty = pole_clearance_penalty(robot, states, _context(robot, case, len(states)), cfg)
    assert torch.count_nonzero(penalty) == 0


def test_clearance_estimate_matches_exact_geometry_near_poles(bundle, tmp_path):
    from pole_task.stress import _make_environment_class

    robot, _, cases, _ = bundle
    case = cases["nominal-01"]
    states = _reference_states(case)
    estimate = pole_clearance(robot, states, _context(robot, case, len(states))).numpy()
    environment = _make_environment_class()(case, tmp_path / "scene.xml", robot)
    frames = np.argsort(estimate)[:20]  # the closest passes
    for frame in frames:
        environment.data.qpos[:] = case.qpos[frame]
        mujoco.mj_forward(environment.model, environment.data)
        assert abs(estimate[frame] - environment.clearance()) < 0.02


def test_penalty_is_positive_inside_safe_distance_and_has_gradient(bundle):
    robot, _, cases, _ = bundle
    case = cases["nominal-01"]
    states = _reference_states(case)
    context = _context(robot, case, len(states))
    clearance = pole_clearance(robot, states, context)
    frame = int(clearance.argmin())
    assert 0.05 < float(clearance[frame]) < 0.15  # reference passes ~0.095 m away
    cfg = ImprovementCfg(pole_clearance_weight=1.0, pole_clearance_safe_m=0.15)
    state = states[frame : frame + 1].clone().requires_grad_(True)
    penalty = pole_clearance_penalty(robot, state, context[:1], cfg)
    assert 0.0 < float(penalty.detach()) < 1.0
    penalty.sum().backward()
    assert state.grad[0, :2].abs().sum() > 0  # root XY moves the penalty


@pytest.mark.skipif(not WARMUP.is_file(), reason="pole warmup checkpoint not downloaded")
def test_clearance_gradient_reaches_actor_pole_inputs_only_when_unfrozen(bundle):
    from pole_task.source_checkpoint import load_source_pole
    from pole_task.source_profile import SOURCE_HISTORY_FRAMES, source_goal_features
    from pole_task.source_recipe import freeze_pole_input_columns, pole_input_columns

    _, motions, cases, _ = bundle
    case = cases["nominal-01"]
    clip = next(i for i, c in enumerate(motions.cases) if c.case_id == case.case_id)

    def actor_gradient(freeze: bool) -> torch.Tensor:
        loaded = load_source_pole(
            ROOT / "courses/pole-weaving/pole_task/source_manifest.json", device="cpu"
        )
        robot, actor, world = loaded.robot, loaded.actor, loaded.world_model
        if freeze:
            freeze_pole_input_columns(actor)
        states = _reference_states(case)
        context = _context(robot, case, len(states))
        frame = int(pole_clearance(robot, states, context).argmin())
        state, ctx = states[frame : frame + 1], context[:1]
        history = robot.observation(state, ctx)[:, None].expand(-1, SOURCE_HISTORY_FRAMES, -1)
        references = _reference_window(motions, clip, frame, torch.arange(1, 11))
        action = actor(history.contiguous(), source_goal_features(robot, references, state))
        next_state = world(state, action, ctx)
        cfg = ImprovementCfg(pole_clearance_weight=1.0, pole_clearance_safe_m=0.3)
        pole_clearance_penalty(robot, next_state, ctx, cfg).sum().backward()
        return actor.decoder[0].weight.grad, list(pole_input_columns())

    unfrozen, columns = actor_gradient(freeze=False)
    frozen, _ = actor_gradient(freeze=True)
    assert unfrozen.abs().sum() > 0
    assert unfrozen[:, columns].abs().sum() > 0
    assert frozen[:, columns].abs().sum() == 0
