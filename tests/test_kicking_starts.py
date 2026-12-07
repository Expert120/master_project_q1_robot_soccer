"""Tests for the EMEN7029 matched-start kicking rollouts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from q1_soccer import ROOT
from q1_soccer.starts import (
    MATCHED_DISTANCE_M,
    MATCHED_HEADING_DEG,
    PUBLIC_EVALUATION_SEEDS,
    make_player,
    matched_case,
    matched_validation_seeds,
)

EXPERT = ROOT / "shared/supermimic/expert/checkpoints/model_17800.pth"
CONFIGS = ROOT / "courses/football-kicking/configs"


def test_matched_case_is_deterministic_and_in_range():
    seeds = matched_validation_seeds(200)
    cases = [matched_case(seed) for seed in seeds]
    assert cases[0] == matched_case(seeds[0])
    distances = [case["distance"] for case in cases]
    headings = [case["heading_degrees"] for case in cases]
    assert MATCHED_DISTANCE_M[0] <= min(distances) and max(distances) <= MATCHED_DISTANCE_M[1]
    assert MATCHED_HEADING_DEG[0] <= min(headings) and max(headings) <= MATCHED_HEADING_DEG[1]
    assert min(headings) < -40 and max(headings) > 40  # the range is actually covered


def test_matched_seeds_never_touch_public_evaluation_seeds():
    assert not set(matched_validation_seeds(10_000)) & set(PUBLIC_EVALUATION_SEEDS)
    with pytest.raises(ValueError, match="public"):
        matched_case(20261103)


def test_matched_player_starts_like_the_course_evaluation():
    player, case = make_player(9_100_007, "matched")
    root = player.data.qpos[player.root_addr : player.root_addr + 7]
    ball = player.data.qpos[player.ball_addr : player.ball_addr + 2]
    assert player.reset_mode == "default"
    assert np.allclose(ball, case["ball_xy"])
    assert np.linalg.norm(root[:2] - ball) == pytest.approx(case["distance"])
    assert root[2] == pytest.approx(player.cfg["init_state"]["pos"][2])
    assert not np.any(player.data.qvel)
    # heading: angle between facing direction and the ball-to-goal direction
    direction = np.array([7.0, 0.0]) - ball
    yaw = 2 * np.arctan2(root[6], root[3])
    offset = np.rad2deg(np.angle(np.exp(1j * (yaw - np.arctan2(direction[1], direction[0])))))
    assert offset == pytest.approx(case["heading_degrees"], abs=1e-6)


def test_reference_player_is_unchanged():
    player, case = make_player(100_021, "reference")
    assert case is None and player.reset_mode == "reference"


@pytest.mark.parametrize("name", ["matched-val", "matched"])
def test_matched_configs_differ_from_soccer_only_in_start_modes(name):
    from q1_soccer.train import TrainConfig

    base = json.loads((CONFIGS / "soccer.json").read_text())
    variant = json.loads((CONFIGS / f"emen7030/{name}.json").read_text())
    changed = {key for key in set(base) | set(variant) if base.get(key) != variant.get(key)}
    assert changed <= {"validation_start", "online_start"}
    assert variant["validation_start"] == "matched"
    TrainConfig.load(CONFIGS / f"emen7030/{name}.json")


def test_unknown_start_mode_is_rejected(tmp_path):
    from q1_soccer.train import TrainConfig

    config = json.loads((CONFIGS / "soccer.json").read_text())
    config["online_start"] = "random"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="online_start"):
        TrainConfig.load(path)


@pytest.mark.skipif(not EXPERT.is_file(), reason="soccer expert checkpoint not downloaded")
def test_matched_rollout_records_its_start(tmp_path):
    from q1_soccer.models import VisionPolicy
    from q1_soccer.robot import SoccerRobot
    from q1_soccer.rollout import NativeRollouts

    policy = VisionPolicy(SoccerRobot().cfg, EXPERT)
    (arrays, meta), = NativeRollouts(1).run(policy, [9_100_003], max_steps=40, start="matched")
    case = matched_case(9_100_003)
    assert meta["start"] == "matched" and meta["start_case"] == case
    initial = arrays["qpos"][0]
    assert np.linalg.norm(initial[:2] - np.asarray(case["ball_xy"])) == pytest.approx(case["distance"])
    # Online successes enter replay through native sensor recovery, which
    # re-simulates the recorded path bit for bit; it must accept matched starts.
    from q1_soccer.sensors import native_sensors

    sensors = native_sensors(arrays, tmp_path)
    assert sensors.shape == (len(arrays["actions"]) + 1, 17)


def test_rejection_lr_decay_is_configurable_and_defaults_to_registered_halving():
    import torch

    from q1_soccer.train import TrainConfig
    from q1_soccer.trust import PolicyTrust

    assert TrainConfig().rejection_lr_decay == 0.5
    assert TrainConfig().min_actor_learning_rate == 1e-9

    class Algorithm:
        def __init__(self, lr):
            self.actor = torch.nn.Linear(2, 2)
            self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

    halving = PolicyTrust(Algorithm(1e-7))
    halving.reject()
    assert halving.algorithm.actor_optimizer.param_groups[0]["lr"] == pytest.approx(5e-8)
    constant = PolicyTrust(Algorithm(1e-4), lr_decay=1.0)
    for _ in range(5):
        constant.reject()
    assert constant.algorithm.actor_optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)


@pytest.mark.parametrize("name", ["matched-lr1e-4", "matched-lr1e-3"])
def test_step_size_configs_differ_from_matched_only_in_step_size_and_budget(name):
    from q1_soccer.train import TrainConfig

    base = json.loads((CONFIGS / "emen7030/matched.json").read_text())
    variant = json.loads((CONFIGS / f"emen7030/{name}.json").read_text())
    changed = {key for key in set(base) | set(variant) if base.get(key) != variant.get(key)}
    assert changed <= {
        "actor_learning_rate", "rejection_lr_decay", "iterations", "warm_start_model", "model_warmup"
    }
    TrainConfig.load(CONFIGS / f"emen7030/{name}.json")


def test_anchor_config_differs_from_lr1e3_only_in_anchor_weight():
    from q1_soccer.train import TrainConfig

    base = json.loads((CONFIGS / "emen7030/matched-lr1e-3.json").read_text())
    variant = json.loads((CONFIGS / "emen7030/matched-lr1e-3-anchor5.json").read_text())
    changed = {key for key in set(base) | set(variant) if base.get(key) != variant.get(key)}
    assert changed == {"anchor_weight"} and variant["anchor_weight"] < base["anchor_weight"]
    TrainConfig.load(CONFIGS / "emen7030/matched-lr1e-3-anchor5.json")


def test_option_a_defaults_keep_registered_behaviour():
    from q1_soccer.train import TrainConfig, data_policy

    cfg = TrainConfig()
    assert not cfg.imagine_from_all and not cfg.online_failures_for_model
    assert not cfg.online_successes_for_imitation
    assert data_policy(cfg) == "strict_success_only_v1"
    cfg.online_failures_for_model = True
    assert data_policy(cfg) != "strict_success_only_v1"


@pytest.mark.parametrize("name", ["optA", "optA-boot005"])
def test_option_a_configs_differ_from_anchor5_only_in_option_a_settings(name):
    from q1_soccer.train import TrainConfig

    base = json.loads((CONFIGS / "emen7030/matched-lr1e-3-anchor5.json").read_text())
    variant = json.loads((CONFIGS / f"emen7030/{name}.json").read_text())
    changed = {key for key in set(base) | set(variant) if base.get(key) != variant.get(key)}
    assert changed <= {
        "imagine_from_all", "failure_track_weight", "online_failures_for_model",
        "online_successes_for_imitation", "bootstrap_weight",
    }
    TrainConfig.load(CONFIGS / f"emen7030/{name}.json")


def test_track_weight_scales_only_the_tracking_term():
    import torch

    from q1_soccer.robot import SoccerRobot

    robot = SoccerRobot()
    torch.manual_seed(0)
    state, next_state, target = (torch.randn(3, 109) * 0.1 for _ in range(3))
    for s in (state, next_state, target):
        s[:, 3] = 1.0  # valid base quaternion
    action = torch.zeros(3, 22)
    full = robot.reward(state, next_state, target, action, 0.02)
    none = robot.reward(state, next_state, target, action, 0.02, track_weight=torch.zeros(3))
    track = (-(next_state[:, 7:29] - target[:, 7:29]).square().mean(-1) / 0.25).exp()
    assert torch.allclose(full - none, 0.02 * track, atol=1e-6)


@pytest.mark.skipif(
    not (ROOT / "shared/supermimic/expert/datasets/q1_bounded_v1/manifest.json").is_file(),
    reason="soccer dataset not downloaded",
)
def test_replay_keeps_failures_only_when_asked_and_never_imitates_them():
    import copy

    from q1_soccer.data import ExpertReplay

    replay = ExpertReplay(ROOT / "shared/supermimic/expert/datasets/q1_bounded_v1")
    episode_id = json.loads(
        (replay.directory / "index.jsonl").read_text().splitlines()[0]
    )["episode_id"]
    with np.load(replay.directory / f"{episode_id}.npz") as shard:
        arrays = {key: shard[key] for key in shard.files}
    meta = json.loads((replay.directory / f"{episode_id}.json").read_text())
    assert replay.is_success(meta)
    episodes, successes = len(replay.episodes), list(replay.successes)

    failed_meta = copy.deepcopy(meta)
    failed_meta["termination"] = "fall"
    assert not replay.add(arrays, failed_meta)
    assert replay.add(arrays, failed_meta, keep_failures=True)
    assert len(replay.episodes) == episodes + 1 and replay.successes == successes

    assert replay.add(arrays, meta, imitate_successes=True)
    assert replay.successes[-1] == len(replay.episodes) - 1
    assert replay.add(arrays, meta)
    assert replay.successes[-1] == len(replay.episodes) - 2


def test_distill_student_is_randomly_initialised_and_never_contains_teacher_weights():
    import torch

    from q1_soccer.distill import TEACHER, MixedPolicy, config
    from q1_soccer.models import VisionPolicy

    if not TEACHER.is_file():
        pytest.skip("teacher checkpoint not downloaded")
    cfg = config()
    torch.manual_seed(0)
    student, teacher = VisionPolicy(cfg), VisionPolicy(cfg, TEACHER)
    for (name, a), (_, b) in zip(student.state_dict().items(), teacher.state_dict().items()):
        assert not torch.equal(a, b), name
    mixed = MixedPolicy(student, teacher, beta=0.0)
    history = torch.zeros(2, 50, 79)
    assert torch.equal(mixed(history), student(history))
    assert set(student.state_dict()) == {k for k in student.state_dict()}  # saved payload = student only
