"""Policy template for the course evaluator.

Run from the repository root with the course environment active. Use
``load_kicking`` or ``load_pole`` to compare a course checkpoint through the
custom-policy entry point. Replace those adapters with your own model loader
and inference code for your policy. ``load`` is only a zero-action smoke test.

Example::

    python -m course_evaluation --task kicking \\
      --policy student_policy_template:load_kicking --checkpoint path/to/best.pt \\
      --episodes 1 --output logs/course-evaluation/kicking.json

For pole weaving, use ``--task pole-weaving`` and
``student_policy_template:load_pole``. Policies implement ``reset(seed)`` and
``act(observation)`` and return 22 finite joint actions.
"""

from pathlib import Path

import torch
import yaml


class KickingPolicy:
    """Course actor adapter. Observation keys are ``observation`` and ``history``.

    History has shape 50 x 79 with the newest frame first. Replace this actor
    construction and inference with the student's model when needed.
    """

    def __init__(self, checkpoint: Path):
        from expert.runtime import ROOT as EXPERT_ROOT
        from q1_soccer.models import VisionPolicy

        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("format") != "primebot_supermimic_soccer_v1":
            raise ValueError("Expected a SuperMimic soccer student checkpoint")
        config = yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())
        self.actor = VisionPolicy(config)
        self.actor.load_state_dict(saved["actor"], strict=True)
        self.actor.eval().requires_grad_(False)

    def reset(self, seed: int) -> None:
        torch.manual_seed(seed)

    def act(self, observation: dict):
        history = torch.as_tensor(observation["history"], dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            return self.actor(history)[0].numpy()


class PolePolicy:
    """Course actor adapter. History is 10 x 78, oldest first, and goal is 570 values."""

    def __init__(self, checkpoint: Path, device: str):
        from pole_task.inference import load_pole_actor

        self.device = torch.device(device)
        self.actor, _ = load_pole_actor(checkpoint, device)

    def reset(self, seed: int) -> None:
        torch.manual_seed(seed)

    def act(self, observation: dict):
        history = torch.as_tensor(
            observation["history"], dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        goal = torch.as_tensor(
            observation["goal"], dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.inference_mode():
            return self.actor(history, goal)[0].cpu().numpy()


class ZeroActionPolicy:
    """Interface smoke test only. This policy does not perform either task."""

    def reset(self, seed: int) -> None:
        pass

    def act(self, observation: dict):
        import numpy as np

        return np.zeros(22, dtype=np.float32)


def load(checkpoint: Path | None, device: str):
    """No-checkpoint factory used only to verify evaluator wiring."""
    return ZeroActionPolicy()


def load_kicking(checkpoint: Path | None, device: str):
    """Load the built-in kicking model for old/new evaluator comparison."""
    if checkpoint is None:
        raise ValueError("Kicking evaluation requires --checkpoint")
    return KickingPolicy(Path(checkpoint))


def load_pole(checkpoint: Path | None, device: str):
    """Load the built-in pole model for old/new evaluator comparison."""
    if checkpoint is None:
        raise ValueError("Pole-weaving evaluation requires --checkpoint")
    return PolePolicy(Path(checkpoint), device)
