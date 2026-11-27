"""Opt-in training changes for the pole-weaving course (EMEN 7030 project).

All options live under an optional ``"improvements"`` object in the pole
config.  When the object is absent every option is off and training is
bit-for-bit the registered source recipe; the strict recipe cross-checks in
``source_recipe`` are not touched.

Options
-------
pole_clearance_weight : float, default 0
    Weight of a pole-proximity penalty added to the imagined (and logged real)
    reward: ``-dt * w * relu(1 - c / safe)^2`` where ``c`` is the estimated
    surface clearance between the closest robot link and the closest pole.
    At contact the penalty is ``w`` per second; the source tracking reward's
    perfect score is 5 per second.
pole_clearance_safe_m : float, default 0.15
    Clearance (m) below which the penalty starts.  The registered reference
    motion passes ~0.095 m from a pole (right elbow), so values above that
    trade a little tracking for margin.
unfreeze_pole_inputs : bool, default False
    Skip the actor-stage gradient mask on the 6 pole-coordinate inputs per
    history frame, so the actor can learn to react to pole positions.
continue_after_push : bool, default False
    During collection, keep rolling out after an exogenous push (the push is
    still a replay boundary) so replay contains push-recovery transitions.
    The source runner ends the episode at the first push.
push_scale : float, default 1.0
    Multiplier on the source push-velocity range during randomized collection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch
from torch import Tensor

from .scene import SOURCE_POLE_RADIUS_M

# Link origins sit inside the limb; calibrated on the registered references,
# origin-to-pole distance minus the pole radius over-estimates the exact
# MuJoCo geom clearance by 0.025-0.044 m near the poles (mean 0.041 m).
LINK_SURFACE_MARGIN_M = 0.04
NO_POLE_SENTINEL_M = 50.0  # pole-free retention cases park poles ~100 m away


@dataclass(frozen=True)
class ImprovementCfg:
    pole_clearance_weight: float = 0.0
    pole_clearance_safe_m: float = 0.15
    unfreeze_pole_inputs: bool = False
    continue_after_push: bool = False
    push_scale: float = 1.0

    @property
    def clearance_enabled(self) -> bool:
        return self.pole_clearance_weight > 0.0

    @property
    def enabled(self) -> bool:
        return self != ImprovementCfg()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_config(cls, config: dict) -> "ImprovementCfg":
        values = config.get("improvements", {}) or {}
        if not isinstance(values, dict):
            raise ValueError("'improvements' must be an object")
        known = set(cls.__dataclass_fields__)
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown improvements options: {sorted(unknown)}")
        cfg = replace(
            cls(),
            **{
                key: (bool(value) if isinstance(getattr(cls(), key), bool) else float(value))
                for key, value in values.items()
            },
        )
        if cfg.pole_clearance_weight < 0:
            raise ValueError("pole_clearance_weight must be nonnegative")
        if cfg.pole_clearance_safe_m <= 0:
            raise ValueError("pole_clearance_safe_m must be positive")
        if cfg.push_scale < 0:
            raise ValueError("push_scale must be nonnegative")
        return cfg


def pole_clearance(robot, state: Tensor, context: Tensor) -> Tensor:
    """Estimated surface clearance (m) from any robot link to any course pole.

    Differentiable in ``state`` (through the robot's forward kinematics), so it
    can shape the actor through the world model's imagined rollouts.  Pole
    centers come from the context's ordered course columns; in this project's
    scenes they are already world coordinates (course frame = identity).
    """
    poles = context[..., robot.context_layout.course_poles].reshape(
        *context.shape[:-1], 3, 2
    )
    links = robot.kinematics(state)[0][..., 1:, :2]  # skip the world body
    centers = (links[..., :, None, :] - poles[..., None, :, :]).norm(dim=-1)
    clearance = centers.amin(dim=(-1, -2)) - SOURCE_POLE_RADIUS_M - LINK_SURFACE_MARGIN_M
    has_poles = poles[..., 0, 0].abs() < NO_POLE_SENTINEL_M
    return torch.where(has_poles, clearance, torch.full_like(clearance, float("inf")))


def pole_clearance_penalty(robot, state: Tensor, context: Tensor, cfg: ImprovementCfg) -> Tensor:
    """Dimensionless per-second penalty; multiply by dt and subtract from reward."""
    if not cfg.clearance_enabled:
        return state.new_zeros(state.shape[:-1])
    clearance = pole_clearance(robot, state, context)
    deficit = (1.0 - clearance / cfg.pole_clearance_safe_m).clamp_min(0.0)
    return cfg.pole_clearance_weight * deficit.square()


__all__ = [
    "ImprovementCfg",
    "LINK_SURFACE_MARGIN_M",
    "pole_clearance",
    "pole_clearance_penalty",
]
