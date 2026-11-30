"""Loading and validating student supplied course policies."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np


class CustomPolicy:
    def __init__(self, policy, entry: str, checkpoint: Path | None):
        if not callable(getattr(policy, "reset", None)) or not callable(getattr(policy, "act", None)):
            raise TypeError("Policy must implement reset(seed) and act(observation)")
        self.policy = policy
        self.entry = entry
        self.identity = {"policy_entry": entry}
        module_name = entry.split(":", 1)[0]
        module = sys.modules.get(module_name)
        module_path = getattr(module, "__file__", None)
        if module_path and Path(module_path).is_file():
            path = Path(module_path).resolve()
            self.identity.update({"policy_source_path": str(path), "policy_source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        if checkpoint is not None:
            path = Path(checkpoint).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Policy checkpoint not found: {path}")
            self.identity.update({"checkpoint_path": str(path), "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def reset(self, seed: int) -> None:
        self.policy.reset(seed)

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        action = np.asarray(self.policy.act(observation), dtype=np.float32)
        if action.shape != (22,):
            raise ValueError(f"Policy action must have shape (22,), got {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError("Policy action must contain only finite values")
        return action


def load_custom_policy(entry: str, checkpoint: Path | None, device: str) -> CustomPolicy:
    module_name, separator, factory_name = entry.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("--policy must use module:factory syntax")
    factory = getattr(importlib.import_module(module_name), factory_name)
    if not callable(factory):
        raise TypeError(f"Policy factory is not callable: {entry}")
    policy = factory(checkpoint=Path(checkpoint).resolve() if checkpoint else None, device=device)
    return CustomPolicy(policy, entry, checkpoint)
