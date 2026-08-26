"""Reference reinforcement-learning and vision-inference examples.

Algorithm modules are imported lazily so ``python -m roboracer_sim.training.ppo``
and its SAC/vision counterparts remain clean executable entry points.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .common import EvaluationResult, evaluate_policy, load_checkpoint, save_checkpoint

__all__ = [
    "EvaluationResult",
    "ObservationNormalizationState",
    "PPOConfig",
    "PPOPolicyState",
    "PPOTrainingResult",
    "RestoredPPOCheckpoint",
    "SACConfig",
    "SACTrainingResult",
    "VisionSmokeResult",
    "evaluate_policy",
    "load_checkpoint",
    "load_ppo_checkpoint",
    "normalize_observation",
    "prepare_vision_input",
    "run_vision_smoke",
    "save_checkpoint",
    "train_ppo",
    "train_sac",
]

_MODULE_EXPORTS = {
    "PPOConfig": ("ppo", "PPOConfig"),
    "ObservationNormalizationState": ("ppo", "ObservationNormalizationState"),
    "PPOPolicyState": ("ppo", "PPOPolicyState"),
    "PPOTrainingResult": ("ppo", "PPOTrainingResult"),
    "RestoredPPOCheckpoint": ("ppo", "RestoredPPOCheckpoint"),
    "load_ppo_checkpoint": ("ppo", "load_ppo_checkpoint"),
    "normalize_observation": ("ppo", "normalize_observation"),
    "train_ppo": ("ppo", "train_ppo"),
    "SACConfig": ("sac", "SACConfig"),
    "SACTrainingResult": ("sac", "SACTrainingResult"),
    "train_sac": ("sac", "train_sac"),
    "VisionSmokeResult": ("vision", "VisionSmokeResult"),
    "prepare_vision_input": ("vision", "prepare_vision_input"),
    "run_vision_smoke": ("vision", "run_vision_smoke"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _MODULE_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(f".{module_name}", __name__), attribute)
    globals()[name] = value
    return value
