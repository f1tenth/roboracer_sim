from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from roboracer_sim.training import load_ppo_checkpoint
from roboracer_sim.training.networks import PPOActorCritic

POLICY_DIR = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "pretrained"
    / "ppo_repaired_terrain_v1_1_1_laptime_seed7"
)
EXPECTED_HASHES = {
    "parameters.msgpack": "81ed369c7ab262ba94fe3170a56d9a267b308eee716e52999aefa9c9d36c915f",
    "parameters.msgpack.json": (
        "4a81f5ac4b3aee968b43cb4ad68ff5ce6ccb5bb97186eda2e672937e6314962c"
    ),
}


def test_curated_ppo_policy_is_complete_and_loadable() -> None:
    checkpoint = POLICY_DIR / "parameters.msgpack"
    metadata_path = checkpoint.with_suffix(checkpoint.suffix + ".json")

    for name, expected in EXPECTED_HASHES.items():
        assert hashlib.sha256((POLICY_DIR / name).read_bytes()).hexdigest() == expected

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["algorithm"] == "ppo"
    assert metadata["completed_updates"] == 1950
    assert metadata["environments"]["evaluation"]["track"]["track"] == "repaired_terrain"
    assert metadata["environments"]["evaluation"]["observation"]["mode"] == "state"
    assert metadata["environments"]["evaluation"]["reward"]["speed_tracking"] == 0.0

    training = metadata["config"]
    normalization = metadata["observation_normalization"]
    observation_size = len(normalization["mean"])
    assert observation_size == len(normalization["variance"]) == 88

    model = PPOActorCritic(
        action_size=2,
        hidden_sizes=tuple(training["hidden_sizes"]),
        separate_trunks=training["separate_actor_critic"],
        initial_log_std=training["initial_log_std"],
    )
    target_params = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((observation_size,), dtype=jnp.float32),
    )["params"]
    restored = load_ppo_checkpoint(checkpoint, target_params)

    assert restored.normalize_observations
    assert restored.observation_normalization.count == normalization["count"]
    assert all(
        np.isfinite(np.asarray(leaf)).all()
        for leaf in jax.tree_util.tree_leaves(restored.params)
    )
