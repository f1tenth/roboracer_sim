from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim.replay import RolloutStore
from roboracer_sim.training.sac import (
    SACConfig,
    add_vector_transition,
    create_replay_buffer,
    sample_replay,
    train_sac,
)

from ._fake_env import FakeRacingEnv


def test_sac_rejects_unreachable_warmup_threshold() -> None:
    with pytest.raises(ValueError, match="cannot exceed replay_capacity"):
        SACConfig(warmup_transitions=33, replay_capacity=32, batch_size=4)


def test_device_replay_inserts_vmapped_transitions_and_wraps() -> None:
    buffer = create_replay_buffer(5, (3,), 2)
    for offset in (0.0, 2.0, 4.0):
        observations = jnp.full((2, 3), offset)
        actions = jnp.full((2, 2), offset)
        buffer = add_vector_transition(
            buffer,
            observations,
            actions,
            jnp.full((2,), offset),
            observations + 1,
            jnp.zeros((2,), dtype=jnp.bool_),
        )
    assert int(buffer.size) == 5
    assert int(buffer.position) == 1
    batch = sample_replay(buffer, jax.random.PRNGKey(0), 4)
    assert batch.observations.shape == (4, 3)
    assert np.isfinite(np.asarray(batch.observations)).all()


def test_short_sac_update_saves_checkpoint_evaluates_and_exports_replay(tmp_path) -> None:
    result = train_sac(
        FakeRacingEnv(),
        SACConfig(
            num_envs=2,
            total_environment_steps=12,
            warmup_transitions=2,
            replay_capacity=32,
            batch_size=4,
            hidden_sizes=(16,),
            evaluation_steps=8,
        ),
        checkpoint_path=tmp_path / "sac",
        replay_root=tmp_path / "replays",
    )

    assert result.checkpoint_path is not None and result.checkpoint_path.is_file()
    assert all(math.isfinite(value) for value in result.metrics.values())
    assert result.metrics["policy/temperature"] > 0
    assert result.evaluation.rollout_path is not None
    run = RolloutStore(tmp_path / "replays").latest()
    assert run is not None and run.manifest.policy["name"] == "sac"
    assert run.manifest.policy["checkpoint"] == str(result.checkpoint_path)
    assert run.manifest.frame_count == 5
    assert math.isclose(run.summary.duration_seconds, 0.4)
    assert run.summary.last_lap_time is None
    assert run.summary.best_lap_time is None
