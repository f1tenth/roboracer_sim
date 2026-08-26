from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp

from roboracer_sim.env_types import TerminationCode, TruncationCode
from roboracer_sim.training.common import _termination_reason


def test_brief_offroad_at_time_limit_is_reported_as_truncation() -> None:
    info = SimpleNamespace(
        termination_code=jnp.asarray(TerminationCode.NONE, dtype=jnp.int32),
        truncation_code=jnp.asarray(TruncationCode.TIME_LIMIT, dtype=jnp.int32),
        terminated=jnp.asarray(False),
        truncated=jnp.asarray(True),
        collision=jnp.asarray(False),
        rollover=jnp.asarray(False),
        unrecoverable=jnp.asarray(False),
        # Off-road telemetry may be true during the final frame without the
        # grace period having elapsed.
        offroad=jnp.asarray(True),
    )

    assert _termination_reason(info, done=True) == "time_limit"


def test_explicit_sustained_offroad_termination_precedes_time_limit() -> None:
    info = SimpleNamespace(
        termination_code=jnp.asarray(TerminationCode.SUSTAINED_OFFROAD, dtype=jnp.int32),
        truncation_code=jnp.asarray(TruncationCode.TIME_LIMIT, dtype=jnp.int32),
        terminated=jnp.asarray(True),
        truncated=jnp.asarray(True),
        offroad=jnp.asarray(True),
    )

    assert _termination_reason(info, done=True) == "offroad"
