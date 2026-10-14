from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim.env_types import VisionObservation
from roboracer_sim.envs.warp import (
    _RESET_INPUT_FIELDS,
    WarpVisionBatchEnv,
    _overwrite_buffer,
    _reset_integration_inputs,
)


@dataclass(frozen=True)
class _ReplaceableData:
    values: dict[str, jax.Array]
    token: Any

    def __getattr__(self, name: str) -> jax.Array:
        try:
            return self.values[name]
        except KeyError as exc:  # pragma: no cover - catches malformed fixtures
            raise AttributeError(name) from exc

    def replace(self, **values: jax.Array) -> _ReplaceableData:
        return _ReplaceableData(self.values | values, self.token)


def test_reset_integration_inputs_restore_template_and_retain_storage_owner() -> None:
    scratch_values = {
        name: jnp.full((), index + 1, dtype=jnp.int32)
        if index % 3 == 0
        else jnp.full((2,), index + 1, dtype=jnp.float32)
        for index, name in enumerate(_RESET_INPUT_FIELDS)
    }
    template_values = {name: jnp.zeros_like(value) for name, value in scratch_values.items()}
    token = object()

    reset = _reset_integration_inputs(
        _ReplaceableData(scratch_values, token),
        _ReplaceableData(template_values, object()),
    )

    assert reset.token is token
    for name in _RESET_INPUT_FIELDS:
        np.testing.assert_array_equal(getattr(reset, name), template_values[name])


def test_observation_full_overwrite_is_jittable_and_shape_checked() -> None:
    scratch = VisionObservation(
        depth=jnp.zeros((2, 3, 4, 1), dtype=jnp.float32),
        proprioception=jnp.zeros((2, 15), dtype=jnp.float32),
    )
    rendered = VisionObservation(
        depth=jnp.full((2, 3, 4, 1), 2.5, dtype=jnp.float32),
        proprioception=jnp.full((2, 15), -0.5, dtype=jnp.float32),
    )

    overwritten = jax.jit(WarpVisionBatchEnv._overwrite_observation)(scratch, rendered)

    assert overwritten.rgb is None
    np.testing.assert_array_equal(overwritten.depth, rendered.depth)
    np.testing.assert_array_equal(overwritten.proprioception, rendered.proprioception)
    with pytest.raises(ValueError, match="shape/dtype"):
        _overwrite_buffer(jnp.zeros((2,)), jnp.zeros((3,)))
    with pytest.raises(ValueError, match="presence"):
        WarpVisionBatchEnv._overwrite_observation(
            scratch,
            rendered.replace(rgb=jnp.zeros((2, 3, 4, 3), dtype=jnp.uint8)),
        )
