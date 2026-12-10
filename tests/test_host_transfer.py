"""Packed transfers of many small arrays between JAX and the host."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from roboracer_sim.host_transfer import device_get_packed, host_jit

leaves = jax.tree_util.tree_leaves


def _tree(scale):
    return {
        "a": jnp.arange(6.0).reshape(2, 3) * scale,
        "flag": jnp.asarray(scale > 0),
        "count": jnp.int32(3) * jnp.int32(scale),
        "empty": jnp.zeros((0,), jnp.float32),
        "nested": (jnp.float32(0.5) * scale, jnp.ones((4,), jnp.int32)),
        "none": None,
    }


def test_host_jit_matches_jit_and_returns_numpy() -> None:
    packed = host_jit(_tree)
    expected = jax.device_get(jax.jit(_tree)(2.0))
    result = packed(np.float32(2.0))
    assert jax.tree_util.tree_structure(result) == jax.tree_util.tree_structure(expected)
    for got, want in zip(leaves(result), leaves(expected), strict=True):
        assert isinstance(got, np.ndarray)
        assert got.dtype == np.asarray(want).dtype and got.shape == np.shape(want)
        np.testing.assert_array_equal(got, want)
    # Results are writable, independent copies.
    result["a"][0, 0] = 99.0
    assert packed(np.float32(2.0))["a"][0, 0] == 0.0


def test_host_jit_retraces_for_new_shapes() -> None:
    packed = host_jit(lambda x: {"double": 2 * x, "total": x.sum()})
    small = packed(np.ones(3, np.float32))
    large = packed(np.ones((2, 5), np.float32))
    assert small["double"].shape == (3,) and float(small["total"]) == 3.0
    assert large["double"].shape == (2, 5) and float(large["total"]) == 10.0
    assert packed(np.ones(3, np.float32))["double"].shape == (3,)


def test_device_get_packed_matches_device_get() -> None:
    tree = {**_tree(1.0), "host": np.arange(3)}
    result = device_get_packed(tree)
    expected = jax.device_get(tree)
    for got, want in zip(leaves(result), leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        assert not isinstance(got, jax.Array)
    assert result["host"] is tree["host"]  # host values pass straight through
