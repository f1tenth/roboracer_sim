"""Moving many small arrays between JAX and the host cheaply.

Every device array JAX hands back costs a fixed overhead whatever its size:
wrapping the output buffer, then copying it to the host. A car's state holds
about a hundred arrays and a step's info some sixty more, so a step that
returns them one by one spends most of its time on that overhead, not on the
physics (several times more on a slow CPU, and more again on Windows).

:func:`host_jit` compiles a function so that it returns its outputs joined
into one flat buffer per dtype, which the host splits back into NumPy arrays
of the original shapes: one copy per dtype instead of one per array. NumPy
inputs to a compiled function are cheap, so state kept on the host this way
goes straight back into the next call.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["Packing", "device_get_packed", "host_jit"]

# A packed layout: the output tree's structure, and for each of its leaves
# (buffer, start, stop, shape) in the packed buffers.
_Layout = tuple[Any, list[tuple[int, int, int, tuple[int, ...]]]]


def _plan(arrays: list[Any]) -> list[tuple[int, int, int, tuple[int, ...]]]:
    """Where each array sits in the packed buffers: (buffer, start, stop, shape).

    One buffer per dtype, in order of first appearance.
    """

    order: dict[Any, int] = {}
    sizes: list[int] = []
    slots = []
    for leaf in arrays:
        buffer = order.setdefault(leaf.dtype, len(order))
        if buffer == len(sizes):
            sizes.append(0)
        start = sizes[buffer]
        sizes[buffer] = start + int(leaf.size)
        slots.append((buffer, start, start + int(leaf.size), tuple(leaf.shape)))
    return slots


def _pack_leaves(leaves: list[Any]) -> list[Any]:
    """Arrays (traced) joined into one flat buffer per dtype, as :func:`_plan` lays out."""

    groups: dict[Any, list[Any]] = {}
    for leaf in leaves:
        groups.setdefault(leaf.dtype, []).append(leaf.reshape(-1))
    return [jnp.concatenate(group) for group in groups.values()]


def _unpack(buffers: list[np.ndarray], layout: _Layout) -> Any:
    treedef, slots = layout
    # Writable copies, so callers may change what they get as with any array.
    buffers = [np.array(buffer) for buffer in buffers]
    leaves = [buffers[b][start:stop].reshape(shape) for b, start, stop, shape in slots]
    return jax.tree_util.tree_unflatten(treedef, leaves)


def host_jit(function: Callable[..., Any], **jit_options: Any) -> Callable[..., Any]:
    """``jax.jit(function)`` returning its outputs as NumPy arrays on the host.

    The compiled function packs its outputs into one buffer per dtype; the
    wrapper copies those few buffers and splits them back into the original
    tree. The layout is recorded when the function is traced and named by an
    index the compiled function returns with the buffers, so retracing for
    new input shapes stays correct.
    """

    layouts: list[_Layout] = []

    def packed(*args: Any, **kwargs: Any) -> tuple[Any, list[Any]]:
        leaves, treedef = jax.tree_util.tree_flatten(function(*args, **kwargs))
        arrays = [jnp.asarray(leaf) for leaf in leaves]
        layouts.append((treedef, _plan(arrays)))
        return jnp.int32(len(layouts) - 1), _pack_leaves(arrays)

    compiled = jax.jit(packed, **jit_options)

    def call(*args: Any, **kwargs: Any) -> Any:
        index, buffers = compiled(*args, **kwargs)
        # Straight to NumPy: jax.device_get would walk this as a tree first.
        return _unpack([np.asarray(buffer) for buffer in buffers], layouts[int(index)])

    call.__wrapped__ = function  # type: ignore[attr-defined]
    return call


_pack_arrays = jax.jit(_pack_leaves)


_PACK_PLANS: dict[Any, list[tuple[int, int, int, tuple]]] = {}


def device_get_packed(tree: Any) -> Any:
    """``jax.device_get(tree)``, copying one buffer per dtype instead of every leaf.

    Leaves already on the host are returned as they are, untouched.
    """

    leaves, treedef = jax.tree_util.tree_flatten(tree)
    device = [i for i, leaf in enumerate(leaves) if isinstance(leaf, jax.Array)]
    if not device:
        return tree
    host = list(leaves)
    if len(device) < 4:
        for i in device:
            host[i] = np.asarray(jax.device_get(leaves[i]))
        return jax.tree_util.tree_unflatten(treedef, host)
    arrays = [leaves[i] for i in device]
    key = (treedef, tuple((leaf.shape, leaf.dtype) for leaf in arrays))
    slots = _PACK_PLANS.get(key)
    if slots is None:
        slots = _PACK_PLANS[key] = _plan(arrays)
    buffers = [np.array(buffer) for buffer in jax.device_get(_pack_arrays(arrays))]
    for i, (b, start, stop, shape) in zip(device, slots, strict=True):
        host[i] = buffers[b][start:stop].reshape(shape)
    return jax.tree_util.tree_unflatten(treedef, host)


class Packing:
    """A fixed tree layout, packed into one flat buffer per dtype and back.

    For trees that cross a compiled call every step, such as a car's state:
    passed as its few buffers, a state costs a few input conversions instead
    of one per array (about a hundred). :meth:`unpack` and :meth:`pack` work
    on NumPy buffers on the host and on traced arrays inside a compiled
    function alike.
    """

    def __init__(self, tree: Any) -> None:
        leaves, self.treedef = jax.tree_util.tree_flatten(tree)
        arrays = [np.asarray(leaf) for leaf in leaves]
        self.slots = _plan(arrays)
        self.dtypes: list[Any] = []
        for leaf, (buffer, *_rest) in zip(arrays, self.slots, strict=True):
            if buffer == len(self.dtypes):
                self.dtypes.append(leaf.dtype)

    def unpack(self, buffers: list[Any]) -> Any:
        """The tree, as views (host) or slices (traced) of ``buffers``."""

        leaves = [buffers[b][start:stop].reshape(shape) for b, start, stop, shape in self.slots]
        return jax.tree_util.tree_unflatten(self.treedef, leaves)

    def pack(self, tree: Any, xp: Any = np) -> list[Any]:
        """``tree`` (of this layout) as its buffers; ``xp`` is numpy or jax.numpy."""

        leaves, treedef = jax.tree_util.tree_flatten(tree)
        if treedef != self.treedef:
            raise ValueError("tree does not match the packed layout")
        groups: list[list[Any]] = [[] for _ in self.dtypes]
        for leaf, (buffer, _start, _stop, shape) in zip(leaves, self.slots, strict=True):
            leaf = xp.asarray(leaf, dtype=self.dtypes[buffer])
            if tuple(leaf.shape) != shape:
                raise ValueError(f"leaf shape {tuple(leaf.shape)} does not match {shape}")
            groups[buffer].append(leaf.reshape(-1))
        return [xp.concatenate(group) for group in groups]
