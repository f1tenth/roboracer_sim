from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import load_track
from roboracer_sim.racing import (
    Projection,
    make_jax_track,
    update_race_state,
)
from roboracer_sim.racing import (
    crosses_gate as crosses_gate_jax,
)
from roboracer_sim.tracks import GateSpec
from roboracer_sim.tracks import crosses_gate as crosses_gate_numpy


class _LapState(NamedTuple):
    next_checkpoint: object
    lap_count: object
    lap_armed: object
    lap_start_time: object
    last_lap_time: object
    best_lap_time: object


def _state(*, next_checkpoint: int = 0, lap_armed: bool = True) -> _LapState:
    return _LapState(
        jnp.asarray(next_checkpoint, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(lap_armed),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(jnp.inf, dtype=jnp.float32),
    )


def _gate_segment(center, normal, *, reverse: bool = False):
    center = jnp.asarray(center, dtype=jnp.float32)
    normal = jnp.asarray(normal, dtype=jnp.float32)
    previous = center - 0.1 * normal
    current = center + 0.1 * normal
    return (current, previous) if reverse else (previous, current)


def _harness():
    track = make_jax_track(load_track("flat_debug"))
    projection = Projection(
        index=jnp.asarray(0, dtype=jnp.int32),
        fraction=jnp.asarray(0.0, dtype=jnp.float32),
        progress=jnp.asarray(0.0, dtype=jnp.float32),
        point=jnp.zeros((3,), dtype=jnp.float32),
        tangent=jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float32),
        lateral_axis=jnp.asarray((0.0, 1.0, 0.0), dtype=jnp.float32),
        up_axis=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float32),
        lateral_error=jnp.asarray(0.0, dtype=jnp.float32),
        vertical_error=jnp.asarray(0.0, dtype=jnp.float32),
        heading_error=jnp.asarray(0.0, dtype=jnp.float32),
        pitch_error=jnp.asarray(0.0, dtype=jnp.float32),
        half_width=jnp.asarray(1.0, dtype=jnp.float32),
        target_speed=jnp.asarray(3.0, dtype=jnp.float32),
        curvature=jnp.asarray(0.0, dtype=jnp.float32),
        grade=jnp.asarray(0.0, dtype=jnp.float32),
        bank=jnp.asarray(0.0, dtype=jnp.float32),
        distance=jnp.asarray(0.0, dtype=jnp.float32),
        continuity_valid=jnp.asarray(True),
        valid=jnp.asarray(True),
    )

    @jax.jit
    def advance(state: _LapState, previous, current, sim_time):
        update = update_race_state(
            track,
            projection,
            previous_progress=jnp.asarray(0.0, dtype=jnp.float32),
            previous_unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
            next_checkpoint=state.next_checkpoint,
            lap_count=state.lap_count,
            lap_start_time=state.lap_start_time,
            last_lap_time=state.last_lap_time,
            best_lap_time=state.best_lap_time,
            sim_time=sim_time,
            control_timestep=0.02,
            previous_position=previous,
            current_position=current,
            lap_armed=state.lap_armed,
        )
        next_state = _LapState(
            update.next_checkpoint,
            update.lap_count,
            update.lap_armed,
            update.lap_start_time,
            update.last_lap_time,
            update.best_lap_time,
        )
        return next_state, update.lap_completed

    return track, advance


@pytest.mark.parametrize(
    ("lateral_offset", "reverse", "expected"),
    ((0.0, False, True), (0.8, False, False), (0.0, True, False)),
)
def test_jax_and_numpy_sloped_gate_crossing_parity(
    lateral_offset: float, reverse: bool, expected: bool
) -> None:
    gate = GateSpec(
        name="sloped",
        center=(1.0, -2.0, 0.5),
        normal=(1.0, 0.0, 0.35),
        half_width=0.5,
        half_height=0.4,
        reference_fraction=0.25,
    )
    center = np.asarray(gate.center)
    normal = np.asarray(gate.normal)
    lateral = np.cross((0.0, 0.0, 1.0), normal)
    lateral /= np.linalg.norm(lateral)
    previous = center - 0.4 * normal + lateral_offset * lateral
    current = center + 0.4 * normal + lateral_offset * lateral
    if reverse:
        previous, current = current, previous

    numpy_result = crosses_gate_numpy(gate, previous, current)
    jax_result = jax.jit(crosses_gate_jax)(
        jnp.asarray(gate.center),
        jnp.asarray(gate.normal),
        jnp.asarray((gate.half_width, gate.half_height)),
        jnp.asarray(previous),
        jnp.asarray(current),
    )

    assert numpy_result is expected
    assert bool(jax_result) is expected


def test_jax_and_numpy_reject_sub_tolerance_gate_jitter() -> None:
    gate = GateSpec(
        name="jitter",
        center=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        half_width=0.5,
        half_height=0.4,
        reference_fraction=0.25,
    )
    previous = np.asarray((-1e-10, 0.0, 0.0), dtype=np.float32)
    current = np.asarray((1e-10, 0.0, 0.0), dtype=np.float32)

    numpy_result = crosses_gate_numpy(gate, previous, current)
    jax_result = jax.jit(crosses_gate_jax)(
        jnp.asarray(gate.center),
        jnp.asarray(gate.normal),
        jnp.asarray((gate.half_width, gate.half_height)),
        jnp.asarray(previous),
        jnp.asarray(current),
    )

    assert numpy_result is False
    assert not bool(jax_result)


def test_jax_and_numpy_accept_sub_tolerance_gate_edge_jitter() -> None:
    gate = GateSpec(
        name="edge-jitter",
        center=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        half_width=1e-4,
        half_height=1e-4,
        reference_fraction=0.25,
    )
    lateral_offset = gate.half_width + 5e-9
    previous = np.asarray((-0.1, lateral_offset, 0.0), dtype=np.float32)
    current = np.asarray((0.1, lateral_offset, 0.0), dtype=np.float32)

    numpy_result = crosses_gate_numpy(gate, previous, current)
    jax_result = jax.jit(crosses_gate_jax)(
        jnp.asarray(gate.center),
        jnp.asarray(gate.normal),
        jnp.asarray((gate.half_width, gate.half_height)),
        jnp.asarray(previous),
        jnp.asarray(current),
    )

    assert numpy_result is True
    assert bool(jax_result)


def test_checkpoints_advance_only_in_order() -> None:
    track, advance = _harness()
    state = _state()

    previous, current = _gate_segment(track.checkpoint_centers[1], track.checkpoint_normals[1])
    state, completed = advance(state, previous, current, jnp.asarray(1.0))
    assert int(state.next_checkpoint) == 0
    assert not bool(completed)

    for expected in range(track.checkpoint_centers.shape[0]):
        previous, current = _gate_segment(
            track.checkpoint_centers[expected], track.checkpoint_normals[expected]
        )
        state, completed = advance(state, previous, current, jnp.asarray(2.0 + expected))
        assert int(state.next_checkpoint) == expected + 1
        assert not bool(completed)


def test_reverse_crossings_and_start_gate_oscillation_never_count() -> None:
    track, advance = _harness()
    ready = _state(next_checkpoint=track.checkpoint_centers.shape[0])
    previous, current = _gate_segment(
        track.start_gate_center, track.start_gate_normal, reverse=True
    )
    state, completed = advance(ready, previous, current, jnp.asarray(5.0))
    assert int(state.lap_count) == 0
    assert int(state.next_checkpoint) == track.checkpoint_centers.shape[0]
    assert not bool(completed)

    # A premature forward crossing and repeated reverse/forward oscillation reset
    # the ordered attempt, but can never manufacture a completed lap.
    premature = _state(next_checkpoint=1)
    previous, current = _gate_segment(track.start_gate_center, track.start_gate_normal)
    state, completed = advance(premature, previous, current, jnp.asarray(6.0))
    assert int(state.lap_count) == 0
    assert int(state.next_checkpoint) == 0
    assert not bool(completed)

    state, completed = advance(state, current, previous, jnp.asarray(6.5))
    assert int(state.lap_count) == 0
    assert not bool(completed)
    state, completed = advance(state, previous, current, jnp.asarray(7.0))
    assert int(state.lap_count) == 0
    assert int(state.next_checkpoint) == 0
    assert not bool(completed)


def test_unarmed_partial_circuit_must_cross_start_before_a_lap_can_count() -> None:
    track, advance = _harness()
    checkpoint_count = track.checkpoint_centers.shape[0]
    state = _state(next_checkpoint=checkpoint_count, lap_armed=False)

    # Even arriving with every checkpoint marked cannot turn a randomized
    # partial initial circuit into a completed lap.  This crossing only arms a
    # fresh attempt and establishes its timer boundary.
    previous, current = _gate_segment(track.start_gate_center, track.start_gate_normal)
    state, completed = advance(state, previous, current, jnp.asarray(3.98))
    assert not bool(completed)
    assert int(state.lap_count) == 0
    assert bool(state.lap_armed)
    assert int(state.next_checkpoint) == 0
    np.testing.assert_allclose(state.lap_start_time, 4.0, atol=1e-6)

    for checkpoint in range(checkpoint_count):
        previous, current = _gate_segment(
            track.checkpoint_centers[checkpoint],
            track.checkpoint_normals[checkpoint],
        )
        state, completed = advance(
            state,
            previous,
            current,
            jnp.asarray(5.0 + checkpoint),
        )
        assert not bool(completed)

    previous, current = _gate_segment(track.start_gate_center, track.start_gate_normal)
    state, completed = advance(state, previous, current, jnp.asarray(11.98))
    assert bool(completed)
    assert int(state.lap_count) == 1
    assert bool(state.lap_armed)
    np.testing.assert_allclose(state.last_lap_time, 8.0, atol=1e-5)


def test_reverse_start_crossing_does_not_arm_randomized_start() -> None:
    track, advance = _harness()
    state = _state(lap_armed=False)
    previous, current = _gate_segment(
        track.start_gate_center,
        track.start_gate_normal,
        reverse=True,
    )

    state, completed = advance(state, previous, current, jnp.asarray(2.0))

    assert not bool(completed)
    assert not bool(state.lap_armed)
    assert int(state.lap_count) == 0
    assert float(state.lap_start_time) == 0.0


def test_valid_multiple_laps_have_last_and_best_times() -> None:
    track, advance = _harness()
    state = _state()

    for completion_time in (10.0, 18.0):
        for checkpoint in range(track.checkpoint_centers.shape[0]):
            previous, current = _gate_segment(
                track.checkpoint_centers[checkpoint],
                track.checkpoint_normals[checkpoint],
            )
            state, completed = advance(
                state,
                previous,
                current,
                jnp.asarray(completion_time - 1.0 + 0.1 * checkpoint),
            )
            assert not bool(completed)
        previous, current = _gate_segment(track.start_gate_center, track.start_gate_normal)
        state, completed = advance(
            state, previous, current, jnp.asarray(completion_time - 0.02)
        )
        assert bool(completed)

    assert int(state.lap_count) == 2
    assert int(state.next_checkpoint) == 0
    np.testing.assert_allclose(state.last_lap_time, 8.0, atol=1e-5)
    np.testing.assert_allclose(state.best_lap_time, 8.0, atol=1e-5)
    np.testing.assert_allclose(state.lap_start_time, 18.0, atol=1e-5)
