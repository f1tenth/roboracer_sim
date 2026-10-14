from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import ResetConfig, RewardConfig, load_track
from roboracer_sim.racing import (
    Projection,
    initial_race_task_state,
    make_jax_track,
    update_race_state,
)

CONTROL_TIMESTEP = 0.02


class _RaceState(NamedTuple):
    next_checkpoint: object
    checkpoint_credit: object
    lap_count: object
    lap_armed: object
    lap_valid: object
    lap_start_time: object
    last_lap_time: object
    best_lap_time: object
    lap_offroad_exposure: object


def _state(*, armed: bool = False, valid: bool = False) -> _RaceState:
    return _RaceState(
        next_checkpoint=jnp.asarray(0, dtype=jnp.int32),
        checkpoint_credit=jnp.asarray(0, dtype=jnp.int32),
        lap_count=jnp.asarray(0, dtype=jnp.int32),
        lap_armed=jnp.asarray(armed),
        lap_valid=jnp.asarray(valid),
        lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
        last_lap_time=jnp.asarray(0.0, dtype=jnp.float32),
        best_lap_time=jnp.asarray(1.0e30, dtype=jnp.float32),
        lap_offroad_exposure=jnp.asarray(0.0, dtype=jnp.float32),
    )


def _projection() -> Projection:
    return Projection(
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


def _crossing(center, normal) -> tuple[jnp.ndarray, jnp.ndarray]:
    center = jnp.asarray(center, dtype=jnp.float32)
    normal = jnp.asarray(normal, dtype=jnp.float32)
    return center - 0.1 * normal, center + 0.1 * normal


def _advance(
    track,
    state: _RaceState,
    center,
    normal,
    *,
    sim_time: float,
    gate_eligible: bool = True,
    unsafe: bool = False,
    offroad_fraction: float = 0.0,
):
    previous, current = _crossing(center, normal)
    update = update_race_state(
        track,
        _projection(),
        previous_progress=jnp.asarray(0.0, dtype=jnp.float32),
        previous_unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
        next_checkpoint=state.next_checkpoint,
        lap_count=state.lap_count,
        lap_start_time=state.lap_start_time,
        last_lap_time=state.last_lap_time,
        best_lap_time=state.best_lap_time,
        sim_time=jnp.asarray(sim_time, dtype=jnp.float32),
        control_timestep=CONTROL_TIMESTEP,
        previous_position=previous,
        current_position=current,
        lap_armed=state.lap_armed,
        lap_valid=state.lap_valid,
        lap_offroad_exposure=state.lap_offroad_exposure,
        checkpoint_credit=state.checkpoint_credit,
        gate_eligible=jnp.asarray(gate_eligible),
        unsafe=jnp.asarray(unsafe),
        offroad_fraction=jnp.asarray(offroad_fraction, dtype=jnp.float32),
        lap_offroad_exposure_limit=RewardConfig.course_completion_focused().lap_offroad_exposure_limit,
    )
    next_state = _RaceState(
        next_checkpoint=update.next_checkpoint,
        checkpoint_credit=update.checkpoint_credit,
        lap_count=update.lap_count,
        lap_armed=update.lap_armed,
        lap_valid=update.lap_valid,
        lap_start_time=update.lap_start_time,
        last_lap_time=update.last_lap_time,
        best_lap_time=update.best_lap_time,
        lap_offroad_exposure=update.lap_offroad_exposure,
    )
    return next_state, update


def _begin_attempt(track, *, sim_time: float = 1.0):
    state, update = _advance(
        track,
        _state(),
        track.start_gate_center,
        track.start_gate_normal,
        sim_time=sim_time,
    )
    assert bool(update.start_armed)
    assert not bool(update.lap_completed)
    assert bool(state.lap_armed)
    assert bool(state.lap_valid)
    return state


def test_deferred_sector_initializes_the_next_checkpoint_from_spawn_phase() -> None:
    track = make_jax_track(load_track("flat_debug"))
    progress = 0.5 * (track.checkpoint_s[0] + track.checkpoint_s[1])
    projection = _projection().replace(progress=progress)

    next_checkpoint, lap_armed, lap_valid = initial_race_task_state(
        track,
        projection,
        ResetConfig(mode="authored", defer_task_until_start=True),
    )

    assert int(next_checkpoint) == 1
    assert not bool(lap_armed)
    assert not bool(lap_valid)


def test_deferred_sector_checkpoint_is_one_shot_and_cannot_complete_partial_lap() -> None:
    track = make_jax_track(load_track("flat_debug"))
    first_local_checkpoint = 1
    state = _state()._replace(
        next_checkpoint=jnp.asarray(first_local_checkpoint, dtype=jnp.int32)
    )
    local_credit = 0.0

    for index in range(first_local_checkpoint, track.checkpoint_centers.shape[0]):
        state, update = _advance(
            track,
            state,
            track.checkpoint_centers[index],
            track.checkpoint_normals[index],
            sim_time=1.0 + index,
        )
        assert bool(update.checkpoint_crossed)
        assert float(update.checkpoint_progress_delta) == pytest.approx(1.0)
        assert not bool(update.lap_completed)
        assert not bool(state.lap_armed)
        assert not bool(state.lap_valid)
        local_credit += float(update.checkpoint_progress_delta)

    # Re-crossing an earlier local gate cannot replay its potential because the
    # phase-ordered target has already advanced past it.
    state, repeated = _advance(
        track,
        state,
        track.checkpoint_centers[first_local_checkpoint],
        track.checkpoint_normals[first_local_checkpoint],
        sim_time=10.0,
    )
    assert not bool(repeated.checkpoint_crossed)
    assert float(repeated.checkpoint_progress_delta) == 0.0

    state, start = _advance(
        track,
        state,
        track.start_gate_center,
        track.start_gate_normal,
        sim_time=11.0,
    )

    assert not bool(start.lap_completed)
    assert int(state.lap_count) == 0
    assert bool(start.start_armed)
    assert bool(state.lap_armed)
    assert bool(state.lap_valid)
    assert int(state.next_checkpoint) == 0
    assert int(state.checkpoint_credit) == 0
    assert float(start.checkpoint_progress_delta) == 0.0
    assert local_credit == pytest.approx(
        float(track.checkpoint_centers.shape[0] - first_local_checkpoint)
    )

    # Once armed, only a complete checkpoint-zero-to-start circuit can count.
    for index in range(track.checkpoint_centers.shape[0]):
        state, official = _advance(
            track,
            state,
            track.checkpoint_centers[index],
            track.checkpoint_normals[index],
            sim_time=12.0 + index,
        )
        assert float(official.checkpoint_progress_delta) == pytest.approx(1.0)
        assert not bool(official.lap_completed)
    state, finish = _advance(
        track,
        state,
        track.start_gate_center,
        track.start_gate_normal,
        sim_time=20.0,
    )
    assert bool(finish.lap_completed)
    assert int(state.lap_count) == 1


def test_deferred_sector_start_rearms_cleanly_at_forward_start_gate() -> None:
    track = make_jax_track(load_track("flat_debug"))
    deferred = _state(armed=False, valid=False)._replace(
        next_checkpoint=jnp.asarray(2, dtype=jnp.int32)
    )

    state, start = _advance(
        track,
        deferred,
        track.start_gate_center,
        track.start_gate_normal,
        sim_time=1.0,
    )

    assert bool(start.start_armed)
    assert not bool(start.lap_completed)
    assert float(start.checkpoint_progress_delta) == 0.0
    assert bool(state.lap_armed)
    assert bool(state.lap_valid)
    assert int(state.next_checkpoint) == 0

    state, checkpoint = _advance(
        track,
        state,
        track.checkpoint_centers[0],
        track.checkpoint_normals[0],
        sim_time=2.0,
    )
    assert bool(checkpoint.checkpoint_crossed)
    assert float(checkpoint.checkpoint_progress_delta) == pytest.approx(1.0)
    assert int(state.checkpoint_credit) == 1


def test_clean_ordered_checkpoints_then_start_complete_one_gate_to_gate_lap() -> None:
    track = make_jax_track(load_track("flat_debug"))
    state = _begin_attempt(track)
    checkpoint_potential = 0.0

    for index in range(track.checkpoint_centers.shape[0]):
        state, update = _advance(
            track,
            state,
            track.checkpoint_centers[index],
            track.checkpoint_normals[index],
            sim_time=2.0 + index,
        )
        assert bool(update.checkpoint_crossed)
        assert int(state.next_checkpoint) == index + 1
        assert int(state.checkpoint_credit) == index + 1
        assert float(update.checkpoint_progress_delta) == pytest.approx(1.0)
        checkpoint_potential += float(update.checkpoint_progress_delta)

    finish_time = 2.0 + track.checkpoint_centers.shape[0]
    state, update = _advance(
        track,
        state,
        track.start_gate_center,
        track.start_gate_normal,
        sim_time=finish_time,
    )

    assert bool(update.lap_completed)
    assert int(state.lap_count) == 1
    assert int(state.checkpoint_credit) == 0
    assert float(update.checkpoint_progress_delta) == 0.0
    assert checkpoint_potential == pytest.approx(float(track.checkpoint_centers.shape[0]))
    np.testing.assert_allclose(
        state.last_lap_time,
        finish_time - 1.0,
        atol=1e-6,
    )


def test_checkpoint_potential_cannot_be_farmed_with_premature_start_crossings() -> None:
    track = make_jax_track(load_track("flat_debug"))
    state = _begin_attempt(track)
    total_delta = 0.0

    for cycle in range(3):
        state, checkpoint = _advance(
            track,
            state,
            track.checkpoint_centers[0],
            track.checkpoint_normals[0],
            sim_time=2.0 + 2.0 * cycle,
        )
        state, premature = _advance(
            track,
            state,
            track.start_gate_center,
            track.start_gate_normal,
            sim_time=3.0 + 2.0 * cycle,
        )
        total_delta += float(checkpoint.checkpoint_progress_delta)
        total_delta += float(premature.checkpoint_progress_delta)

        assert not bool(premature.lap_completed)
        assert int(state.checkpoint_credit) == 0
        assert int(state.next_checkpoint) == 0
        assert float(checkpoint.checkpoint_progress_delta) == pytest.approx(1.0)
        assert float(premature.checkpoint_progress_delta) == pytest.approx(-1.0)

    assert total_delta == pytest.approx(0.0)


def test_unsafe_finish_crossing_invalidates_and_cannot_count_or_pay() -> None:
    track = make_jax_track(load_track("flat_debug"))
    state = _begin_attempt(track)
    accumulated = 0.0
    for index in range(track.checkpoint_centers.shape[0]):
        state, update = _advance(
            track,
            state,
            track.checkpoint_centers[index],
            track.checkpoint_normals[index],
            sim_time=2.0 + index,
        )
        accumulated += float(update.checkpoint_progress_delta)

    state, unsafe_finish = _advance(
        track,
        state,
        track.start_gate_center,
        track.start_gate_normal,
        sim_time=10.0,
        gate_eligible=False,
        unsafe=True,
    )
    accumulated += float(unsafe_finish.checkpoint_progress_delta)

    assert bool(unsafe_finish.lap_invalidated)
    assert not bool(unsafe_finish.lap_completed)
    assert int(state.lap_count) == 0
    assert not bool(state.lap_valid)
    assert int(state.checkpoint_credit) == 0
    assert float(unsafe_finish.checkpoint_progress_delta) <= 0.0
    assert accumulated == pytest.approx(0.0)


def test_first_invalidation_claws_back_credit_and_is_sticky_until_clean_start() -> None:
    track = make_jax_track(load_track("flat_debug"))
    state = _begin_attempt(track)
    state, earned = _advance(
        track,
        state,
        track.checkpoint_centers[0],
        track.checkpoint_normals[0],
        sim_time=2.0,
    )
    state, invalidated = _advance(
        track,
        state,
        track.checkpoint_centers[1],
        track.checkpoint_normals[1],
        sim_time=3.0,
        gate_eligible=False,
        unsafe=True,
    )
    state, repeated = _advance(
        track,
        state,
        track.checkpoint_centers[0],
        track.checkpoint_normals[0],
        sim_time=4.0,
    )

    assert float(earned.checkpoint_progress_delta) == pytest.approx(1.0)
    assert float(invalidated.checkpoint_progress_delta) == pytest.approx(-1.0)
    assert bool(invalidated.lap_invalidated)
    assert not bool(repeated.checkpoint_crossed)
    assert float(repeated.checkpoint_progress_delta) == 0.0
    assert not bool(state.lap_valid)

    state, restarted = _advance(
        track,
        state,
        track.start_gate_center,
        track.start_gate_normal,
        sim_time=5.0,
    )
    assert not bool(restarted.lap_completed)
    assert bool(state.lap_valid)
    assert int(state.next_checkpoint) == 0


def test_invalid_attempt_cannot_farm_remaining_checkpoints_or_finish() -> None:
    track = make_jax_track(load_track("flat_debug"))
    state = _begin_attempt(track)
    state, earned = _advance(
        track,
        state,
        track.checkpoint_centers[0],
        track.checkpoint_normals[0],
        sim_time=2.0,
    )
    state, invalidated = _advance(
        track,
        state,
        track.checkpoint_centers[1],
        track.checkpoint_normals[1],
        sim_time=3.0,
        gate_eligible=False,
        unsafe=True,
    )
    cumulative_credit = float(earned.checkpoint_progress_delta)
    cumulative_credit += float(invalidated.checkpoint_progress_delta)

    assert not bool(state.lap_valid)
    assert cumulative_credit == pytest.approx(0.0)

    # The invalid attempt may continue moving through physical gates, but none
    # of those crossings can recreate the clawed-back checkpoint potential.
    for index in range(1, track.checkpoint_centers.shape[0]):
        state, crossed = _advance(
            track,
            state,
            track.checkpoint_centers[index],
            track.checkpoint_normals[index],
            sim_time=4.0 + index,
        )
        cumulative_credit += float(crossed.checkpoint_progress_delta)
        assert float(crossed.checkpoint_progress_delta) == 0.0
        assert not bool(state.lap_valid)

    state, finish = _advance(
        track,
        state,
        track.start_gate_center,
        track.start_gate_normal,
        sim_time=10.0,
    )
    cumulative_credit += float(finish.checkpoint_progress_delta)

    assert not bool(finish.lap_completed)
    assert int(state.lap_count) == 0
    assert cumulative_credit == pytest.approx(0.0)
    assert bool(state.lap_valid)
    assert int(state.next_checkpoint) == 0


def test_sustained_wheel_offroad_exposure_rejects_a_cut_before_termination() -> None:
    track = make_jax_track(load_track("flat_debug"))
    config = RewardConfig.course_completion_focused()
    state = _begin_attempt(track)
    state, earned = _advance(
        track,
        state,
        track.checkpoint_centers[0],
        track.checkpoint_normals[0],
        sim_time=2.0,
    )
    assert float(earned.checkpoint_progress_delta) == pytest.approx(1.0)

    steps_to_limit = int(np.ceil(config.lap_offroad_exposure_limit / CONTROL_TIMESTEP))
    invalidation = None
    for step in range(steps_to_limit):
        state, update = _advance(
            track,
            state,
            track.checkpoint_centers[1],
            track.checkpoint_normals[1],
            sim_time=3.0 + step * CONTROL_TIMESTEP,
            gate_eligible=False,
            offroad_fraction=1.0,
        )
        if bool(update.lap_invalidated):
            invalidation = update
            break

    assert invalidation is not None
    assert not bool(state.lap_valid)
    assert float(invalidation.checkpoint_progress_delta) == pytest.approx(-1.0)
    assert float(state.lap_offroad_exposure) >= config.lap_offroad_exposure_limit
