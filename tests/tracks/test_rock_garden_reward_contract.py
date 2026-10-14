from __future__ import annotations

import jax
import numpy as np
import pytest

from roboracer_sim import EnvConfig, ResetConfig, TrackConfig, VehicleConfig, load_track, make
from roboracer_sim.racing import quaternion_to_matrix
from roboracer_sim.tracks import LapProgress, advance_lap_progress, project_to_reference


def _crossing(gate) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(gate.center, dtype=np.float64)
    normal = np.asarray(gate.normal, dtype=np.float64)
    return center - 0.1 * normal, center + 0.1 * normal


def test_rock_reference_corridor_is_continuously_drivable() -> None:
    track = load_track("rock_garden")
    reference = track.reference_line
    labels = track.sample_surface(reference.points[:, :2])
    offroad_ids = np.asarray([surface.id for surface in track.surfaces if surface.off_track])

    assert not np.isin(labels, offroad_ids).any()
    assert float(np.min(reference.widths)) >= 0.65
    assert np.all(np.diff(track.checkpoint_s) > 0.0)
    assert float(track.checkpoint_s[-1]) < reference.total_length


def test_rock_authored_spawn_is_on_road_and_before_the_forward_start_gate() -> None:
    track = load_track("rock_garden")
    spawn = track.spawns[0]
    position = np.asarray(spawn.position, dtype=np.float64)
    rotation = np.asarray(quaternion_to_matrix(np.asarray(spawn.quaternion_wxyz)))
    gate_center = np.asarray(track.start_gate.center, dtype=np.float64)
    gate_normal = np.asarray(track.start_gate.normal, dtype=np.float64)
    projection = project_to_reference(track.reference_line, position)

    assert float(np.dot(position - gate_center, gate_normal)) < -1.0e-3
    assert float(np.dot(rotation[:, 0], gate_normal)) > 0.99
    assert projection.progress_s / track.reference_line.total_length > 0.95
    assert not track.surfaces[int(track.sample_surface(position[:2]))].off_track


def test_rock_first_lap_timing_is_established_by_a_clean_start_crossing() -> None:
    track = load_track("rock_garden")
    # Authored resets are armed for backward compatibility.  Because this spawn
    # is just before start and has no checkpoint credit, its first crossing is
    # necessarily a non-completing boundary that starts the real lap timer.
    state = LapProgress(lap_armed=True, lap_start_time=0.0)

    state, completed = advance_lap_progress(
        track,
        state,
        *_crossing(track.start_gate),
        time_seconds=3.0,
    )
    assert not completed
    assert state.lap_armed
    assert state.lap_start_time == pytest.approx(3.0)

    for offset, checkpoint in enumerate(track.checkpoints, start=1):
        state, completed = advance_lap_progress(
            track,
            state,
            *_crossing(checkpoint),
            time_seconds=3.0 + offset,
        )
        assert not completed
    state, completed = advance_lap_progress(
        track,
        state,
        *_crossing(track.start_gate),
        time_seconds=12.0,
    )

    assert completed
    assert state.lap_count == 1
    assert state.last_lap_time == pytest.approx(9.0)


@pytest.mark.slow
def test_rock_random_reset_targets_the_next_checkpoint_ahead() -> None:
    pytest.importorskip("mujoco.mjx", reason="MJX is not installed")
    env = make(
        EnvConfig(
            track=TrackConfig(track="rock_garden"),
            reset=ResetConfig(
                mode="road_randomized",
                reference_fraction_start=0.05,
                reference_fraction_span=0.90,
                lateral_offset_fraction_range=(0.0, 0.0),
                heading_error_range=(0.0, 0.0),
            ),
            vehicle=VehicleConfig(
                control_decimation=1,
                settling_steps=0,
                spawn_xy_noise=0.0,
                spawn_yaw_noise=0.0,
            ),
        )
    )
    keys = jax.random.split(jax.random.key(4021), 16)
    _, states = jax.jit(jax.vmap(env.reset))(keys)
    states = jax.device_get(states)
    expected = np.searchsorted(
        np.asarray(env.track.checkpoint_s),
        np.asarray(states.progress),
        side="right",
    ).astype(np.int32)

    np.testing.assert_array_equal(states.next_checkpoint, expected)
    assert np.unique(expected).size >= 3
    assert not np.asarray(states.lap_armed).any()
    assert np.asarray(states.lap_valid).all()
