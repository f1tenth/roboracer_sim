from __future__ import annotations

import math

import numpy as np
import pytest

from roboracer_sim.tracks import (
    GateSpec,
    LapProgress,
    ReferenceLine,
    advance_lap_progress,
    crosses_gate,
    load_track,
    project_to_reference,
)


def _crossing(gate, *, forward: bool = True, lateral: float = 0.0):
    center = np.asarray(gate.center)
    normal = np.asarray(gate.normal)
    left = np.cross(np.asarray((0.0, 0.0, 1.0)), normal)
    left /= np.linalg.norm(left)
    before = center - normal + lateral * left
    after = center + normal + lateral * left
    return (before, after) if forward else (after, before)


def test_projection_returns_progress_errors_and_heading() -> None:
    track = load_track("flat_debug")
    reference = track.reference_line
    index = 17
    start = reference.points[index]
    end = reference.points[index + 1]
    tangent = end - start
    tangent /= np.linalg.norm(tangent)
    left = np.asarray((-tangent[1], tangent[0], 0.0))
    query = start + 0.35 * (end - start) + 0.4 * left + np.asarray((0.0, 0.0, 0.2))

    projection = project_to_reference(
        reference,
        query,
        previous_segment=index,
        window=2,
        heading=tangent,
    )

    assert projection.segment_index == index
    assert projection.segment_fraction == pytest.approx(0.35, abs=1e-4)
    assert projection.signed_lateral_error == pytest.approx(0.4, abs=1e-4)
    assert projection.vertical_error == pytest.approx(0.2, abs=1e-4)
    assert projection.heading_error == pytest.approx(0.0, abs=1e-6)
    assert projection.progress_s == pytest.approx(
        reference.cumulative_s[index] + 0.35 * reference.segment_lengths[index],
        abs=1e-4,
    )


def test_projection_uses_banked_road_frame_for_lateral_vertical_and_heading() -> None:
    bank = math.radians(24.0)
    points = np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 2.0, 0.4), (0.0, 2.0, 0.4)))
    surface_up = np.asarray((0.0, -math.sin(bank), math.cos(bank)))
    reference = ReferenceLine(
        points,
        np.ones((4, 2)),
        np.full(4, 3.0),
        surface_normals=np.repeat(surface_up[None, :], 4, axis=0),
    )
    tangent = reference.tangents[0]
    segment_fraction = 0.4
    lateral = (1.0 - segment_fraction) * reference.lateral_axes[
        0
    ] + segment_fraction * reference.lateral_axes[1]
    lateral -= np.dot(lateral, tangent) * tangent
    lateral /= np.linalg.norm(lateral)
    up = np.cross(tangent, lateral)
    query = np.asarray((0.8, 0.0, 0.0)) + 0.4 * lateral + 0.2 * up
    heading = math.cos(0.18) * tangent + math.sin(0.18) * lateral

    projection = project_to_reference(
        reference, query, previous_segment=0, window=0, heading=heading
    )

    assert projection.signed_lateral_error == pytest.approx(0.4, abs=1e-6)
    assert projection.vertical_error == pytest.approx(0.2, abs=1e-6)
    assert projection.heading_error == pytest.approx(0.18, abs=1e-6)


def test_banked_gate_bounds_use_explicit_road_axes() -> None:
    bank = math.radians(35.0)
    tangent = np.asarray((1.0, 0.0, 0.0))
    lateral = np.asarray((0.0, math.cos(bank), math.sin(bank)))
    up = np.cross(tangent, lateral)
    gate = GateSpec(
        name="banked",
        center=(1.0, -2.0, 0.8),
        normal=tuple(tangent),
        lateral_axis=tuple(lateral),
        up_axis=tuple(up),
        half_width=0.5,
        half_height=0.35,
        reference_fraction=0.25,
    )
    center = np.asarray(gate.center)
    before = center - tangent + 0.45 * lateral + 0.3 * up
    after = center + tangent + 0.45 * lateral + 0.3 * up

    assert crosses_gate(gate, before, after)
    assert not crosses_gate(gate, before + 0.1 * lateral, after + 0.1 * lateral)
    np.testing.assert_allclose(np.cross(gate.normal, gate.lateral_axis), gate.up_axis)


def test_gate_requires_forward_finite_in_bounds_crossing() -> None:
    gate = load_track("flat_debug").start_gate
    before, after = _crossing(gate)
    assert crosses_gate(gate, before, after)
    assert not crosses_gate(gate, after, before)
    outside_before, outside_after = _crossing(gate, lateral=gate.half_width + 0.1)
    assert not crosses_gate(gate, outside_before, outside_after)
    bad = before.copy()
    bad[0] = math.nan
    assert not crosses_gate(gate, bad, after)


def test_laps_require_ordered_checkpoints_then_forward_start() -> None:
    track = load_track("flat_debug")
    state = LapProgress(lap_start_time=1.0)
    time = 2.0
    for expected_index, checkpoint in enumerate(track.checkpoints, start=1):
        state, completed = advance_lap_progress(
            track, state, *_crossing(checkpoint), time_seconds=time
        )
        assert not completed
        assert state.next_checkpoint == expected_index
        time += 1.0
    state, completed = advance_lap_progress(
        track, state, *_crossing(track.start_gate), time_seconds=8.0
    )
    assert completed
    assert state.lap_count == 1
    assert state.last_lap_time == pytest.approx(7.0)
    assert state.best_lap_time == pytest.approx(7.0)

    # Reverse and gate oscillation cannot create a second lap.
    state, completed = advance_lap_progress(
        track, state, *_crossing(track.start_gate, forward=False), time_seconds=9.0
    )
    assert not completed
    state, completed = advance_lap_progress(
        track, state, *_crossing(track.start_gate), time_seconds=10.0
    )
    assert not completed
    assert state.lap_count == 1
    assert state.next_checkpoint == 0


def test_premature_start_resets_checkpoint_sequence() -> None:
    track = load_track("flat_debug")
    state = LapProgress(lap_start_time=0.0)
    state, _ = advance_lap_progress(
        track, state, *_crossing(track.checkpoints[0]), time_seconds=1.0
    )
    assert state.next_checkpoint == 1
    state, completed = advance_lap_progress(
        track, state, *_crossing(track.start_gate), time_seconds=2.0
    )
    assert not completed
    assert state.next_checkpoint == 0
    assert state.lap_start_time == 2.0


def test_unarmed_host_lap_state_rejects_partial_first_circuit() -> None:
    track = load_track("flat_debug")
    state = LapProgress(
        next_checkpoint=len(track.checkpoints),
        lap_armed=False,
        lap_start_time=0.0,
    )

    state, completed = advance_lap_progress(
        track,
        state,
        *_crossing(track.start_gate),
        time_seconds=4.0,
    )

    assert not completed
    assert state.lap_count == 0
    assert state.lap_armed
    assert state.next_checkpoint == 0
    assert state.lap_start_time == 4.0

    for offset, checkpoint in enumerate(track.checkpoints, start=1):
        state, completed = advance_lap_progress(
            track,
            state,
            *_crossing(checkpoint),
            time_seconds=4.0 + offset,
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
    assert state.last_lap_time == pytest.approx(8.0)


def test_reverse_host_start_crossing_does_not_arm() -> None:
    track = load_track("flat_debug")
    state = LapProgress(lap_armed=False)

    state, completed = advance_lap_progress(
        track,
        state,
        *_crossing(track.start_gate, forward=False),
        time_seconds=1.0,
    )

    assert not completed
    assert not state.lap_armed
    assert state.lap_start_time == 0.0
