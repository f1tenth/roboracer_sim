from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from roboracer_sim.model import _collision_heightfield_shape, _sample_heightfield_grid
from roboracer_sim.tracks import (
    ReferenceLine,
    TrackBounds,
    collision_proxy_field,
    validate_swept_footprint_clearance,
)


def _fine_circular_track() -> tuple[SimpleNamespace, np.ndarray, np.ndarray]:
    bounds = TrackBounds(-2.0, 2.0, -2.0, 2.0, -0.5, 0.5)
    shape = (201, 201)  # exact 2 cm authored samples
    phase = np.linspace(0.0, 1.0, 256, endpoint=False)
    angle = 2.0 * np.pi * phase
    reference_xy = np.column_stack((np.cos(angle), np.sin(angle)))
    reference = ReferenceLine(
        points=np.column_stack((reference_xy, np.zeros(phase.size))),
        widths=np.full((phase.size, 2), 0.70, dtype=np.float32),
        target_speeds=np.ones(phase.size, dtype=np.float32),
    )
    track = SimpleNamespace(bounds=bounds, shape=shape, reference_line=reference)

    x_values = np.linspace(bounds.x_min, bounds.x_max, shape[1])
    y_values = np.linspace(bounds.y_min, bounds.y_max, shape[0])
    x, y = np.meshgrid(x_values, y_values)
    obstacle_index = 0
    tangent = reference.tangents[obstacle_index, :2].astype(np.float64)
    tangent /= np.linalg.norm(tangent)
    lateral = reference.lateral_axes[obstacle_index, :2].astype(np.float64)
    lateral /= np.linalg.norm(lateral)
    center = reference_xy[obstacle_index] - 0.25 * lateral
    difference = np.stack((x - center[0], y - center[1]), axis=-1)
    along = difference @ tangent
    across = difference @ lateral
    radial = (np.abs(along) / 0.25) ** 4 + (np.abs(across) / 0.20) ** 4
    blocking_relief = 0.25 * np.clip(1.0 - radial, 0.0, 1.0)
    return track, reference_xy, blocking_relief


def test_collision_proxy_field_matches_runtime_endpoint_sampling() -> None:
    track, _, field = _fine_circular_track()

    proxy = collision_proxy_field(track, field, minimum_spacing_m=0.15)
    expected_shape = _collision_heightfield_shape(track, 0.15)
    expected = _sample_heightfield_grid(field, expected_shape)

    assert proxy.shape == (27, 27)
    np.testing.assert_array_equal(proxy, expected)
    assert not proxy.flags.writeable


def test_swept_proxy_validator_rejects_centerline_and_accepts_smooth_bypass() -> None:
    track, reference_xy, blocking_relief = _fine_circular_track()
    phase = np.linspace(0.0, 1.0, reference_xy.shape[0], endpoint=False)
    circular_distance = np.abs((phase + 0.5) % 1.0 - 0.5)
    influence = np.where(
        circular_distance < 0.12,
        0.5 + 0.5 * np.cos(np.pi * circular_distance / 0.12),
        0.0,
    )
    bypass = reference_xy + (
        0.22 * influence[:, None] * track.reference_line.lateral_axes[:, :2]
    )

    centered = validate_swept_footprint_clearance(
        track,
        reference_xy,
        blocking_relief,
        minimum_collision_spacing_m=0.15,
        footprint_length_m=0.40,
        footprint_width_m=0.30,
        maximum_blocking_relief_m=0.05,
        minimum_corridor_clearance_m=0.10,
    )
    first = validate_swept_footprint_clearance(
        track,
        bypass,
        blocking_relief,
        minimum_collision_spacing_m=0.15,
        footprint_length_m=0.40,
        footprint_width_m=0.30,
        maximum_blocking_relief_m=0.05,
        minimum_corridor_clearance_m=0.10,
    )
    second = validate_swept_footprint_clearance(
        track,
        bypass,
        blocking_relief,
        minimum_collision_spacing_m=0.15,
        footprint_length_m=0.40,
        footprint_width_m=0.30,
        maximum_blocking_relief_m=0.05,
        minimum_corridor_clearance_m=0.10,
    )

    assert not centered.passed
    assert centered.maximum_blocking_relief_m > 0.15
    assert first.passed
    assert first.proxy_shape == (27, 27)
    assert first.maximum_blocking_relief_m < 0.05
    assert first.minimum_corridor_clearance_m > 0.10
    assert first == second


def test_swept_proxy_validator_enforces_requested_side_clearance() -> None:
    track, reference_xy, blocking_relief = _fine_circular_track()
    result = validate_swept_footprint_clearance(
        track,
        reference_xy,
        np.zeros_like(blocking_relief),
        minimum_collision_spacing_m=0.15,
        footprint_length_m=0.40,
        footprint_width_m=0.30,
        maximum_blocking_relief_m=0.0,
        minimum_corridor_clearance_m=0.60,
    )

    assert not result.passed
    assert result.maximum_blocking_relief_m == 0.0
    assert result.minimum_corridor_clearance_m < result.required_corridor_clearance_m
