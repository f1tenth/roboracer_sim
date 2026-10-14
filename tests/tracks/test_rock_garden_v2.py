from __future__ import annotations

import json
import struct
import tomllib

import numpy as np
import pytest

from roboracer_sim import list_tracks, load_track
from roboracer_sim.tracks import LapProgress, advance_lap_progress
from roboracer_sim.tracks.generators import (
    _polyline_distance,
    _rock_garden_v2_safe_lateral,
    _sample_height,
    generate,
)


def _manifest_and_feature_free_terrain(track_id: str):
    track = load_track(track_id)
    assert track.source_path is not None
    manifest = tomllib.loads(track.source_path.read_text(encoding="utf-8"))
    configuration = dict(manifest["generator"])
    configuration.update(
        washboard_amplitude=0.0,
        camber_degrees=0.0,
        rut_depth=0.0,
        rock_count=0,
        slalom_count=0,
    )
    baseline = generate(
        configuration,
        manifest["reference"],
        track.bounds,
        track.shape,
        [surface.color_rgb for surface in track.surfaces],
        bundle_dir=track.source_path.parent,
        allowed_root=track.source_path.parent,
    )
    return track, manifest, baseline


def _measured_feature_relief(track_id: str) -> np.ndarray:
    track, _, baseline = _manifest_and_feature_free_terrain(track_id)
    feature_height = track.heightfield_m - baseline.heightfield_m
    x, y = np.meshgrid(
        np.linspace(track.bounds.x_min, track.bounds.x_max, track.shape[1]),
        np.linspace(track.bounds.y_min, track.bounds.y_max, track.shape[0]),
    )
    distance, nearest, _ = _polyline_distance(
        x,
        y,
        track.reference_line.points[:, :2],
    )
    phase = nearest.astype(np.float64) / len(track.reference_line.points)
    road = distance <= 1.2

    def sector(low: float, high: float) -> np.ndarray:
        return feature_height[road & (phase >= low) & (phase < high)]

    return np.asarray(
        (
            float(sector(0.08, 0.22).max()),
            float(np.max(np.abs(sector(0.245, 0.315)))),
            float(-sector(0.68, 0.76).min()),
            float(sector(0.835, 0.915).max()),
        )
    )


def test_rock_garden_v2_is_separate_physics_safe_builtin() -> None:
    assert "rock_garden" in list_tracks()
    assert "rock_garden_v2" in list_tracks()
    v1 = load_track("rock_garden")
    v2 = load_track("rock_garden_v2")

    assert v1.version == "1.0.0"
    assert v1.shape == (113, 129)
    assert v2.version == "2.0.2"
    assert v2.shape == (113, 129)
    assert v1.content_hash != v2.content_hash
    assert np.ptp(v2.heightfield_m) > 2.5
    assert np.ptp(v2.reference_line.points[:, 2]) > 1.8
    assert v2.metadata["browser_full_resolution"] is True

    loose_rock = next(surface for surface in v2.surfaces if surface.name == "loose_rock")
    assert loose_rock.traction_scale == pytest.approx(0.62)
    assert loose_rock.rolling_resistance == pytest.approx(0.06)


def test_rock_garden_v2_packaged_glb_preserves_every_physics_sample() -> None:
    track = load_track("rock_garden_v2")
    packaged = track.browser_asset_bytes("terrain_glb")
    assert packaged == track.terrain_glb_bytes()
    assert track.browser_asset_bytes("albedo_texture") == track.albedo_png_bytes()

    json_length, json_kind = struct.unpack("<I4s", packaged[12:20])
    assert json_kind == b"JSON"
    document = json.loads(packaged[20 : 20 + json_length])
    assert document["accessors"][0]["count"] == int(np.prod(track.shape))


def test_rock_garden_v2_physical_safe_line_crossings_complete_a_lap() -> None:
    track = load_track("rock_garden_v2")
    reference = track.reference_line
    state = LapProgress()

    for time_seconds, gate in enumerate((*track.checkpoints, track.start_gate), start=1):
        distance = gate.reference_fraction * reference.total_length
        index = int(np.searchsorted(reference.cumulative_s, distance, side="right") - 1)
        index = max(0, min(index, len(reference.points) - 1))
        fraction = (distance - reference.cumulative_s[index]) / reference.segment_lengths[index]
        next_index = (index + 1) % len(reference.points)
        point = reference.points[index] + fraction * (
            reference.points[next_index] - reference.points[index]
        )
        lateral = reference.lateral_axes[index]
        safe_offset = float(_rock_garden_v2_safe_lateral(np.asarray(gate.reference_fraction)))
        crossing = np.asarray(point, dtype=np.float64) + safe_offset * lateral
        crossing[2] = float(track.sample_height(crossing[None, :2])[0]) + 0.12
        normal = np.asarray(gate.normal, dtype=np.float64)

        state, completed = advance_lap_progress(
            track,
            state,
            crossing - 0.1 * normal,
            crossing + 0.1 * normal,
            float(time_seconds),
        )

    assert completed
    assert state.next_checkpoint == 0
    assert state.lap_count == 1


def test_rock_garden_v2_features_are_at_least_three_times_v1_height() -> None:
    v1 = _measured_feature_relief("rock_garden")
    v2 = _measured_feature_relief("rock_garden_v2")

    # Compare physical samples rather than only manifest amplitudes. In order:
    # rock field, washboard, ruts, and boulder slalom.
    assert np.all(v2 / v1 >= 3.0), (v1, v2, v2 / v1)


def test_rock_garden_v2_safe_line_is_steerable_and_removes_boulder_tails() -> None:
    track = load_track("rock_garden_v2")
    assert track.source_path is not None
    manifest = tomllib.loads(track.source_path.read_text(encoding="utf-8"))
    configuration = dict(manifest["generator"])
    configuration.update(rock_count=0, slalom_count=0)
    no_rocks = generate(
        configuration,
        manifest["reference"],
        track.bounds,
        track.shape,
        [surface.color_rgb for surface in track.surfaces],
        bundle_dir=track.source_path.parent,
        allowed_root=track.source_path.parent,
    )

    reference = track.reference_line
    sample_count = int(np.ceil(reference.total_length / 0.04))
    phase = np.arange(sample_count, dtype=np.float64) / sample_count
    source_phase = np.arange(len(reference.points) + 1, dtype=np.float64) / len(
        reference.points
    )

    def interpolate_closed(values: np.ndarray) -> np.ndarray:
        return np.column_stack(
            tuple(
                np.interp(
                    phase,
                    source_phase,
                    np.append(values[:, component], values[0, component]),
                )
                for component in range(values.shape[1])
            )
        )

    centers = interpolate_closed(reference.points[:, :2])
    tangents = interpolate_closed(reference.tangents[:, :2])
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    laterals = interpolate_closed(reference.lateral_axes[:, :2])
    laterals /= np.linalg.norm(laterals, axis=1, keepdims=True)
    centers += _rock_garden_v2_safe_lateral(phase)[:, None] * laterals

    offsets = np.asarray(
        (
            (-0.24, -0.22),
            (-0.24, 0.22),
            (0.24, -0.22),
            (0.24, 0.22),
        )
    )
    wheel_xy = (
        centers[:, None]
        + offsets[None, :, :1] * tangents[:, None]
        + offsets[None, :, 1:] * laterals[:, None]
    )
    wheel_height = track.sample_height(wheel_xy.reshape(-1, 2)).reshape(-1, 4)
    no_rock_height = _sample_height(
        no_rocks.heightfield_m,
        track.bounds,
        wheel_xy.reshape(-1, 2),
    ).reshape(-1, 4)
    rock_only_height = wheel_height - no_rock_height
    diagonal_warp = np.abs(
        wheel_height[:, 0] + wheel_height[:, 3] - wheel_height[:, 1] - wheel_height[:, 2]
    )

    # The compact mask is exactly zero over the vehicle-width tube. The total
    # diagonal metric still includes pervasive rolling relief and camber.
    assert float(np.max(np.abs(rock_only_height))) < 1e-6
    assert float(diagonal_warp.max()) <= 0.06
    labels = track.sample_surface(centers)
    assert not np.any(track.to_numpy().surface_off_track[labels])

    # Curvature belongs to the authored 512-point polyline. Measuring it after
    # linearly subdividing segments would concentrate the same vertex turn over
    # an artificially shorter denominator and overestimate curvature.
    native_phase = np.arange(len(reference.points), dtype=np.float64) / len(reference.points)
    native_centers = (
        reference.points[:, :2]
        + _rock_garden_v2_safe_lateral(native_phase)[:, None] * reference.lateral_axes[:, :2]
    )
    safe_segments = np.roll(native_centers, -1, axis=0) - native_centers
    segment_lengths = np.linalg.norm(safe_segments, axis=1)
    safe_tangents = safe_segments / segment_lengths[:, None]
    following = np.roll(safe_tangents, -1, axis=0)
    turns = np.arctan2(
        safe_tangents[:, 0] * following[:, 1] - safe_tangents[:, 1] * following[:, 0],
        np.sum(safe_tangents * following, axis=1),
    )
    curvature = turns / (0.5 * (segment_lengths + np.roll(segment_lengths, -1)))
    assert 1.0 / float(np.max(np.abs(curvature))) > 1.5


def test_rock_garden_v2_nominal_reference_stays_smooth_over_physical_relief() -> None:
    track = load_track("rock_garden_v2")
    reference = track.reference_line
    grades = np.degrees(
        np.arctan2(
            reference.tangents[:, 2],
            np.linalg.norm(reference.tangents[:, :2], axis=1),
        )
    )

    assert float(np.max(np.abs(grades))) < 12.0
    assert float(reference.target_speeds.min()) == pytest.approx(2.0)
    assert float(reference.target_speeds.max()) == pytest.approx(4.5)


def test_rock_garden_v2_adds_relief_inside_nominally_flat_road_sectors() -> None:
    track = load_track("rock_garden_v2")
    assert track.source_path is not None
    manifest = tomllib.loads(track.source_path.read_text(encoding="utf-8"))
    configuration = dict(manifest["generator"])
    configuration.update(
        road_long_relief_amplitude=0.0,
        road_medium_relief_amplitude=0.0,
        road_fine_relief_amplitude=0.0,
    )
    smooth = generate(
        configuration,
        manifest["reference"],
        track.bounds,
        track.shape,
        [surface.color_rgb for surface in track.surfaces],
        bundle_dir=track.source_path.parent,
        allowed_root=track.source_path.parent,
    )
    added_relief = track.heightfield_m - smooth.heightfield_m

    x, y = np.meshgrid(
        np.linspace(track.bounds.x_min, track.bounds.x_max, track.shape[1]),
        np.linspace(track.bounds.y_min, track.bounds.y_max, track.shape[0]),
    )
    distance, nearest, _ = _polyline_distance(
        x,
        y,
        track.reference_line.points[:, :2],
    )
    phase = nearest.astype(np.float64) / len(track.reference_line.points)
    away_from_gate = (phase >= 0.03) & (phase <= 0.97)
    road_relief = added_relief[(distance <= 1.0) & away_from_gate]

    assert np.ptp(road_relief) >= 0.20
    assert float(np.median(np.abs(road_relief))) >= 0.03
