from __future__ import annotations

import json
import struct
import tomllib

import numpy as np
import pytest

from roboracer_sim.config import VehicleConfig
from roboracer_sim.model import suspension_mount_height
from roboracer_sim.tracks import (
    LapProgress,
    TrackArrays,
    advance_lap_progress,
    list_tracks,
    load_track,
    project_to_reference,
)
from roboracer_sim.tracks.generators import (
    _closed_catmull_rom,
    _curvature_speed_scale,
    _polyline_distance,
    _rock_garden_safe_lateral,
    _sample_height,
    generate,
)

BUILTINS = ("flat_debug", "repaired_terrain", "offroad_3d", "rock_garden")


def _glb_parts(value: bytes) -> tuple[dict[str, object], bytes]:
    json_length, json_kind = struct.unpack("<I4s", value[12:20])
    assert json_kind == b"JSON"
    document = json.loads(value[20 : 20 + json_length])
    binary_header = 20 + json_length
    binary_length, binary_kind = struct.unpack("<II", value[binary_header : binary_header + 8])
    assert binary_kind == 0x004E4942
    binary = value[binary_header + 8 : binary_header + 8 + binary_length]
    return document, binary


@pytest.mark.parametrize("track_id", BUILTINS)
def test_builtins_are_complete_immutable_bundles(track_id: str) -> None:
    track = load_track(track_id)
    arrays = track.to_numpy()

    assert track.track_id == track_id
    assert track.schema_version == 1
    assert track.heightfield_m.shape == track.surface_labels.shape
    assert track.albedo_rgb.shape == (*track.shape, 3)
    assert np.isfinite(track.heightfield_m).all()
    assert np.isfinite(track.reference_line.points).all()
    assert track.reference_line.cumulative_s.shape == (track.reference_line.points.shape[0],)
    assert np.all(np.diff(track.reference_line.cumulative_s) > 0)
    assert np.all(np.diff(arrays.checkpoint_s) > 0)
    assert int(track.surface_labels.max()) < len(track.surfaces)
    assert not track.heightfield_m.flags.writeable
    assert not track.surface_labels.flags.writeable
    assert not track.reference_line.points.flags.writeable
    assert len(track.content_hash) == 64
    assert "browser.terrain_glb" in track.asset_hashes
    assert "browser.albedo_texture" in track.asset_hashes


def test_registry_has_stable_builtin_order() -> None:
    assert list_tracks()[:4] == BUILTINS


@pytest.mark.parametrize("track_id", BUILTINS)
def test_builtin_directories_are_self_contained_exact_path_bundles(track_id: str) -> None:
    registered = load_track(track_id)
    assert registered.source_path is not None

    exact = load_track(registered.source_path.parent)

    assert exact.track_id == track_id
    assert exact.content_hash == registered.content_hash
    assert exact.metadata["license"] == "MIT"


def test_track_array_field_contract_is_stable() -> None:
    assert TrackArrays._fields == (
        "heightfield_m",
        "albedo_rgb",
        "surface_labels",
        "bounds_xy",
        "origin_xy",
        "cell_size_xy",
        "reference_points",
        "reference_cumulative_s",
        "reference_segment_lengths",
        "reference_tangents",
        "reference_lateral_axes",
        "reference_up_axes",
        "reference_widths",
        "target_speeds",
        "start_gate_center",
        "start_gate_normal",
        "start_gate_lateral_axis",
        "start_gate_up_axis",
        "start_gate_half_extents",
        "checkpoint_centers",
        "checkpoint_normals",
        "checkpoint_lateral_axes",
        "checkpoint_up_axes",
        "checkpoint_half_extents",
        "checkpoint_s",
        "spawn_positions",
        "spawn_quaternions_wxyz",
        "surface_traction",
        "surface_rolling_resistance",
        "surface_off_track",
    )


def test_road_and_gate_frames_have_numpy_jax_array_parity() -> None:
    pytest.importorskip("jax")
    track = load_track("repaired_terrain")
    numpy_arrays = track.to_numpy()
    jax_arrays = track.to_jax()

    assert jax_arrays._fields == numpy_arrays._fields
    for name in (
        "reference_tangents",
        "reference_lateral_axes",
        "reference_up_axes",
        "start_gate_lateral_axis",
        "start_gate_up_axis",
        "checkpoint_lateral_axes",
        "checkpoint_up_axes",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(jax_arrays, name)), getattr(numpy_arrays, name)
        )


def test_repaired_terrain_uses_measured_span_and_fills_holes() -> None:
    track = load_track("repaired_terrain")
    assert track.version == "1.1.1"
    assert track.bounds.x_max - track.bounds.x_min == pytest.approx(23.7653028)
    assert track.bounds.y_max - track.bounds.y_min == pytest.approx(23.7700922)
    assert np.isfinite(track.heightfield_m).all()
    # The prior MJCF interpreted the roughly 24 m scan as a 48 m-wide field.
    assert track.bounds.x_max < 12.0
    assert np.ptp(track.heightfield_m) > 4.0


def test_repaired_terrain_preserves_legacy_texture_and_follows_its_p_loop() -> None:
    track = load_track("repaired_terrain")
    reference_grid = track.world_to_grid(track.reference_line.points[:, :2])

    # Quarter-turn samples trace the scan's P-shaped closed loop: center spur,
    # upper-right, top, upper-left, lower-left, then back through the inner leg.
    np.testing.assert_allclose(
        reference_grid[[0, 128, 256, 384, 448]],
        np.asarray(
            (
                (100.0, 110.0),
                (21.0, 153.0),
                (36.0, 22.0),
                (171.0, 32.0),
                (166.0, 97.0),
            )
        ),
        atol=3.0,
    )
    labels = track.sample_surface(track.reference_line.points[:, :2])
    assert np.all(labels == 1)
    # The original tiled grass/gravel texture has substantially more detail
    # than the four flat colors of a generated debug surface map.
    assert len(np.unique(track.albedo_rgb.reshape(-1, 3), axis=0)) > 1_000


def test_repaired_terrain_dense_reference_preserves_legacy_speed_profile() -> None:
    track = load_track("repaired_terrain")
    manifest_path = track.source_path
    assert manifest_path is not None
    with manifest_path.open("rb") as stream:
        manifest = tomllib.load(stream)

    waypoints = np.asarray(manifest["generator"]["reference_grid_waypoints"], dtype=np.float64)
    waypoints_xy = np.column_stack(
        (
            track.bounds.x_min
            + waypoints[:, 1]
            * (track.bounds.x_max - track.bounds.x_min)
            / (track.shape[1] - 1),
            track.bounds.y_min
            + waypoints[:, 0]
            * (track.bounds.y_max - track.bounds.y_min)
            / (track.shape[0] - 1),
        )
    )
    canonical_xy = _closed_catmull_rom(waypoints_xy, 256)
    canonical_speeds = 5.5 * _curvature_speed_scale(canonical_xy)

    assert track.reference_line.points.shape == (512, 3)
    np.testing.assert_allclose(
        track.reference_line.target_speeds[::2],
        canonical_speeds,
        rtol=1e-6,
        atol=1e-6,
    )
    assert float(track.reference_line.target_speeds.min()) == pytest.approx(
        float(canonical_speeds.min())
    )
    assert float(track.reference_line.target_speeds.max()) == pytest.approx(
        float(canonical_speeds.max())
    )


def test_repaired_terrain_reference_is_dense_at_projection_failure_sector() -> None:
    track = load_track("repaired_terrain")
    reference = track.reference_line
    failure_s = 57.360077
    failure_index = int(np.searchsorted(reference.cumulative_s, failure_s, side="right") - 1)
    local_indices = np.arange(failure_index - 3, failure_index + 4) % len(reference.points)

    # Version 1.1.0 had roughly 0.26 m segments here.  A vehicle travelling one
    # control step could then cross a sharp polyline vertex while the continuity
    # gate rejected the outgoing segment.  The denser geometry keeps the whole
    # problematic handoff below 0.14 m without changing the authored route.
    assert float(reference.segment_lengths[local_indices].max()) < 0.14

    previous_position = np.asarray((-1.39383745, 7.93064022, 2.07278037))
    current_position = np.asarray((-1.38739669, 7.92557812, 2.07157683))
    previous = project_to_reference(reference, previous_position)
    current = project_to_reference(
        reference,
        current_position,
        previous_segment=previous.segment_index,
    )
    assert current.segment_index >= previous.segment_index
    assert current.progress_s > previous.progress_s
    assert current.progress_s - previous.progress_s < 0.02


def test_offroad_track_has_3d_relief_banking_and_variable_targets() -> None:
    track = load_track("offroad_3d")
    assert np.ptp(track.heightfield_m) > 1.0
    assert np.ptp(track.reference_line.points[:, 2]) > 0.4
    assert np.ptp(track.reference_line.target_speeds) > 0.5
    assert len(track.spawns) == 2
    assert {surface.name for surface in track.surfaces} >= {
        "packed_dirt",
        "loose_gravel",
        "rough_grass",
    }


def test_rock_garden_is_a_drivable_bidirectional_technical_course() -> None:
    track = load_track("rock_garden")
    reference = track.reference_line
    xy = reference.points[:, :2].astype(np.float64)
    segments = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(segments, axis=1)
    tangents = segments / lengths[:, None]
    following = np.roll(tangents, -1, axis=0)
    turns = np.arctan2(
        tangents[:, 0] * following[:, 1] - tangents[:, 1] * following[:, 0],
        np.sum(tangents * following, axis=1),
    )
    curvature = turns / (0.5 * (lengths + np.roll(lengths, -1)))
    turn_sign = np.sign(curvature)
    grades = np.degrees(
        np.arctan2(
            reference.tangents[:, 2],
            np.linalg.norm(reference.tangents[:, :2], axis=1),
        )
    )

    assert track.version == "1.0.0"
    assert track.shape == (113, 129)
    start_parameter = 2.0 * np.pi * 0.125
    expected_start = np.asarray(
        (
            (9.0 + 2.5 * np.cos(3.0 * start_parameter)) * np.cos(start_parameter) - 1.8,
            (7.0 + 2.0 * np.cos(3.0 * start_parameter)) * np.sin(start_parameter),
        )
    )
    np.testing.assert_allclose(reference.points[0, :2], expected_start, atol=2e-3)
    assert abs(float(curvature[0])) < 0.01
    assert reference.total_length == pytest.approx(59.0, abs=0.25)
    assert np.ptp(reference.segment_lengths) / np.mean(reference.segment_lengths) < 2e-4
    assert np.ptp(track.heightfield_m) > 2.5
    assert np.ptp(reference.points[:, 2]) > 1.8
    assert float(np.max(np.abs(grades))) <= 15.0
    assert float(grades[int(0.34 * len(grades)) : int(0.50 * len(grades))].mean()) > 4.0
    assert float(grades[int(0.64 * len(grades)) : int(0.80 * len(grades))].mean()) < -6.0
    assert float(reference.target_speeds.min()) == pytest.approx(2.0)
    assert float(reference.target_speeds.max()) == pytest.approx(4.5)
    reference_lap_time = float(
        np.sum(reference.segment_lengths / reference.target_speeds, dtype=np.float64)
    )
    assert reference_lap_time < 20.0
    assert reference_lap_time < reference.total_length / 3.0
    right_hairpin = curvature[int(0.50 * len(curvature)) : int(0.60 * len(curvature))]
    assert float(right_hairpin.max()) < -0.08
    assert float(right_hairpin.min()) < -0.25
    assert float(curvature.min()) < -0.4
    assert float(curvature.max()) > 0.6
    assert int(np.sum(turn_sign * np.roll(turn_sign, 1) < 0)) >= 6
    assert 1.0 / float(np.max(np.abs(curvature))) > 1.5
    assert set(np.unique(track.surface_labels)) == set(range(5))
    assert {surface.name for surface in track.surfaces} == {
        "packed_dirt",
        "bedrock",
        "loose_rock",
        "gravel_shoulder",
        "scrub",
    }

    cumulative = reference.cumulative_s.astype(np.float64)
    nonlocal_minimum = np.inf
    for index, point in enumerate(xy):
        distance = np.linalg.norm(xy - point, axis=1)
        arc_distance = np.abs(cumulative - cumulative[index])
        arc_distance = np.minimum(arc_distance, reference.total_length - arc_distance)
        distance[arc_distance < 6.0] = np.inf
        nonlocal_minimum = min(nonlocal_minimum, float(distance.min()))
    assert nonlocal_minimum > 4.8


def test_rock_garden_retains_a_connected_vehicle_width_safe_line() -> None:
    track = load_track("rock_garden")
    reference = track.reference_line
    phase = np.linspace(0.0, 1.0, len(reference.points), endpoint=False)
    lateral_offset = _rock_garden_safe_lateral(phase)
    centers = reference.points[:, :2] + lateral_offset[:, None] * reference.lateral_axes[:, :2]
    footprint_labels: list[int] = []
    wheel_height_spreads: list[float] = []
    for center, tangent, lateral in zip(
        centers,
        reference.tangents[:, :2],
        reference.lateral_axes[:, :2],
        strict=True,
    ):
        footprint = np.asarray(
            [
                center + longitudinal * tangent + transverse * lateral
                for longitudinal in (-0.24, 0.24)
                for transverse in (-0.325, 0.325)
            ]
        )
        footprint_labels.extend(track.sample_surface(footprint).tolist())
        wheel_height_spreads.append(float(np.ptp(track.sample_height(footprint))))

    off_track = track.to_numpy().surface_off_track
    assert not np.any(off_track[np.asarray(footprint_labels, dtype=np.int32)])
    assert max(wheel_height_spreads) < 0.22
    assert float(np.max(np.abs(lateral_offset))) < 0.5


def test_rock_garden_physical_sectors_have_authored_height_and_camber() -> None:
    track = load_track("rock_garden")
    assert track.source_path is not None
    manifest = tomllib.loads(track.source_path.read_text(encoding="utf-8"))
    generator_config = dict(manifest["generator"])
    assert generator_config["washboard_amplitude"] == pytest.approx(0.025)
    assert generator_config["washboard_wavelength"] >= 0.8
    assert 8.0 <= generator_config["camber_degrees"] <= 10.0
    assert 0.035 <= generator_config["rut_depth"] <= 0.05

    baseline_config = dict(generator_config)
    baseline_config.update(
        washboard_amplitude=0.0,
        camber_degrees=0.0,
        rut_depth=0.0,
        rock_count=0,
        slalom_count=0,
    )
    baseline = generate(
        baseline_config,
        manifest["reference"],
        track.bounds,
        track.shape,
        [surface.color_rgb for surface in track.surfaces],
        bundle_dir=track.source_path.parent,
        allowed_root=track.source_path.parent,
    )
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

    assert 0.05 <= float(sector(0.08, 0.22).max()) <= 0.095
    assert 0.022 <= float(np.max(np.abs(sector(0.245, 0.315)))) <= 0.03
    assert -0.20 <= float(sector(0.52, 0.59).min()) <= -0.12
    assert 0.12 <= float(sector(0.52, 0.59).max()) <= 0.20
    assert -0.05 <= float(sector(0.68, 0.76).min()) <= -0.035
    assert 0.07 <= float(sector(0.835, 0.915).max()) <= 0.10

    # The whole authored right hairpin, including both endpoints, keeps the
    # requested 8--10 degree outward bank.  Measure the camber contribution
    # relative to the feature-free baseline so macro terrain does not mask it.
    for fraction in (0.50, 0.53, 0.57, 0.61, 0.64):
        index = int(round(fraction * len(track.reference_line.points))) % len(
            track.reference_line.points
        )
        center = track.reference_line.points[index, :2]
        lateral = track.reference_line.lateral_axes[index, :2]
        sample_points = np.asarray((center - 0.6 * lateral, center + 0.6 * lateral))
        crossfall = np.diff(_sample_height(feature_height, track.bounds, sample_points))[0]
        bank_degrees = abs(float(np.degrees(np.arctan2(crossfall, 1.2))))
        assert 8.0 <= bank_degrees <= 10.0


def test_rock_garden_packaged_browser_assets_match_the_physical_heightfield() -> None:
    track = load_track("rock_garden")
    assert track.browser_asset_bytes("terrain_glb") == track.terrain_glb_bytes()
    assert track.browser_asset_bytes("albedo_texture") == track.albedo_png_bytes()

    document, binary = _glb_parts(track.browser_asset_bytes("terrain_glb"))
    accessor = document["accessors"][0]
    assert accessor["count"] == int(np.prod(track.shape))
    view = document["bufferViews"][accessor["bufferView"]]
    offset = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    vertices = np.frombuffer(
        binary,
        dtype="<f4",
        count=3 * accessor["count"],
        offset=offset,
    ).reshape(track.shape[0], track.shape[1], 3)
    expected_x, expected_y = np.meshgrid(
        np.linspace(track.bounds.x_min, track.bounds.x_max, track.shape[1]),
        np.linspace(track.bounds.y_min, track.bounds.y_max, track.shape[0]),
    )
    np.testing.assert_array_equal(vertices[..., 0], expected_x.astype(np.float32))
    np.testing.assert_array_equal(vertices[..., 1], expected_y.astype(np.float32))
    np.testing.assert_array_equal(vertices[..., 2], track.heightfield_m)
    assert int(track.albedo_rgb.max()) < 200


def test_rock_garden_ordered_gates_complete_one_forward_lap() -> None:
    track = load_track("rock_garden")
    state = LapProgress()
    time_seconds = 0.0
    for gate in (*track.checkpoints, track.start_gate):
        center = np.asarray(gate.center)
        normal = np.asarray(gate.normal)
        time_seconds += 1.0
        state, completed = advance_lap_progress(
            track,
            state,
            center - 0.1 * normal,
            center + 0.1 * normal,
            time_seconds,
        )

    assert completed
    assert state.lap_count == 1
    assert state.last_lap_time == pytest.approx(time_seconds)


def _rotation_matrix(quaternion_wxyz: tuple[float, ...]) -> np.ndarray:
    w, x, y, z = quaternion_wxyz
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        )
    )


@pytest.mark.parametrize("track_id", BUILTINS)
def test_spawn_is_road_aligned_and_all_tires_start_near_contact(track_id: str) -> None:
    track = load_track(track_id)
    for spawn in track.spawns:
        rotation = _rotation_matrix(spawn.quaternion_wxyz)
        projection = project_to_reference(track.reference_line, spawn.position)
        frame = np.column_stack(
            (
                track.reference_line.tangents[projection.segment_index],
                track.reference_line.lateral_axes[projection.segment_index],
                track.reference_line.up_axes[projection.segment_index],
            )
        )
        np.testing.assert_allclose(rotation, frame, atol=2e-6)

        vehicle = VehicleConfig()
        half_wheelbase, half_track = 0.5 * vehicle.wheelbase, 0.5 * vehicle.track_width
        wheel_offsets = np.asarray(
            (
                (half_wheelbase, half_track),
                (half_wheelbase, -half_track),
                (-half_wheelbase, half_track),
                (-half_wheelbase, -half_track),
            )
        )
        mount = suspension_mount_height(vehicle.wheel_radius, vehicle.body_scale)
        tire_bottoms = (
            np.asarray(spawn.position)
            + wheel_offsets[:, :1] * rotation[:, 0]
            + wheel_offsets[:, 1:] * rotation[:, 1]
            + (mount - vehicle.wheel_radius) * rotation[:, 2]
        )
        clearances = tire_bottoms[:, 2] - track.sample_height(tire_bottoms[:, :2])
        assert np.all(clearances >= 0.005 - 2e-6)
        assert float(np.min(clearances)) == pytest.approx(0.005, abs=2e-6)


@pytest.mark.parametrize("track_id", BUILTINS)
def test_reference_road_frames_are_continuous_right_handed_and_orthonormal(
    track_id: str,
) -> None:
    reference = load_track(track_id).reference_line
    tangent, lateral, up = (
        reference.tangents,
        reference.lateral_axes,
        reference.up_axes,
    )
    np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), 1.0, atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(lateral, axis=1), 1.0, atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(up, axis=1), 1.0, atol=2e-6)
    np.testing.assert_allclose(np.sum(tangent * lateral, axis=1), 0.0, atol=2e-6)
    np.testing.assert_allclose(np.sum(tangent * up, axis=1), 0.0, atol=2e-6)
    np.testing.assert_allclose(np.sum(lateral * up, axis=1), 0.0, atol=2e-6)
    np.testing.assert_allclose(np.cross(tangent, lateral), up, atol=2e-6)
    assert np.all(up[:, 2] > 0.35)
    assert np.all(np.sum(up * np.roll(up, -1, axis=0), axis=1) > 0.9)
    assert np.all(np.sum(lateral * np.roll(lateral, -1, axis=0), axis=1) > 0.75)


@pytest.mark.parametrize("track_id", BUILTINS)
def test_reference_line_is_on_drivable_surface(track_id: str) -> None:
    track = load_track(track_id)
    labels = track.sample_surface(track.reference_line.points[:, :2])
    assert not np.any(track.to_numpy().surface_off_track[labels])


@pytest.mark.parametrize("track_id", BUILTINS)
def test_generated_browser_assets_have_valid_headers(track_id: str) -> None:
    track = load_track(track_id)
    png = track.browser_asset_bytes("albedo_texture")
    glb = track.browser_asset_bytes("terrain_glb")
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    magic, version, declared_length = struct.unpack("<4sII", glb[:12])
    assert magic == b"glTF"
    assert version == 2
    assert declared_length == len(glb)
    json_length, json_kind = struct.unpack("<I4s", glb[12:20])
    assert json_kind == b"JSON"
    document = json.loads(glb[20 : 20 + json_length])
    position_accessor = document["accessors"][0]
    assert position_accessor["min"][0] == pytest.approx(track.bounds.x_min)
    assert position_accessor["max"][0] == pytest.approx(track.bounds.x_max)
    assert position_accessor["min"][1] == pytest.approx(track.bounds.y_min)
    assert position_accessor["max"][1] == pytest.approx(track.bounds.y_max)
    assert document["extras"]["coordinateConvention"] == "right-handed-z-up-wxyz"


@pytest.mark.parametrize("track_id", BUILTINS)
def test_surface_overlay_glb_shares_terrain_geometry_and_uses_surface_colors(
    track_id: str,
) -> None:
    track = load_track(track_id)
    terrain_document, terrain_binary = _glb_parts(track.terrain_glb_bytes())
    surface_document, surface_binary = _glb_parts(track.surface_glb_bytes())

    terrain_positions = terrain_document["bufferViews"][0]
    surface_positions = surface_document["bufferViews"][0]
    assert terrain_positions["byteLength"] == surface_positions["byteLength"]
    terrain_start = terrain_positions.get("byteOffset", 0)
    surface_start = surface_positions.get("byteOffset", 0)
    assert (
        terrain_binary[terrain_start : terrain_start + terrain_positions["byteLength"]]
        == surface_binary[surface_start : surface_start + surface_positions["byteLength"]]
    )

    color_view = surface_document["bufferViews"][1]
    color_start = color_view.get("byteOffset", 0)
    colors = np.frombuffer(
        surface_binary,
        dtype=np.uint8,
        count=color_view["byteLength"],
        offset=color_start,
    ).reshape(-1, 3)
    palette = {tuple(surface.color_rgb) for surface in track.surfaces}
    assert {tuple(color) for color in colors} <= palette
    assert len(np.unique(colors, axis=0)) >= 2
    assert surface_document["extras"]["visualization"] == "surface_labels"
    assert surface_document["materials"][0]["alphaMode"] == "BLEND"


@pytest.mark.parametrize("track_id", BUILTINS)
def test_mujoco_hfield_asset_loads(track_id: str) -> None:
    mujoco = pytest.importorskip("mujoco")
    track = load_track(track_id)
    x, y, z = track.mujoco_geom_position
    xml = (
        "<mujoco><asset>"
        + track.scene_asset_xml()
        + "</asset><worldbody>"
        + f'<geom type="hfield" hfield="track_heightfield" pos="{x} {y} {z}"/>'
        + f'<geom name="terrain_visual" type="mesh" mesh="track_visual_mesh" '
        f'pos="{x} {y} {z}" material="track_albedo_material" '
        'contype="0" conaffinity="0"/>' + "</worldbody></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(
        xml,
        assets={
            "track_heightfield.png": track.heightfield_png_bytes(),
            "track_albedo.png": track.albedo_png_bytes(),
            "track_visual.obj": track.mujoco_visual_obj_bytes(),
        },
    )
    assert int(model.hfield_nrow[0]) == track.shape[0]
    assert int(model.hfield_ncol[0]) == track.shape[1]
    assert float(model.hfield_size[0, 0]) == pytest.approx(
        (track.bounds.x_max - track.bounds.x_min) * 0.5
    )
    decoded = np.asarray(model.hfield_data).reshape(track.shape)
    normalized, _, _ = track.normalized_heightfield()
    # MuJoCo currently quantizes PNG height samples to eight bits internally;
    # this bound also proves that row-y/column-x was not flipped or transposed.
    np.testing.assert_allclose(decoded, normalized, atol=1.0 / 255.0 + 1e-6)
    mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, "track_visual_mesh")
    visual_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_visual")
    assert mesh_id >= 0 and visual_id >= 0
    assert int(model.mesh_texcoordnum[mesh_id]) > 0
    assert int(model.geom_contype[visual_id]) == 0
    assert int(model.geom_conaffinity[visual_id]) == 0
    assert int(model.geom_matid[visual_id]) >= 0
    assert np.ptp(np.asarray(model.tex_data, dtype=np.int16)) > 20
