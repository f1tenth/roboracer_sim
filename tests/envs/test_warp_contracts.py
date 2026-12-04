from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from roboracer_sim import EnvConfig, ObservationConfig, ResetConfig, VehicleConfig, load_track
from roboracer_sim.envs.warp import WarpVisionBatchEnv, _rotation_matrix_wxyz
from roboracer_sim.model import (
    MODEL_NAMES,
    build_scene_xml,
    load_mujoco_model,
    suspension_mount_height,
)


def _road_reset_environment() -> WarpVisionBatchEnv:
    environment = WarpVisionBatchEnv.__new__(WarpVisionBatchEnv)
    environment.config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
        observation=ObservationConfig(mode="depth"),
        reset=ResetConfig(mode="road_randomized"),
    )
    environment.track_spec = load_track("offroad_3d")
    environment._track_arrays = environment.track_spec.to_numpy()
    vehicle = environment.config.vehicle
    half_wheelbase = 0.5 * vehicle.wheelbase
    half_track = 0.5 * vehicle.track_width
    mount = suspension_mount_height(vehicle.wheel_radius, vehicle.body_scale)
    environment._reset_wheel_offsets = np.asarray(
        (
            (half_wheelbase, half_track, mount),
            (half_wheelbase, -half_track, mount),
            (-half_wheelbase, half_track, mount),
            (-half_wheelbase, -half_track, mount),
        ),
        dtype=np.float32,
    )
    environment._reset_wheel_radii = np.full(4, vehicle.wheel_radius, dtype=np.float32)
    return environment


def test_observation_array_backend_is_validated() -> None:
    assert ObservationConfig().array_backend == "numpy"
    assert ObservationConfig(array_backend="jax").array_backend == "jax"
    assert ObservationConfig(camera="terrain_depth", depth_max=4.0).depth_min == 0.1
    with pytest.raises(ValueError, match="array backend"):
        ObservationConfig(array_backend="torch")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="depth_min must be below depth_max"):
        ObservationConfig(depth_min=4.0, depth_max=4.0)


def test_terrain_depth_camera_is_stable_and_points_32_degrees_down() -> None:
    root = ET.fromstring(build_scene_xml())
    camera = root.find(".//camera[@name='terrain_depth']")

    assert camera is not None
    assert "terrain_depth" in MODEL_NAMES.cameras
    body_scale = VehicleConfig().body_scale
    assert tuple(float(value) for value in camera.get("pos", "").split()) == pytest.approx(
        (0.1789 * body_scale, 0.0, 0.2476 * body_scale)
    )
    assert float(camera.get("fovy", "nan")) == pytest.approx(60.0)
    axes = np.asarray([float(value) for value in camera.get("xyaxes", "").split()])
    x_axis, y_axis = axes[:3], axes[3:]
    viewing_direction = -np.cross(x_axis, y_axis)
    pitch = math.atan2(-viewing_direction[2], viewing_direction[0])
    assert pitch == pytest.approx(math.radians(32.0), abs=1e-7)
    # The center ray intersects a chassis-local terrain plane ahead of the
    # front axle, proving this camera observes a ground patch, not the horizon.
    origin = np.asarray([float(value) for value in camera.get("pos", "").split()])
    intersection = origin + (-origin[2] / viewing_direction[2]) * viewing_direction
    assert intersection[0] == pytest.approx(0.5751 * body_scale, abs=1e-3)
    assert intersection[1] == pytest.approx(0.0, abs=1e-7)
    assert intersection[2] == pytest.approx(0.0, abs=1e-7)


def test_track_model_uses_exact_trackspec_heightfield_samples() -> None:
    track = load_track("offroad_3d")
    model = load_mujoco_model(track=track)
    normalized, _, _ = track.normalized_heightfield()

    decoded = np.asarray(model.hfield_data).reshape(track.shape)
    np.testing.assert_array_equal(decoded, normalized)


def test_collision_heightfield_proxy_preserves_full_resolution_visual_mesh() -> None:
    mujoco = pytest.importorskip("mujoco")
    source = load_track("flat_debug")
    track = replace(
        source,
        metadata={**source.metadata, "browser_full_resolution": True},
    )
    minimum_spacing = 0.4

    model = load_mujoco_model(
        track=track,
        minimum_collision_heightfield_spacing=minimum_spacing,
    )
    heightfield_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_HFIELD,
        "track_heightfield",
    )
    mesh_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_MESH,
        "track_visual_mesh",
    )
    rows = int(model.hfield_nrow[heightfield_id])
    columns = int(model.hfield_ncol[heightfield_id])
    row_spacing = (track.bounds.y_max - track.bounds.y_min) / (rows - 1)
    column_spacing = (track.bounds.x_max - track.bounds.x_min) / (columns - 1)

    assert rows < track.shape[0]
    assert columns < track.shape[1]
    assert row_spacing >= minimum_spacing
    assert column_spacing >= minimum_spacing
    assert int(model.mesh_vertnum[mesh_id]) == int(np.prod(track.shape))

    normalized, _, _ = track.normalized_heightfield()
    row_indices = np.rint(np.linspace(0, track.shape[0] - 1, rows)).astype(np.int64)
    column_indices = np.rint(np.linspace(0, track.shape[1] - 1, columns)).astype(np.int64)
    expected = normalized[np.ix_(row_indices, column_indices)]
    decoded = np.asarray(model.hfield_data).reshape(rows, columns)
    np.testing.assert_array_equal(decoded, expected)


def test_road_reset_pose_is_four_tire_clear_and_road_aligned() -> None:
    environment = _road_reset_environment()
    position, quaternion = environment._road_reset_pose(0.37, 0.6, 0.15)
    rotation = _rotation_matrix_wxyz(quaternion)
    wheel_centers = position + environment._reset_wheel_offsets @ rotation.T
    tire_bottoms = wheel_centers - environment._reset_wheel_radii[:, None] * rotation[:, 2]
    terrain_height = environment.track_spec.sample_height(tire_bottoms[:, :2])
    terrain_points = tire_bottoms.copy()
    terrain_points[:, 2] = terrain_height
    clearance = np.sum((tire_bottoms - terrain_points) * rotation[:, 2], axis=-1)

    assert np.isfinite(position).all()
    assert np.isfinite(quaternion).all()
    assert np.linalg.norm(quaternion) == pytest.approx(1.0, abs=1e-6)
    assert np.all(clearance >= environment.config.reset.contact_margin - 2e-6)


def test_lane_specific_reset_randomness_does_not_depend_on_mask_membership() -> None:
    environment = _road_reset_environment()

    positions, quaternions = environment._sample_reset_poses(
        73,
        np.asarray((0, 1, 2), dtype=np.int64),
    )
    selected_position, selected_quaternion = environment._sample_reset_poses(
        73,
        np.asarray((1,), dtype=np.int64),
    )

    np.testing.assert_array_equal(selected_position[0], positions[1])
    np.testing.assert_array_equal(selected_quaternion[0], quaternions[1])
