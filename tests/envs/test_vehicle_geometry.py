from __future__ import annotations

import numpy as np
import pytest

from roboracer_sim.config import VehicleConfig
from roboracer_sim.model import MODEL_NAMES, load_mujoco_model, resolve_model_ids

mujoco = pytest.importorskip("mujoco", reason="MuJoCo is not installed")


def test_nondefault_vehicle_geometry_reaches_the_compiled_model() -> None:
    config = VehicleConfig(
        wheelbase=0.62,
        track_width=0.50,
        wheel_radius=0.125,
    )
    model = load_mujoco_model(config, spawn_position=(1.2, -0.4, 0.30))
    ids = resolve_model_ids(model)

    suspension_names = (
        "suspension_fl",
        "suspension_fr",
        "suspension_bl",
        "suspension_br",
    )
    suspension_ids = np.asarray(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in suspension_names]
    )
    expected_offsets = np.asarray(
        [
            (0.5 * config.wheelbase, 0.5 * config.track_width),
            (0.5 * config.wheelbase, -0.5 * config.track_width),
            (-0.5 * config.wheelbase, 0.5 * config.track_width),
            (-0.5 * config.wheelbase, -0.5 * config.track_width),
        ]
    )
    expected_suspension_z = config.body_scale * 0.0488 + (
        config.wheel_radius - config.body_scale * 0.10
    )

    np.testing.assert_allclose(model.body_pos[suspension_ids, :2], expected_offsets)
    np.testing.assert_allclose(model.body_pos[suspension_ids, 2], expected_suspension_z)
    np.testing.assert_allclose(model.body_pos[np.asarray(ids.wheel_bodies)], 0.0)

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    compiled_wheel_offsets = (
        data.xpos[np.asarray(ids.wheel_bodies)] - data.xpos[ids.chassis_body]
    )
    np.testing.assert_allclose(compiled_wheel_offsets[:, :2], expected_offsets)
    np.testing.assert_allclose(compiled_wheel_offsets[:, 2], expected_suspension_z)

    visual_ids = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in MODEL_NAMES.wheel_visual_geoms
        ]
    )
    np.testing.assert_allclose(
        model.geom_size[np.asarray(ids.wheel_collision_geoms), 0],
        config.wheel_radius,
    )
    assert np.all(model.geom_type[visual_ids] == mujoco.mjtGeom.mjGEOM_MESH)
    visual_mesh_ids = model.geom_dataid[visual_ids]
    assert len(set(np.asarray(visual_mesh_ids).tolist())) == 1
    np.testing.assert_allclose(
        model.mesh_scale[int(visual_mesh_ids[0])],
        (config.wheel_radius / 0.10, config.body_scale, config.wheel_radius / 0.10),
    )

    inertia_scale = (config.wheel_radius / 0.10) ** 2
    expected_wheel_inertia = np.asarray((0.0015, 0.00225, 0.0015)) * inertia_scale
    np.testing.assert_allclose(
        model.body_inertia[np.asarray(ids.wheel_bodies)],
        np.tile(expected_wheel_inertia, (4, 1)),
    )


def test_authored_left_wheel_visual_faces_outward_without_rotating_physics() -> None:
    model = load_mujoco_model()
    ids = resolve_model_ids(model)

    def geom_id(name: str) -> int:
        result = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert result >= 0
        return result

    def rotation(quaternion: np.ndarray) -> np.ndarray:
        result = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(result, np.asarray(quaternion, dtype=np.float64))
        return result.reshape(3, 3)

    half_turn_z = np.diag((-1.0, -1.0, 1.0))
    for left_name, right_name in (
        ("wheel_fl_visual", "wheel_fr_visual"),
        ("wheel_bl_visual", "wheel_br_visual"),
    ):
        left_id = geom_id(left_name)
        right_id = geom_id(right_name)
        left_rotation = rotation(model.geom_quat[left_id])
        right_rotation = rotation(model.geom_quat[right_id])
        np.testing.assert_allclose(left_rotation @ right_rotation.T, half_turn_z, atol=1e-7)
        np.testing.assert_allclose(
            model.geom_pos[left_id],
            half_turn_z @ model.geom_pos[right_id],
            atol=1e-7,
        )

        # wheel.stl's authored outer face points toward source -Y.  The right
        # mount leaves that direction at vehicle -Y; the left visual-only
        # half-turn maps the same face to vehicle +Y.
        source_outer = right_rotation.T @ np.asarray((0.0, -1.0, 0.0))
        np.testing.assert_allclose(
            right_rotation @ source_outer,
            (0.0, -1.0, 0.0),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            left_rotation @ source_outer,
            (0.0, 1.0, 0.0),
            atol=1e-12,
        )

    collision_ids = np.asarray(ids.wheel_collision_geoms)
    np.testing.assert_allclose(model.geom_pos[collision_ids], 0.0)
    np.testing.assert_allclose(
        model.geom_quat[collision_ids],
        np.tile((2**-0.5, 2**-0.5, 0.0, 0.0), (4, 1)),
    )
    np.testing.assert_allclose(
        model.jnt_axis[np.asarray(ids.wheel_joints)],
        np.tile((0.0, 1.0, 0.0), (4, 1)),
    )


def test_loader_spawn_footprint_matches_default_vehicle() -> None:
    from roboracer_sim.config import VehicleConfig
    from roboracer_sim.model import suspension_mount_height
    from roboracer_sim.tracks import loader

    vehicle = VehicleConfig()
    assert loader._SPAWN_HALF_WHEELBASE_M == pytest.approx(0.5 * vehicle.wheelbase)
    assert loader._SPAWN_HALF_TRACK_M == pytest.approx(0.5 * vehicle.track_width)
    assert loader._SPAWN_WHEEL_RADIUS_M == pytest.approx(vehicle.wheel_radius)
    assert loader._SPAWN_SUSPENSION_Z_M == pytest.approx(
        suspension_mount_height(vehicle.wheel_radius, vehicle.body_scale)
    )
