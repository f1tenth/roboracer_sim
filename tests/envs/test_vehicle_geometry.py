from __future__ import annotations

import numpy as np
import pytest

from roboracer_sim.config import VehicleConfig
from roboracer_sim.model import (
    MODEL_NAMES,
    load_mujoco_model,
    resolve_model_ids,
    suspension_mount_height,
)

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
    expected_suspension_z = suspension_mount_height(config.wheel_radius, config.body_scale)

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
    # Left wheels share the left tyre, right wheels the right one, each sized
    # radially to the configured radius (authored in mm for 0.048 m).
    visual_mesh_ids = np.asarray(model.geom_dataid[visual_ids])
    assert visual_mesh_ids[0] == visual_mesh_ids[2] != visual_mesh_ids[1] == visual_mesh_ids[3]
    radial = config.wheel_radius / 0.048
    for mesh_id in visual_mesh_ids[:2]:
        np.testing.assert_allclose(
            model.mesh_scale[int(mesh_id)],
            (0.001 * radial, 0.001 * config.body_scale, 0.001 * radial),
        )

    inertia_scale = radial**2
    expected_wheel_inertia = np.asarray((7.60083e-05, 0.0001152, 7.60083e-05)) * inertia_scale
    np.testing.assert_allclose(
        model.body_inertia[np.asarray(ids.wheel_bodies)],
        np.tile(expected_wheel_inertia, (4, 1)),
        rtol=1e-6,
    )


def test_wheel_visuals_face_outward_without_rotating_physics() -> None:
    model = load_mujoco_model()
    ids = resolve_model_ids(model)
    mujoco_data = mujoco.MjData(model)
    mujoco.mj_forward(model, mujoco_data)
    # Each tyre's mesh lies on the outer side of its wheel's hub: its centre is
    # outboard (away from the car's centre line) of the wheel joint.
    for name, wheel, sign in (
        ("wheel_fl_visual", "wheel_fl", 1.0),
        ("wheel_fr_visual", "wheel_fr", -1.0),
        ("wheel_bl_visual", "wheel_bl", 1.0),
        ("wheel_br_visual", "wheel_br", -1.0),
    ):
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wheel)
        offset = mujoco_data.geom_xpos[geom, 1] - mujoco_data.xpos[body, 1]
        assert sign * offset >= -1e-3, (name, offset)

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
