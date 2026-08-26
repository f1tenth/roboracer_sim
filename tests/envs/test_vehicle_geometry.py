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
    expected_suspension_z = 0.0488 + (config.wheel_radius - 0.10)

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
    np.testing.assert_allclose(
        model.geom_size[visual_ids, 0],
        config.wheel_radius,
    )

    inertia_scale = (config.wheel_radius / 0.10) ** 2
    expected_wheel_inertia = np.asarray((0.0015, 0.00225, 0.0015)) * inertia_scale
    np.testing.assert_allclose(
        model.body_inertia[np.asarray(ids.wheel_bodies)],
        np.tile(expected_wheel_inertia, (4, 1)),
    )
