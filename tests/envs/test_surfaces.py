from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import load_track
from roboracer_sim.config import VehicleConfig
from roboracer_sim.model import load_mujoco_model, resolve_model_ids
from roboracer_sim.racing import make_jax_track, sample_surface


def test_surface_lookup_returns_track_material_coefficients() -> None:
    spec = load_track("offroad_3d")
    arrays = spec.to_numpy()
    track = make_jax_track(spec)
    unique_labels = np.unique(arrays.surface_labels)
    assert unique_labels.size >= 2

    sampled = []
    for label in unique_labels[:2]:
        row, column = np.argwhere(arrays.surface_labels == label)[0]
        xy = spec.grid_to_world(np.asarray((row, column), dtype=np.float32))
        surface_id, traction, resistance, offroad = sample_surface(
            track, jnp.asarray(xy, dtype=jnp.float32)
        )
        sampled.append((int(surface_id), float(traction), float(resistance), bool(offroad)))
        assert int(surface_id) == int(label)
        assert float(traction) == arrays.surface_traction[label]
        assert float(resistance) == arrays.surface_rolling_resistance[label]
        assert bool(offroad) == bool(arrays.surface_off_track[label])

    assert sampled[0][1:3] != sampled[1][1:3]


def test_mjx_control_and_drag_change_with_surface_physics(mjx_runtime) -> None:
    key = jax.random.key(73)
    _, state = mjx_runtime.reset_one(key)
    moving_data = state.data.replace(qvel=state.data.qvel.at[0].set(2.0))
    action = jnp.asarray((0.1, 4.0), dtype=jnp.float32)

    grippy, grippy_model = mjx_runtime.env._apply_control(
        moving_data,
        action,
        traction=jnp.full((4,), 1.0),
        resistance=jnp.full((4,), 0.01),
    )
    loose, loose_model = mjx_runtime.env._apply_control(
        moving_data,
        action,
        traction=jnp.full((4,), 0.5),
        resistance=jnp.full((4,), 0.08),
    )

    np.testing.assert_allclose(grippy.ctrl[1:], 4.0)
    np.testing.assert_allclose(loose.ctrl[1:], 4.0)
    wheel_geoms = np.asarray(mjx_runtime.env.model_ids.wheel_collision_geoms)
    np.testing.assert_allclose(grippy_model.geom_friction[wheel_geoms, 0], 1.0)
    np.testing.assert_allclose(loose_model.geom_friction[wheel_geoms, 0], 0.5)
    wheels = np.asarray(mjx_runtime.env.model_ids.wheel_bodies)
    assert np.linalg.norm(np.asarray(loose.xfrc_applied[wheels, :3])) > np.linalg.norm(
        np.asarray(grippy.xfrc_applied[wheels, :3])
    )


def test_mjx_split_surface_coefficients_are_applied_per_wheel(mjx_runtime) -> None:
    _, state = mjx_runtime.reset_one(jax.random.key(74))
    moving_data = state.data.replace(qvel=state.data.qvel.at[0].set(2.0))
    controlled, physics_model = mjx_runtime.env._apply_control(
        moving_data,
        jnp.asarray((0.0, 4.0), dtype=jnp.float32),
        traction=jnp.asarray((1.0, 0.4, 0.8, 0.2), dtype=jnp.float32),
        resistance=jnp.asarray((0.01, 0.08, 0.02, 0.12), dtype=jnp.float32),
    )

    np.testing.assert_allclose(controlled.ctrl, (0.0, 4.0, 4.0, 4.0, 4.0))
    wheel_geoms = np.asarray(mjx_runtime.env.model_ids.wheel_collision_geoms)
    np.testing.assert_allclose(
        physics_model.geom_friction[wheel_geoms, 0], (1.0, 0.4, 0.8, 0.2)
    )
    wheel_forces = np.asarray(controlled.xfrc_applied)[
        np.asarray(mjx_runtime.env.model_ids.wheel_bodies), :3
    ]
    assert np.unique(np.linalg.norm(wheel_forces, axis=1)).size == 4


def test_surface_friction_changes_native_acceleration_and_wheel_slip() -> None:
    mujoco = pytest.importorskip("mujoco")

    def response(traction: float) -> tuple[float, float]:
        model = load_mujoco_model(track=load_track("flat_debug"))
        ids = resolve_model_ids(model)
        wheel_geoms = np.asarray(ids.wheel_collision_geoms)
        model.geom_friction[wheel_geoms, 0] = traction
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data, nstep=250)
        # Match environment reset semantics: settling establishes contacts but
        # its residual velocity is not inherited by the rollout.
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)
        # Measure the first 40 ms of launch. Later, the deliberately very loose
        # 0.2-friction wheels can bounce and intermittently lose contact; one
        # final body-speed sample then measures solver/contact phase instead of
        # longitudinal traction.
        data.ctrl[:] = (0.0, 5.0, 5.0, 5.0, 5.0)
        mujoco.mj_step(model, data, nstep=20)
        rotation = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
        body_speed = float((rotation.reshape(3, 3).T @ data.qvel[:3])[0])
        wheel_dofs = np.asarray([model.jnt_dofadr[joint] for joint in ids.wheel_joints])
        wheel_speed = float(np.mean(data.qvel[wheel_dofs]) * VehicleConfig().wheel_radius)
        return body_speed, wheel_speed

    grippy_body, grippy_wheel = response(1.0)
    loose_body, loose_wheel = response(0.2)

    assert grippy_body > loose_body + 0.04
    grippy_slip = abs(grippy_wheel - grippy_body)
    loose_slip = abs(loose_wheel - loose_body)
    assert loose_slip > grippy_slip + 0.15
