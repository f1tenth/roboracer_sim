from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.config import VehicleConfig
from roboracer_sim.model import (
    MODEL_NAMES,
    PACKAGE_ROOT,
    load_mujoco_model,
    resolve_model_ids,
    step_mujoco_control,
)
from roboracer_sim.tracks import list_tracks, load_track

mujoco = pytest.importorskip("mujoco", reason="MuJoCo is not installed")


def test_generated_vehicle_compiles_and_resolves_all_stable_names() -> None:
    model = load_mujoco_model()
    ids = resolve_model_ids(model)

    assert model.opt.timestep == pytest.approx(0.002)
    assert model.nu == 5
    assert model.nq > 7 and model.nv > 6
    assert len(set(ids.wheel_bodies)) == 4
    assert len(set(ids.suspension_joints)) == 4
    assert len(set(ids.wheel_joints)) == 4
    assert len(set(ids.wheel_collision_geoms)) == 4
    # The RoboRacer car v2: 2.99 kg sprung, 3.63 kg in all.
    assert model.body_mass[ids.chassis_body] == pytest.approx(2.90843)
    assert 3.5 < float(np.sum(model.body_mass)) < 3.6


def test_collision_proxies_and_visual_wheels_have_backend_safe_types() -> None:
    model = load_mujoco_model()
    ids = resolve_model_ids(model)

    for geom_id in ids.wheel_collision_geoms:
        assert model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_CAPSULE
        assert model.geom_group[geom_id] == 3
        assert model.geom_contype[geom_id] == 0
        assert model.geom_conaffinity[geom_id] == 1
    for name, side in zip(
        MODEL_NAMES.wheel_visual_geoms, ("left", "right", "left", "right"), strict=True
    ):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert geom_id >= 0
        assert model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH
        assert model.geom_group[geom_id] == 2
        assert model.geom_contype[geom_id] == 0
        assert model.geom_conaffinity[geom_id] == 0
        mesh_id = int(model.geom_dataid[geom_id])
        assert (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
            == f"detail_wheel_{side}_tire"
        )


@pytest.mark.parametrize(
    ("left_body", "right_body"),
    (("suspension_fl", "suspension_fr"), ("suspension_bl", "suspension_br")),
)
def test_compiled_suspension_visuals_are_left_right_mirrors(
    left_body: str,
    right_body: str,
) -> None:
    model = load_mujoco_model(spawn_position=(0.0, 0.0, 1.0))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def mesh_bounds(body_name: str) -> np.ndarray:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        bounds = []
        for geom_id in range(model.ngeom):
            if model.geom_bodyid[geom_id] != body_id or model.geom_group[geom_id] != 2:
                continue
            assert model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH
            mesh_id = int(model.geom_dataid[geom_id])
            start = int(model.mesh_vertadr[mesh_id])
            count = int(model.mesh_vertnum[mesh_id])
            vertices = np.asarray(model.mesh_vert[start : start + count])
            rotation = np.asarray(data.geom_xmat[geom_id]).reshape(3, 3)
            vertices = vertices @ rotation.T + data.geom_xpos[geom_id]
            bounds.append(np.stack((vertices.min(axis=0), vertices.max(axis=0))))
        return np.stack(bounds)

    left = mesh_bounds(left_body)
    right = mesh_bounds(right_body)
    assert left.shape == right.shape == (2, 2, 3)  # C-hub and its fittings
    # The car's CAD meshes were decimated per side: mirrors to well under 1 mm.
    np.testing.assert_allclose(left[..., (0, 2)], right[..., (0, 2)], atol=5e-4)
    np.testing.assert_allclose(left[:, 0, 1], -right[:, 1, 1], atol=5e-4)
    np.testing.assert_allclose(left[:, 1, 1], -right[:, 0, 1], atol=5e-4)


def test_suspension_and_actuator_limits_are_symmetric_and_bounded() -> None:
    model = load_mujoco_model()
    ids = resolve_model_ids(model)

    ranges = model.jnt_range[np.asarray(ids.suspension_joints)]
    np.testing.assert_allclose(ranges, np.tile((-0.03, 0.025), (4, 1)))  # the car's travel
    np.testing.assert_allclose(
        model.actuator_ctrlrange,
        ((-0.4189, 0.4189), *[(-2.0, 5.0)] * 4),
    )
    assert np.all(model.actuator_ctrllimited)
    assert np.all(model.actuator_forcelimited)


def test_native_model_settles_and_control_decimation_steps_finitely() -> None:
    model = load_mujoco_model(spawn_position=(0.0, 0.0, 0.25))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=250)
    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()

    previous_time = data.time
    step_mujoco_control(model, data, (9.0, 99.0), control_decimation=3)
    np.testing.assert_allclose(data.ctrl, (0.4189, 5.0, 5.0, 5.0, 5.0))
    assert data.time == pytest.approx(previous_time + 3 * model.opt.timestep)
    assert np.isfinite(data.qpos).all()


def test_passive_vehicle_contacts_only_the_terrain() -> None:
    model = load_mujoco_model(spawn_position=(0.0, 0.0, 0.20))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=500)
    terrain = resolve_model_ids(model).terrain_geom

    assert data.ncon > 0
    for pair in data.contact.geom[: data.ncon]:
        assert terrain in pair, f"unexpected vehicle self-contact: {tuple(pair)}"


def test_positive_target_speed_drives_forward_and_zero_target_brakes() -> None:
    model = load_mujoco_model()
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=250)
    initial_x = float(data.qpos[0])

    data.ctrl[:] = (0.0, 3.0, 3.0, 3.0, 3.0)
    mujoco.mj_step(model, data, nstep=500)
    driven_speed = float(data.qvel[0])
    assert data.qpos[0] > initial_x + 1.0
    assert driven_speed > 2.0
    assert abs(data.qpos[1]) < 0.02

    data.ctrl[:] = 0.0
    mujoco.mj_step(model, data, nstep=500)
    assert 0 <= data.qvel[0] < 0.1 * driven_speed


def test_steering_servo_tracks_and_produces_a_stable_turning_circle() -> None:
    model = load_mujoco_model()
    ids = resolve_model_ids(model)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=250)
    previous_xy = data.qpos[:2].copy()
    travelled = 0.0
    turned = 0.0  # unwrapped yaw: the car may circle more than half a turn
    data.ctrl[:] = (0.3, 1.0, 1.0, 1.0, 1.0)
    for _ in range(3_000):
        mujoco.mj_step(model, data)
        current_xy = data.qpos[:2].copy()
        travelled += float(np.linalg.norm(current_xy - previous_xy))
        previous_xy = current_xy
        turned += float(data.qvel[5]) * model.opt.timestep

    command = float(data.qpos[model.jnt_qposadr[ids.steering_command_joint]])
    left, right = (float(data.qpos[model.jnt_qposadr[joint]]) for joint in ids.steering_joints)
    quaternion = data.qpos[3:7]
    rotation = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation, quaternion)

    assert command == pytest.approx(0.3, abs=0.025)
    assert left > command > right > 0.0
    assert travelled > 4.0
    assert turned > 2.0
    # Kinematic radius 0.325 / tan(0.3) = 1.05 m; tyre slip widens it a little.
    assert 1.0 < travelled / turned < 1.4
    assert rotation.reshape(3, 3)[2, 2] > 0.98


def test_backward_compatible_scene_compiles() -> None:
    legacy_path = Path(PACKAGE_ROOT) / "roboracer.xml"
    model = mujoco.MjModel.from_xml_path(str(legacy_path))
    assert model.opt.timestep == pytest.approx(0.002)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain") >= 0


@pytest.mark.parametrize("track_id", list_tracks())
def test_builtin_track_heightfields_compile_from_memory(track_id: str) -> None:
    track = load_track(track_id)
    model = load_mujoco_model(track=track)
    ids = resolve_model_ids(model)

    assert model.nhfield == 1
    assert model.geom_type[ids.terrain_geom] == mujoco.mjtGeom.mjGEOM_HFIELD
    visual_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_visual")
    assert visual_id >= 0
    assert model.geom_type[visual_id] == mujoco.mjtGeom.mjGEOM_MESH
    assert model.geom_contype[visual_id] == 0
    assert model.geom_conaffinity[visual_id] == 0
    assert model.geom_matid[visual_id] >= 0
    assert model.ntex == 1
    expected_half_extents = (
        0.5 * (track.bounds.x_max - track.bounds.x_min),
        0.5 * (track.bounds.y_max - track.bounds.y_min),
    )
    np.testing.assert_allclose(model.hfield_size[0, :2], expected_half_extents)
    np.testing.assert_allclose(model.body_pos[ids.chassis_body], track.spawns[0].position)


def test_vehicle_converts_to_mjx_when_available() -> None:
    mjx = pytest.importorskip("mujoco.mjx", reason="MJX is not installed")
    converted = mjx.put_model(load_mujoco_model(track=load_track("flat_debug")))
    assert converted.nq > 7
    assert converted.nu == 5


@pytest.mark.slow
def test_native_and_mjx_single_step_remain_physically_aligned() -> None:
    jax = pytest.importorskip("jax", reason="JAX is not installed")
    mjx = pytest.importorskip("mujoco.mjx", reason="MJX is not installed")
    model = load_mujoco_model(track=load_track("flat_debug"))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=250)
    data.ctrl[:] = (0.1, 1.0, 1.0, 1.0, 1.0)
    mjx_model = mjx.put_model(model)
    mjx_data = mjx.put_data(model, data)

    mujoco.mj_step(model, data)
    mjx_data = jax.jit(mjx.step)(mjx_model, mjx_data)

    # Contact/equality solvers are intentionally backend-specific. Compare the
    # physical position and quaternion angle rather than individual near-zero
    # quaternion components, whose relative errors are not meaningful. The
    # road-aligned near-contact spawn produces a nine-point capsule/heightfield
    # manifold; after one step the backends remain within tens of micrometres
    # and a fraction of a milliradian.
    mjx_position = np.asarray(mjx_data.qpos[:3], dtype=np.float64)
    native_position = np.asarray(data.qpos[:3], dtype=np.float64)
    assert np.linalg.norm(mjx_position - native_position) < 5e-5
    mjx_quaternion = np.asarray(mjx_data.qpos[3:7], dtype=np.float64)
    native_quaternion = np.asarray(data.qpos[3:7], dtype=np.float64)
    mjx_quaternion /= np.linalg.norm(mjx_quaternion)
    native_quaternion /= np.linalg.norm(native_quaternion)
    quaternion_dot = np.clip(abs(float(mjx_quaternion @ native_quaternion)), -1.0, 1.0)
    orientation_error = 2.0 * np.arccos(quaternion_dot)
    assert orientation_error < 5e-4
    linear_velocity_error = np.linalg.norm(
        np.asarray(mjx_data.qvel[:3], dtype=np.float64) - data.qvel[:3]
    )
    angular_velocity_error = np.linalg.norm(
        np.asarray(mjx_data.qvel[3:6], dtype=np.float64) - data.qvel[3:6]
    )
    assert linear_velocity_error < 2.5e-2
    assert angular_velocity_error < 8e-2
    # Wheel spin angles are compared as distance rolled at the tyre (an angle
    # error grows as the wheel shrinks); other joints stay within 5 mrad.
    joint_error = np.abs(np.asarray(mjx_data.qpos[7:], dtype=np.float64) - data.qpos[7:])
    spin = np.asarray(
        [model.jnt_qposadr[joint] - 7 for joint in resolve_model_ids(model).wheel_joints]
    )
    rolled = joint_error[spin] * VehicleConfig().wheel_radius
    assert float(np.max(rolled)) < 5e-4
    assert float(np.max(np.delete(joint_error, spin))) < 5e-3
    # Wheel/contact velocities diverge more than chassis motion because MJX and
    # native MuJoCo use different contact solvers. Wheel spin is bounded as
    # tangential speed at the tyre; the light 1/10-scale front wheels steer
    # quickly enough that their one-step steering rates differ by ~2 rad/s.
    joint_rate_error = np.abs(np.asarray(mjx_data.qvel[6:], dtype=np.float64) - data.qvel[6:])
    assert float(np.max(joint_rate_error[spin] * VehicleConfig().wheel_radius)) < 0.25
    assert float(np.max(np.delete(joint_rate_error, spin))) < 2.5
