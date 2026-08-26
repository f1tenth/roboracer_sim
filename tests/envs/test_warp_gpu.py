from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import (
    ActionConfig,
    EnvConfig,
    ObservationConfig,
    TrackConfig,
    VehicleConfig,
    make,
)

pytestmark = pytest.mark.gpu


def _require_cuda_warp():
    wp = pytest.importorskip("warp", reason="Warp CUDA extra is not installed")
    pytest.importorskip("mujoco_warp", reason="MuJoCo-Warp is not installed")
    if wp.get_cuda_device_count() < 1:
        pytest.skip("no NVIDIA CUDA device is available")


def _assert_bounded_float32_batch(
    values: np.ndarray,
    batch_size: int,
    *,
    lower: float,
    upper: float,
) -> None:
    assert values.shape == (batch_size,)
    assert values.dtype == np.float32
    assert np.isfinite(values).all()
    assert np.all(values >= lower - 1e-6)
    assert np.all(values <= upper + 1e-6)


class _HostArray:
    def __init__(self, values) -> None:
        self._values = np.asarray(values)

    def numpy(self) -> np.ndarray:
        return self._values


def test_warp_collision_query_ignores_inactive_contact_capacity() -> None:
    """Only ``nacon`` entries are valid; Warp contact arrays retain spare capacity."""

    from roboracer_sim.envs.warp import WarpVisionBatchEnv

    chassis_geom = 7
    env = WarpVisionBatchEnv.__new__(WarpVisionBatchEnv)
    env.batch_size = 2
    env.model_ids = SimpleNamespace(chassis_collision_geom=chassis_geom)
    data = SimpleNamespace(
        nacon=_HostArray((1,)),
        contact=SimpleNamespace(
            # Entry zero is the only active contact and is separated. Entry one
            # looks like a collision but is stale buffer capacity and must be ignored.
            geom=_HostArray(((chassis_geom, 3), (chassis_geom, 4))),
            worldid=_HostArray((0, 1)),
            dist=_HostArray((0.01, -0.1)),
        ),
    )

    np.testing.assert_array_equal(env._collisions(data), (False, False))


@pytest.mark.parametrize("mode", ("rgb", "depth", "rgbd"))
@pytest.mark.parametrize("resolution", (64, 128))
def test_warp_render_shapes_dtypes_and_camera(mode: str, resolution: int) -> None:
    _require_cuda_warp()
    config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(settling_steps=0, control_decimation=1),
        track=TrackConfig(track="repaired_terrain"),
        observation=ObservationConfig(
            mode=mode,
            width=resolution,
            height=resolution,
            camera="first_person",
        ),
        warp_batch_size=2,
    )
    env = make(config)
    assert env._camera_id == env.model_ids.cameras[0]
    observation, state = env.reset(7)
    np.testing.assert_array_equal(state.lap_armed, np.ones(2, dtype=np.bool_))
    _assert_bounded_float32_batch(
        state.previous_lateral_error_cost,
        2,
        lower=0.0,
        upper=1.0,
    )
    _assert_bounded_float32_batch(
        state.previous_heading_error_cost,
        2,
        lower=0.0,
        upper=1.0,
    )

    if mode in {"rgb", "rgbd"}:
        assert observation.rgb.shape == (2, resolution, resolution, 3)
        assert observation.rgb.dtype == np.uint8
        # The textured visual mesh overlays the collision hfield because Warp
        # heightfield ray hits do not provide UVs themselves.
        assert np.unique(observation.rgb[0].reshape(-1, 3), axis=0).shape[0] > 16
        assert np.ptp(observation.rgb[0].astype(np.int16)) > 20
    else:
        assert observation.rgb is None
    if mode in {"depth", "rgbd"}:
        assert observation.depth.shape == (2, resolution, resolution, 1)
        assert observation.depth.dtype == np.float32
        assert np.isfinite(observation.depth).all()
        assert np.all(observation.depth >= 0.0)
    else:
        assert observation.depth is None
    assert observation.proprioception.shape == (2, 15)
    assert observation.proprioception.dtype == np.float32

    next_observation, next_state, reward, done, info = env.step(
        8, state, np.zeros((2, 2), dtype=np.float32)
    )
    assert next_observation.proprioception.shape == (2, 15)
    assert reward.shape == done.shape == info.speed.shape == (2,)
    assert info.projection_valid.shape == info.projection_continuity_valid.shape == (2,)
    assert info.projection_valid.dtype == np.bool_
    assert info.projection_continuity_valid.dtype == np.bool_
    assert info.vertical_error.shape == info.pitch_error.shape == (2,)
    assert info.track_speed.shape == info.rewards.speed_tracking.shape == (2,)
    assert info.progress_delta.shape == info.projected_progress_delta.shape == (2,)
    assert info.credited_progress_delta.shape == (2,)
    assert info.progress_delta.dtype == np.float32
    assert info.projected_progress_delta.dtype == np.float32
    assert info.credited_progress_delta.dtype == np.float32
    assert np.isfinite(info.progress_delta).all()
    assert np.isfinite(info.projected_progress_delta).all()
    assert np.isfinite(info.credited_progress_delta).all()
    assert np.isfinite(info.track_speed).all()
    np.testing.assert_array_equal(next_state.lap_armed, np.ones(2, dtype=np.bool_))
    assert info.current_lap_time.shape == (2,)
    assert info.current_lap_time.dtype == np.float32
    assert np.isfinite(info.current_lap_time).all()
    _assert_bounded_float32_batch(
        next_state.previous_lateral_error_cost,
        2,
        lower=0.0,
        upper=1.0,
    )
    _assert_bounded_float32_batch(
        next_state.previous_heading_error_cost,
        2,
        lower=0.0,
        upper=1.0,
    )
    _assert_bounded_float32_batch(
        info.rewards.lateral_error_improvement,
        2,
        lower=-config.reward.lateral_error_improvement,
        upper=config.reward.lateral_error_improvement,
    )
    _assert_bounded_float32_batch(
        info.rewards.heading_error_improvement,
        2,
        lower=-config.reward.heading_error_improvement,
        upper=config.reward.heading_error_improvement,
    )


def test_warp_native_multiworld_actions_are_isolated() -> None:
    _require_cuda_warp()
    config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(
            settling_steps=0,
            control_decimation=10,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
        observation=ObservationConfig(mode="depth", width=64, height=64),
        action=ActionConfig(mode="physical"),
        warp_batch_size=4,
    )
    env = make(config)
    _, state = env.reset(19)
    actions = np.zeros((4, 2), dtype=np.float32)
    actions[0, 1] = 3.0
    _, next_state, _, _, _ = env.step(20, state, actions)

    controls = next_state.data.ctrl.numpy()
    assert controls[0, 1] > controls[1, 1]
    np.testing.assert_allclose(controls[1:], 0.0, atol=1e-7)
    qpos = next_state.data.qpos.numpy()
    np.testing.assert_allclose(qpos[1], qpos[2], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(qpos[2], qpos[3], rtol=1e-5, atol=1e-6)


def test_warp_reset_restores_friction_and_same_key_state_after_mutation() -> None:
    _require_cuda_warp()
    config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(
            settling_steps=10,
            control_decimation=1,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
        observation=ObservationConfig(mode="depth", width=64, height=64),
        action=ActionConfig(mode="physical"),
        warp_batch_size=1,
    )
    env = make(config)
    _, state = env.reset(29)
    expected_qpos = state.data.qpos.numpy().copy()
    expected_lateral_error_cost = state.previous_lateral_error_cost.copy()
    expected_heading_error_cost = state.previous_heading_error_cost.copy()
    expected_lap_armed = state.lap_armed.copy()
    changed_friction = env._geom_friction_host.copy()
    changed_friction[:, env.model_ids.wheel_collision_geoms, 0] = 0.05
    env._copy_to_device(env.model.geom_friction, changed_friction)

    _, reset_state = env.reset(29)

    np.testing.assert_allclose(env.model.geom_friction.numpy(), env._geom_friction_host)
    np.testing.assert_array_equal(reset_state.data.qvel.numpy(), 0.0)
    np.testing.assert_allclose(
        reset_state.data.qpos.numpy(), expected_qpos, rtol=1e-6, atol=1e-7
    )
    np.testing.assert_array_equal(
        reset_state.previous_lateral_error_cost,
        expected_lateral_error_cost,
    )
    np.testing.assert_array_equal(
        reset_state.previous_heading_error_cost,
        expected_heading_error_cost,
    )
    np.testing.assert_array_equal(reset_state.lap_armed, expected_lap_armed)


def test_warp_nonfinite_lane_returns_unrecoverable_terminal_transition() -> None:
    _require_cuda_warp()
    config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(
            settling_steps=0,
            control_decimation=1,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
        observation=ObservationConfig(mode="depth", width=64, height=64),
        action=ActionConfig(mode="physical"),
        warp_batch_size=1,
    )
    env = make(config)
    _, state = env.reset(31)
    qpos = state.data.qpos.numpy()
    qpos[0, 0] = np.nan
    env._copy_to_device(state.data.qpos, qpos)

    observation, next_state, reward, done, info = env.step(
        32, state, np.zeros((1, 2), dtype=np.float32)
    )

    assert bool(done[0])
    assert bool(info.unrecoverable[0])
    assert np.isfinite(reward).all()
    assert np.isfinite(next_state.data.qpos.numpy()).all()
    assert np.isfinite(next_state.data.qvel.numpy()).all()
    assert np.isfinite(observation.depth).all()
    assert np.isfinite(observation.proprioception).all()


def test_warp_vertical_forward_axis_returns_rollover_terminal_transition() -> None:
    _require_cuda_warp()
    config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(
            settling_steps=0,
            control_decimation=1,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
        observation=ObservationConfig(mode="depth", width=64, height=64),
        action=ActionConfig(mode="physical"),
        warp_batch_size=1,
    )
    env = make(config)
    _, state = env.reset(37)
    qpos = state.data.qpos.numpy()
    qpos[0, 2] = 2.0
    qpos[0, 3:7] = np.asarray((np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0))
    env._copy_to_device(state.data.qpos, qpos)
    state.data.qvel.zero_()
    env._mjw.forward(env.model, state.data)

    observation, _, reward, done, info = env.step(38, state, np.zeros((1, 2), dtype=np.float32))

    assert bool(done[0])
    assert bool(info.rollover[0])
    assert np.isfinite(reward).all()
    assert np.isfinite(observation.depth).all()
    assert np.isfinite(observation.proprioception).all()


@pytest.mark.gpu
@pytest.mark.slow
def test_mjx_and_warp_flat_surface_dynamics_remain_bounded() -> None:
    """Exercise equivalent per-wheel surface physics across both GPU backends."""

    _require_cuda_warp()
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("JAX has no CUDA device")

    vehicle = VehicleConfig(
        settling_steps=50,
        control_decimation=5,
        spawn_xy_noise=0.0,
        spawn_yaw_noise=0.0,
        rolling_resistance_scale=1.25,
    )
    track = TrackConfig(track="flat_debug")
    action_config = ActionConfig(mode="physical")
    mjx_env = make(
        EnvConfig(
            backend="mjx",
            vehicle=vehicle,
            track=track,
            observation=ObservationConfig(mode="state"),
            action=action_config,
        )
    )
    warp_env = make(
        EnvConfig(
            backend="warp",
            vehicle=vehicle,
            track=track,
            observation=ObservationConfig(mode="depth", width=64, height=64),
            action=action_config,
            warp_batch_size=1,
        )
    )
    reset_mjx = jax.jit(mjx_env.reset)
    step_mjx = jax.jit(mjx_env.step)
    _, mjx_state = reset_mjx(jax.random.key(811))
    _, warp_state = warp_env.reset(811)
    track_arrays = mjx_env.track_spec.to_numpy()

    position_errors: list[float] = []
    orientation_errors: list[float] = []
    speed_errors: list[float] = []
    action = np.asarray((0.08, 2.5), dtype=np.float32)
    for step_index in range(30):
        _, mjx_state, mjx_reward, mjx_done, mjx_info = step_mjx(
            jax.random.key(900 + step_index),
            mjx_state,
            jnp.asarray(action),
        )
        _, warp_state, warp_reward, warp_done, warp_info = warp_env.step(
            900 + step_index,
            warp_state,
            action[None, :],
        )

        mjx_surfaces = np.asarray(mjx_info.wheel_surface_ids)
        warp_surfaces = np.asarray(warp_info.wheel_surface_ids[0])
        expected_traction = track_arrays.surface_traction[mjx_surfaces]
        expected_resistance = track_arrays.surface_rolling_resistance[mjx_surfaces]
        np.testing.assert_array_equal(mjx_surfaces, warp_surfaces)
        np.testing.assert_allclose(
            np.asarray(mjx_info.surface_traction),
            expected_traction.mean(),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            np.asarray(warp_info.surface_traction[0]),
            expected_traction.mean(),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            np.asarray(mjx_info.surface_rolling_resistance),
            expected_resistance.mean(),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            np.asarray(warp_info.surface_rolling_resistance[0]),
            expected_resistance.mean(),
            rtol=1e-6,
            atol=1e-7,
        )
        assert np.isfinite(np.asarray(mjx_reward))
        assert np.isfinite(warp_reward).all()
        assert not bool(np.asarray(mjx_done))
        assert not bool(warp_done[0])

        mjx_qpos = np.asarray(mjx_state.data.qpos)
        warp_qpos = warp_state.data.qpos.numpy()[0]
        position_errors.append(float(np.linalg.norm(mjx_qpos[:3] - warp_qpos[:3])))
        mjx_quaternion = mjx_qpos[3:7] / np.linalg.norm(mjx_qpos[3:7])
        warp_quaternion = warp_qpos[3:7] / np.linalg.norm(warp_qpos[3:7])
        quaternion_overlap = np.clip(
            abs(float(np.dot(mjx_quaternion, warp_quaternion))), 0.0, 1.0
        )
        orientation_errors.append(2.0 * float(np.arccos(quaternion_overlap)))
        speed_errors.append(abs(float(mjx_info.speed) - float(warp_info.speed[0])))

    mjx_wheels = np.asarray(mjx_env.model_ids.wheel_bodies)
    warp_wheels = np.asarray(warp_env.model_ids.wheel_bodies)
    mjx_drag = np.linalg.norm(np.asarray(mjx_state.data.xfrc_applied)[mjx_wheels, :3])
    warp_drag = np.linalg.norm(warp_state.data.xfrc_applied.numpy()[0, warp_wheels, :3])
    assert mjx_drag > 0.0
    assert warp_drag > 0.0
    assert 0.5 <= mjx_drag / warp_drag <= 2.0

    # MJX and MuJoCo-Warp use different accelerated contact solvers. The bounds
    # intentionally catch semantic or coordinate-frame regressions while allowing
    # ordinary solver drift over this 0.3-second controlled trajectory.
    assert max(position_errors) < 0.35
    assert max(orientation_errors) < 0.35
    assert max(speed_errors) < 0.75
