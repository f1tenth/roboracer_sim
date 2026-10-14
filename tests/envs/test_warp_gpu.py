from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco import mjx

from roboracer_sim import (
    ActionConfig,
    EnvConfig,
    ObservationConfig,
    ResetConfig,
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
    terrain_geom = env.model_ids.terrain_geom
    assert env.model_mujoco.geom_margin[terrain_geom] == pytest.approx(0.0)
    assert env.model_mujoco.geom_gap[terrain_geom] == pytest.approx(0.0)
    assert env.model_mujoco.opt.ccd_tolerance >= 1.0e-4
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

    controls = np.asarray(jax.device_get(next_state.data.ctrl))
    assert controls[0, 1] > controls[1, 1]
    np.testing.assert_allclose(controls[1:], 0.0, atol=1e-7)
    qpos = np.asarray(jax.device_get(next_state.data.qpos))
    np.testing.assert_allclose(qpos[1], qpos[2], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(qpos[2], qpos[3], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("batch_size", (1, 4, 32))
def test_rock_garden_terrain_depth_native_batch_contract(batch_size: int) -> None:
    _require_cuda_warp()
    config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(
            settling_steps=0,
            control_decimation=1,
            minimum_target_speed=0.0,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
        track=TrackConfig(track="rock_garden"),
        reset=ResetConfig(mode="road_randomized"),
        observation=ObservationConfig(
            mode="depth",
            width=96,
            height=64,
            camera="terrain_depth",
            depth_max=4.0,
        ),
        warp_batch_size=batch_size,
    )
    env = make(config)
    assert env._camera_id == env.model_ids.cameras[2]
    observation, state = env.reset(101)
    depth = np.asarray(observation.depth)

    assert depth.shape == (batch_size, 64, 96, 1)
    assert depth.dtype == np.float32
    assert np.isfinite(depth).all()
    assert np.all(
        (depth >= config.observation.depth_min) & (depth <= config.observation.depth_max)
    )
    assert all(np.ptp(depth[lane]) > 1e-4 for lane in range(batch_size))
    if batch_size > 1:
        assert np.unique(state.previous_position, axis=0).shape[0] == batch_size
        assert np.max(np.abs(depth[0] - depth[-1])) > 1e-4

    actions = np.zeros((batch_size, 2), dtype=np.float32)
    actions[:, 1] = -1.0
    actions[0, 1] = 1.0
    _, next_state, _, _, _ = env.step(102, state, actions)
    controls = np.asarray(jax.device_get(next_state.data.ctrl))
    if batch_size > 1:
        assert controls[0, 1] > controls[-1, 1]
    else:
        assert controls[0, 1] > 0.0
    if batch_size > 1:
        np.testing.assert_allclose(controls[1:], 0.0, atol=1e-7)


def test_warp_jax_depth_outputs_privileged_state_and_masked_reset() -> None:
    _require_cuda_warp()
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("JAX has no CUDA device")
    config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(
            settling_steps=8,
            control_decimation=1,
            minimum_target_speed=0.0,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
        track=TrackConfig(track="rock_garden"),
        reset=ResetConfig(mode="road_randomized"),
        observation=ObservationConfig(
            mode="depth",
            width=96,
            height=64,
            camera="terrain_depth",
            depth_max=4.0,
            array_backend="jax",
        ),
        warp_batch_size=2,
    )
    env = make(config)
    observation, state = env.reset(jax.random.PRNGKey(41))
    initial_observation = observation

    assert isinstance(observation.depth, jax.Array)
    assert observation.depth.shape == (2, 64, 96, 1)
    assert observation.depth.devices().pop().platform == "gpu"
    privileged = env.privileged_observation(state)
    assert isinstance(privileged, jax.Array)
    assert privileged.shape == (2, env.privileged_observation_size)
    assert privileged.devices().pop().platform == "gpu"
    assert np.isfinite(np.asarray(jax.device_get(privileged))).all()
    retained_depth = np.asarray(jax.device_get(initial_observation.depth)).copy()

    observation, stepped, reward, done, info = env.step(
        jax.random.PRNGKey(42),
        state,
        jnp.zeros((2, 2), dtype=jnp.float32),
    )
    assert isinstance(reward, jax.Array)
    assert isinstance(done, jax.Array)
    assert isinstance(info.rewards.progress, jax.Array)
    assert reward.devices().pop().platform == "gpu"
    # A later render must not overwrite the previous observation through the
    # reusable Warp render buffer.
    np.testing.assert_array_equal(jax.device_get(initial_observation.depth), retained_depth)
    retained_qpos = np.asarray(jax.device_get(stepped.data.qpos))[1].copy()
    retained_qvel = np.asarray(jax.device_get(stepped.data.qvel))[1].copy()
    retained_step = int(stepped.step[1])
    retained_task = {
        name: np.asarray(getattr(stepped, name))[1].copy()
        for name in stepped.__dataclass_fields__
        if name != "data"
    }

    reset_observation, reset_state = env.reset_where(
        jax.random.PRNGKey(43),
        stepped,
        jnp.asarray((True, False)),
    )

    assert isinstance(reset_observation.depth, jax.Array)
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(reset_state.data.qpos))[1], retained_qpos
    )
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(reset_state.data.qvel))[1], retained_qvel
    )
    for name, expected in retained_task.items():
        np.testing.assert_array_equal(np.asarray(getattr(reset_state, name))[1], expected)
    assert int(reset_state.step[0]) == 0
    assert int(reset_state.step[1]) == retained_step
    assert not bool(reset_state.lap_armed[0])
    assert np.all(np.asarray(jax.device_get(reset_state.data.qvel))[0] == 0.0)

    _, _, _, _, stable_info = env.step(
        jax.random.PRNGKey(44),
        reset_state,
        jnp.asarray(((0.0, -1.0), (0.0, -1.0)), dtype=jnp.float32),
    )
    assert not bool(jax.device_get(stable_info.collision[0]))
    assert not bool(jax.device_get(stable_info.rollover[0]))
    assert not bool(jax.device_get(stable_info.unrecoverable[0]))

    # PPO caches one settled reset batch outside its time scan and performs
    # this pure Data/task selection inside the scan (no render/physics FFI).
    cached_observation, cached_state = env.reset(jax.random.key(45))
    del cached_observation
    merged = jax.jit(env.merge_reset_candidate)(
        stepped, cached_state, jnp.asarray((True, False))
    )
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(merged.data.qpos))[0],
        np.asarray(jax.device_get(cached_state.data.qpos))[0],
    )
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(merged.data.qpos))[1], retained_qpos
    )
    _, _, _, _, merged_info = env.step(
        jax.random.key(46),
        merged,
        jnp.asarray(((0.0, -1.0), (0.0, -1.0)), dtype=jnp.float32),
    )
    assert not bool(jax.device_get(merged_info.collision[0]))
    assert not bool(jax.device_get(merged_info.unrecoverable[0]))


def test_warp_reset_is_deterministic_and_model_parameters_are_immutable() -> None:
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
    expected_qpos = np.asarray(jax.device_get(state.data.qpos)).copy()
    expected_lateral_error_cost = np.asarray(state.previous_lateral_error_cost).copy()
    expected_heading_error_cost = np.asarray(state.previous_heading_error_cost).copy()
    expected_lap_armed = np.asarray(state.lap_armed).copy()
    expected_friction = np.asarray(jax.device_get(env.model.geom_friction)).copy()

    env.step(30, state, np.asarray(((0.2, 2.0),), dtype=np.float32))

    _, reset_state = env.reset(29)

    np.testing.assert_array_equal(
        np.asarray(jax.device_get(env.model.geom_friction)), expected_friction
    )
    np.testing.assert_array_equal(np.asarray(jax.device_get(reset_state.data.qvel)), 0.0)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(reset_state.data.qpos)),
        expected_qpos,
        rtol=1e-6,
        atol=1e-7,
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


def test_warp_refresh_reset_candidate_matches_clean_reset() -> None:
    """Scratch refresh preserves reset semantics after its buffers were used."""

    _require_cuda_warp()
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("JAX has no CUDA device")
    config = EnvConfig(
        backend="warp",
        vehicle=VehicleConfig(
            settling_steps=2,
            control_decimation=1,
            minimum_target_speed=0.0,
        ),
        track=TrackConfig(track="rock_garden"),
        reset=ResetConfig(mode="road_randomized"),
        observation=ObservationConfig(
            mode="depth",
            width=64,
            height=64,
            camera="terrain_depth",
            depth_max=4.0,
            array_backend="jax",
        ),
        warp_batch_size=2,
    )
    env = make(config)
    expected_observation, expected_state = env.reset(jax.random.key(311))
    scratch_observation, scratch_state = env.reset(jax.random.key(312))
    scratch_observation, scratch_state, _, _, _ = env.step(
        jax.random.key(313),
        scratch_state,
        jnp.asarray(((0.2, 0.4), (-0.1, 0.6)), dtype=jnp.float32),
    )

    refreshed_observation, refreshed_state = env.refresh_reset_candidate(
        jax.random.key(311),
        scratch_state,
        scratch_observation,
    )

    np.testing.assert_allclose(
        jax.device_get(refreshed_state.data.qpos),
        jax.device_get(expected_state.data.qpos),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        jax.device_get(refreshed_state.data.qvel),
        jax.device_get(expected_state.data.qvel),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        jax.device_get(refreshed_observation.depth),
        jax.device_get(expected_observation.depth),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_array_equal(jax.device_get(refreshed_state.step), (0, 0))
    np.testing.assert_array_equal(jax.device_get(refreshed_state.done), (False, False))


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
    data = state.data.replace(qpos=state.data.qpos.at[0, 0].set(jnp.nan))
    state = state.replace(data=data)

    observation, next_state, reward, done, info = env.step(
        32, state, np.zeros((1, 2), dtype=np.float32)
    )

    assert bool(done[0])
    assert bool(info.unrecoverable[0])
    assert np.isfinite(reward).all()
    assert np.isfinite(np.asarray(jax.device_get(next_state.data.qpos))).all()
    assert np.isfinite(np.asarray(jax.device_get(next_state.data.qvel))).all()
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
    qpos = state.data.qpos.at[0, 2].set(2.0)
    qpos = qpos.at[0, 3:7].set(jnp.asarray((np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0)))
    data = state.data.replace(qpos=qpos, qvel=jnp.zeros_like(state.data.qvel))
    state = state.replace(
        data=jax.jit(jax.vmap(lambda lane: mjx.forward(env.model, lane)))(data)
    )

    observation, _, reward, done, info = env.step(38, state, np.zeros((1, 2), dtype=np.float32))

    assert bool(done[0])
    assert bool(info.rollover[0])
    assert np.isfinite(reward).all()
    assert np.isfinite(observation.depth).all()
    assert np.isfinite(observation.proprioception).all()


@pytest.mark.slow
def test_warp_128_world_functional_lax_scan() -> None:
    """The public fixed-batch API remains a PyTree through a compiled rollout."""

    _require_cuda_warp()
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("JAX has no CUDA device")
    batch_size = 128
    env = make(
        EnvConfig(
            backend="warp",
            vehicle=VehicleConfig(
                settling_steps=0,
                control_decimation=1,
                minimum_target_speed=0.0,
            ),
            track=TrackConfig(track="rock_garden"),
            reset=ResetConfig(mode="road_randomized"),
            observation=ObservationConfig(
                mode="depth",
                width=96,
                height=64,
                camera="terrain_depth",
                depth_max=4.0,
                array_backend="jax",
            ),
            warp_batch_size=batch_size,
        )
    )
    _, state = env.reset(jax.random.key(701))
    actions = jnp.tile(jnp.asarray((0.0, -1.0), dtype=jnp.float32), (batch_size, 1))

    @jax.jit
    def rollout(initial_state, key):
        def body(carry, _):
            current, rng = carry
            rng, step_key = jax.random.split(rng)
            observation, current, reward, done, info = env.step(step_key, current, actions)
            values = (
                jnp.mean(observation.depth),
                jnp.mean(reward),
                jnp.sum(done),
                jnp.sum(info.collision),
            )
            return (current, rng), values

        return jax.lax.scan(body, (initial_state, key), None, length=64)

    (final_state, _), values = rollout(state, jax.random.key(702))
    jax.block_until_ready((final_state, values))

    assert final_state.data.qpos.shape[0] == batch_size
    assert values[0].shape == (64,)
    assert np.isfinite(np.asarray(jax.device_get(values[0]))).all()
    active_contacts = int(jax.device_get(final_state.data._impl.nacon[0]))
    assert active_contacts <= env._contact_capacity
    world_ids = np.asarray(
        jax.device_get(final_state.data._impl.contact__worldid[:active_contacts])
    )
    assert np.all((world_ids >= 0) & (world_ids < batch_size))
    assert not np.any(np.asarray(jax.device_get(final_state.data._impl.overflow)))
    assert np.all(
        np.asarray(jax.device_get(final_state.data._impl.nefc))
        <= env.config.warp_execution.constraint_capacity_per_world
    )


@pytest.mark.slow
def test_warp_eager_sequence_matches_jitted_scan_including_depth() -> None:
    """Functional state and renderer tokens are equivalent under time scan."""

    _require_cuda_warp()
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("JAX has no CUDA device")
    batch_size = 4
    env = make(
        EnvConfig(
            backend="warp",
            vehicle=VehicleConfig(
                settling_steps=0,
                control_decimation=1,
                minimum_target_speed=0.0,
                spawn_xy_noise=0.0,
                spawn_yaw_noise=0.0,
            ),
            track=TrackConfig(track="rock_garden"),
            reset=ResetConfig(mode="road_randomized"),
            observation=ObservationConfig(
                mode="depth",
                width=64,
                height=64,
                camera="terrain_depth",
                depth_max=4.0,
                array_backend="jax",
            ),
            warp_batch_size=batch_size,
        )
    )
    reset_key = jax.random.key(731)
    step_keys = jax.random.split(jax.random.key(732), 4)
    actions = jnp.zeros((4, batch_size, 2), dtype=jnp.float32).at[..., 1].set(-1.0)

    _, eager_state = env.reset(reset_key)
    eager_depth = []
    eager_reward = []
    eager_done = []
    for index in range(4):
        observation, eager_state, reward, done, _ = env.step(
            step_keys[index], eager_state, actions[index]
        )
        eager_depth.append(observation.depth)
        eager_reward.append(reward)
        eager_done.append(done)

    _, scan_state = env.reset(reset_key)

    @jax.jit
    def rollout(initial_state):
        def body(current, inputs):
            key, action = inputs
            observation, current, reward, done, _ = env.step(key, current, action)
            return current, (observation.depth, reward, done)

        return jax.lax.scan(body, initial_state, (step_keys, actions))

    scan_state, (scan_depth, scan_reward, scan_done) = rollout(scan_state)
    jax.block_until_ready((scan_state, scan_depth, scan_reward, scan_done))

    np.testing.assert_allclose(
        jax.device_get(scan_state.data.qpos),
        jax.device_get(eager_state.data.qpos),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        jax.device_get(scan_depth),
        jax.device_get(jnp.stack(eager_depth)),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        jax.device_get(scan_reward),
        jax.device_get(jnp.stack(eager_reward)),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_array_equal(
        jax.device_get(scan_done), jax.device_get(jnp.stack(eager_done))
    )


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
        warp_qpos = np.asarray(jax.device_get(warp_state.data.qpos))[0]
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
    warp_drag = np.linalg.norm(
        np.asarray(jax.device_get(warp_state.data.xfrc_applied))[0, warp_wheels, :3]
    )
    assert mjx_drag > 0.0
    assert warp_drag > 0.0
    assert 0.5 <= mjx_drag / warp_drag <= 2.0

    # MJX and MuJoCo-Warp use different accelerated contact solvers. The bounds
    # intentionally catch semantic or coordinate-frame regressions while allowing
    # ordinary solver drift over this 0.3-second controlled trajectory.
    assert max(position_errors) < 0.35
    assert max(orientation_errors) < 0.35
    assert max(speed_errors) < 0.75
