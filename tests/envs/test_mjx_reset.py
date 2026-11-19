from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import (
    EnvConfig,
    ResetConfig,
    TrackConfig,
    VehicleConfig,
    load_track,
    make,
)
from roboracer_sim.envs.mjx import MjxRacingEnv
from roboracer_sim.racing import project_reference, quaternion_to_matrix


def _ready(tree):
    return jax.tree.map(
        lambda leaf: leaf.block_until_ready() if hasattr(leaf, "block_until_ready") else leaf,
        tree,
    )


def _road_environment(track: str, *, settling_steps: int = 0) -> MjxRacingEnv:
    pytest.importorskip("mujoco.mjx", reason="MJX is not installed")
    return make(
        EnvConfig(
            track=TrackConfig(track=track),
            reset=ResetConfig(
                mode="road_randomized",
                reference_fraction_start=0.1,
                reference_fraction_span=0.8,
                lateral_offset_fraction_range=(-0.6, 0.6),
                heading_error_range=(-0.3, 0.3),
            ),
            vehicle=VehicleConfig(
                control_decimation=1,
                settling_steps=settling_steps,
                spawn_xy_noise=0.0,
                spawn_yaw_noise=0.0,
            ),
        )
    )


@pytest.fixture(scope="module")
def flat_road_env() -> MjxRacingEnv:
    return _road_environment("flat_debug")


@pytest.fixture(scope="module")
def offroad_road_env() -> MjxRacingEnv:
    return _road_environment("offroad_3d", settling_steps=8)


def _project_pose(env: MjxRacingEnv, qpos: jax.Array):
    rotation = quaternion_to_matrix(qpos[3:7])
    return project_reference(
        env.track,
        qpos[:3],
        rotation[:, 0],
        None,
        env.config.track.projection_window,
        vehicle_up=rotation[:, 2],
    )


def _assert_finite_valid_batch(env: MjxRacingEnv, batch_size: int = 4) -> None:
    keys = jax.random.split(jax.random.key(907), batch_size)
    observations, states = _ready(jax.jit(jax.vmap(env.reset))(keys))
    projections = _ready(jax.vmap(lambda qpos: _project_pose(env, qpos))(states.data.qpos))
    surface_state = _ready(jax.jit(jax.vmap(env._surface_state))(states.data))

    assert observations.shape == (batch_size, env.observation_size)
    assert np.isfinite(np.asarray(observations)).all()
    assert np.isfinite(np.asarray(states.data.qpos)).all()
    assert np.isfinite(np.asarray(states.data.qvel)).all()
    assert np.asarray(projections.valid).all()
    assert np.asarray(projections.continuity_valid).all()
    np.testing.assert_array_equal(surface_state[3], np.zeros(batch_size, dtype=np.float32))
    assert not np.asarray(states.lap_armed).any()
    assert np.all(np.asarray(states.previous_lateral_error_cost) >= 0.0)
    assert np.all(np.asarray(states.previous_lateral_error_cost) <= 1.0)
    assert np.all(np.asarray(states.previous_heading_error_cost) >= 0.0)
    assert np.all(np.asarray(states.previous_heading_error_cost) <= 1.0)


def test_authored_spawn_index_is_validated_and_selected() -> None:
    track = load_track("offroad_3d")
    vehicle = VehicleConfig(
        control_decimation=1,
        settling_steps=0,
        spawn_xy_noise=0.0,
        spawn_yaw_noise=0.0,
    )
    with pytest.raises(ValueError, match="authored_spawn_index 2 is out of range"):
        MjxRacingEnv(
            EnvConfig(
                track=TrackConfig(track=track),
                reset=ResetConfig(mode="authored", authored_spawn_index=2),
                vehicle=vehicle,
            ),
            track=track,
        )

    env = MjxRacingEnv(
        EnvConfig(
            track=TrackConfig(track=track),
            reset=ResetConfig(mode="authored", authored_spawn_index=1),
            vehicle=vehicle,
        ),
        track=track,
    )
    _, state = _ready(jax.jit(env.reset)(jax.random.key(11)))
    expected = track.to_numpy()

    np.testing.assert_allclose(state.data.qpos[:3], expected.spawn_positions[1], atol=1e-6)
    np.testing.assert_allclose(
        state.data.qpos[3:7],
        expected.spawn_quaternions_wxyz[1],
        atol=1e-6,
    )
    assert bool(state.lap_armed)


def test_authored_sector_start_initializes_phase_but_defers_task_credit() -> None:
    track = load_track("offroad_3d")
    env = MjxRacingEnv(
        EnvConfig(
            track=TrackConfig(track=track),
            reset=ResetConfig(
                mode="authored",
                authored_spawn_index=1,
                defer_task_until_start=True,
            ),
            vehicle=VehicleConfig(
                control_decimation=1,
                settling_steps=0,
                spawn_xy_noise=0.0,
                spawn_yaw_noise=0.0,
            ),
        ),
        track=track,
    )

    _, state = _ready(jax.jit(env.reset)(jax.random.key(19)))
    expected_checkpoint = np.searchsorted(
        np.asarray(env.track.checkpoint_s),
        float(state.progress),
        side="right",
    )

    assert int(state.next_checkpoint) == int(expected_checkpoint)
    assert int(state.next_checkpoint) > 0
    assert not bool(state.lap_armed)
    assert not bool(state.lap_valid)
    assert float(state.checkpoint_credit) == 0.0


def test_road_reset_rejects_corridor_narrower_than_vehicle_footprint() -> None:
    pytest.importorskip("mujoco.mjx", reason="MJX is not installed")
    track = load_track("flat_debug")
    narrow_reference = replace(
        track.reference_line,
        # This corridor can fit the 0.151 m zero-heading half-track plus the
        # 0.05 m margin, but not the wheelbase contribution at +/-0.3 rad.
        widths=np.full_like(track.reference_line.widths, 0.22),
    )
    narrow_track = replace(track, reference_line=narrow_reference)

    with pytest.raises(
        ValueError,
        match=(
            r"road_randomized reset cannot fit the configured vehicle footprint: "
            r"reference 0 left half-width 0.22 m must exceed 0.243\d* m"
        ),
    ):
        MjxRacingEnv(
            EnvConfig(
                track=TrackConfig(track=narrow_track),
                reset=ResetConfig(
                    mode="road_randomized",
                    heading_error_range=(-0.3, 0.3),
                ),
            ),
            track=narrow_track,
        )


def test_road_reset_is_deterministic_and_starts_with_unarmed_lap(
    flat_road_env: MjxRacingEnv,
) -> None:
    reset = jax.jit(flat_road_env.reset)
    first = _ready(reset(jax.random.key(101)))
    second = _ready(reset(jax.random.key(101)))

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1].data.qpos, second[1].data.qpos)
    np.testing.assert_array_equal(
        first[1].previous_lateral_error_cost,
        second[1].previous_lateral_error_cost,
    )
    np.testing.assert_array_equal(
        first[1].previous_heading_error_cost,
        second[1].previous_heading_error_cost,
    )
    assert not bool(first[1].lap_armed)


def test_bidirectional_road_reset_uniformly_samples_both_track_orientations() -> None:
    env = _road_environment("flat_debug")
    env = MjxRacingEnv(
        replace(
            env.config,
            reset=replace(env.config.reset, road_heading_mode="bidirectional"),
        ),
        track=env.track_spec,
    )
    keys = jax.random.split(jax.random.key(157), 256)
    _, states = _ready(jax.jit(jax.vmap(env.reset))(keys))
    projections = _ready(jax.vmap(lambda qpos: _project_pose(env, qpos))(states.data.qpos))
    heading = np.asarray(projections.heading_error)
    forward = np.abs(heading) < 0.5 * np.pi
    reverse = np.abs(heading) > 0.5 * np.pi

    assert forward.sum() > 96
    assert reverse.sum() > 96
    assert np.all(forward | reverse)


@pytest.mark.parametrize("batch_size", (1, 4, 32))
def test_road_reset_scalar_matches_jit_vmap_and_covers_phase(
    flat_road_env: MjxRacingEnv,
    batch_size: int,
) -> None:
    keys = jax.random.split(jax.random.key(211), batch_size)
    scalar = _ready(jax.jit(flat_road_env.reset)(keys[0]))
    batched = _ready(jax.jit(jax.vmap(flat_road_env.reset))(keys))

    # float32 GPU math reorders across batch sizes; 100 settling steps of the
    # light 1/10-scale car amplify that rounding to a few 1e-6.
    np.testing.assert_allclose(batched[0][0], scalar[0], rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        batched[1].data.qpos[0],
        scalar[1].data.qpos,
        rtol=2e-5,
        atol=2e-5,
    )
    assert batched[0].shape == (batch_size, flat_road_env.observation_size)
    assert batched[1].previous_lateral_error_cost.shape == (batch_size,)
    assert batched[1].previous_heading_error_cost.shape == (batch_size,)
    assert batched[1].lap_armed.shape == (batch_size,)
    if batch_size == 32:
        phases = np.asarray(batched[1].progress / flat_road_env.track.length)
        assert phases.min() >= 0.08
        assert phases.max() <= 0.92
        assert np.ptp(phases) > 0.5
        assert np.unique(np.asarray(batched[1].data.qpos[:, :2]), axis=0).shape[0] == 32


def test_road_reset_batch_supports_vmapped_step_and_scan(
    flat_road_env: MjxRacingEnv,
) -> None:
    batch_size = 4
    keys = jax.random.split(jax.random.key(271), batch_size)
    observations, states = _ready(jax.jit(jax.vmap(flat_road_env.reset))(keys))
    actions = jnp.zeros((batch_size, flat_road_env.action_size), dtype=jnp.float32)
    step_batch = jax.jit(jax.vmap(flat_road_env.step, in_axes=(0, 0, 0)))
    one_step = _ready(step_batch(keys, states, actions))

    assert one_step[0].shape == observations.shape
    assert one_step[1].lap_armed.shape == (batch_size,)
    assert one_step[2].shape == one_step[3].shape == (batch_size,)
    assert np.isfinite(np.asarray(one_step[0])).all()
    assert np.isfinite(np.asarray(one_step[2])).all()

    scan_keys = jax.random.split(jax.random.key(277), 3 * batch_size).reshape(
        3,
        batch_size,
    )

    def scan_rollout(initial_states, rollout_keys):
        def advance(current_states, step_keys):
            next_observations, next_states, rewards, done, info = jax.vmap(
                flat_road_env.step,
                in_axes=(0, 0, 0),
            )(step_keys, current_states, actions)
            return next_states, (
                next_observations,
                rewards,
                done,
                info.projection_valid,
            )

        return jax.lax.scan(advance, initial_states, rollout_keys)

    final_states, rollout = _ready(jax.jit(scan_rollout)(states, scan_keys))
    assert final_states.lap_armed.shape == (batch_size,)
    assert rollout[0].shape == (3, batch_size, flat_road_env.observation_size)
    assert rollout[1].shape == rollout[2].shape == rollout[3].shape == (3, batch_size)
    assert np.isfinite(np.asarray(rollout[0])).all()
    assert np.isfinite(np.asarray(rollout[1])).all()


def test_banked_seam_pose_is_proper_clear_and_inside_wheel_corridor(
    offroad_road_env: MjxRacingEnv,
) -> None:
    env = offroad_road_env
    fractions = jnp.linspace(0.0, 1.0, 257, endpoint=False, dtype=jnp.float32)
    frames = _ready(jax.vmap(env._road_frame_at_fraction)(fractions))
    up_axes = np.asarray(frames[3])
    bank_index = int(np.argmax(np.linalg.norm(up_axes[:, :2], axis=1)))
    bank_fraction = fractions[bank_index]

    seam_frames = _ready(
        jax.vmap(env._road_frame_at_fraction)(jnp.asarray((0.0, 1.0 - 1e-6), dtype=jnp.float32))
    )
    for axis in (1, 2, 3):
        assert float(jnp.dot(seam_frames[axis][0], seam_frames[axis][1])) > 0.999

    point, tangent, lateral, up, widths = (np.asarray(value[bank_index]) for value in frames)
    frame = np.column_stack((tangent, lateral, up))
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=2e-6)
    assert np.linalg.det(frame) == pytest.approx(1.0, abs=2e-6)
    assert np.linalg.norm(up[:2]) > 0.05

    for lateral_fraction in (-1.0, 1.0):
        for heading_error in (-0.3, 0.3):
            position, quaternion = _ready(
                jax.jit(env._road_reset_pose_from_samples)(
                    bank_fraction,
                    jnp.asarray(lateral_fraction, dtype=jnp.float32),
                    jnp.asarray(heading_error, dtype=jnp.float32),
                )
            )
            rotation = np.asarray(quaternion_to_matrix(quaternion))
            position = np.asarray(position)
            quaternion = np.asarray(quaternion)
            assert np.isfinite(position).all()
            assert np.isfinite(quaternion).all()
            assert np.linalg.norm(quaternion) == pytest.approx(1.0, abs=2e-6)
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-6)
            assert np.linalg.det(rotation) == pytest.approx(1.0, abs=2e-6)
            np.testing.assert_allclose(rotation[:, 2], up, atol=2e-6)

            wheel_offsets = np.asarray(env._reset_wheel_offsets) @ rotation.T
            wheel_centers = position + wheel_offsets
            wheel_lateral = (wheel_centers - point) @ lateral
            assert np.all(
                wheel_lateral <= widths[0] - env.config.reset.corridor_edge_margin + 2e-5
            )
            assert np.all(
                wheel_lateral >= -widths[1] + env.config.reset.corridor_edge_margin - 2e-5
            )

            tire_bottoms = (
                wheel_centers - np.asarray(env._reset_wheel_radii)[:, None] * rotation[:, 2]
            )
            terrain_height = np.asarray(
                env._sample_heightfield(jnp.asarray(tire_bottoms[:, :2]))
            )
            terrain_points = tire_bottoms.copy()
            terrain_points[:, 2] = terrain_height
            clearance = (tire_bottoms - terrain_points) @ rotation[:, 2]
            assert np.all(clearance >= env.config.reset.contact_margin - 2e-5)
            assert clearance.min() == pytest.approx(
                env.config.reset.contact_margin,
                abs=2e-5,
            )

            projection = _ready(_project_pose(env, jnp.asarray((*position, *quaternion))))
            assert bool(projection.valid)
            assert abs(float(projection.lateral_error)) < float(projection.half_width)


def test_repaired_and_offroad_road_resets_are_finite_and_valid(
    offroad_road_env: MjxRacingEnv,
) -> None:
    repaired = _road_environment("repaired_terrain", settling_steps=8)
    _assert_finite_valid_batch(repaired)
    _assert_finite_valid_batch(offroad_road_env)


def test_unarmed_road_session_reports_zero_current_lap_time(
    flat_road_env: MjxRacingEnv,
) -> None:
    key = jax.random.key(313)
    _, state = _ready(jax.jit(flat_road_env.reset)(key))
    _, next_state, _, _, info = _ready(
        jax.jit(flat_road_env.step)(
            key,
            state,
            jnp.zeros((2,), dtype=jnp.float32),
        )
    )

    assert not bool(state.lap_armed)
    assert not bool(next_state.lap_armed)
    assert float(info.current_lap_time) == 0.0
