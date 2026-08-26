from __future__ import annotations

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import (
    EnvConfig,
    EpisodeConfig,
    ObservationConfig,
    ResetConfig,
    RewardConfig,
    load_track,
)
from roboracer_sim.envs.warp import (
    WarpVisionBatchEnv,
    _current_lap_time_numpy,
    _lap_time_reward_score_numpy,
    _physical_progress_delta,
    _project_reference_numpy,
    _reward_terms_numpy,
    _road_relative_rollover,
    _safe_projection_heading,
    _sanitize_kinematics,
)
from roboracer_sim.racing import (
    Projection,
    RaceUpdate,
    lap_time_reward_score,
    make_jax_track,
    reward_terms,
)
from roboracer_sim.tracks import ReferenceLine


class _FakeDeviceArray:
    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def numpy(self) -> np.ndarray:
        return self._values


class _FakeMujocoWarp:
    def __init__(self) -> None:
        self.camera_calls: list[tuple[str, int]] = []

    def render(self, model: object, data: object, context: object) -> None:
        del model, data, context

    def get_rgb(self, context: object, camera_index: int, output: object) -> None:
        del context, output
        self.camera_calls.append(("rgb", camera_index))

    def get_depth(
        self,
        context: object,
        camera_index: int,
        depth_scale: float,
        output: object,
    ) -> None:
        del context, depth_scale, output
        self.camera_calls.append(("depth", camera_index))


def test_warp_rejects_unsupported_road_randomized_reset_before_runtime_setup() -> None:
    config = EnvConfig(
        backend="warp",
        observation=ObservationConfig(mode="depth"),
        reset=ResetConfig(mode="road_randomized"),
    )

    with pytest.raises(ValueError, match="does not yet support.*road_randomized"):
        WarpVisionBatchEnv(config)


def test_warp_current_lap_time_is_zero_until_lap_is_armed() -> None:
    elapsed = _current_lap_time_numpy(
        np.asarray((8.0, 8.0, 8.0), dtype=np.float32),
        np.asarray((2.0, 3.0, 8.0), dtype=np.float32),
        np.asarray((True, False, True)),
    )

    np.testing.assert_array_equal(elapsed, np.asarray((6.0, 0.0, 0.0), dtype=np.float32))
    assert elapsed.dtype == np.float32


def test_warp_render_uses_configured_camera_for_rgb_and_depth() -> None:
    renderer = _FakeMujocoWarp()
    environment = WarpVisionBatchEnv.__new__(WarpVisionBatchEnv)
    environment._mjw = renderer
    environment.model = object()
    environment.render_context = object()
    environment._camera_id = 7
    environment._rgb_device = _FakeDeviceArray(np.zeros((2, 3, 4, 3), dtype=np.float32))
    environment._depth_device = _FakeDeviceArray(np.ones((2, 3, 4), dtype=np.float32))
    environment.config = SimpleNamespace(
        observation=SimpleNamespace(depth_max=25.0, include_proprioception=False)
    )
    environment._proprioception = lambda state: np.zeros((2, 15), dtype=np.float32)

    observation = environment._render(SimpleNamespace(data=object()))

    assert renderer.camera_calls == [("rgb", 7), ("depth", 7)]
    assert observation.rgb.shape == (2, 3, 4, 3)
    assert observation.depth.shape == (2, 3, 4, 1)


def test_warp_invalid_kinematics_use_previous_finite_terminal_pose() -> None:
    qpos0 = np.asarray((4.0, 5.0, 0.2, 1.0, 0.0, 0.0, 0.0, 0.3), dtype=np.float32)
    qpos = np.stack((qpos0, qpos0, qpos0))
    qvel = np.zeros((3, 7), dtype=np.float32)
    qpos[1, 0] = np.nan
    qvel[2, 4] = np.inf
    previous = np.asarray(
        ((1.0, 2.0, 0.3), (6.0, 7.0, 0.4), (np.nan, 8.0, 0.5)),
        dtype=np.float32,
    )

    safe_qpos, safe_qvel, unrecoverable = _sanitize_kinematics(qpos, qvel, previous, qpos0)

    np.testing.assert_array_equal(unrecoverable, (False, True, True))
    np.testing.assert_array_equal(safe_qpos[0], qpos[0])
    np.testing.assert_allclose(safe_qpos[1, :3], previous[1])
    np.testing.assert_allclose(safe_qpos[2, :3], qpos0[:3])
    np.testing.assert_allclose(safe_qpos[1:, 3:], np.broadcast_to(qpos0[3:], (2, 5)))
    np.testing.assert_array_equal(safe_qvel[1:], 0.0)
    assert np.isfinite(safe_qpos).all()
    assert np.isfinite(safe_qvel).all()


def test_warp_vertical_heading_falls_back_to_reference_tangent() -> None:
    heading = _safe_projection_heading(
        np.asarray((0.0, 0.0, 1.0), dtype=np.float32),
        np.asarray((0.2, -0.4, 0.3), dtype=np.float32),
    )

    np.testing.assert_allclose(heading, (0.2, -0.4, 0.3))
    assert np.linalg.norm(heading[:2]) > 0.0


def test_warp_projection_uses_banked_road_frame_and_reports_pitch() -> None:
    bank = math.radians(30.0)
    points = np.asarray(
        ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 2.0, 0.2), (0.0, 2.0, 0.2)),
        dtype=np.float32,
    )
    road_up_hint = np.asarray((0.0, -math.sin(bank), math.cos(bank)))
    reference = ReferenceLine(
        points,
        np.ones((4, 2), dtype=np.float32),
        np.full(4, 3.0, dtype=np.float32),
        surface_normals=np.repeat(road_up_hint[None, :], 4, axis=0),
    )
    tangent = reference.tangents[0]
    lateral = reference.lateral_axes[0]
    road_up = reference.up_axes[0]
    yaw_error = 0.2
    pitch_error = 0.1
    road_heading = math.cos(yaw_error) * tangent + math.sin(yaw_error) * lateral
    forward = math.cos(pitch_error) * road_heading + math.sin(pitch_error) * road_up
    query = 0.4 * points[1] + 0.3 * lateral + 0.1 * road_up

    projection = _project_reference_numpy(
        reference,
        query,
        forward,
        previous_index=0,
        window=0,
    )

    assert projection.index == 0
    assert projection.lateral_error == pytest.approx(0.3, abs=1e-6)
    assert projection.vertical_error == pytest.approx(0.1, abs=1e-6)
    assert projection.heading_error == pytest.approx(yaw_error, abs=1e-6)
    assert projection.pitch_error == pytest.approx(pitch_error, abs=1e-6)
    assert projection.valid
    np.testing.assert_allclose(projection.up_axis, road_up, atol=1e-6)


def test_warp_projection_rejects_physically_unreachable_progress() -> None:
    points = np.asarray(
        ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 2.0, 0.0), (0.0, 2.0, 0.0)),
        dtype=np.float32,
    )
    reference = ReferenceLine(
        points,
        np.ones((4, 2), dtype=np.float32),
        np.full(4, 3.0, dtype=np.float32),
    )
    query = np.asarray((0.5, 0.0, 0.0), dtype=np.float32)
    projection = _project_reference_numpy(
        reference,
        query,
        np.asarray((1.0, 0.0, 0.0), dtype=np.float32),
        previous_index=0,
        previous_progress=0.5 * reference.total_length,
        previous_position=query - np.asarray((0.01, 0.0, 0.0), dtype=np.float32),
        window=1,
        reach_scale=2.0,
        continuity_slack=0.05,
    )

    assert not projection.valid


def test_warp_projection_hands_off_at_repaired_terrain_outside_bend() -> None:
    reference = load_track("repaired_terrain").reference_line
    previous = np.asarray((-1.42053413, 7.95022821, 2.07689571), dtype=np.float32)
    current = np.asarray((-1.41377616, 7.94537354, 2.07570958), dtype=np.float32)
    initial = _project_reference_numpy(
        reference,
        previous,
        np.asarray((1.0, 0.0, 0.0), dtype=np.float32),
        previous_index=None,
        window=24,
    )
    global_current = _project_reference_numpy(
        reference,
        current,
        reference.tangents[initial.index],
        previous_index=None,
        window=24,
    )
    count = reference.points.shape[0]
    assert (global_current.index - initial.index) % count == 1

    displacement = current.astype(np.float64) - previous.astype(np.float64)
    predicted_delta = float(np.dot(displacement, reference.tangents[initial.index]))
    candidate_delta = (
        global_current.progress - initial.progress + 0.5 * reference.total_length
    ) % reference.total_length - 0.5 * reference.total_length
    junction_progress = float(reference.cumulative_s[global_current.index])
    junction_delta = (
        junction_progress - initial.progress + 0.5 * reference.total_length
    ) % reference.total_length - 0.5 * reference.total_length
    junction_error = abs(junction_delta - predicted_delta)
    candidate_error = abs(candidate_delta - predicted_delta)
    assert junction_error < candidate_error
    handoff_slack = 0.5 * (junction_error + candidate_error)

    constrained = _project_reference_numpy(
        reference,
        current,
        reference.tangents[initial.index],
        previous_index=initial.index,
        previous_progress=initial.progress,
        previous_position=previous,
        window=24,
        reach_scale=0.0,
        continuity_slack=handoff_slack,
    )

    assert junction_error < handoff_slack < candidate_error
    assert global_current.index == constrained.index
    assert constrained.continuity_valid
    assert constrained.progress == pytest.approx(global_current.progress, abs=1e-8)


def test_warp_progress_is_signed_and_bounded_by_physical_displacement() -> None:
    previous = np.zeros((2, 3), dtype=np.float32)
    current = np.asarray(((0.1, 0.2, 0.0), (-0.2, 0.1, 0.0)), dtype=np.float32)
    projections = [
        SimpleNamespace(tangent=np.asarray((1.0, 0.0, 0.0), dtype=np.float32)),
        SimpleNamespace(tangent=np.asarray((1.0, 0.0, 0.0), dtype=np.float32)),
    ]

    delta = _physical_progress_delta(previous, current, projections)

    np.testing.assert_allclose(delta, (0.1, -0.2), atol=1e-7)
    assert np.all(np.abs(delta) <= np.linalg.norm(current - previous, axis=1))


def test_warp_rollover_is_relative_to_road_up_not_world_up() -> None:
    bank = math.radians(60.0)
    road_up = np.asarray((0.0, math.sin(bank), math.cos(bank)), dtype=np.float32)
    rotation = np.eye(3, dtype=np.float32)
    rotation[:, 2] = road_up
    rotation[:, 1] = np.cross(road_up, rotation[:, 0])

    rollover = _road_relative_rollover(
        rotation[None, ...],
        [SimpleNamespace(up_axis=road_up)],
        threshold=0.7,
    )

    assert rotation[2, 2] < 0.7
    assert not bool(rollover[0])


def test_warp_reward_uses_signed_progress_speed_tracking_and_validity_mask() -> None:
    reward_config = RewardConfig()
    track_length = 10.0
    terms = _reward_terms_numpy(
        reward_config=reward_config,
        episode_config=EpisodeConfig(),
        control_timestep=0.02,
        track_length=track_length,
        reference_time=track_length / 3.0,
        progress_delta=np.asarray((0.1, -0.1, 0.1), dtype=np.float32),
        projection_continuity_valid=np.asarray((True, True, True)),
        projection_valid=np.asarray((True, True, False)),
        lateral_error=np.zeros(3, dtype=np.float32),
        half_width=np.ones(3, dtype=np.float32),
        heading_error=np.zeros(3, dtype=np.float32),
        target_speed=np.full(3, 3.0, dtype=np.float32),
        track_speed=np.asarray((3.0, -3.0, 3.0), dtype=np.float32),
        last_lap_time=np.zeros(3, dtype=np.float32),
        lap_completed=np.zeros(3, dtype=np.bool_),
        offroad_fraction=np.zeros(3, dtype=np.float32),
        sustained_offroad=np.zeros(3, dtype=np.bool_),
        action=np.zeros((3, 2), dtype=np.float32),
        previous_action=np.zeros((3, 2), dtype=np.float32),
        previous_lateral_error_cost=np.zeros(3, dtype=np.float32),
        previous_heading_error_cost=np.zeros(3, dtype=np.float32),
        jerk=np.zeros((3, 3), dtype=np.float32),
        slip=np.zeros(3, dtype=np.float32),
        collision=np.zeros(3, dtype=np.bool_),
        rollover=np.zeros(3, dtype=np.bool_),
        unrecoverable=np.zeros(3, dtype=np.bool_),
    )

    expected_progress = reward_config.progress * 0.1 / track_length
    assert terms.progress[0] == pytest.approx(expected_progress)
    assert terms.progress[1] == pytest.approx(-expected_progress)
    assert terms.progress[2] == pytest.approx(0.0)
    assert terms.speed_tracking[0] == pytest.approx(0.0)
    assert terms.speed_tracking[1] < 0.0
    assert terms.reverse[1] < 0.0
    np.testing.assert_array_equal(terms.lateral_error_improvement, np.zeros(3))
    np.testing.assert_array_equal(terms.heading_error_improvement, np.zeros(3))


def test_warp_and_jax_lap_time_reference_ratio_scores_match() -> None:
    config = RewardConfig.lap_time_focused()
    episode = EpisodeConfig()
    track = make_jax_track(load_track("repaired_terrain"))
    reference_time = float(jnp.sum(track.segment_lengths / track.target_speeds))
    lap_times = np.asarray(
        (0.5 * reference_time, reference_time, 2.0 * reference_time, reference_time),
        dtype=np.float32,
    )
    completed = np.asarray((True, True, True, False))

    numpy_scores = _lap_time_reward_score_numpy(
        reward_config=config,
        episode_config=episode,
        reference_time=reference_time,
        last_lap_time=lap_times,
        lap_completed=completed,
    )
    jax_scores = jax.jit(
        jax.vmap(
            lambda lap_time, lap_completed: lap_time_reward_score(
                track,
                lap_time,
                lap_completed,
                config,
                episode,
            )
        )
    )(jnp.asarray(lap_times), jnp.asarray(completed))

    np.testing.assert_allclose(numpy_scores, np.asarray(jax_scores), atol=1e-6)
    np.testing.assert_allclose(numpy_scores, (1.5, 1.0, 0.5, 0.0), atol=1e-6)


def test_warp_frenet_improvement_matches_jax_for_nonzero_batched_cases() -> None:
    """Cover correction, degradation, equality, clipping, and branch rejection."""

    config = RewardConfig()
    episode = EpisodeConfig()
    track = make_jax_track(load_track("flat_debug"))
    lateral_error = np.asarray((0.2, 0.8, -0.5, 5.0, 0.0), dtype=np.float32)
    half_width = np.ones(5, dtype=np.float32)
    heading_error = np.asarray(
        (0.1 * np.pi, 0.4 * np.pi, -0.25 * np.pi, np.pi, 0.0),
        dtype=np.float32,
    )
    previous_lateral_cost = np.asarray((0.81, 0.04, 0.25, 0.0, 1.0), dtype=np.float32)
    previous_heading_cost = np.asarray((0.64, 0.04, 0.25, 0.0, 1.0), dtype=np.float32)
    continuity_valid = np.asarray((True, True, True, True, False), dtype=np.bool_)
    zeros = np.zeros(5, dtype=np.float32)
    false = np.zeros(5, dtype=np.bool_)

    numpy_terms = _reward_terms_numpy(
        reward_config=config,
        episode_config=episode,
        control_timestep=0.02,
        track_length=float(track.length),
        reference_time=float(jnp.sum(track.segment_lengths / track.target_speeds)),
        progress_delta=zeros,
        projection_continuity_valid=continuity_valid,
        projection_valid=continuity_valid,
        lateral_error=lateral_error,
        half_width=half_width,
        heading_error=heading_error,
        target_speed=np.full(5, 3.0, dtype=np.float32),
        track_speed=np.full(5, 3.0, dtype=np.float32),
        last_lap_time=zeros,
        lap_completed=false,
        offroad_fraction=zeros,
        sustained_offroad=false,
        action=np.zeros((5, 2), dtype=np.float32),
        previous_action=np.zeros((5, 2), dtype=np.float32),
        previous_lateral_error_cost=previous_lateral_cost,
        previous_heading_error_cost=previous_heading_cost,
        jerk=np.zeros((5, 3), dtype=np.float32),
        slip=zeros,
        collision=false,
        rollover=false,
        unrecoverable=false,
    )
    assert all(
        getattr(numpy_terms, name).dtype == np.float32
        for name in numpy_terms.__dataclass_fields__
    )

    def jax_terms(
        lane_lateral_error,
        lane_half_width,
        lane_heading_error,
        lane_continuity_valid,
        lane_previous_lateral_cost,
        lane_previous_heading_cost,
    ):
        projection = Projection(
            index=jnp.asarray(0, dtype=jnp.int32),
            fraction=jnp.asarray(0.0, dtype=jnp.float32),
            progress=jnp.asarray(0.0, dtype=jnp.float32),
            point=jnp.zeros((3,), dtype=jnp.float32),
            tangent=jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float32),
            lateral_axis=jnp.asarray((0.0, 1.0, 0.0), dtype=jnp.float32),
            up_axis=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float32),
            lateral_error=lane_lateral_error,
            vertical_error=jnp.asarray(0.0, dtype=jnp.float32),
            heading_error=lane_heading_error,
            pitch_error=jnp.asarray(0.0, dtype=jnp.float32),
            half_width=lane_half_width,
            target_speed=jnp.asarray(3.0, dtype=jnp.float32),
            curvature=jnp.asarray(0.0, dtype=jnp.float32),
            grade=jnp.asarray(0.0, dtype=jnp.float32),
            bank=jnp.asarray(0.0, dtype=jnp.float32),
            distance=jnp.asarray(0.0, dtype=jnp.float32),
            continuity_valid=lane_continuity_valid,
            valid=lane_continuity_valid,
        )
        race = RaceUpdate(
            projection=projection,
            progress_delta=jnp.asarray(0.0, dtype=jnp.float32),
            projected_progress_delta=jnp.asarray(0.0, dtype=jnp.float32),
            unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
            next_checkpoint=jnp.asarray(0, dtype=jnp.int32),
            lap_count=jnp.asarray(0, dtype=jnp.int32),
            lap_armed=jnp.asarray(True),
            lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
            last_lap_time=jnp.asarray(0.0, dtype=jnp.float32),
            best_lap_time=jnp.asarray(1.0e30, dtype=jnp.float32),
            lap_completed=jnp.asarray(False),
        )
        terms = reward_terms(
            track=track,
            race=race,
            reward_config=config,
            episode_config=episode,
            control_timestep=0.02,
            action=jnp.zeros((2,), dtype=jnp.float32),
            previous_action=jnp.zeros((2,), dtype=jnp.float32),
            velocity=jnp.zeros((3,), dtype=jnp.float32),
            previous_velocity=jnp.zeros((3,), dtype=jnp.float32),
            speed=jnp.asarray(3.0, dtype=jnp.float32),
            track_speed=jnp.asarray(3.0, dtype=jnp.float32),
            slip=jnp.asarray(0.0, dtype=jnp.float32),
            offroad_fraction=jnp.asarray(0.0, dtype=jnp.float32),
            collision=jnp.asarray(False),
            rollover=jnp.asarray(False),
            previous_lateral_error_cost=lane_previous_lateral_cost,
            previous_heading_error_cost=lane_previous_heading_cost,
        )
        return (
            terms.cross_track,
            terms.lateral_error_improvement,
            terms.heading_error_improvement,
        )

    jax_cross_track, jax_lateral, jax_heading = jax.jit(jax.vmap(jax_terms))(
        jnp.asarray(lateral_error),
        jnp.asarray(half_width),
        jnp.asarray(heading_error),
        jnp.asarray(continuity_valid),
        jnp.asarray(previous_lateral_cost),
        jnp.asarray(previous_heading_cost),
    )

    np.testing.assert_allclose(numpy_terms.cross_track, np.asarray(jax_cross_track), atol=1e-7)
    np.testing.assert_allclose(
        numpy_terms.lateral_error_improvement, np.asarray(jax_lateral), atol=1e-7
    )
    np.testing.assert_allclose(
        numpy_terms.heading_error_improvement, np.asarray(jax_heading), atol=1e-7
    )
    assert numpy_terms.lateral_error_improvement[0] > 0.0
    assert numpy_terms.heading_error_improvement[0] > 0.0
    assert numpy_terms.lateral_error_improvement[1] < 0.0
    assert numpy_terms.heading_error_improvement[1] < 0.0
    assert numpy_terms.lateral_error_improvement[2] == pytest.approx(0.0, abs=1e-7)
    assert numpy_terms.heading_error_improvement[2] == pytest.approx(0.0, abs=1e-7)
    assert numpy_terms.lateral_error_improvement[3] == pytest.approx(
        -config.lateral_error_improvement
    )
    assert numpy_terms.heading_error_improvement[3] == pytest.approx(
        -config.heading_error_improvement
    )
    assert numpy_terms.lateral_error_improvement[4] == pytest.approx(0.0)
    assert numpy_terms.heading_error_improvement[4] == pytest.approx(0.0)
    assert numpy_terms.cross_track[3] == pytest.approx(
        -config.cross_track * config.cross_track_cost_clip * 0.02
    )
