from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import EpisodeConfig, RewardConfig, load_track
from roboracer_sim.racing import (
    Projection,
    RaceUpdate,
    make_jax_track,
    project_reference,
    reward_terms,
    update_race_state,
)


def _race(*, lap_completed: bool, last_lap_time: float = 30.0) -> tuple[object, RaceUpdate]:
    track = make_jax_track(load_track("flat_debug"))
    projection = Projection(
        index=jnp.asarray(0, dtype=jnp.int32),
        fraction=jnp.asarray(0.0, dtype=jnp.float32),
        progress=jnp.asarray(0.0, dtype=jnp.float32),
        point=jnp.zeros((3,), dtype=jnp.float32),
        tangent=jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float32),
        lateral_axis=jnp.asarray((0.0, 1.0, 0.0), dtype=jnp.float32),
        up_axis=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float32),
        lateral_error=jnp.asarray(0.0, dtype=jnp.float32),
        vertical_error=jnp.asarray(0.0, dtype=jnp.float32),
        heading_error=jnp.asarray(0.0, dtype=jnp.float32),
        pitch_error=jnp.asarray(0.0, dtype=jnp.float32),
        half_width=jnp.asarray(1.0, dtype=jnp.float32),
        target_speed=jnp.asarray(3.0, dtype=jnp.float32),
        curvature=jnp.asarray(0.0, dtype=jnp.float32),
        grade=jnp.asarray(0.0, dtype=jnp.float32),
        bank=jnp.asarray(0.0, dtype=jnp.float32),
        distance=jnp.asarray(0.0, dtype=jnp.float32),
        continuity_valid=jnp.asarray(True),
        valid=jnp.asarray(True),
    )
    race = RaceUpdate(
        projection=projection,
        progress_delta=0.49 * track.length,
        projected_progress_delta=0.49 * track.length,
        unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
        next_checkpoint=jnp.asarray(0, dtype=jnp.int32),
        lap_count=jnp.asarray(int(lap_completed), dtype=jnp.int32),
        lap_armed=jnp.asarray(True),
        lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
        last_lap_time=jnp.asarray(last_lap_time, dtype=jnp.float32),
        best_lap_time=jnp.asarray(last_lap_time, dtype=jnp.float32),
        lap_completed=jnp.asarray(lap_completed),
    )
    return track, race


def _terms(
    *,
    reward_config: RewardConfig | None = None,
    collision: bool = False,
    rollover: bool = False,
    sustained_offroad: bool = False,
    lap_completed: bool = True,
    progress_delta: float | None = None,
    track_speed: float = 3.0,
    offroad_fraction: float = 0.0,
    lap_valid: bool = True,
    projection_valid: bool = True,
    projection_continuity_valid: bool = True,
    lateral_error: float = 0.0,
    heading_error: float = 0.0,
    previous_lateral_error_cost: float | None = None,
    previous_heading_error_cost: float | None = None,
    last_lap_time: float = 30.0,
):
    track, race = _race(
        lap_completed=lap_completed,
        last_lap_time=last_lap_time,
    )
    if progress_delta is not None:
        race = race.replace(
            progress_delta=jnp.asarray(progress_delta, dtype=jnp.float32),
            projected_progress_delta=jnp.asarray(progress_delta, dtype=jnp.float32),
        )
    race = race.replace(
        lap_valid=jnp.asarray(lap_valid),
        projection=race.projection.replace(
            continuity_valid=jnp.asarray(projection_continuity_valid),
            valid=jnp.asarray(projection_valid),
            lateral_error=jnp.asarray(lateral_error, dtype=jnp.float32),
            heading_error=jnp.asarray(heading_error, dtype=jnp.float32),
        ),
    )
    return reward_terms(
        track=track,
        race=race,
        reward_config=reward_config or RewardConfig(),
        episode_config=EpisodeConfig(),
        control_timestep=0.02,
        action=jnp.zeros((2,), dtype=jnp.float32),
        previous_action=jnp.zeros((2,), dtype=jnp.float32),
        velocity=jnp.asarray((3.0, 0.0, 0.0), dtype=jnp.float32),
        previous_velocity=jnp.asarray((3.0, 0.0, 0.0), dtype=jnp.float32),
        speed=jnp.asarray(track_speed, dtype=jnp.float32),
        track_speed=jnp.asarray(track_speed, dtype=jnp.float32),
        slip=jnp.asarray(0.0, dtype=jnp.float32),
        offroad_fraction=jnp.asarray(offroad_fraction, dtype=jnp.float32),
        collision=jnp.asarray(collision),
        rollover=jnp.asarray(rollover),
        sustained_offroad=jnp.asarray(sustained_offroad),
        previous_lateral_error_cost=(
            None
            if previous_lateral_error_cost is None
            else jnp.asarray(previous_lateral_error_cost, dtype=jnp.float32)
        ),
        previous_heading_error_cost=(
            None
            if previous_heading_error_cost is None
            else jnp.asarray(previous_heading_error_cost, dtype=jnp.float32)
        ),
    )


def test_lap_time_reward_is_emitted_only_on_valid_completion() -> None:
    incomplete = _terms(lap_completed=False)
    complete = _terms(lap_completed=True)

    assert float(incomplete.lap_completion) == 0.0
    assert float(incomplete.lap_time) == 0.0
    assert float(complete.lap_completion) > 0.0
    assert float(complete.lap_time) > 0.0


def test_default_lap_time_reward_preserves_episode_fraction_behavior() -> None:
    terms = _terms(lap_completed=True, last_lap_time=30.0)

    assert RewardConfig().lap_time_mode == "episode_fraction"
    assert float(terms.lap_time) == pytest.approx(2.0 * (1.0 - 30.0 / 120.0))


def test_lap_time_focused_reward_uses_bounded_map_reference_ratio() -> None:
    config = RewardConfig.lap_time_focused()
    track, _ = _race(lap_completed=True)
    reference_time = float(jnp.sum(track.segment_lengths / track.target_speeds))

    capped = _terms(
        reward_config=config,
        lap_completed=True,
        last_lap_time=0.5 * reference_time,
    )
    matched = _terms(
        reward_config=config,
        lap_completed=True,
        last_lap_time=reference_time,
    )
    slow = _terms(
        reward_config=config,
        lap_completed=True,
        last_lap_time=2.0 * reference_time,
    )
    incomplete = _terms(
        reward_config=config,
        lap_completed=False,
        last_lap_time=0.5 * reference_time,
    )

    assert float(capped.lap_time) == pytest.approx(1.5 * config.lap_time)
    assert float(matched.lap_time) == pytest.approx(config.lap_time)
    assert float(slow.lap_time) == pytest.approx(0.5 * config.lap_time)
    assert float(incomplete.lap_time) == 0.0


def test_lap_time_focused_reward_has_no_dense_speed_profile_objective() -> None:
    terms = _terms(
        reward_config=RewardConfig.lap_time_focused(),
        lap_completed=False,
        progress_delta=0.0,
        track_speed=0.0,
    )

    assert float(terms.speed_tracking) == 0.0


def test_collision_and_rollover_dominate_maximum_progress_and_lap_shaping() -> None:
    safe = _terms()
    collision = _terms(collision=True)
    rollover = _terms(rollover=True)

    assert float(safe.total()) > 0.0
    assert float(collision.progress) == 0.0
    assert float(collision.lap_completion) == 0.0
    assert float(collision.lap_time) == 0.0
    assert float(rollover.progress) == 0.0
    assert float(rollover.lap_completion) == 0.0
    assert float(rollover.lap_time) == 0.0
    assert float(collision.total()) == pytest.approx(-RewardConfig().collision)
    assert float(rollover.total()) == pytest.approx(-RewardConfig().rollover)


def test_collision_dominates_adversarial_constructed_progress_delta() -> None:
    collision = _terms(
        collision=True,
        lap_completed=True,
        progress_delta=1.0e6,
        track_speed=3.0,
    )

    assert float(collision.total()) < 0.0
    assert float(collision.progress) == 0.0
    assert float(collision.lap_completion) == 0.0
    assert float(collision.lap_time) == 0.0


def test_bounded_frenet_improvement_terms_telescope_over_transitions() -> None:
    config = RewardConfig()
    first = _terms(
        lap_completed=False,
        progress_delta=0.0,
        lateral_error=0.5,
        heading_error=0.2 * np.pi,
        previous_lateral_error_cost=0.81,
        previous_heading_error_cost=0.64,
    )
    second = _terms(
        lap_completed=False,
        progress_delta=0.0,
        lateral_error=0.2,
        heading_error=0.05 * np.pi,
        previous_lateral_error_cost=0.25,
        previous_heading_error_cost=0.16,
    )

    expected_lateral = config.lateral_error_improvement * (0.81 - 0.04)
    expected_heading = config.heading_error_improvement * (0.64 - 0.01)
    assert float(first.lateral_error_improvement) > 0.0
    assert float(first.heading_error_improvement) > 0.0
    assert float(first.lateral_error_improvement + second.lateral_error_improvement) == (
        pytest.approx(expected_lateral, abs=1e-7)
    )
    assert float(first.heading_error_improvement + second.heading_error_improvement) == (
        pytest.approx(expected_heading, abs=1e-7)
    )


def test_absolute_frenet_penalties_remain_and_missing_history_gives_no_bonus() -> None:
    terms = _terms(
        lap_completed=False,
        progress_delta=0.0,
        lateral_error=0.5,
        heading_error=0.25 * np.pi,
    )

    assert float(terms.cross_track) < 0.0
    assert float(terms.heading) < 0.0
    assert float(terms.lateral_error_improvement) == 0.0
    assert float(terms.heading_error_improvement) == 0.0


def test_far_offroad_cross_track_cost_is_bounded_but_safety_impulse_dominates() -> None:
    config = RewardConfig(cross_track_cost_clip=0.25)
    terms = _terms(
        reward_config=config,
        lap_completed=False,
        progress_delta=0.0,
        lateral_error=100.0,
        projection_valid=False,
        offroad_fraction=1.0,
        sustained_offroad=True,
        previous_lateral_error_cost=1.0,
    )

    expected_cross_track = -config.cross_track * config.cross_track_cost_clip * 0.02
    expected_offroad = -config.offroad * 0.02 - config.offroad_termination
    assert float(terms.cross_track) == pytest.approx(expected_cross_track)
    assert float(terms.offroad) == pytest.approx(expected_offroad)
    assert abs(float(terms.offroad)) > 1_000.0 * abs(float(terms.cross_track))
    assert float(terms.total()) < -config.offroad_termination


def test_frenet_improvement_is_bounded_and_zero_on_continuity_failure() -> None:
    config = RewardConfig()
    worsening = _terms(
        lap_completed=False,
        progress_delta=0.0,
        lateral_error=100.0,
        heading_error=np.pi,
        previous_lateral_error_cost=0.0,
        previous_heading_error_cost=0.0,
    )
    invalid = _terms(
        lap_completed=False,
        progress_delta=0.0,
        projection_continuity_valid=False,
        projection_valid=False,
        previous_lateral_error_cost=1.0,
        previous_heading_error_cost=1.0,
    )

    assert float(worsening.lateral_error_improvement) == pytest.approx(
        -config.lateral_error_improvement
    )
    assert float(worsening.heading_error_improvement) == pytest.approx(
        -config.heading_error_improvement
    )
    assert float(invalid.lateral_error_improvement) == 0.0
    assert float(invalid.heading_error_improvement) == 0.0


def test_terminal_penalty_dominates_maximum_frenet_correction_bonus() -> None:
    collision = _terms(
        collision=True,
        lap_completed=True,
        progress_delta=1.0e6,
        lateral_error=0.0,
        heading_error=0.0,
        previous_lateral_error_cost=1.0,
        previous_heading_error_cost=1.0,
    )

    assert float(collision.lateral_error_improvement) == 0.0
    assert float(collision.heading_error_improvement) == 0.0
    assert float(collision.progress) == 0.0
    assert float(collision.lap_completion) == 0.0
    assert float(collision.lap_time) == 0.0
    assert float(collision.total()) < 0.0


def test_sustained_offroad_terminal_impulse_dominates_positive_shaping() -> None:
    safe = _terms()
    sustained_offroad = _terms(sustained_offroad=True)

    assert float(safe.total()) > 0.0
    assert float(sustained_offroad.progress) == 0.0
    assert float(sustained_offroad.lap_completion) == 0.0
    assert float(sustained_offroad.lap_time) == 0.0
    assert float(sustained_offroad.total()) == pytest.approx(
        -RewardConfig().offroad_termination
    )


def test_signed_progress_cannot_profit_from_forward_reverse_oscillation() -> None:
    forward = _terms(
        lap_completed=False,
        progress_delta=0.1,
        track_speed=3.0,
    )
    reverse = _terms(
        lap_completed=False,
        progress_delta=-0.1,
        track_speed=-3.0,
    )

    np.testing.assert_allclose(forward.progress, -reverse.progress, rtol=1e-6)
    assert float(forward.progress + reverse.progress) == pytest.approx(0.0, abs=1e-7)
    assert float(forward.total() + reverse.total()) < 0.0


def test_invalid_or_offroad_projection_cannot_receive_positive_progress() -> None:
    invalid = _terms(
        lap_completed=False,
        progress_delta=0.1,
        projection_valid=False,
    )
    offroad = _terms(
        lap_completed=False,
        progress_delta=0.1,
        offroad_fraction=0.25,
    )

    assert float(invalid.progress) == 0.0
    assert float(offroad.progress) == 0.0
    assert float(offroad.offroad) < 0.0


def test_invalidated_lap_resumes_safe_dense_progress_after_rejoining() -> None:
    config = RewardConfig.course_completion_focused()
    invalid_attempt = _terms(
        reward_config=config,
        lap_completed=False,
        lap_valid=False,
        progress_delta=0.1,
        offroad_fraction=0.0,
    )

    track = make_jax_track(load_track("flat_debug"))
    assert float(invalid_attempt.progress) == pytest.approx(
        config.progress * 0.1 / track.length
    )
    assert float(invalid_attempt.total()) > 0.0


@pytest.mark.parametrize(
    ("overrides"),
    (
        {"projection_continuity_valid": False},
        {"projection_valid": False},
        {"lateral_error": 1.001},
        {"heading_error": 0.5 * np.pi},
        {"offroad_fraction": 0.01},
    ),
)
def test_invalidated_lap_still_requires_locally_safe_positive_progress(
    overrides: dict[str, object],
) -> None:
    terms = _terms(
        reward_config=RewardConfig.course_completion_focused(),
        lap_completed=False,
        lap_valid=False,
        progress_delta=0.1,
        **overrides,
    )

    assert float(terms.progress) == 0.0


def test_invalidated_lap_keeps_negative_progress_signed() -> None:
    config = RewardConfig.course_completion_focused()
    terms = _terms(
        reward_config=config,
        lap_completed=False,
        lap_valid=False,
        progress_delta=-0.1,
    )
    track = make_jax_track(load_track("flat_debug"))

    assert float(terms.progress) == pytest.approx(-config.progress * 0.1 / track.length)


def test_forward_centerline_reward_orders_above_stop_reverse_and_crash() -> None:
    forward = _terms(lap_completed=False, progress_delta=0.06, track_speed=3.0)
    stopped = _terms(lap_completed=False, progress_delta=0.0, track_speed=0.0)
    reverse = _terms(lap_completed=False, progress_delta=-0.06, track_speed=-3.0)
    crashed = _terms(
        lap_completed=False,
        progress_delta=0.06,
        track_speed=3.0,
        collision=True,
    )

    assert float(forward.total()) > float(stopped.total()) > float(reverse.total())
    assert float(crashed.total()) < float(reverse.total())


def test_default_reward_rejects_the_safe_nearly_stopped_local_optimum() -> None:
    """Regress the low-speed policy found with the old 10/0.2 weighting."""

    target_speed = _terms(
        lap_completed=False,
        progress_delta=3.0 * 0.02,
        track_speed=3.0,
    )
    crawling = _terms(
        lap_completed=False,
        progress_delta=0.25 * 0.02,
        track_speed=0.25,
    )
    stopped = _terms(
        lap_completed=False,
        progress_delta=0.0,
        track_speed=0.0,
    )

    assert float(target_speed.total()) > 0.0
    assert float(crawling.total()) < 0.0
    assert float(stopped.total()) < -0.015
    assert float(target_speed.total()) > float(crawling.total()) > float(stopped.total())


def test_physical_progress_rejects_lateral_and_vertical_motion() -> None:
    track, race = _race(lap_completed=False)
    previous = jnp.asarray((1.0, 2.0, 3.0), dtype=jnp.float32)
    for displacement in (race.projection.lateral_axis, race.projection.up_axis):
        update = update_race_state(
            track,
            race.projection,
            previous_progress=jnp.asarray(0.0, dtype=jnp.float32),
            previous_unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
            next_checkpoint=jnp.asarray(0, dtype=jnp.int32),
            lap_count=jnp.asarray(0, dtype=jnp.int32),
            lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
            last_lap_time=jnp.asarray(0.0, dtype=jnp.float32),
            best_lap_time=jnp.asarray(1.0e30, dtype=jnp.float32),
            sim_time=jnp.asarray(0.0, dtype=jnp.float32),
            control_timestep=0.02,
            previous_position=previous,
            current_position=previous + 0.1 * displacement,
        )
        assert float(update.progress_delta) == pytest.approx(0.0, abs=1e-7)


def test_finite_solver_teleport_cannot_exceed_half_lap_reward_bound() -> None:
    track, race = _race(lap_completed=False)
    previous = jnp.zeros((3,), dtype=jnp.float32)
    current = 2.0 * track.length * race.projection.tangent
    update = update_race_state(
        track,
        race.projection,
        previous_progress=jnp.asarray(0.0, dtype=jnp.float32),
        previous_unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
        next_checkpoint=jnp.asarray(0, dtype=jnp.int32),
        lap_count=jnp.asarray(0, dtype=jnp.int32),
        lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
        last_lap_time=jnp.asarray(0.0, dtype=jnp.float32),
        best_lap_time=jnp.asarray(1.0e30, dtype=jnp.float32),
        sim_time=jnp.asarray(0.0, dtype=jnp.float32),
        control_timestep=0.02,
        previous_position=previous,
        current_position=current,
    )

    assert float(update.progress_delta) == pytest.approx(0.5 * float(track.length), rel=1e-6)


def test_continuity_failure_cannot_advance_credible_progress() -> None:
    track, race = _race(lap_completed=False)
    invalid_projection = race.projection.replace(
        continuity_valid=jnp.asarray(False),
        valid=jnp.asarray(False),
    )
    previous = jnp.zeros((3,), dtype=jnp.float32)
    update = update_race_state(
        track,
        invalid_projection,
        previous_progress=jnp.asarray(0.0, dtype=jnp.float32),
        previous_unwrapped_progress=jnp.asarray(2.0, dtype=jnp.float32),
        next_checkpoint=jnp.asarray(0, dtype=jnp.int32),
        lap_count=jnp.asarray(0, dtype=jnp.int32),
        lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
        last_lap_time=jnp.asarray(0.0, dtype=jnp.float32),
        best_lap_time=jnp.asarray(1.0e30, dtype=jnp.float32),
        sim_time=jnp.asarray(0.0, dtype=jnp.float32),
        control_timestep=0.02,
        previous_position=previous,
        current_position=previous + 0.1 * invalid_projection.tangent,
    )

    assert float(update.progress_delta) == 0.0
    assert float(update.unwrapped_progress) == 2.0


def test_repaired_terrain_outside_bend_hands_off_to_adjacent_segment() -> None:
    """Regress the 57.36 m pin seen in the repaired-terrain PPO rollout."""

    track = make_jax_track(load_track("repaired_terrain"))
    # Consecutive 20 ms poses from the failing bend.  The car is about 0.91 m
    # from the reference on the outside of the turn, so its closest projection
    # moves from one segment to a nonzero fraction of its immediate successor.
    previous = jnp.asarray((-1.42053413, 7.95022821, 2.07689571), dtype=jnp.float32)
    current = jnp.asarray((-1.41377616, 7.94537354, 2.07570958), dtype=jnp.float32)
    initial = project_reference(
        track,
        previous,
        jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float32),
        None,
        window=24,
    )
    global_current = project_reference(
        track,
        current,
        track.reference_tangents[initial.index],
        None,
        window=24,
    )
    count = track.reference_points.shape[0]
    assert int(jnp.mod(global_current.index - initial.index, count)) == 1

    displacement = current - previous
    predicted_delta = jnp.dot(displacement, track.reference_tangents[initial.index])
    candidate_delta = (
        jnp.mod(
            global_current.progress - initial.progress + 0.5 * track.length,
            track.length,
        )
        - 0.5 * track.length
    )
    junction_progress = track.cumulative_s[global_current.index]
    junction_delta = (
        jnp.mod(
            junction_progress - initial.progress + 0.5 * track.length,
            track.length,
        )
        - 0.5 * track.length
    )
    junction_error = float(jnp.abs(junction_delta - predicted_delta))
    candidate_error = float(jnp.abs(candidate_delta - predicted_delta))
    assert junction_error < candidate_error
    handoff_slack = 0.5 * (junction_error + candidate_error)

    constrained = project_reference(
        track,
        current,
        track.reference_tangents[initial.index],
        initial.index,
        window=24,
        previous_progress=initial.progress,
        previous_position=previous,
        reach_scale=0.0,
        continuity_slack=handoff_slack,
    )

    assert junction_error < handoff_slack < candidate_error
    assert int(constrained.index) == int(global_current.index)
    assert bool(constrained.continuity_valid)
    np.testing.assert_allclose(
        constrained.progress, global_current.progress, rtol=0.0, atol=1e-6
    )


def test_prior_rollout_branch_jump_is_continuity_and_motion_bounded() -> None:
    """Regress the old 4.63 m reward jump after only 2.97 cm of motion."""

    track = make_jax_track(load_track("repaired_terrain"))
    previous = jnp.asarray((3.0510068, 2.8477039, -0.0012768963), dtype=jnp.float32)
    current = jnp.asarray((3.0806642, 2.8476665, -0.00329849), dtype=jnp.float32)
    initial = project_reference(
        track,
        previous,
        jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float32),
        None,
        window=48,
    )
    projection = project_reference(
        track,
        current,
        track.reference_tangents[initial.index],
        initial.index,
        window=48,
        previous_progress=initial.progress,
        previous_position=previous,
    )
    race = update_race_state(
        track,
        projection,
        previous_progress=initial.progress,
        previous_unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
        next_checkpoint=jnp.asarray(0, dtype=jnp.int32),
        lap_count=jnp.asarray(0, dtype=jnp.int32),
        lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
        last_lap_time=jnp.asarray(0.0, dtype=jnp.float32),
        best_lap_time=jnp.asarray(1.0e30, dtype=jnp.float32),
        sim_time=jnp.asarray(0.0, dtype=jnp.float32),
        control_timestep=0.02,
        previous_position=previous,
        current_position=current,
    )
    physical_distance = float(jnp.linalg.norm(current - previous))
    global_projection = project_reference(
        track,
        current,
        track.reference_tangents[initial.index],
        None,
        window=48,
    )

    assert physical_distance == pytest.approx(0.0297262, abs=1e-6)
    count = track.reference_points.shape[0]
    branch_distance = int(
        jnp.minimum(
            jnp.mod(global_projection.index - initial.index, count),
            jnp.mod(initial.index - global_projection.index, count),
        )
    )
    assert 1 < branch_distance <= 48
    assert int(projection.index) == int(initial.index)
    assert abs(float(race.projected_progress_delta)) <= 0.05 + 2.0 * physical_distance
    assert abs(float(race.progress_delta)) <= physical_distance + 1e-7
    assert abs(float(race.projected_progress_delta) - 4.63459) > 4.0
