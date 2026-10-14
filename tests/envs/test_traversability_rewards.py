from __future__ import annotations

from dataclasses import fields, replace

import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import EpisodeConfig, RewardConfig, load_track
from roboracer_sim.racing import Projection, RaceUpdate, make_jax_track, reward_terms


def _race(
    track,
    *,
    lap_completed: bool = False,
    last_lap_time: float = 30.0,
    lateral_fraction: float = 0.0,
    progress_delta: float = 0.0,
    checkpoint_delta: float = 0.0,
    lap_valid: bool = True,
) -> RaceUpdate:
    projection = Projection(
        index=jnp.asarray(0, dtype=jnp.int32),
        fraction=jnp.asarray(0.0, dtype=jnp.float32),
        progress=jnp.asarray(0.0, dtype=jnp.float32),
        point=jnp.zeros((3,), dtype=jnp.float32),
        tangent=jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float32),
        lateral_axis=jnp.asarray((0.0, 1.0, 0.0), dtype=jnp.float32),
        up_axis=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float32),
        lateral_error=jnp.asarray(lateral_fraction, dtype=jnp.float32),
        vertical_error=jnp.asarray(0.0, dtype=jnp.float32),
        heading_error=jnp.asarray(0.0, dtype=jnp.float32),
        pitch_error=jnp.asarray(0.0, dtype=jnp.float32),
        half_width=jnp.asarray(1.0, dtype=jnp.float32),
        target_speed=jnp.asarray(0.5, dtype=jnp.float32),
        curvature=jnp.asarray(0.0, dtype=jnp.float32),
        grade=jnp.asarray(0.0, dtype=jnp.float32),
        bank=jnp.asarray(0.0, dtype=jnp.float32),
        distance=jnp.asarray(abs(lateral_fraction), dtype=jnp.float32),
        continuity_valid=jnp.asarray(True),
        valid=jnp.asarray(True),
    )
    values: dict[str, object] = {
        "projection": projection,
        "progress_delta": jnp.asarray(progress_delta, dtype=jnp.float32),
        "projected_progress_delta": jnp.asarray(progress_delta, dtype=jnp.float32),
        "unwrapped_progress": jnp.asarray(progress_delta, dtype=jnp.float32),
        "next_checkpoint": jnp.asarray(0, dtype=jnp.int32),
        "lap_count": jnp.asarray(int(lap_completed), dtype=jnp.int32),
        "lap_armed": jnp.asarray(True),
        "lap_start_time": jnp.asarray(0.0, dtype=jnp.float32),
        "last_lap_time": jnp.asarray(last_lap_time, dtype=jnp.float32),
        "best_lap_time": jnp.asarray(last_lap_time, dtype=jnp.float32),
        "lap_completed": jnp.asarray(lap_completed),
        "checkpoint_progress_delta": jnp.asarray(checkpoint_delta, dtype=jnp.float32),
        "lap_valid": jnp.asarray(lap_valid),
    }
    names = {field.name for field in fields(RaceUpdate)}
    return RaceUpdate(**{name: value for name, value in values.items() if name in names})


def _terms(
    config: RewardConfig,
    *,
    lap_completed: bool = False,
    last_lap_time: float = 30.0,
    lateral_fraction: float = 0.0,
    progress_delta: float = 0.0,
    checkpoint_delta: float = 0.0,
    lap_valid: bool = True,
    action: tuple[float, float] = (0.0, 0.0),
    collision: bool = False,
    rollover: bool = False,
    sustained_offroad: bool = False,
    unrecoverable: bool = False,
):
    track = make_jax_track(load_track("flat_debug"))
    return reward_terms(
        track=track,
        race=_race(
            track,
            lap_completed=lap_completed,
            last_lap_time=last_lap_time,
            lateral_fraction=lateral_fraction,
            progress_delta=progress_delta,
            checkpoint_delta=checkpoint_delta,
            lap_valid=lap_valid,
        ),
        reward_config=config,
        episode_config=EpisodeConfig(),
        control_timestep=0.02,
        action=jnp.asarray(action, dtype=jnp.float32),
        previous_action=jnp.zeros((2,), dtype=jnp.float32),
        velocity=jnp.zeros((3,), dtype=jnp.float32),
        previous_velocity=jnp.zeros((3,), dtype=jnp.float32),
        speed=jnp.asarray(0.0, dtype=jnp.float32),
        track_speed=jnp.asarray(0.0, dtype=jnp.float32),
        slip=jnp.asarray(100.0, dtype=jnp.float32),
        offroad_fraction=jnp.asarray(float(sustained_offroad), dtype=jnp.float32),
        collision=jnp.asarray(collision),
        rollover=jnp.asarray(rollover),
        sustained_offroad=jnp.asarray(sustained_offroad),
        unrecoverable=jnp.asarray(unrecoverable),
    )


def test_traversability_preset_has_only_map_independent_task_shaping() -> None:
    config = RewardConfig.traversability_focused()

    assert config.speed_tracking == 0.0
    assert config.progress == pytest.approx(40.0)
    assert config.cross_track_deadzone_fraction == 0.55
    assert config.heading == pytest.approx(0.25)
    assert config.lateral_error_improvement == pytest.approx(2.0)
    assert config.heading_error_improvement == pytest.approx(1.0)
    assert config.stall == 0.0
    assert config.slip == 0.0
    assert config.jerk == 0.0
    assert config.lap_arming == 0.0
    assert config.lap_invalidation == 0.0
    assert config.action_rate == pytest.approx(1.0e-4)
    assert config.checkpoint_progress == pytest.approx(5.0)
    assert config.normalize_checkpoint_progress is True
    assert config.lap_completion == pytest.approx(25.0)
    assert config.lap_time_mode == "average_speed"
    assert config.lap_speed_normalization == pytest.approx(5.0)
    assert {
        config.collision,
        config.rollover,
        config.offroad_termination,
        config.unrecoverable,
    } == {15.0}


def test_crawler_completion_preset_rewards_passage_without_centerline_correction() -> None:
    config = RewardConfig.crawler_completion_focused()

    assert config.progress == pytest.approx(50.0)
    assert config.speed_tracking == 0.0
    assert config.lateral_error_improvement == 0.0
    assert config.heading_error_improvement == 0.0
    assert config.checkpoint_progress == pytest.approx(100.0)
    assert config.normalize_checkpoint_progress is True
    assert config.lap_completion == pytest.approx(25.0)
    assert config.lap_time == 0.0
    assert config.offroad_termination == pytest.approx(15.0)
    assert config.collision == pytest.approx(15.0)
    assert config.rollover == pytest.approx(15.0)

    speed_stage = RewardConfig.crawler_completion_focused(lap_time=8.0)
    assert speed_stage.lap_time == pytest.approx(8.0)
    assert speed_stage.progress == config.progress


def test_crawler_sector_success_dominates_longest_approach_and_failures() -> None:
    config = RewardConfig.crawler_completion_focused()
    crawler_length_m = 29.3565
    longest_approach_m = 2.5245
    dense_approach = config.progress * longest_approach_m / crawler_length_m
    gate_credit = config.checkpoint_progress / 10.0

    assert dense_approach + gate_credit > 0.0
    assert dense_approach - 10.0 < 0.0  # training-only no-progress boundary
    assert dense_approach - config.offroad_termination < 0.0
    assert dense_approach - config.collision < 0.0
    completed_task_return = config.progress + config.checkpoint_progress + config.lap_completion
    assert completed_task_return == pytest.approx(175.0)


def test_boundary_hinge_starts_outside_inner_fifty_five_percent() -> None:
    config = RewardConfig.traversability_focused()
    center = _terms(config, lateral_fraction=0.0)
    inner_edge = _terms(config, lateral_fraction=0.55)
    margin = _terms(config, lateral_fraction=0.8)
    corridor_edge = _terms(config, lateral_fraction=1.0)

    assert float(center.cross_track) == 0.0
    assert float(inner_edge.cross_track) == pytest.approx(0.0, abs=1e-9)
    assert float(corridor_edge.cross_track) == pytest.approx(-config.cross_track * 0.02)
    assert float(corridor_edge.cross_track) < float(margin.cross_track) < 0.0


def test_checkpoint_potential_is_normalized_by_track_gate_count() -> None:
    config = RewardConfig.traversability_focused()
    track = make_jax_track(load_track("flat_debug"))
    terms = _terms(config, checkpoint_delta=1.0)

    assert track.checkpoint_centers.shape[0] == 3
    assert float(terms.checkpoint_progress) == pytest.approx(5.0 / 3.0)


def test_average_speed_bonus_is_completion_only_and_target_profile_independent() -> None:
    config = RewardConfig.traversability_focused(lap_time=8.0)
    track = make_jax_track(load_track("flat_debug"))
    length = float(track.length)

    incomplete = _terms(config, lap_completed=False, last_lap_time=length / 5.0)
    slow = _terms(config, lap_completed=True, last_lap_time=length / 2.5)
    fast = _terms(config, lap_completed=True, last_lap_time=length / 5.0)
    capped = _terms(config, lap_completed=True, last_lap_time=length / 10.0)

    assert float(incomplete.lap_time) == 0.0
    assert float(slow.lap_time) == pytest.approx(4.0, rel=1e-6)
    assert float(fast.lap_time) == pytest.approx(8.0, rel=1e-6)
    assert float(capped.lap_time) == pytest.approx(8.0, rel=1e-6)
    assert float(slow.lap_time) < float(fast.lap_time)

    altered_profile = track.replace(target_speeds=track.target_speeds * 100.0)
    original = _race(track, lap_completed=True, last_lap_time=length / 2.5)
    common = dict(
        race=original,
        reward_config=config,
        episode_config=EpisodeConfig(),
        control_timestep=0.02,
        action=jnp.zeros((2,), dtype=jnp.float32),
        previous_action=jnp.zeros((2,), dtype=jnp.float32),
        velocity=jnp.zeros((3,), dtype=jnp.float32),
        previous_velocity=jnp.zeros((3,), dtype=jnp.float32),
        speed=jnp.asarray(0.0, dtype=jnp.float32),
        track_speed=jnp.asarray(0.0, dtype=jnp.float32),
        slip=jnp.asarray(0.0, dtype=jnp.float32),
        offroad_fraction=jnp.asarray(0.0, dtype=jnp.float32),
        collision=jnp.asarray(False),
        rollover=jnp.asarray(False),
    )
    baseline = reward_terms(track=track, **common)
    changed = reward_terms(track=altered_profile, **common)
    assert float(changed.lap_time) == pytest.approx(float(baseline.lap_time), rel=1e-7)


@pytest.mark.parametrize(
    "cause",
    ("collision", "rollover", "sustained_offroad", "unrecoverable"),
)
def test_early_failure_cannot_collect_progress_checkpoint_or_completion(cause: str) -> None:
    config = RewardConfig.traversability_focused(lap_time=8.0)
    track = make_jax_track(load_track("flat_debug"))
    failure = _terms(
        config,
        lap_completed=True,
        last_lap_time=float(track.length) / 5.0,
        progress_delta=float(track.length) / 2.0,
        checkpoint_delta=1.0,
        **{cause: True},
    )

    assert float(failure.progress) == 0.0
    assert float(failure.checkpoint_progress) == 0.0
    assert float(failure.lap_completion) == 0.0
    assert float(failure.lap_time) == 0.0
    assert float(failure.total()) <= -10.0


def test_course_progress_orders_failures_but_completion_remains_dominant() -> None:
    config = RewardConfig.traversability_focused()
    track = make_jax_track(load_track("flat_debug"))
    length = float(track.length)

    # Just before finishing, the greatest attainable nonterminal potential is
    # one lap of dense progress plus the track-normalized checkpoint credit.
    partial_return = config.progress + config.checkpoint_progress
    late_failure_return = partial_return - config.collision
    early_failure_return = -config.collision
    waiting_return = 0.0
    slow_completion_return = (
        config.progress
        + config.checkpoint_progress
        + config.lap_completion
        + float(
            _terms(
                config,
                lap_completed=True,
                last_lap_time=120.0,
                progress_delta=0.0,
            ).lap_time
        )
    )

    assert length > 0.0
    assert early_failure_return < waiting_return < late_failure_return < slow_completion_return
    assert config.lap_completion > config.collision


def test_stopping_or_waiting_has_no_unconditional_time_cost() -> None:
    config = RewardConfig.traversability_focused()
    stopped = _terms(config)

    assert float(stopped.total()) == 0.0
    assert float(stopped.stall) == 0.0
    assert float(stopped.slip) == 0.0
    assert float(stopped.speed_tracking) == 0.0


def test_deferred_sector_start_still_credits_safe_forward_progress() -> None:
    config = RewardConfig.traversability_focused()
    track = make_jax_track(load_track("flat_debug"))
    distance = 0.25
    terms = _terms(
        config,
        progress_delta=distance,
        lap_valid=False,
    )

    assert float(terms.progress) == pytest.approx(
        config.progress * distance / float(track.length),
        rel=1e-6,
    )
    assert float(terms.progress) > 0.0


def test_only_tiny_action_rate_cost_remains_for_a_stationary_command_change() -> None:
    config = RewardConfig.traversability_focused()
    terms = _terms(config, action=(1.0, 1.0))

    assert float(terms.total()) == pytest.approx(-2.0e-4)


@pytest.mark.parametrize("value", (-0.1, 1.0, np.nan, np.inf))
def test_cross_track_deadzone_fraction_must_lie_in_half_open_unit_interval(
    value: float,
) -> None:
    with pytest.raises(ValueError, match="cross_track_deadzone_fraction"):
        replace(RewardConfig(), cross_track_deadzone_fraction=value)
