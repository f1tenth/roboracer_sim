from __future__ import annotations

from dataclasses import fields

import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import EpisodeConfig, RewardConfig, load_track
from roboracer_sim.racing import Projection, RaceUpdate, make_jax_track, reward_terms

CONTROL_TIMESTEP = 0.02


def _projection() -> Projection:
    return Projection(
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


def _race(**overrides: object) -> RaceUpdate:
    """Build a RaceUpdate while tolerating additive telemetry fields."""

    values: dict[str, object] = {
        "projection": _projection(),
        "progress_delta": jnp.asarray(0.1, dtype=jnp.float32),
        "projected_progress_delta": jnp.asarray(0.1, dtype=jnp.float32),
        "unwrapped_progress": jnp.asarray(0.1, dtype=jnp.float32),
        "next_checkpoint": jnp.asarray(1, dtype=jnp.int32),
        "lap_count": jnp.asarray(1, dtype=jnp.int32),
        "lap_armed": jnp.asarray(True),
        "lap_valid": jnp.asarray(True),
        "lap_start_time": jnp.asarray(0.0, dtype=jnp.float32),
        "last_lap_time": jnp.asarray(20.0, dtype=jnp.float32),
        "best_lap_time": jnp.asarray(20.0, dtype=jnp.float32),
        "lap_completed": jnp.asarray(True),
        "checkpoint_crossed": jnp.asarray(True),
        "checkpoint_progress_delta": jnp.asarray(1.0, dtype=jnp.float32),
        "checkpoint_credit": jnp.asarray(1, dtype=jnp.int32),
        "start_armed": jnp.asarray(True),
        "lap_invalidated": jnp.asarray(False),
        "lap_offroad_exposure": jnp.asarray(0.0, dtype=jnp.float32),
    }
    values.update(overrides)
    field_names = {field.name for field in fields(RaceUpdate)}
    return RaceUpdate(**{name: value for name, value in values.items() if name in field_names})


def _terms(
    *,
    config: RewardConfig,
    track_speed: float = 3.0,
    slip: float = 0.0,
    collision: bool = False,
    rollover: bool = False,
    sustained_offroad: bool = False,
    unrecoverable: bool = False,
):
    track = make_jax_track(load_track("flat_debug"))
    return reward_terms(
        track=track,
        race=_race(),
        reward_config=config,
        episode_config=EpisodeConfig(),
        control_timestep=CONTROL_TIMESTEP,
        action=jnp.zeros((2,), dtype=jnp.float32),
        previous_action=jnp.zeros((2,), dtype=jnp.float32),
        velocity=jnp.asarray((track_speed, 0.0, 0.0), dtype=jnp.float32),
        previous_velocity=jnp.asarray((track_speed, 0.0, 0.0), dtype=jnp.float32),
        speed=jnp.asarray(track_speed, dtype=jnp.float32),
        track_speed=jnp.asarray(track_speed, dtype=jnp.float32),
        slip=jnp.asarray(slip, dtype=jnp.float32),
        offroad_fraction=jnp.asarray(float(sustained_offroad), dtype=jnp.float32),
        collision=jnp.asarray(collision),
        rollover=jnp.asarray(rollover),
        sustained_offroad=jnp.asarray(sustained_offroad),
        unrecoverable=jnp.asarray(unrecoverable),
        previous_lateral_error_cost=jnp.asarray(1.0, dtype=jnp.float32),
        previous_heading_error_cost=jnp.asarray(1.0, dtype=jnp.float32),
    )


def test_course_completion_preset_prioritizes_valid_course_events() -> None:
    config = RewardConfig.course_completion_focused()

    assert config.speed_tracking == 0.0
    assert config.checkpoint_progress > 0.0
    assert config.lap_arming > 0.0
    assert config.lap_invalidation > 0.0
    assert config.lap_completion > 0.0
    assert config.lap_time_mode == "reference_ratio"
    assert config.lap_time == 0.0
    assert config.lap_completion >= config.progress
    assert config.lap_completion > 5.0 * config.checkpoint_progress
    assert config.progress > config.offroad_termination
    assert config.cross_track < config.progress
    assert config.heading < config.progress


def test_terminal_masking_decouples_sparse_bonus_and_safety_scales() -> None:
    config = RewardConfig(
        progress=1_000.0,
        lateral_error_improvement=1_000.0,
        heading_error_improvement=1_000.0,
        checkpoint_progress=1_000.0,
        lap_arming=1_000.0,
        lap_completion=1_000.0,
        lap_time=1_000.0,
        cross_track=0.0,
        heading=0.0,
        speed_tracking=0.0,
        stall=0.0,
        slip=0.0,
        action_rate=0.0,
        collision=0.5,
        rollover=0.5,
        offroad_termination=0.5,
        unrecoverable=0.5,
    )

    terms = _terms(config=config, collision=True)

    assert float(terms.progress) == 0.0
    assert float(terms.checkpoint_progress) == 0.0
    assert float(terms.lap_completion) == 0.0
    assert float(terms.total()) == pytest.approx(-0.5)


def test_stall_penalty_is_continuous_and_monotone_at_threshold() -> None:
    config = RewardConfig.course_completion_focused()
    threshold = config.stall_speed
    epsilon = threshold * 1.0e-3

    stopped = float(_terms(config=config, track_speed=0.0).stall)
    halfway = float(_terms(config=config, track_speed=0.5 * threshold).stall)
    just_below = float(_terms(config=config, track_speed=threshold - epsilon).stall)
    at_threshold = float(_terms(config=config, track_speed=threshold).stall)
    just_above = float(_terms(config=config, track_speed=threshold + epsilon).stall)

    assert stopped < halfway < just_below < 0.0
    assert at_threshold == pytest.approx(0.0, abs=1e-8)
    assert just_above == pytest.approx(0.0, abs=1e-8)
    assert abs(just_below) < 0.01 * abs(stopped)


def test_slip_penalty_saturates_at_the_configured_cost_cap() -> None:
    config = RewardConfig.course_completion_focused()
    cap = config.slip_cost_clip
    at_cap = _terms(config=config, slip=float(np.sqrt(cap)))
    extreme = _terms(config=config, slip=1.0e6)

    assert float(extreme.slip) == pytest.approx(float(at_cap.slip), rel=1e-6)
    assert float(extreme.slip) == pytest.approx(
        -config.slip * cap * CONTROL_TIMESTEP,
        rel=1e-6,
    )


@pytest.mark.parametrize(
    "unsafe",
    ("collision", "rollover", "sustained_offroad", "unrecoverable"),
)
def test_unsafe_terminal_masks_every_positive_reward_component(unsafe: str) -> None:
    config = RewardConfig.course_completion_focused()
    terms = _terms(config=config, **{unsafe: True})

    positive_components = [
        terms.progress,
        terms.lateral_error_improvement,
        terms.heading_error_improvement,
        terms.checkpoint_progress,
        terms.lap_arming,
        terms.lap_completion,
        terms.lap_time,
    ]
    np.testing.assert_array_equal(
        np.asarray(positive_components, dtype=np.float32),
        np.zeros(len(positive_components), dtype=np.float32),
    )
    assert float(terms.total()) < 0.0
