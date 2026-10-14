from __future__ import annotations

import runpy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import load_track


@pytest.fixture(scope="module")
def example() -> dict[str, object]:
    path = Path(__file__).resolve().parents[2] / "examples" / "run_pure_pursuit.py"
    return runpy.run_path(str(path), run_name="pure_pursuit_example_test")


def test_pure_pursuit_steers_toward_body_frame_target(example: dict[str, object]) -> None:
    config_type = example["PurePursuitConfig"]
    action_function = example["pure_pursuit_action"]
    config = config_type()

    straight = np.asarray(action_function(jnp.asarray((1.0, 0.0, 0.0)), 2.0, config))
    left = np.asarray(action_function(jnp.asarray((1.0, 0.4, 0.0)), 2.0, config))
    right = np.asarray(action_function(jnp.asarray((1.0, -0.4, 0.0)), 2.0, config))

    assert straight[0] == pytest.approx(0.0, abs=1.0e-7)
    assert 0.0 < left[0] <= config.steering_limit
    assert -config.steering_limit <= right[0] < 0.0
    assert right[0] == pytest.approx(-left[0], rel=1.0e-6)


def test_pure_pursuit_action_is_jittable_and_physically_bounded(
    example: dict[str, object],
) -> None:
    config_type = example["PurePursuitConfig"]
    action_function = example["pure_pursuit_action"]
    config = config_type(minimum_speed=0.6, maximum_speed=1.4, obstacle_speed=1.0)
    action = np.asarray(
        jax.jit(action_function, static_argnums=2)(
            jnp.asarray((1.0, 5.0, 0.0)),
            5.0,
            config,
        )
    )

    assert action.shape == (2,)
    assert np.isfinite(action).all()
    assert abs(action[0]) <= config.steering_limit
    assert config.minimum_speed <= action[1] <= config.maximum_speed


def test_v2_planned_reference_is_connected_and_inside_the_corridor(
    example: dict[str, object],
) -> None:
    planned_reference = example["planned_reference"]
    track = load_track("rock_garden_v2")
    route, _phase, offset = planned_reference(track)

    assert route.closed
    assert route.points.shape == track.reference_line.points.shape
    assert route.total_length == pytest.approx(60.78, abs=0.10)
    assert 0.50 < float(np.max(offset)) < 0.55
    assert float(np.min(offset)) > -0.37
    assert float(np.max(np.abs(offset))) < float(np.min(track.reference_line.widths))

    phase = np.asarray(track.reference_line.cumulative_s) / track.reference_line.total_length
    climb = (phase >= 0.47) & (phase <= 0.60)
    assert float(np.min(offset[climb])) > 0.50


def test_generic_track_uses_its_authored_reference(
    example: dict[str, object],
) -> None:
    planned_reference = example["planned_reference"]
    track = load_track("flat_debug")
    route, phase, offset = planned_reference(track)

    assert route is track.reference_line
    np.testing.assert_allclose(offset, 0.0)
    assert phase[0] == pytest.approx(0.0)
    assert np.all(np.diff(phase) >= 0.0)
