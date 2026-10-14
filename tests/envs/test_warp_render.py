from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from roboracer_sim import EnvConfig, ObservationConfig
from roboracer_sim.env_types import EnvState, VisionObservation, WarpBatchState
from roboracer_sim.envs.warp import (
    WarpVisionBatchEnv,
    _as_jax_key,
    _body_relative_reference_waypoints,
    _body_specific_force,
    _compact_reference_features,
    _rotation_matrix_wxyz,
)


@struct.dataclass
class _ContactImpl:
    nacon: jax.Array
    contact__geom: jax.Array
    contact__worldid: jax.Array
    contact__dist: jax.Array


@struct.dataclass
class _ContactData:
    _impl: _ContactImpl


def test_warp_batch_state_is_the_shared_env_state() -> None:
    assert WarpBatchState is EnvState


def test_rotation_matrix_wxyz_handles_scalar_and_batch() -> None:
    identity = _rotation_matrix_wxyz(np.asarray((1.0, 0.0, 0.0, 0.0)))
    batched = _rotation_matrix_wxyz(np.asarray(((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))))

    np.testing.assert_allclose(identity, np.eye(3), atol=1e-7)
    np.testing.assert_allclose(batched[0], np.eye(3), atol=1e-7)
    np.testing.assert_allclose(batched[1], np.diag((-1.0, -1.0, 1.0)), atol=1e-7)


def test_integer_keys_are_normalized_without_changing_jax_keys() -> None:
    integer_key = _as_jax_key(17)
    typed_key = jax.random.key(23)

    np.testing.assert_array_equal(jax.random.key_data(integer_key), (0, 17))
    assert _as_jax_key(typed_key) is typed_key


def test_compact_navigation_tail_honors_track_phase_without_changing_width() -> None:
    projection = SimpleNamespace(
        progress=jnp.asarray(15.0),
        lateral_error=jnp.asarray(0.3),
        half_width=jnp.asarray(1.2),
        vertical_error=jnp.asarray(-0.4),
        heading_error=jnp.asarray(0.25 * np.pi),
        target_speed=jnp.asarray(3.5),
    )

    phased = _compact_reference_features(
        projection,
        jnp.asarray(60.0),
        include_track_phase=True,
    )
    legacy = _compact_reference_features(
        projection,
        jnp.asarray(60.0),
        include_track_phase=False,
    )

    np.testing.assert_allclose(phased, (0.25, 0.25, 3.5, 1.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(legacy, (0.25, 0.25, -0.4, 3.5), atol=1e-6)
    assert phased.shape == (5,)
    assert legacy.shape == (4,)


def _square_track(*, offset: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    points = jnp.asarray(
        (
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (10.0, 10.0, 0.0),
            (0.0, 10.0, 0.0),
        ),
        dtype=jnp.float32,
    ) + jnp.asarray(offset, dtype=jnp.float32)
    return SimpleNamespace(
        length=jnp.asarray(40.0, dtype=jnp.float32),
        reference_points=points,
        cumulative_s=jnp.asarray((0.0, 10.0, 20.0, 30.0), dtype=jnp.float32),
        segment_lengths=jnp.full((4,), 10.0, dtype=jnp.float32),
    )


def test_sim_to_real_config_validates_two_ordered_route_waypoints() -> None:
    config = ObservationConfig(proprioception_layout="sim_to_real")

    assert config.route_waypoint_distances == (1.5, 3.5)
    with np.testing.assert_raises_regex(ValueError, "exactly two"):
        ObservationConfig(route_waypoint_distances=(1.5,))  # type: ignore[arg-type]
    with np.testing.assert_raises_regex(ValueError, "finite and positive"):
        ObservationConfig(route_waypoint_distances=(0.0, 3.5))
    with np.testing.assert_raises_regex(ValueError, "far.*exceed"):
        ObservationConfig(route_waypoint_distances=(3.5, 1.5))
    with np.testing.assert_raises_regex(ValueError, "unsupported proprioception"):
        ObservationConfig(proprioception_layout="privileged")  # type: ignore[arg-type]


def test_specific_force_is_jittable_and_has_imu_stationary_convention() -> None:
    observe = jax.jit(_body_specific_force)

    stationary = observe(jnp.eye(3, dtype=jnp.float32), jnp.zeros((3,), dtype=jnp.float32))
    accelerating = observe(
        jnp.eye(3, dtype=jnp.float32),
        jnp.asarray((1.0, -2.0, 3.0), dtype=jnp.float32),
    )

    np.testing.assert_allclose(stationary, (0.0, 0.0, 9.81), atol=1e-6)
    np.testing.assert_allclose(accelerating, (1.0, -2.0, 12.81), atol=1e-6)


def test_route_waypoints_are_body_relative_and_translation_invariant() -> None:
    distances = jnp.asarray((1.5, 3.5), dtype=jnp.float32)
    base_track = _square_track()
    translated_track = _square_track(offset=(83.0, -27.0, 4.0))
    observe_base = jax.jit(
        lambda progress, position, rotation, lookahead: _body_relative_reference_waypoints(
            base_track, progress, position, rotation, lookahead
        )
    )
    observe_translated = jax.jit(
        lambda progress, position, rotation, lookahead: _body_relative_reference_waypoints(
            translated_track, progress, position, rotation, lookahead
        )
    )
    base = observe_base(
        jnp.asarray(0.0),
        jnp.zeros((3,), dtype=jnp.float32),
        jnp.eye(3, dtype=jnp.float32),
        distances,
    )
    offset = (83.0, -27.0, 4.0)
    translated = observe_translated(
        jnp.asarray(0.0),
        jnp.asarray(offset, dtype=jnp.float32),
        jnp.eye(3, dtype=jnp.float32),
        distances,
    )

    np.testing.assert_allclose(base, (1.5, 0.0, 3.5, 0.0), atol=1e-6)
    np.testing.assert_allclose(translated, base, atol=1e-6)


def test_sim_to_real_proprioception_content_and_no_privileged_leakage(monkeypatch) -> None:
    env = WarpVisionBatchEnv.__new__(WarpVisionBatchEnv)
    env.config = EnvConfig(
        backend="warp",
        observation=ObservationConfig(
            mode="depth",
            array_backend="jax",
            proprioception_layout="sim_to_real",
        ),
    )
    env._route_waypoint_distances = jnp.asarray((1.5, 3.5), dtype=jnp.float32)
    rotation = jnp.eye(3, dtype=jnp.float32)
    env._core = SimpleNamespace(
        track=_square_track(),
        _pose=lambda data: (jnp.zeros((3,), dtype=jnp.float32), None, rotation),
        _body_velocity=lambda data, orientation: (
            jnp.asarray((99.0, 98.0, 97.0), dtype=jnp.float32),
            jnp.asarray((0.1, 0.2, 0.3), dtype=jnp.float32),
        ),
        _effective_projection=lambda projection: projection,
    )
    projection = SimpleNamespace(progress=jnp.asarray(0.0, dtype=jnp.float32))
    monkeypatch.setattr(
        "roboracer_sim.envs.warp.project_reference",
        lambda *args, **kwargs: projection,
    )
    state_values = {
        "data": object(),
        "reference_index": jnp.asarray(0, dtype=jnp.int32),
        "progress": jnp.asarray(0.0, dtype=jnp.float32),
        "previous_position": jnp.zeros((3,), dtype=jnp.float32),
        "previous_acceleration": jnp.asarray((1.0, -2.0, 3.0), dtype=jnp.float32),
        "previous_action": jnp.asarray((-0.25, 0.75), dtype=jnp.float32),
        "lap_count": jnp.asarray(0, dtype=jnp.int32),
        "checkpoint_credit": jnp.asarray(0.0, dtype=jnp.float32),
        "lap_valid": jnp.asarray(True),
        "offroad_time": jnp.asarray(0.0, dtype=jnp.float32),
        "done": jnp.asarray(False),
    }
    base_state = SimpleNamespace(**state_values)
    privileged_changes = dict(state_values)
    privileged_changes.update(
        lap_count=jnp.asarray(42, dtype=jnp.int32),
        checkpoint_credit=jnp.asarray(5.0, dtype=jnp.float32),
        lap_valid=jnp.asarray(False),
        offroad_time=jnp.asarray(9.0, dtype=jnp.float32),
        done=jnp.asarray(True),
    )

    observed = env._proprioception_lane(base_state)
    observed_after_privileged_change = env._proprioception_lane(
        SimpleNamespace(**privileged_changes)
    )

    np.testing.assert_allclose(
        observed,
        (0.1, 0.2, 0.3, 1.0, -2.0, 12.81, -0.25, 0.75, 1.5, 0.0, 3.5, 0.0),
        atol=1e-6,
    )
    np.testing.assert_array_equal(observed_after_privileged_change, observed)
    assert observed.shape == (12,)


def test_observation_size_reports_selected_proprioception_layout() -> None:
    env = WarpVisionBatchEnv.__new__(WarpVisionBatchEnv)
    env.batch_size = 4
    env.config = EnvConfig(
        backend="warp",
        observation=ObservationConfig(
            mode="depth",
            width=96,
            height=64,
            proprioception_layout="sim_to_real",
        ),
        warp_batch_size=4,
    )

    assert env.observation_size == {
        "depth": (4, 64, 96, 1),
        "proprioception": (4, 12),
    }


def test_collision_filters_capacity_and_world_id() -> None:
    env = WarpVisionBatchEnv.__new__(WarpVisionBatchEnv)
    env.model_ids = SimpleNamespace(chassis_collision_geom=7)
    data = _ContactData(
        _impl=_ContactImpl(
            nacon=jnp.asarray((3,), dtype=jnp.int32),
            contact__geom=jnp.asarray(((7, 3), (7, 4), (7, 5), (7, 6))),
            contact__worldid=jnp.asarray((0, 1, 0, 1), dtype=jnp.int32),
            # Lane 0's active chassis contact is separated. Lane 1 penetrates.
            # The final lane-1 penetration is beyond nacon and therefore stale.
            contact__dist=jnp.asarray((0.01, -0.1, 0.02, -1.0)),
        )
    )

    collision = jax.jit(jax.vmap(env._collision_lane, in_axes=(None, 0)))(
        data, jnp.arange(2, dtype=jnp.int32)
    )

    np.testing.assert_array_equal(collision, (False, True))


def test_task_leaf_mask_selection_broadcasts_over_features() -> None:
    mask = jnp.asarray((True, False, True))
    candidate = jnp.arange(6, dtype=jnp.float32).reshape(3, 2)
    live = -jnp.ones((3, 2), dtype=jnp.float32)

    selected = WarpVisionBatchEnv._select_task_leaf(mask, candidate, live)

    np.testing.assert_array_equal(
        selected,
        np.asarray(((0.0, 1.0), (-1.0, -1.0), (4.0, 5.0))),
    )


def test_numpy_boundary_converts_observation_without_touching_state_contract() -> None:
    env = WarpVisionBatchEnv.__new__(WarpVisionBatchEnv)
    env.config = EnvConfig(
        backend="warp",
        observation=ObservationConfig(mode="depth", array_backend="numpy"),
    )
    observation = VisionObservation(
        depth=jnp.ones((1, 2, 3, 1), dtype=jnp.float32),
        proprioception=jnp.zeros((1, 15), dtype=jnp.float32),
    )

    public = env._public_observation(observation)

    assert isinstance(public.depth, np.ndarray)
    assert isinstance(public.proprioception, np.ndarray)
    assert public.rgb is None


def test_jax_boundary_preserves_device_arrays() -> None:
    env = WarpVisionBatchEnv.__new__(WarpVisionBatchEnv)
    env.config = EnvConfig(
        backend="warp",
        observation=ObservationConfig(mode="depth", array_backend="jax"),
    )
    observation = VisionObservation(depth=jnp.ones((1, 2, 3, 1)))

    assert env._public_observation(observation) is observation
