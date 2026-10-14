from __future__ import annotations

from types import SimpleNamespace

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import ReplayConfig
from roboracer_sim import replay as replay_module
from roboracer_sim.replay import RolloutStore
from roboracer_sim.replay.server import _finite_json
from roboracer_sim.tracks import load_track
from roboracer_sim.training.common import (
    EvaluationResult,
    _vehicle_joint_fields,
    evaluate_policy,
)

from ._fake_env import FakeRacingEnv


@flax.struct.dataclass
class _TelemetryState:
    step: jax.Array
    unwrapped_progress: jax.Array


@flax.struct.dataclass
class _TelemetryInfo:
    terminated: jax.Array
    truncated: jax.Array
    collision: jax.Array
    rollover: jax.Array
    unrecoverable: jax.Array
    offroad: jax.Array
    lap_count: jax.Array
    lateral_error: jax.Array
    heading_error: jax.Array


class _TelemetryEnv:
    action_size = 2

    def __init__(
        self,
        *,
        progress_delta: float = -1.25,
        lateral_error: float = -0.4,
        heading_error: float = -0.25,
        horizon: int = 2,
    ) -> None:
        self.progress_delta = progress_delta
        self.lateral_error = lateral_error
        self.heading_error = heading_error
        self.horizon = horizon
        self.config = SimpleNamespace(max_steps=horizon)

    def reset(self, key: jax.Array) -> tuple[jax.Array, _TelemetryState]:
        del key
        return jnp.zeros((1,), dtype=jnp.float32), _TelemetryState(
            step=jnp.asarray(0, dtype=jnp.int32),
            unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
        )

    def step(self, key, state, action):
        del key, action
        step = state.step + 1
        done = step >= self.horizon
        next_state = state.replace(
            step=step,
            unwrapped_progress=(
                state.unwrapped_progress + jnp.asarray(self.progress_delta, dtype=jnp.float32)
            ),
        )
        false = jnp.asarray(False)
        info = _TelemetryInfo(
            terminated=false,
            truncated=done,
            collision=false,
            rollover=false,
            unrecoverable=false,
            offroad=false,
            lap_count=jnp.asarray(0, dtype=jnp.int32),
            lateral_error=jnp.asarray(self.lateral_error, dtype=jnp.float32),
            heading_error=jnp.asarray(self.heading_error, dtype=jnp.float32),
        )
        return (
            jnp.zeros((1,), dtype=jnp.float32),
            next_state,
            jnp.asarray(0.0, dtype=jnp.float32),
            done,
            info,
        )


def test_evaluation_result_new_telemetry_preserves_legacy_construction(tmp_path) -> None:
    rollout_path = tmp_path / "legacy-path"
    result = EvaluationResult(1.0, 2, 3, "time_limit", rollout_path)

    assert result.rollout_path is rollout_path
    assert result.distance_m == 0.0
    assert result.final_absolute_lateral_error_m == 0.0
    assert result.final_absolute_heading_error_rad == 0.0


def test_evaluation_reports_signed_distance_and_absolute_reference_errors() -> None:
    result = evaluate_policy(
        _TelemetryEnv(),
        None,
        lambda _params, _observation: jnp.zeros((2,), dtype=jnp.float32),
    )

    assert result.termination_reason == "time_limit"
    assert result.steps == 2
    assert result.distance_m == pytest.approx(-2.5)
    assert result.final_absolute_lateral_error_m == pytest.approx(0.4)
    assert result.final_absolute_heading_error_rad == pytest.approx(0.25)


def test_evaluation_can_pass_state_to_a_deterministic_controller() -> None:
    visited_steps: list[int] = []

    def controller(_params, _observation, state):
        visited_steps.append(int(state.step))
        return jnp.zeros((2,), dtype=jnp.float32)

    result = evaluate_policy(
        _TelemetryEnv(horizon=2),
        None,
        controller,
        policy_uses_state=True,
    )

    assert result.steps == 2
    assert visited_steps == [0, 1]


def test_evaluation_replaces_nonfinite_gate_telemetry_with_zero() -> None:
    result = evaluate_policy(
        _TelemetryEnv(
            progress_delta=float("inf"),
            lateral_error=float("nan"),
            heading_error=float("inf"),
            horizon=1,
        ),
        None,
        lambda _params, _observation: jnp.zeros((2,), dtype=jnp.float32),
    )

    assert result.distance_m == 0.0
    assert result.final_absolute_lateral_error_m == 0.0
    assert result.final_absolute_heading_error_rad == 0.0


def test_vehicle_joint_fields_follow_mujoco_qpos_addresses() -> None:
    qpos = jnp.asarray([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    model = SimpleNamespace(jnt_qposadr=np.asarray([8, 3, 6, 1, 9, 0, 7, 2, 5, 4]))
    model_ids = SimpleNamespace(
        steering_joints=(0, 1),
        suspension_joints=(2, 3, 4, 5),
        wheel_joints=(6, 7, 8, 9),
    )
    state = SimpleNamespace(data=SimpleNamespace(qpos=qpos))

    fields = _vehicle_joint_fields(state, model, model_ids)

    np.testing.assert_array_equal(fields["steering_angles"], [90.0, 40.0])
    np.testing.assert_array_equal(fields["suspension_displacements"], [70.0, 20.0, 100.0, 10.0])
    np.testing.assert_array_equal(fields["wheel_angles"], [80.0, 30.0, 60.0, 50.0])


def test_evaluation_honors_enabled_environment_replay_config(tmp_path) -> None:
    env = FakeRacingEnv(horizon=1)
    env.track_spec = load_track("flat_debug")
    env.config = SimpleNamespace(
        max_steps=env.horizon,
        replay=ReplayConfig(
            enabled=True,
            root=tmp_path / "configured-replays",
            chunk_size=2,
            policy_name="configured-policy",
        ),
    )
    result = evaluate_policy(
        env,
        None,
        lambda _params, _observation: jnp.zeros((2,), dtype=jnp.float32),
    )

    assert result.rollout_path is not None
    run = RolloutStore(tmp_path / "configured-replays").latest()
    assert run is not None
    assert run.manifest.chunk_size == 2
    assert run.manifest.policy["name"] == "configured-policy"
    assert run.manifest.frame_count == 2
    assert run.summary.duration_seconds == pytest.approx(env.control_timestep)
    assert run.summary.last_lap_time is None
    assert run.summary.best_lap_time is None

    chunk = RolloutStore(tmp_path / "configured-replays").load_chunk(run.manifest.run_id, 0)
    assert np.isnan(chunk["last_lap_time"]).all()
    assert np.isnan(chunk["best_lap_time"]).all()
    assert _finite_json(chunk["last_lap_time"]) == [None, None]
    assert _finite_json(chunk["best_lap_time"]) == [None, None]

    expected_surfaces = [surface.name for surface in env.track_spec.surfaces]
    assert run.manifest.config["surface_names"] == expected_surfaces
    viewer = run.manifest.config["viewer"]
    assert viewer["track_asset"] == "track/terrain.glb"
    assert viewer["albedo_asset"] == "track/albedo.png"
    assert viewer["track_metadata"] == "track/metadata.json"
    assert viewer["reference_line"] == env.track_spec.reference_line.points.tolist()
    assert len(viewer["checkpoints"]) == len(env.track_spec.checkpoints)


def test_evaluation_aborts_staging_run_when_asset_snapshot_fails(
    tmp_path,
    monkeypatch,
) -> None:
    env = FakeRacingEnv(horizon=1)
    env.track_spec = load_track("flat_debug")
    env.model_mujoco = object()

    def fail_snapshot(*_args, **_kwargs):
        raise RuntimeError("broken vehicle export")

    monkeypatch.setattr(replay_module, "snapshot_vehicle_asset", fail_snapshot)
    replay_root = tmp_path / "replays"
    with pytest.raises(RuntimeError, match="broken vehicle export"):
        evaluate_policy(
            env,
            None,
            lambda _params, _observation: jnp.zeros((2,), dtype=jnp.float32),
            max_steps=1,
            replay_root=replay_root,
        )

    assert replay_root.is_dir()
    assert list(replay_root.iterdir()) == []
