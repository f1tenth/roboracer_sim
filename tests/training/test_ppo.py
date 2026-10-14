from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import roboracer_sim.training.ppo as ppo_module
from roboracer_sim import EnvConfig, ResetConfig, RewardConfig, VehicleConfig
from roboracer_sim.replay import RolloutStore
from roboracer_sim.training.common import load_checkpoint
from roboracer_sim.training.networks import PPOActorCritic
from roboracer_sim.training.ppo import (
    PPOConfig,
    PPOTransition,
    compute_gae,
    initialize_observation_normalization,
    load_ppo_checkpoint,
    normalize_observation,
    train_ppo,
    update_observation_normalization,
)

from ._fake_env import FakeRacingEnv


@pytest.mark.parametrize(
    "overrides",
    ({"value_coefficient": -0.1}, {"entropy_coefficient": -0.1}),
)
def test_ppo_rejects_negative_loss_coefficients(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="coefficients must be nonnegative"):
        PPOConfig(**overrides)


def test_gae_stops_bootstrapping_at_terminal_transitions() -> None:
    transitions = PPOTransition(
        observation=jnp.zeros((2, 1, 1)),
        action=jnp.zeros((2, 1, 2)),
        raw_action=jnp.zeros((2, 1, 2)),
        log_probability=jnp.zeros((2, 1)),
        value=jnp.asarray(((0.5,), (0.25,))),
        next_value=jnp.asarray(((0.25,), (9.0,))),
        reward=jnp.asarray(((1.0,), (2.0,))),
        terminated=jnp.asarray(((False,), (True,))),
        done=jnp.asarray(((False,), (True,))),
    )
    advantage, target = compute_gae(
        transitions,
        gamma=1.0,
        gae_lambda=1.0,
    )
    np.testing.assert_allclose(advantage[:, 0], np.asarray((2.5, 1.75)))
    np.testing.assert_allclose(target[:, 0], np.asarray((3.0, 2.0)))


def test_gae_bootstraps_time_limit_but_stops_trace_at_reset() -> None:
    transitions = PPOTransition(
        observation=jnp.zeros((2, 1, 1)),
        action=jnp.zeros((2, 1, 2)),
        raw_action=jnp.zeros((2, 1, 2)),
        log_probability=jnp.zeros((2, 1)),
        value=jnp.asarray(((0.5,), (0.25,))),
        next_value=jnp.asarray(((0.25,), (3.0,))),
        reward=jnp.asarray(((1.0,), (2.0,))),
        terminated=jnp.asarray(((False,), (False,))),
        done=jnp.asarray(((False,), (True,))),
    )

    advantage, target = compute_gae(transitions, gamma=1.0, gae_lambda=1.0)

    np.testing.assert_allclose(advantage[:, 0], np.asarray((5.5, 4.75)))
    np.testing.assert_allclose(target[:, 0], np.asarray((6.0, 5.0)))


def test_short_ppo_update_saves_checkpoint_evaluates_and_exports_replay(tmp_path) -> None:
    progress: list[tuple[int, int, dict[str, float]]] = []
    result = train_ppo(
        FakeRacingEnv(),
        PPOConfig(
            num_envs=2,
            rollout_steps=4,
            total_updates=1,
            update_epochs=1,
            num_minibatches=2,
            hidden_sizes=(16,),
            evaluation_steps=8,
        ),
        checkpoint_path=tmp_path / "ppo",
        replay_root=tmp_path / "replays",
        progress_callback=lambda completed, total, metrics: progress.append(
            (completed, total, dict(metrics))
        ),
    )

    assert result.checkpoint_path is not None and result.checkpoint_path.is_file()
    assert result.checkpoint_path.with_suffix(".msgpack.json").is_file()
    restored = load_checkpoint(result.checkpoint_path, result.params)
    assert jnp.allclose(
        jnp.concatenate([leaf.reshape(-1) for leaf in jax.tree.leaves(restored)]),
        jnp.concatenate([leaf.reshape(-1) for leaf in jax.tree.leaves(result.params)]),
    )
    restored_policy = load_ppo_checkpoint(result.checkpoint_path, result.params)
    assert restored_policy.normalize_observations
    np.testing.assert_allclose(
        restored_policy.observation_normalization.mean,
        result.observation_normalization.mean,
    )
    np.testing.assert_allclose(
        restored_policy.observation_normalization.variance,
        result.observation_normalization.variance,
    )
    assert all(math.isfinite(value) for value in result.metrics.values())
    assert result.evaluation.steps == 4
    assert result.evaluation.rollout_path is not None
    run = RolloutStore(tmp_path / "replays").latest()
    assert run is not None and run.manifest.policy["name"] == "ppo"
    assert run.manifest.policy["checkpoint"] == str(result.checkpoint_path)
    assert run.manifest.frame_count == 5
    assert math.isclose(run.summary.duration_seconds, 0.4)
    assert run.summary.last_lap_time is None
    assert run.summary.best_lap_time is None
    assert len(progress) == 1
    assert progress[0][:2] == (1, 1)
    assert progress[0][2] == result.metrics
    assert {
        "policy/action_saturation_fraction",
        "policy/clip_fraction",
        "value/explained_variance",
        "optimizer/learning_rate",
    } <= result.metrics.keys()
    metadata = json.loads(result.checkpoint_path.with_suffix(".msgpack.json").read_text())
    assert metadata["environments"]["training"] == metadata["environments"]["evaluation"]


def test_distinct_environment_routes_training_evaluation_replay_and_metadata(
    monkeypatch,
    tmp_path,
) -> None:
    training_env = FakeRacingEnv()
    training_env.config = EnvConfig(reset=ResetConfig(mode="road_randomized"))
    evaluation_env = FakeRacingEnv()
    evaluation_env.config = EnvConfig(
        vehicle=VehicleConfig(spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
        reset=ResetConfig(mode="authored", authored_spawn_index=0),
    )
    update_environments: list[object] = []
    evaluation_calls: list[tuple[object, object]] = []
    make_update = ppo_module._make_update
    evaluate = ppo_module.evaluate_policy

    def capture_update(env, *args, **kwargs):
        update_environments.append(env)
        return make_update(env, *args, **kwargs)

    def capture_evaluation(env, *args, **kwargs):
        evaluation_calls.append((env, kwargs.get("replay_root")))
        return evaluate(env, *args, **kwargs)

    monkeypatch.setattr(ppo_module, "_make_update", capture_update)
    monkeypatch.setattr(ppo_module, "evaluate_policy", capture_evaluation)
    result = train_ppo(
        training_env,
        PPOConfig(
            num_envs=2,
            rollout_steps=4,
            total_updates=1,
            update_epochs=1,
            num_minibatches=2,
            hidden_sizes=(8,),
            evaluation_steps=4,
            evaluation_interval=1,
        ),
        evaluation_env=evaluation_env,
        checkpoint_path=tmp_path / "ppo",
        replay_root=tmp_path / "replays",
    )

    assert update_environments == [training_env]
    assert evaluation_calls == [(evaluation_env, None), (evaluation_env, tmp_path / "replays")]
    assert result.checkpoint_path is not None
    metadata = json.loads(result.checkpoint_path.with_suffix(".msgpack.json").read_text())
    assert metadata["environments"]["training"]["reset"]["mode"] == "road_randomized"
    assert metadata["environments"]["evaluation"]["reset"] == {
        "authored_spawn_index": 0,
        "contact_margin": 0.005,
        "corridor_edge_margin": 0.05,
        "defer_task_until_start": False,
        "heading_error_range": [-0.2, 0.2],
        "lateral_offset_fraction_range": [-0.35, 0.35],
        "mode": "authored",
        "reference_fraction_span": 1.0,
        "reference_fraction_start": 0.0,
        "road_heading_mode": "forward",
    }
    replay = RolloutStore(tmp_path / "replays").latest()
    assert replay is not None
    assert replay.manifest.config["environment"]["reset"]["mode"] == "authored"


@pytest.mark.parametrize(
    ("attribute", "value", "match"),
    (
        ("action_size", 3, "action_size"),
        ("observation_size", 5, "observation_size"),
        ("control_timestep", 0.2, "control_timestep"),
    ),
)
def test_ppo_rejects_shape_or_timestep_incompatible_evaluation_environment(
    attribute: str,
    value: object,
    match: str,
) -> None:
    training_env = FakeRacingEnv()
    evaluation_env = FakeRacingEnv()
    setattr(evaluation_env, attribute, value)

    with pytest.raises(ValueError, match=match):
        train_ppo(training_env, evaluation_env=evaluation_env)


def test_ppo_rejects_action_mode_or_track_incompatible_evaluation_environment() -> None:
    training_env = FakeRacingEnv()
    evaluation_env = FakeRacingEnv()
    training_env.config = SimpleNamespace(
        max_steps=4,
        action=SimpleNamespace(mode="normalized"),
    )
    evaluation_env.config = SimpleNamespace(
        max_steps=4,
        action=SimpleNamespace(mode="physical"),
    )
    with pytest.raises(ValueError, match="normalized actions"):
        train_ppo(training_env, evaluation_env=evaluation_env)

    evaluation_env.config.action.mode = "normalized"
    training_env.track_spec = SimpleNamespace(
        track_id="same",
        version="1.0.0",
        content_hash="training-hash",
    )
    evaluation_env.track_spec = SimpleNamespace(
        track_id="same",
        version="1.0.0",
        content_hash="evaluation-hash",
    )
    with pytest.raises(ValueError, match="track hash"):
        train_ppo(training_env, evaluation_env=evaluation_env)


def test_running_observation_normalization_is_jittable_and_matches_numpy() -> None:
    first = jnp.asarray(((1.0, 2.0), (3.0, 4.0)), dtype=jnp.float32)
    second = jnp.asarray(((5.0, 6.0), (7.0, 8.0)), dtype=jnp.float32)

    state = initialize_observation_normalization(first)
    state = jax.jit(update_observation_normalization)(state, second)
    combined = np.concatenate((np.asarray(first), np.asarray(second)), axis=0)

    assert float(state.count) == 4.0
    np.testing.assert_allclose(state.mean, combined.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(state.variance, combined.var(axis=0), rtol=1e-6)
    conditioned = jax.jit(
        lambda value: normalize_observation(value, state, epsilon=1e-6, clip=1.0)
    )(jnp.asarray((100.0, -100.0)))
    np.testing.assert_array_equal(conditioned, np.asarray((1.0, -1.0)))


def test_initial_log_std_and_actor_critic_trunks_are_configurable() -> None:
    observations = jnp.zeros((2, 4), dtype=jnp.float32)
    separate = PPOActorCritic(hidden_sizes=(8,), initial_log_std=-1.25)
    separate_params = separate.init(jax.random.PRNGKey(0), observations)["params"]
    assert {"actor_trunk", "critic_trunk"} <= separate_params.keys()
    np.testing.assert_allclose(separate_params["log_std"], -1.25)

    shared = PPOActorCritic(hidden_sizes=(8,), separate_trunks=False)
    shared_params = shared.init(jax.random.PRNGKey(1), observations)["params"]
    assert "actor_trunk" in shared_params and "critic_trunk" not in shared_params


def test_periodic_evaluation_and_wandb_log_every_update(monkeypatch) -> None:
    logged: list[tuple[dict[str, float], int | None]] = []
    finished: list[bool] = []

    class FakeRun:
        def log(self, metrics, *, step=None):
            logged.append((dict(metrics), step))

        def finish(self):
            finished.append(True)

    initialized: list[dict[str, object]] = []

    def init(**kwargs):
        initialized.append(kwargs)
        return FakeRun()

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init))
    result = train_ppo(
        FakeRacingEnv(),
        PPOConfig(
            num_envs=2,
            rollout_steps=4,
            total_updates=2,
            update_epochs=1,
            num_minibatches=2,
            hidden_sizes=(8,),
            evaluation_steps=4,
            evaluation_interval=1,
            wandb_project="test-project",
            wandb_run_name="test-run",
        ),
    )

    assert initialized[0]["project"] == "test-project"
    assert [step for _, step in logged[:2]] == [1, 2]
    assert "evaluation/return" in result.history[0]
    assert {
        "evaluation/distance_m",
        "evaluation/final_absolute_lateral_error_m",
        "evaluation/final_absolute_heading_error_rad",
        "evaluation/termination_reason_code",
    } <= result.history[0].keys()
    assert {
        "evaluation/distance_m",
        "evaluation/final_absolute_lateral_error_m",
        "evaluation/final_absolute_heading_error_rad",
        "evaluation/termination_reason_code",
    } <= logged[-1][0].keys()
    assert "policy/action_saturation_fraction" in logged[0][0]
    assert finished == [True]


def test_periodic_checkpoints_preserve_the_canonical_final_save(tmp_path) -> None:
    checkpoint_root = tmp_path / "ppo"
    result = train_ppo(
        FakeRacingEnv(),
        PPOConfig(
            num_envs=1,
            rollout_steps=2,
            total_updates=2,
            update_epochs=1,
            num_minibatches=1,
            hidden_sizes=(8,),
            evaluation_steps=2,
            checkpoint_interval=1,
        ),
        checkpoint_path=checkpoint_root,
    )

    assert PPOConfig().checkpoint_interval == 50
    assert result.checkpoint_path == checkpoint_root / "parameters.msgpack"
    assert result.checkpoint_path.is_file()
    for completed in (1, 2):
        snapshot = (
            checkpoint_root / "checkpoints" / f"update-{completed:06d}" / "parameters.msgpack"
        )
        assert snapshot.is_file()
        metadata = json.loads(snapshot.with_suffix(".msgpack.json").read_text())
        assert metadata["checkpoint_kind"] == "periodic"
        assert metadata["completed_updates"] == completed
        assert metadata["config"]["checkpoint_interval"] == 1
        assert "environment" in metadata
        assert metadata["environments"]["training"] == metadata["environments"]["evaluation"]
        assert metadata["observation_normalization"]["count"] > 0


def test_main_exposes_checkpoint_interval_and_prints_optional_metrics(
    monkeypatch,
    capsys,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(ppo_module, "make", lambda config: config)

    def fake_train(env, config, **kwargs):
        captured["env"] = env
        captured["evaluation_env"] = kwargs["evaluation_env"]
        captured["config"] = config
        callback = kwargs["progress_callback"]
        callback(
            1,
            1,
            {
                "rollout/mean_reward": 0.125,
                "rollout/done_fraction": 0.01,
                "task/mean_track_speed_mps": 2.75,
                "task/lap_completions": 1.0,
                "policy/action_saturation_fraction": 0.02,
                "value/explained_variance": 0.5,
                "evaluation/return": 12.5,
                "evaluation/completed_laps": 2.0,
                "evaluation/steps": 42.0,
                "evaluation/distance_m": -3.25,
                "evaluation/termination_reason_code": 4.0,
                "policy/action_mean_0": -0.125,
                "policy/action_mean_1": 0.625,
                "events/offroad_fraction": 0.1,
                "events/collision_fraction": 0.02,
                "events/rollover_fraction": 0.0,
            },
        )
        return SimpleNamespace(
            evaluation=SimpleNamespace(
                return_=14.25,
                completed_laps=3,
                steps=57,
                distance_m=87.5,
                termination_reason="time_limit",
                rollout_path=tmp_path / "replay",
            ),
            checkpoint_path=tmp_path / "ppo" / "parameters.msgpack",
        )

    monkeypatch.setattr(ppo_module, "train_ppo", fake_train)
    ppo_module.main(
        [
            "--updates",
            "1",
            "--track",
            "repaired_terrain",
            "--reset-reference-fraction-start",
            "0.1",
            "--reset-reference-fraction-span",
            "0.6",
            "--reset-lateral-offset-fraction-range",
            "-0.25",
            "0.30",
            "--reset-heading-error-range",
            "-0.12",
            "0.18",
            "--checkpoint-every",
            "7",
            "--maximum-target-speed",
            "3.0",
            "--reward-preset",
            "laptime",
            "--value-coefficient",
            "0.2",
            "--max-grad-norm",
            "0.75",
            "--checkpoint",
            str(tmp_path / "ppo"),
            "--replay-root",
            str(tmp_path / "replays"),
        ]
    )

    assert captured["config"].checkpoint_interval == 7
    assert captured["config"].value_coefficient == 0.2
    assert captured["config"].max_grad_norm == 0.75
    assert captured["env"].vehicle.maximum_target_speed == 3.0
    assert captured["env"].reward == RewardConfig.lap_time_focused()
    assert captured["env"].reset == ResetConfig(
        mode="road_randomized",
        reference_fraction_start=0.1,
        reference_fraction_span=0.6,
        lateral_offset_fraction_range=(-0.25, 0.30),
        heading_error_range=(-0.12, 0.18),
    )
    assert captured["evaluation_env"].track == captured["env"].track
    assert captured["evaluation_env"].reward == captured["env"].reward
    assert captured["evaluation_env"].reset == ResetConfig(
        mode="authored",
        authored_spawn_index=0,
    )
    assert captured["evaluation_env"].vehicle.spawn_xy_noise == 0.0
    assert captured["evaluation_env"].vehicle.spawn_yaw_noise == 0.0
    output = capsys.readouterr().out
    assert "eval_return=12.500 eval_laps=2" in output
    assert "eval_steps=42 eval_distance=-3.250m eval_reason=offroad" in output
    assert "action_mean=(-0.125,0.625)" in output
    assert "events=(offroad=0.100,collision=0.020,rollover=0.000)" in output
    assert (
        "PPO complete: return=14.250, laps=3, steps=57, "
        "distance=87.500m, reason=time_limit" in output
    )


def test_main_preserves_default_reward_preset(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(ppo_module, "make", lambda config: config)

    def fake_train(env, config, **kwargs):
        del config
        captured["env"] = env
        captured["evaluation_env"] = kwargs["evaluation_env"]
        return SimpleNamespace(
            evaluation=SimpleNamespace(
                return_=0.0,
                completed_laps=0,
                steps=1,
                distance_m=0.0,
                termination_reason="time_limit",
                rollout_path=None,
            ),
            checkpoint_path=tmp_path / "ppo" / "parameters.msgpack",
        )

    monkeypatch.setattr(ppo_module, "train_ppo", fake_train)
    ppo_module.main(
        [
            "--updates",
            "1",
            "--checkpoint",
            str(tmp_path / "ppo"),
            "--replay-root",
            str(tmp_path / "replays"),
        ]
    )

    assert captured["env"].reward == RewardConfig()
    assert captured["evaluation_env"].reward == RewardConfig()
