from __future__ import annotations

import numpy as np
import pytest

from roboracer_sim import EnvConfig, EpisodeConfig, VehicleConfig, make
from roboracer_sim.replay import RolloutStore
from roboracer_sim.training.ppo import PPOConfig, train_ppo
from roboracer_sim.training.sac import SACConfig, train_sac


@pytest.mark.slow
@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_real_mjx_update_checkpoint_evaluation_and_replay(algorithm: str, tmp_path) -> None:
    env = make(
        EnvConfig(
            vehicle=VehicleConfig(control_decimation=1, settling_steps=0),
            episode=EpisodeConfig(duration_seconds=0.02),
        )
    )
    if algorithm == "ppo":
        result = train_ppo(
            env,
            PPOConfig(
                num_envs=1,
                rollout_steps=1,
                total_updates=1,
                update_epochs=1,
                num_minibatches=1,
                hidden_sizes=(8,),
                evaluation_steps=1,
            ),
            checkpoint_path=tmp_path / "ppo",
            replay_root=tmp_path / "replays",
        )
    else:
        result = train_sac(
            env,
            SACConfig(
                num_envs=1,
                total_environment_steps=1,
                warmup_transitions=0,
                replay_capacity=1,
                batch_size=1,
                hidden_sizes=(8,),
                evaluation_steps=1,
            ),
            checkpoint_path=tmp_path / "sac",
            replay_root=tmp_path / "replays",
        )
    assert result.checkpoint_path is not None and result.checkpoint_path.is_file()
    assert result.evaluation.steps == 1
    assert result.evaluation.rollout_path is not None
    run = RolloutStore(tmp_path / "replays").latest()
    assert run is not None
    assert run.manifest.frame_count == 2
    assert run.summary.duration_seconds == pytest.approx(env.control_timestep)
    assert run.summary.last_lap_time is None
    assert run.summary.best_lap_time is None
    assets = {asset.path for asset in run.manifest.assets}
    assert {
        "track/terrain.glb",
        "track/albedo.png",
        "track/metadata.json",
        "vehicle/vehicle.glb",
    } <= assets
    assert run.manifest.config["surface_names"] == [
        surface.name for surface in env.track_spec.surfaces
    ]
    assert run.manifest.config["viewer"]["track_asset"] == "track/terrain.glb"
    assert run.manifest.config["viewer"]["vehicle_asset"] == "vehicle/vehicle.glb"
    chunk = RolloutStore(tmp_path / "replays").load_chunk(run.manifest.run_id, 0)
    assert chunk["steering_angles"].shape == (2, 2)
    assert chunk["suspension_displacements"].shape == (2, 4)
    assert chunk["wheel_angles"].shape == (2, 4)
    assert np.isfinite(chunk["steering_angles"]).all()
    assert np.isfinite(chunk["suspension_displacements"]).all()
    assert np.isfinite(chunk["wheel_angles"]).all()
