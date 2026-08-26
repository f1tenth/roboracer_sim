from __future__ import annotations

import pytest

from roboracer_sim import EnvConfig, ObservationConfig
from roboracer_sim.training.vision import run_vision_smoke

pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")


@pytest.mark.gpu
@pytest.mark.parametrize(("mode", "resolution"), [("rgb", 64), ("rgbd", 128)])
def test_native_warp_rollout_encoder_and_inference(mode: str, resolution: int) -> None:
    result = run_vision_smoke(
        EnvConfig(
            backend="warp",
            observation=ObservationConfig(
                mode=mode,
                width=resolution,
                height=resolution,
            ),
            warp_batch_size=2,
        ),
        steps=1,
    )
    assert result.observation_shapes["rgb"] == (2, resolution, resolution, 3)
    if mode == "rgbd":
        assert result.observation_shapes["depth"] == (2, resolution, resolution, 1)
    assert result.action_shape == (2, 2)
    assert result.finite_depth
