from __future__ import annotations

import jax
import pytest

from roboracer_sim import EnvConfig, ObservationConfig
from roboracer_sim.training.vision import run_vision_smoke

wp = pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")


def _require_cuda() -> None:
    if wp.get_cuda_device_count() < 1 or not any(
        device.platform == "gpu" for device in jax.devices()
    ):
        pytest.skip("native Warp vision requires an NVIDIA CUDA device")


@pytest.mark.gpu
@pytest.mark.parametrize(("mode", "resolution"), [("rgb", 64), ("rgbd", 128)])
def test_native_warp_rollout_encoder_and_inference(mode: str, resolution: int) -> None:
    _require_cuda()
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
