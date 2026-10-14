from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from roboracer_sim import EnvConfig, ObservationConfig
from roboracer_sim.training import vision as vision_module
from roboracer_sim.training.networks import VisionEncoder, VisionPolicy
from roboracer_sim.training.vision import prepare_vision_input, run_vision_smoke


def test_rgbd_encoder_and_inference_shapes() -> None:
    observation = SimpleNamespace(
        rgb=np.full((4, 64, 64, 3), 127, dtype=np.uint8),
        depth=np.full((4, 64, 64, 1), 15.0, dtype=np.float32),
        proprioception=np.zeros((4, 15), dtype=np.float32),
    )
    image = prepare_vision_input(observation, depth_max=30.0)
    encoder = VisionEncoder(feature_size=32)
    encoder_variables = encoder.init(jax.random.PRNGKey(0), image, observation.proprioception)
    features = encoder.apply(encoder_variables, image, observation.proprioception)
    policy = VisionPolicy(feature_size=32)
    policy_variables = policy.init(jax.random.PRNGKey(1), image, observation.proprioception)
    actions = policy.apply(policy_variables, image, observation.proprioception)

    assert image.shape == (4, 64, 64, 4)
    assert features.shape == (4, 32)
    assert actions.shape == (4, 2)
    assert np.all(np.abs(np.asarray(actions)) <= 1.0)


def test_vision_smoke_uses_jax_boundary_and_device_actions(monkeypatch) -> None:
    observation = SimpleNamespace(
        rgb=None,
        depth=jnp.ones((2, 32, 32, 1), dtype=jnp.float32),
        proprioception=jnp.zeros((2, 15), dtype=jnp.float32),
    )
    observed_configs = []
    observed_actions = []

    class FakeEnv:
        def reset(self, key):
            assert isinstance(key, jax.Array)
            return observation, SimpleNamespace(previous_position=jnp.zeros((2, 3)))

        def step(self, key, state, action):
            assert isinstance(key, jax.Array)
            observed_actions.append(action)
            next_state = SimpleNamespace(
                previous_position=state.previous_position
                + jnp.asarray(((1.0, 0.0, 0.0), (2.0, 0.0, 0.0)))
            )
            return observation, next_state, None, None, None

    def fake_make(config):
        observed_configs.append(config)
        return FakeEnv()

    monkeypatch.setattr(vision_module, "make", fake_make)
    result = run_vision_smoke(
        EnvConfig(
            backend="warp",
            observation=ObservationConfig(
                mode="depth",
                width=32,
                height=32,
                array_backend="numpy",
            ),
            warp_batch_size=2,
        ),
        steps=2,
    )

    assert observed_configs[0].observation.array_backend == "jax"
    assert all(isinstance(action, jax.Array) for action in observed_actions)
    assert result.observation_shapes["depth"] == (2, 32, 32, 1)
    assert result.finite_depth
    assert result.worlds_changed_independently
