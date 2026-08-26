from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np

from roboracer_sim.training.networks import VisionEncoder, VisionPolicy
from roboracer_sim.training.vision import prepare_vision_input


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
