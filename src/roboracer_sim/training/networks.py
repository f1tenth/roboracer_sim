"""Small Flax networks used by the reference training programs."""

from __future__ import annotations

from collections.abc import Sequence

import flax.linen as nn
import jax.numpy as jnp

from .distributions import bounded_log_std


class MLP(nn.Module):
    """A compact fully-connected feature encoder."""

    hidden_sizes: Sequence[int] = (128, 128)
    activate_final: bool = True

    @nn.compact
    def __call__(self, inputs: jnp.ndarray) -> jnp.ndarray:
        value = inputs
        kernel_init = nn.initializers.orthogonal(jnp.sqrt(2.0))
        for width in self.hidden_sizes:
            value = nn.Dense(width, kernel_init=kernel_init)(value)
            value = nn.tanh(value)
        return value


class PPOActorCritic(nn.Module):
    """Bounded-Gaussian actor and scalar critic.

    Separate trunks are the default because racing policy features (for
    example upcoming curvature) and value features (for example remaining
    episode risk) need not share a representation.  The shared-trunk option is
    retained for small smoke tests and backwards-compatible experiments.
    """

    action_size: int = 2
    hidden_sizes: Sequence[int] = (128, 128)
    separate_trunks: bool = True
    initial_log_std: float = -0.5

    @nn.compact
    def __call__(
        self, observations: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        actor_features = MLP(self.hidden_sizes, name="actor_trunk")(observations)
        critic_features = (
            MLP(self.hidden_sizes, name="critic_trunk")(observations)
            if self.separate_trunks
            else actor_features
        )
        mean = nn.Dense(
            self.action_size,
            kernel_init=nn.initializers.orthogonal(0.01),
            bias_init=nn.initializers.zeros_init(),
            name="actor_mean",
        )(actor_features)
        log_std = self.param(
            "log_std",
            nn.initializers.constant(self.initial_log_std),
            (self.action_size,),
        )
        log_std = jnp.broadcast_to(bounded_log_std(log_std), mean.shape)
        value = nn.Dense(
            1,
            kernel_init=nn.initializers.orthogonal(1.0),
            bias_init=nn.initializers.zeros_init(),
            name="critic_value",
        )(critic_features)
        return mean, log_std, jnp.squeeze(value, axis=-1)


class SACActor(nn.Module):
    """State-conditioned tanh-Gaussian actor."""

    action_size: int = 2
    hidden_sizes: Sequence[int] = (256, 256)

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        features = MLP(self.hidden_sizes)(observations)
        mean = nn.Dense(
            self.action_size,
            kernel_init=nn.initializers.orthogonal(0.01),
        )(features)
        log_std = nn.Dense(
            self.action_size,
            kernel_init=nn.initializers.orthogonal(0.01),
        )(features)
        return mean, bounded_log_std(log_std)


class SACCritic(nn.Module):
    """One scalar Q function; SAC instantiates this module twice."""

    hidden_sizes: Sequence[int] = (256, 256)

    @nn.compact
    def __call__(self, observations: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        features = MLP(self.hidden_sizes)(jnp.concatenate((observations, actions), axis=-1))
        value = nn.Dense(
            1,
            kernel_init=nn.initializers.orthogonal(1.0),
            bias_init=nn.initializers.zeros_init(),
        )(features)
        return jnp.squeeze(value, axis=-1)


class VisionEncoder(nn.Module):
    """Minimal NHWC encoder for Warp RGB, depth, or RGB-D inference smoke tests."""

    feature_size: int = 128

    @nn.compact
    def __call__(self, image: jnp.ndarray, proprioception: jnp.ndarray) -> jnp.ndarray:
        value = image.astype(jnp.float32)
        if jnp.issubdtype(image.dtype, jnp.integer):
            value = value / 255.0
        for channels in (16, 32, 64):
            value = nn.Conv(channels, (5, 5), strides=(2, 2), padding="SAME")(value)
            value = nn.relu(value)
        value = value.reshape((value.shape[0], -1))
        value = jnp.concatenate((value, proprioception.astype(jnp.float32)), axis=-1)
        value = nn.Dense(self.feature_size)(value)
        return nn.tanh(value)


class VisionPolicy(nn.Module):
    """Encoder plus bounded two-control inference head (training intentionally omitted)."""

    action_size: int = 2
    feature_size: int = 128

    @nn.compact
    def __call__(self, image: jnp.ndarray, proprioception: jnp.ndarray) -> jnp.ndarray:
        features = VisionEncoder(self.feature_size)(image, proprioception)
        return jnp.tanh(nn.Dense(self.action_size)(features))


__all__ = ["MLP", "PPOActorCritic", "SACActor", "SACCritic", "VisionEncoder", "VisionPolicy"]
