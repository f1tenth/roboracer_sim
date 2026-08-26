"""Validated public environment factory."""

from __future__ import annotations

from .config import EnvConfig


def make(config: EnvConfig | None = None):
    """Construct the one backend implied by a validated :class:`EnvConfig`.

    State observations select the pure MJX environment.  RGB, depth, and RGB-D
    observations select the native MuJoCo-Warp multiworld environment.
    """

    config = config or EnvConfig()
    if not isinstance(config, EnvConfig):
        raise TypeError("make(config) requires an EnvConfig instance")
    if config.resolved_backend == "mjx":
        from .envs.mjx import MjxRacingEnv

        return MjxRacingEnv(config)
    from .envs.warp import WarpVisionBatchEnv

    return WarpVisionBatchEnv(config)


__all__ = ["make"]
