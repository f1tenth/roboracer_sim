"""A persistent JAX compilation cache for the command-line tools.

The first launch of a tool compiles the physics and saves the programs to
disk; later launches with the same track, settings, JAX version, and device
load them instead of compiling again. Each machine keeps its own cache.

``ROBORACER_SIM_JAX_CACHE`` sets the folder (default
``~/.cache/roboracer_sim/jax``), or ``off`` disables it. JAX's own
``JAX_COMPILATION_CACHE_DIR``, when set, is left in charge.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DIR = Path("~/.cache/roboracer_sim/jax")


def cache_dir() -> Path | None:
    """The folder the cache uses, or None when it is turned off."""
    setting = os.environ.get("ROBORACER_SIM_JAX_CACHE", "").strip()
    if setting.lower() in {"off", "0", "false", "no", "none"}:
        return None
    return Path(setting or DEFAULT_DIR).expanduser()


def enable_compilation_cache() -> Path | None:
    """Turn the cache on for this process; returns its folder, or None."""
    import jax

    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        return Path(os.environ["JAX_COMPILATION_CACHE_DIR"])
    folder = cache_dir()
    if folder is None:
        return None
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None  # an unwritable home: run without the cache
    jax.config.update("jax_compilation_cache_dir", str(folder))
    # Save every program that takes noticeable time to compile, not only
    # those over JAX's 1 s default: startup is many medium-sized programs.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return folder
