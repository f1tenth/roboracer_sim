from __future__ import annotations

import os
import tempfile

import pytest


def pytest_configure(config: pytest.Config) -> None:
    # Set before collection: some tests are parametrized over `list_tracks()`.
    os.environ["ROBORACER_SIM_USER_TRACK_DIR"] = tempfile.mkdtemp(prefix="user_tracks_")
    os.environ["ROBORACER_SIM_PROPS_DIR"] = tempfile.mkdtemp(prefix="user_props_")
    os.environ.setdefault("ROBORACER_SIM_JAX_CACHE", "off")  # tests compile fresh


@pytest.fixture(autouse=True)
def _isolated_user_tracks(tmp_path_factory: pytest.TempPathFactory, monkeypatch) -> None:
    """Keep custom maps in the developer's home folder out of every test."""

    monkeypatch.setenv(
        "ROBORACER_SIM_USER_TRACK_DIR", str(tmp_path_factory.mktemp("user_tracks"))
    )
    # Props placed on maps in the developer's home folder stay out too.
    monkeypatch.setenv("ROBORACER_SIM_PROPS_DIR", str(tmp_path_factory.mktemp("user_props")))


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_programs():
    """Free each test file's compiled JAX programs when it finishes.

    Every compiled program keeps memory mappings; one process running the
    whole suite would otherwise approach the kernel's per-process limit
    (``vm.max_map_count``, 65530 by default), at which XLA aborts mid-compile.
    """

    yield
    import sys

    if "jax" in sys.modules:
        import gc

        sys.modules["jax"].clear_caches()
        gc.collect()
