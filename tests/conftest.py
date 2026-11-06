from __future__ import annotations

import os
import tempfile

import pytest


def pytest_configure(config: pytest.Config) -> None:
    # Set before collection: some tests are parametrized over `list_tracks()`.
    os.environ["ROBORACER_SIM_USER_TRACK_DIR"] = tempfile.mkdtemp(prefix="user_tracks_")


@pytest.fixture(autouse=True)
def _isolated_user_tracks(tmp_path_factory: pytest.TempPathFactory, monkeypatch) -> None:
    """Keep custom maps in the developer's home folder out of every test."""

    monkeypatch.setenv(
        "ROBORACER_SIM_USER_TRACK_DIR", str(tmp_path_factory.mktemp("user_tracks"))
    )
