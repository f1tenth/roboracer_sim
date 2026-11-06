from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.replay.paths import list_paths, load_path, path_name, save_path

SQUARE = [[0, 0, 0], [4, 0, 0.5], [4, 3, 0], [0, 3, 0]]


def test_save_list_and_load_round_trip(tmp_path: Path) -> None:
    summary = save_path(tmp_path, "pump_track", "My Fast Line", SQUARE, kind="raceline")
    assert summary["name"] == "my_fast_line"
    assert summary["waypoints"] == 4
    assert summary["length_m"] == pytest.approx(14.0)
    assert load_path(tmp_path, "pump_track", "my_fast_line") == [
        [float(v) for v in p] for p in SQUARE
    ]
    assert [item["name"] for item in list_paths(tmp_path, "pump_track")] == ["my_fast_line"]
    # The CSV is the x,y column format `roboracer-add-map --route` reads.
    table = np.loadtxt(
        tmp_path / "pump_track" / "my_fast_line.csv", delimiter=",", comments="#"
    )
    assert table.shape == (4, 3)


def test_save_validates_and_refuses_silent_overwrite(tmp_path: Path) -> None:
    save_path(tmp_path, "oval", "line", SQUARE)
    with pytest.raises(FileExistsError):
        save_path(tmp_path, "oval", "line", SQUARE)
    assert save_path(tmp_path, "oval", "line", SQUARE[:3], overwrite=True)["waypoints"] == 3
    for bad in ([[0, 0]], [[0, 0, 0], [1, "x", 0], [2, 2, 2]], [[0, 0, float("nan")]] * 3):
        with pytest.raises((ValueError, TypeError)):
            save_path(tmp_path, "oval", "bad", bad)
    with pytest.raises(ValueError):
        save_path(tmp_path, "../escape", "line", SQUARE)
    with pytest.raises(ValueError):
        save_path(tmp_path, "oval", "line", SQUARE, kind="spline")
    with pytest.raises(ValueError):
        path_name("  ---  ")


def test_path_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from roboracer_sim.replay.server import create_app

    local = TestClient(
        create_app(tmp_path / "runs", allow_imports=True, path_root=tmp_path / "paths")
    )
    saved = local.post(
        "/api/tracks/oval/paths",
        json={"name": "Line A", "kind": "centerline", "points": SQUARE},
    )
    assert saved.status_code == 200 and saved.json()["kind"] == "centerline"
    assert (
        local.post(
            "/api/tracks/oval/paths", json={"name": "Line A", "points": SQUARE}
        ).status_code
        == 409
    )
    assert local.get("/api/tracks/oval/paths").json()["paths"][0]["name"] == "line_a"
    assert len(local.get("/api/tracks/oval/paths/line_a").json()["points"]) == 4
    assert local.get("/api/tracks/oval/paths/missing").status_code == 404

    read_only = TestClient(create_app(tmp_path / "runs", path_root=tmp_path / "paths"))
    assert (
        read_only.post(
            "/api/tracks/oval/paths", json={"name": "b", "points": SQUARE}
        ).status_code
        == 403
    )
    assert read_only.get("/api/tracks/oval/paths").status_code == 200


def test_checkpoints_saved_with_a_path_move_the_lap_checkpoints(tmp_path):
    from roboracer_sim.replay.paths import load_checkpoints
    from roboracer_sim.tracks import load_track
    from roboracer_sim.tracks.loader import with_checkpoints

    square = [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]]
    summary = save_path(tmp_path, "flat_debug", "cp", square, checkpoints=[0.6, 0.2, 0.6])
    assert summary["checkpoints"] == [0.2, 0.6]
    assert load_checkpoints(tmp_path, "flat_debug", "cp") == [0.2, 0.6]
    save_path(tmp_path, "flat_debug", "plain", square)
    assert load_checkpoints(tmp_path, "flat_debug", "plain") is None
    with pytest.raises(ValueError):
        save_path(tmp_path, "flat_debug", "bad", square, checkpoints=[0.0])

    track = with_checkpoints(load_track("flat_debug"), [0.2, 0.6])
    assert [gate.reference_fraction for gate in track.checkpoints] == [0.2, 0.6]
    assert track.content_hash != load_track("flat_debug").content_hash
