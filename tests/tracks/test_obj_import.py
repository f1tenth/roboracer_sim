from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.tracks import list_tracks, load_track
from roboracer_sim.tracks.obj_import import import_obj_map, track_id_from, user_track_dir


def write_ring_obj(path: Path, *, scale: float = 1.0) -> Path:
    """A Y-up coloured OBJ: a grey elliptical path through green ground."""

    spacing = 0.12
    xs = np.arange(0.0, 15.0, spacing)
    ys = np.arange(0.0, 19.0, spacing)
    xx, yy = np.meshgrid(xs, ys)
    radius = np.hypot((xx - 7.5) / 5.0, (yy - 9.5) / 7.0)
    ring = np.abs(radius - 1.0) * 6.0 < 0.7
    height = 0.15 * np.sin(xx / 2.0) * np.cos(yy / 3.0)
    colors = np.where(ring[..., None], (0.42, 0.44, 0.47), (0.35, 0.48, 0.22)).reshape(-1, 3)
    # Z-up (x, y, z) written as Y-up (x, z, -y), in file units.
    vertices = np.column_stack((xx.ravel(), height.ravel(), -yy.ravel())) / scale
    rows, columns = xx.shape
    index = np.arange(rows * columns).reshape(rows, columns) + 1
    a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
    c, d = index[1:, :-1].ravel(), index[1:, 1:].ravel()
    lines = [
        f"v {x:.4f} {y:.4f} {z:.4f} {r:.3f} {g:.3f} {bl:.3f}"
        for (x, y, z), (r, g, bl) in zip(vertices, colors, strict=True)
    ]
    lines += [f"f {p} {q} {s}" for p, q, s in zip(a, d, b, strict=True)]
    lines += [f"f {p} {q} {s}" for p, q, s in zip(a, c, d, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_track_ids_are_sanitized() -> None:
    assert track_id_from("My Pump-Track") == "my_pump_track"
    assert track_id_from("2026 scan") == "map_2026_scan"
    with pytest.raises(ValueError):
        track_id_from("---")


def test_obj_becomes_a_registered_map_with_preview(tmp_path: Path) -> None:
    from roboracer_sim.replay import RolloutStore
    from roboracer_sim.replay.preview import PREVIEW_POLICY, record_map_preview

    mesh = write_ring_obj(tmp_path / "ring.obj", scale=0.01)  # file in centimetres
    result = import_obj_map(mesh, name="Ring Park", units="cm")
    assert result.track_id == "ring_park"
    assert result.path.parent == user_track_dir()
    assert result.route_mode == "path-colour"
    # The ring's centre line: 2*pi*sqrt((5^2 + 7^2)/2) is about 38 m.
    assert result.lap_length == pytest.approx(37.7, rel=0.05)

    # Found by ID like any packaged map, with a sharper display texture.
    assert "ring_park" in list_tracks()
    track = load_track("ring_park")
    assert {"scanned", "custom"} <= set(track.metadata["tags"])
    assert "terrain_glb" not in track.browser_assets
    from PIL import Image

    with Image.open(result.path / "albedo.png") as texture:
        assert max(texture.size) > 2 * max(track.shape)

    with pytest.raises(FileExistsError):
        import_obj_map(mesh, name="Ring Park", units="cm")
    assert import_obj_map(mesh, name="Ring Park", units="cm", overwrite=True).track_id

    run_id = record_map_preview("ring_park", tmp_path / "rollouts")
    run = RolloutStore(tmp_path / "rollouts").get(run_id)
    assert run.manifest.track.id == "ring_park"
    assert run.manifest.policy["name"] == PREVIEW_POLICY
    assert run.summary.termination_reason == "map_preview"


def test_viewer_import_endpoint_converts_uploads(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from roboracer_sim.replay.server import create_app

    mesh = write_ring_obj(tmp_path / "ring.obj").read_bytes()
    closed = TestClient(create_app(tmp_path / "closed"))
    assert closed.get("/api/health").json()["imports"] is False
    assert (
        closed.post("/api/maps/import", params={"name": "x"}, content=mesh).status_code == 403
    )

    client = TestClient(
        create_app(tmp_path / "rollouts", allow_imports=True, track_root=tmp_path / "maps")
    )
    assert client.get("/api/health").json() == {
        "status": "ok",
        "read_only": False,
        "imports": True,
    }
    rejected = client.post("/api/maps/import", params={"name": "x"}, content=b"not a mesh")
    assert rejected.status_code == 422

    submitted = client.post("/api/maps/import", params={"name": "Yard Loop"}, content=mesh)
    assert submitted.status_code == 202
    job_id = submitted.json()["job_id"]
    deadline = time.monotonic() + 180
    while True:
        status = client.get(f"/api/maps/import/{job_id}").json()
        if status["state"] in {"done", "failed"} or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    assert status["state"] == "done", status
    assert status["track_id"] == "yard_loop"
    assert (tmp_path / "maps" / "yard_loop" / "manifest.toml").is_file()
    runs = client.get("/api/runs").json()["runs"]
    assert [(run["track"], run["policy"], run["run_id"]) for run in runs] == [
        ("yard_loop", "map-preview", status["run_id"])
    ]
    assert not list((tmp_path / "rollouts" / ".imports").iterdir())


def test_custom_map_library_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from roboracer_sim.replay.server import create_app

    mesh = write_ring_obj(tmp_path / "ring.obj")
    maps = tmp_path / "maps"
    first = import_obj_map(mesh, name="loop", output_root=maps)
    second = import_obj_map(mesh, name="loop", output_root=maps, unique=True)
    assert (first.track_id, second.track_id) == ("loop", "loop_2")

    client = TestClient(create_app(tmp_path / "rollouts", allow_imports=True, track_root=maps))
    listed = client.get("/api/maps").json()["maps"]
    assert {item["track_id"] for item in listed} == {"loop", "loop_2"}
    assert all(item["latest_run_id"] is None for item in listed)
    assert listed[0]["lap_length_m"] == pytest.approx(37.7, rel=0.05)

    run_id = client.post("/api/maps/loop/preview").json()["run_id"]
    by_id = {item["track_id"]: item for item in client.get("/api/maps").json()["maps"]}
    assert by_id["loop"]["latest_run_id"] == run_id
    assert client.post("/api/maps/missing/preview").status_code == 404
    assert client.post("/api/maps/..%2Fescape/preview").status_code == 404

    closed = TestClient(create_app(tmp_path / "rollouts"))
    assert closed.get("/api/maps").status_code == 403
