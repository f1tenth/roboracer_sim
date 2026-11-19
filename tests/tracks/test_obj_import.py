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


def write_hallway_objs(folder: Path) -> tuple[Path, Path]:
    """Z-up floor and walls exported separately, in one frame: a 1.4 m wide
    corridor ring around a closed 8 x 4 m room. The floor uses coarse 0.5 m
    triangles, like CAD or floor-plan exports."""

    xs, ys = np.arange(0.0, 11.01, 0.5), np.arange(0.0, 7.01, 0.5)
    xx, yy = np.meshgrid(xs, ys)
    rows, columns = xx.shape
    index = np.arange(rows * columns).reshape(rows, columns) + 1
    a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
    c, d = index[1:, :-1].ravel(), index[1:, 1:].ravel()
    floor = [f"v {x:.3f} {y:.3f} 0.0" for x, y in zip(xx.ravel(), yy.ravel(), strict=True)]
    floor += [f"f {p} {q} {s}" for p, q, s in zip(a, d, b, strict=True)]
    floor += [f"f {p} {q} {s}" for p, q, s in zip(a, c, d, strict=True)]
    walls: list[str] = []

    def rectangle(x0: float, y0: float, x1: float, y1: float) -> None:
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1], strict=True):
            base = sum(1 for line in walls if line.startswith("v ")) + 1
            walls.extend(
                [f"v {ax} {ay} 0.0", f"v {bx} {by} 0.0", f"v {bx} {by} 1.0", f"v {ax} {ay} 1.0"]
            )
            walls.extend([f"f {base} {base + 1} {base + 2}", f"f {base} {base + 2} {base + 3}"])

    rectangle(0.2, 0.2, 10.8, 6.8)  # outer walls
    rectangle(1.6, 1.6, 9.4, 5.4)  # the room in the middle
    floor_path, walls_path = folder / "floor.obj", folder / "walls.obj"
    floor_path.write_text("\n".join(floor) + "\n", encoding="utf-8")
    walls_path.write_text("\n".join(walls) + "\n", encoding="utf-8")
    return floor_path, walls_path


def test_floor_and_walls_files_stitch_into_a_hallway_map(tmp_path: Path) -> None:
    floor, walls = write_hallway_objs(tmp_path)
    result = import_obj_map([floor, walls], name="hall", up="z")
    assert result.route_mode == "corridor"
    # The corridor's centre line runs about 0.9 m inside the outer walls.
    assert result.lap_length == pytest.approx(2 * (9.2 + 5.2), rel=0.12)

    track = load_track("hall")
    points = np.asarray(track.reference_line.points)
    # Walls are solid: raised in the physics heightfield and never on-track.
    for x, y in ((0.2, 3.5), (5.5, 1.6), (9.4, 3.0)):
        assert track.sample_height(np.array([[x, y]]))[0] > 0.3
    distance_to_walls = np.minimum.reduce(
        [
            np.abs(points[:, 0] - 0.2),
            np.abs(points[:, 0] - 10.8),
            np.abs(points[:, 1] - 0.2),
            np.abs(points[:, 1] - 6.8),
            np.where(
                (points[:, 1] > 1.6) & (points[:, 1] < 5.4),
                np.minimum(np.abs(points[:, 0] - 1.6), np.abs(points[:, 0] - 9.4)),
                np.inf,
            ),
            np.where(
                (points[:, 0] > 1.6) & (points[:, 0] < 9.4),
                np.minimum(np.abs(points[:, 1] - 1.6), np.abs(points[:, 1] - 5.4)),
                np.inf,
            ),
        ]
    )
    assert distance_to_walls.min() > 0.3


def test_floor_alone_with_coarse_triangles_is_fully_scanned(tmp_path: Path) -> None:
    floor, _ = write_hallway_objs(tmp_path)
    result = import_obj_map(floor, name="open_floor", up="z")
    assert result.route_mode == "drivable"
    assert result.lap_length > 20.0


def test_viewer_upload_of_several_meshes_is_split_into_parts(tmp_path: Path) -> None:
    from roboracer_sim.replay.imports import split_parts

    floor, walls = write_hallway_objs(tmp_path)
    upload = tmp_path / "upload.obj"
    upload.write_bytes(
        b"# roboracer-part floor.obj\n"
        + floor.read_bytes()
        + b"\n# roboracer-part ../walls.obj\n"
        + walls.read_bytes()
    )
    parts = split_parts(upload)
    assert [part.name for part in parts] == ["00_floor.obj", "01_walls.obj"]
    assert all(part.parent == tmp_path / "upload" for part in parts)
    assert parts[1].read_text().strip() == walls.read_text().strip()
    assert split_parts(floor) == [floor]


def write_red_floor_splat(path: Path, *, z: float = 0.12) -> Path:
    """A 3DGS PLY of red splats on the floor, 12 cm above the mesh floor."""

    xs, ys = np.meshgrid(np.arange(0.3, 10.7, 0.08), np.arange(0.3, 6.7, 0.08))
    count = xs.size
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    names += [f"scale_{k}" for k in range(3)] + [f"rot_{k}" for k in range(4)]
    data = np.zeros((count, len(names)), dtype="<f4")
    data[:, 0], data[:, 1], data[:, 2] = xs.ravel(), ys.ravel(), z
    data[:, 3:6] = (1.5, -1.7, -1.7)  # spherical-harmonic DC of a strong red
    data[:, 6] = 6.0  # opacity logit: fully opaque
    data[:, 7:10] = np.log(0.04)
    data[:, 10] = 1.0  # identity rotation
    header = "ply\nformat binary_little_endian 1.0\n"
    header += f"element vertex {count}\n" + "".join(f"property float {n}\n" for n in names)
    path.write_bytes((header + "end_header\n").encode() + data.tobytes())
    return path


def test_splat_colours_stitched_meshes(tmp_path: Path) -> None:
    from PIL import Image

    floor, walls = write_hallway_objs(tmp_path)
    splat = write_red_floor_splat(tmp_path / "capture.ply")
    import_obj_map([floor, walls], name="red_hall", up="z", colour_from=splat)
    with Image.open(user_track_dir() / "red_hall" / "albedo.png") as texture:
        pixels = np.asarray(texture.convert("RGB"), dtype=float)
    centre = pixels[pixels.shape[0] // 2 - 40 : pixels.shape[0] // 2 + 40, 40:200]
    red, green = centre[..., 0].mean(), centre[..., 1].mean()
    assert red > 1.5 * green


def test_erasing_flattens_a_custom_map_and_records_a_preview(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from roboracer_sim.replay.server import create_app

    floor, walls = write_hallway_objs(tmp_path)
    import_obj_map([floor, walls], name="hall", up="z", output_root=tmp_path / "maps")
    bundle = tmp_path / "maps" / "hall"
    assert load_track(bundle).sample_height(np.array([[5.5, 1.6]]))[0] > 0.3

    client = TestClient(
        create_app(tmp_path / "rollouts", allow_imports=True, track_root=tmp_path / "maps")
    )
    response = client.post("/api/maps/hall/erase", json={"circles": [[5.5, 1.6, 0.4]]})
    assert response.status_code == 200, response.text
    assert response.json()["cells"] > 0
    edited = load_track(bundle)  # hashes were rewritten, so it still verifies
    assert abs(edited.sample_height(np.array([[5.5, 1.6]]))[0]) < 0.05
    runs = client.get("/api/runs").json()["runs"]
    assert response.json()["run_id"] in [run["run_id"] for run in runs]

    assert client.post("/api/maps/nope/erase", json={"circles": [[0, 0, 1]]}).status_code == 404
    bad = client.post("/api/maps/hall/erase", json={"circles": [[0, 0, -1]]})
    assert bad.status_code == 422


def test_exported_map_with_edits_and_splat_view_restores(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from roboracer_sim.replay.server import create_app
    from roboracer_sim.tracks.bundle_archive import export_map, restore_map

    floor, walls = write_hallway_objs(tmp_path)
    splat = write_red_floor_splat(tmp_path / "capture.ply")
    maps = tmp_path / "maps"
    import_obj_map([floor, walls], name="hall", up="z", colour_from=splat, output_root=maps)
    assert "splat" in load_track(maps / "hall").browser_assets  # photorealistic 3-D view

    client = TestClient(create_app(tmp_path / "rollouts", allow_imports=True, track_root=maps))
    erase = client.post("/api/maps/hall/erase", json={"circles": [[5.5, 1.6, 0.4]]})
    assert erase.status_code == 200
    exported = client.get("/api/maps/hall/export")
    assert exported.status_code == 200
    assert exported.headers["content-type"] == "application/zip"

    restored = client.post(
        "/api/maps/restore", params={"name": "hall copy"}, content=exported.content
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["track_id"] == "hall_copy"
    copy = load_track(maps / "hall_copy")
    assert copy.track_id == "hall_copy"
    assert abs(copy.sample_height(np.array([[5.5, 1.6]]))[0]) < 0.05  # the edit came along
    assert "splat" in copy.browser_assets
    runs = client.get("/api/runs").json()["runs"]
    assert restored.json()["run_id"] in [run["run_id"] for run in runs]

    assert client.post("/api/maps/restore", content=b"not a zip").status_code == 422
    with pytest.raises(FileExistsError):
        restore_map(export_map(maps / "hall"), name="hall_copy", output_root=maps)
