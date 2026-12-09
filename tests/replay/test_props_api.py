"""The viewer's prop endpoints: the library, the meshes, and each map's placements."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("fastapi")

from roboracer_sim.props import load_placements  # noqa: E402
from roboracer_sim.replay.server import create_app  # noqa: E402


def _call(app: Any, method: str, path: str, body: Any = None) -> httpx.Response:
    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.request(method, path, json=body)

    return asyncio.run(request())


def test_library_and_meshes_are_served(tmp_path: Path) -> None:
    app = create_app(tmp_path)
    catalog = _call(app, "GET", "/api/props/catalog").json()
    assert len(catalog["props"]) == 20 and catalog["live_apply"] is False
    mesh = _call(app, "GET", "/api/props/assets/cone.glb")
    assert mesh.status_code == 200 and mesh.content[:4] == b"glTF"
    assert mesh.headers["content-type"] == "model/gltf-binary"
    picture = _call(app, "GET", "/api/props/assets/cone.png")
    assert picture.status_code == 200 and picture.headers["content-type"] == "image/png"
    assert _call(app, "GET", "/api/props/assets/cone.txt").status_code == 404
    assert _call(app, "GET", "/api/props/assets/rocket.glb").status_code == 404
    assert _call(app, "GET", "/api/props/assets/..%2Fcatalog.py").status_code == 404


def test_read_only_server_shows_but_never_saves_props(tmp_path: Path) -> None:
    app = create_app(tmp_path)
    shown = _call(app, "GET", "/api/tracks/flat_debug/props").json()
    assert shown["props"] == [] and shown["editable"] is False
    # Every spawn is a spot props keep clear of.
    assert shown["keep_clear"] and all(spot["radius"] > 0.3 for spot in shown["keep_clear"])
    body = {"props": [{"type": "cone", "x": 0, "y": 0}]}
    assert _call(app, "PUT", "/api/tracks/flat_debug/props", body).status_code == 403
    assert load_placements("flat_debug") == ()


def test_local_server_saves_props_for_any_map(tmp_path: Path) -> None:
    applied: list[str] = []
    app = create_app(
        tmp_path,
        allow_imports=True,
        on_props_applied=lambda track: applied.append(track) or {"status": "rebuilding"},
    )
    body = {"props": [{"type": "tyre_red_3", "x": 1.5, "y": -2, "yaw": 0.5, "scale": 1.5}]}
    saved = _call(app, "PUT", "/api/tracks/flat_debug/props", body)
    assert saved.status_code == 200
    assert saved.json()["props"] == [
        {"type": "tyre_red_3", "x": 1.5, "y": -2.0, "yaw": 0.5, "scale": 1.5}
    ]
    assert [p.type for p in load_placements("flat_debug")] == ["tyre_red_3"]
    shown = _call(app, "GET", "/api/tracks/flat_debug/props").json()
    assert shown["editable"] is True and len(shown["props"]) == 1
    bad = {"props": [{"type": "tyre_red_3", "x": 0, "y": 0, "scale": 99}]}
    assert _call(app, "PUT", "/api/tracks/flat_debug/props", bad).status_code == 422
    assert _call(app, "PUT", "/api/tracks/..%2Fx/props", body).status_code in (404, 422)
    assert _call(app, "GET", "/api/props/catalog").json()["live_apply"] is True
    assert _call(app, "POST", "/api/tracks/flat_debug/props/apply").json() == {
        "status": "rebuilding"
    }
    assert applied == ["flat_debug"]
    # Without a live sim there is nothing to rebuild.
    plain = create_app(tmp_path, allow_imports=True)
    assert _call(plain, "POST", "/api/tracks/flat_debug/props/apply").status_code == 409


def test_props_on_the_start_grid_are_refused(tmp_path: Path) -> None:
    from roboracer_sim.tracks import load_track

    app = create_app(tmp_path, allow_imports=True)
    x, y = load_track("flat_debug", props=False).spawns[0].position[:2]
    on_grid = {"props": [{"type": "cone", "x": float(x) + 0.1, "y": float(y)}]}
    refused = _call(app, "PUT", "/api/tracks/flat_debug/props", on_grid)
    assert refused.status_code == 422 and "start" in refused.json()["detail"]
    assert load_placements("flat_debug") == ()
    clear = {"props": [{"type": "cone", "x": float(x) + 1.0, "y": float(y)}]}
    assert _call(app, "PUT", "/api/tracks/flat_debug/props", clear).status_code == 200
