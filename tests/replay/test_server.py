from __future__ import annotations

import asyncio
import re
import zipfile
from io import BytesIO

import httpx
import numpy as np
import pytest

pytest.importorskip("fastapi")

from roboracer_sim.replay import RolloutStore, RolloutWriter  # noqa: E402
from roboracer_sim.replay.server import DEFAULT_HOST, create_app  # noqa: E402


class ASGIClient:
    """Synchronous test facade backed by httpx's non-threaded async transport."""

    def __init__(self, app):
        self.app = app

    def get(self, path: str) -> httpx.Response:
        async def request() -> httpx.Response:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                return await client.get(path)

        return asyncio.run(request())


def make_run(root, run_id="api-run", track_id="debug_oval"):
    writer = RolloutWriter(
        root,
        track_id=track_id,
        timestep=0.05,
        run_id=run_id,
        chunk_size=2,
        config={"viewer": {"reference_line": [[0, 0, 0], [1, 0, 0]]}},
    )
    asset = root / f"{run_id}.glb"
    asset.parent.mkdir(parents=True, exist_ok=True)
    asset.write_bytes(b"glTF")
    writer.add_asset(asset, "track/scene.glb")
    for index in range(3):
        writer.append(
            position=np.asarray([index, 0, 0], dtype=np.float32),
            orientation=np.asarray([1, 0, 0, 0], dtype=np.float32),
            reward=np.asarray(float("nan") if index == 1 else 1.0, dtype=np.float32),
            action=np.asarray([0.0, 1.0], dtype=np.float32),
        )
    return writer.finalize()


def test_discovery_metadata_chunk_and_asset_endpoints(tmp_path):
    make_run(tmp_path)
    client = ASGIClient(create_app(store=RolloutStore(tmp_path)))

    assert client.get("/api/health").json() == {"status": "ok", "read_only": True}
    listing = client.get("/api/runs").json()
    assert listing["total"] == 1
    assert listing["runs"][0]["run_id"] == "api-run"
    assert client.get("/api/runs/latest").json()["run_id"] == "api-run"
    assert client.get("/api/runs/latest?track_id=missing").status_code == 404
    assert client.get("/api/tracks").json()["tracks"][0]["id"] == "debug_oval"

    manifest = client.get("/api/runs/api-run/manifest").json()
    assert manifest["frame_count"] == 3
    assert client.get("/api/runs/api-run/summary").json()["termination_reason"] == "completed"
    chunks = client.get("/api/runs/api-run/chunks").json()["chunks"]
    assert [chunk["count"] for chunk in chunks] == [2, 1]

    json_chunk = client.get("/api/runs/api-run/chunks/0")
    assert json_chunk.status_code == 200
    assert json_chunk.json()["fields"]["reward"] == [1.0, None]
    assert "immutable" in json_chunk.headers["cache-control"]

    npz_chunk = client.get("/api/runs/api-run/chunks/0?encoding=npz")
    assert npz_chunk.status_code == 200
    with np.load(BytesIO(npz_chunk.content), allow_pickle=False) as archive:
        assert archive["position"].shape == (2, 3)

    asset = client.get("/api/runs/api-run/assets/track/scene.glb")
    assert asset.content == b"glTF"
    assert client.get("/api/runs/api-run/assets/not-there.glb").status_code == 404


def test_download_is_self_contained_zip_and_static_app_is_served(tmp_path):
    make_run(tmp_path)
    client = ASGIClient(create_app(root=tmp_path))
    response = client.get("/api/runs/api-run/download")
    assert response.status_code == 200
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {
            "manifest.json",
            "summary.json",
            "chunks/frames-000000.npz",
            "chunks/frames-000001.npz",
            "assets/track/scene.glb",
        }
    index = client.get("/")
    assert index.status_code == 200
    assert "RoboRacer Replay" in index.text
    built_assets = re.findall(r'(?:src|href)="(/static/assets/[^"]+)"', index.text)
    # The locale-safe bootstrap dynamically imports the heavier application,
    # so Vite needs only one direct hashed entry in index.html.
    assert built_assets
    for asset_url in built_assets:
        assert client.get(asset_url).status_code == 200
    assert "cdn.jsdelivr.net" not in index.text


def test_invalid_and_missing_resources_are_not_disclosed(tmp_path):
    make_run(tmp_path)
    client = ASGIClient(create_app(root=tmp_path))
    assert client.get("/api/runs/not-present/manifest").status_code == 404
    assert client.get("/api/runs/api-run/chunks/99").status_code == 404
    assert client.get("/api/runs/api-run/chunks/0?encoding=pickle").status_code == 400
    assert client.get("/api/runs/%2E%2E/manifest").status_code in {404, 422}
    assert client.get("/static/%2E%2E/manifest.json").status_code == 404


def test_server_defaults_to_loopback_only():
    assert DEFAULT_HOST == "127.0.0.1"
