"""Local-only FastAPI server for completed RoboRacer rollouts."""

from __future__ import annotations

import argparse
import math
import mimetypes
import os
import zipfile
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from .schema import ReplaySchemaError
from .store import ReplayStoreError, RolloutStore

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
STATIC_DIR = Path(__file__).with_name("static")


class ViewerDependencyError(RuntimeError):
    """Raised when optional local-viewer dependencies are not installed."""


def _require_fastapi() -> dict[str, Any]:
    try:
        from fastapi import FastAPI, HTTPException, Query
        from fastapi.responses import JSONResponse, StreamingResponse
    except ImportError as exc:  # pragma: no cover - exercised without viewer extra
        raise ViewerDependencyError(
            "The replay viewer requires FastAPI. Install roboracer-sim with its "
            "viewer extra (FastAPI and Uvicorn)."
        ) from exc
    return {
        "FastAPI": FastAPI,
        "HTTPException": HTTPException,
        "Query": Query,
        "JSONResponse": JSONResponse,
        "StreamingResponse": StreamingResponse,
    }


def _finite_json(value: Any) -> Any:
    """Convert NumPy data to strict JSON, representing non-finite floats as null."""

    if isinstance(value, np.ndarray):
        return _finite_json(value.tolist())
    if isinstance(value, np.generic):
        return _finite_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    if isinstance(value, tuple):
        return [_finite_json(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _finite_json(item) for key, item in value.items()}
    return value


def _zip_stream(store: RolloutStore, run_id: str) -> tuple[BytesIO, int]:
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for relative, path in store.iter_files(run_id):
            bundle.write(path, relative)
    size = archive.tell()
    archive.seek(0)
    return archive, size


async def _stream_file(stream: BytesIO, block_size: int = 1024 * 1024) -> AsyncIterator[bytes]:
    try:
        while block := stream.read(block_size):
            yield block
    finally:
        stream.close()


async def _stream_path(path: Path, block_size: int = 1024 * 1024) -> AsyncIterator[bytes]:
    """Stream a local file without Starlette's AnyIO worker-thread adapter.

    Python 3.13's in-process ASGI transport can deadlock while dispatching the
    synchronous worker used by ``FileResponse``/``StaticFiles``.  The viewer is
    a local, read-only service, so small synchronous reads inside this async
    generator are predictable and keep both Uvicorn and contract tests on one
    code path.
    """

    with path.open("rb") as stream:
        while block := stream.read(block_size):
            yield block


def create_app(
    root: str | os.PathLike[str] | None = None,
    *,
    store: RolloutStore | None = None,
) -> Any:
    """Create the read-only replay application.

    Importing the storage package does not import FastAPI; the optional dependency
    is required only when this factory is called.
    """

    dependencies = _require_fastapi()
    FastAPI = dependencies["FastAPI"]
    HTTPException = dependencies["HTTPException"]
    Query = dependencies["Query"]
    JSONResponse = dependencies["JSONResponse"]
    StreamingResponse = dependencies["StreamingResponse"]

    replay_store = store or RolloutStore(root)
    app = FastAPI(
        title="RoboRacer Replay",
        version="1.0.0",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.rollout_store = replay_store

    def not_found(kind: str, identifier: Any) -> Any:
        return HTTPException(status_code=404, detail=f"{kind} {identifier!r} not found")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "read_only": True}

    @app.get("/api/tracks")
    async def tracks() -> dict[str, Any]:
        values: dict[str, dict[str, Any]] = {}
        for run in replay_store.list_runs():
            track = run.manifest.track
            entry = values.setdefault(
                track.id,
                {"id": track.id, "versions": set(), "run_count": 0},
            )
            entry["versions"].add(track.version)
            entry["run_count"] += 1
        result = []
        for value in values.values():
            value["versions"] = sorted(value["versions"])
            result.append(value)
        result.sort(key=lambda item: item["id"])
        return {"tracks": result}

    @app.get("/api/runs")
    async def runs(
        track_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        all_runs = replay_store.list_runs(track_id=track_id)
        selected = all_runs[offset : offset + limit]
        return {
            "runs": [run.discovery_dict() for run in selected],
            "total": len(all_runs),
            "offset": offset,
            "limit": limit,
        }

    @app.get("/api/runs/latest")
    async def latest(track_id: str | None = None) -> dict[str, Any]:
        run = replay_store.latest(track_id=track_id)
        if run is None:
            raise not_found("rollout", "latest")
        return run.discovery_dict()

    @app.get("/api/runs/{run_id}/manifest")
    async def manifest(run_id: str) -> dict[str, Any]:
        try:
            return replay_store.get(run_id).manifest.to_dict()
        except (KeyError, ReplayStoreError, ReplaySchemaError):
            raise not_found("rollout", run_id) from None

    @app.get("/api/runs/{run_id}/summary")
    async def summary(run_id: str) -> dict[str, Any]:
        try:
            return replay_store.get(run_id).summary.to_dict()
        except (KeyError, ReplayStoreError, ReplaySchemaError):
            raise not_found("rollout", run_id) from None

    @app.get("/api/runs/{run_id}/chunks")
    async def chunks(run_id: str) -> dict[str, Any]:
        try:
            run = replay_store.get(run_id)
        except (KeyError, ReplayStoreError, ReplaySchemaError):
            raise not_found("rollout", run_id) from None
        return {
            "run_id": run_id,
            "chunks": [
                {
                    "index": chunk.index,
                    "start": chunk.start,
                    "count": chunk.count,
                    "bytes": chunk.bytes,
                    "sha256": chunk.sha256,
                    "npz_url": f"/api/runs/{run_id}/chunks/{chunk.index}?encoding=npz",
                }
                for chunk in run.manifest.chunks
            ],
        }

    @app.get("/api/runs/{run_id}/chunks/{index}")
    async def chunk(run_id: str, index: int, encoding: str = "json") -> Any:
        if encoding not in {"json", "npz"}:
            raise HTTPException(status_code=400, detail="encoding must be 'json' or 'npz'")
        try:
            run = replay_store.get(run_id)
            descriptor = run.manifest.chunks[index] if index >= 0 else None
            if descriptor is None:
                raise IndexError(index)
            path = replay_store.chunk_path(run_id, index)
        except (KeyError, IndexError, ReplayStoreError, ReplaySchemaError):
            raise not_found("chunk", index) from None
        headers = {
            "Cache-Control": "public, max-age=31536000, immutable",
            "ETag": f'"{descriptor.sha256}"',
        }
        if encoding == "npz":
            return StreamingResponse(
                _stream_path(path),
                media_type="application/octet-stream",
                headers={
                    **headers,
                    "Content-Disposition": f'attachment; filename="{path.name}"',
                    "Content-Length": str(descriptor.bytes),
                },
            )
        # Image observations use a dedicated binary endpoint.  Excluding them
        # here keeps ordinary telemetry chunks small and, because NPZ members
        # are decompressed lazily, avoids decoding depth just to update plots.
        telemetry_fields = tuple(name for name in run.manifest.fields if name != "depth")
        arrays = replay_store.load_chunk_fields(run_id, index, telemetry_fields)
        return JSONResponse(
            {
                "run_id": run_id,
                "index": descriptor.index,
                "start": descriptor.start,
                "count": descriptor.count,
                "fields": _finite_json(arrays),
            },
            headers=headers,
        )

    @app.get("/api/runs/{run_id}/chunks/{index}/depth")
    async def depth_chunk(run_id: str, index: int) -> Any:
        """Return exact recorded policy-depth values as little-endian float32.

        Float16 is the compact on-disk representation.  Expanding it to float32
        is lossless and gives JavaScript a native typed-array view while leaving
        color mapping entirely at the presentation boundary.
        """

        try:
            run = replay_store.get(run_id)
            descriptor = run.manifest.chunks[index] if index >= 0 else None
            if descriptor is None or "depth" not in run.manifest.fields:
                raise IndexError(index)
            arrays = replay_store.load_chunk_fields(run_id, index, ("depth",))
        except (KeyError, IndexError, ReplayStoreError, ReplaySchemaError):
            raise not_found("depth chunk", index) from None

        depth = np.asarray(arrays["depth"])
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 3 or depth.shape[0] != descriptor.count:
            raise HTTPException(status_code=422, detail="depth field must have shape (T,H,W)")

        sensor = run.manifest.config.get("sensor_observation", {})
        sensor = sensor if isinstance(sensor, dict) else {}
        representation = sensor.get("stored_representation", "policy_normalized_linear")
        depth_min = float(sensor.get("source_depth_min", 0.0))
        depth_max = float(sensor.get("source_depth_max", 1.0))
        normalized = np.asarray(depth, dtype=np.float32)
        if representation == "metric_linear":
            if not math.isfinite(depth_max) or depth_max <= 0.0:
                raise HTTPException(status_code=422, detail="invalid metric depth range")
            normalized = normalized / depth_max
        elif representation != "policy_normalized_linear":
            raise HTTPException(status_code=422, detail="unsupported depth representation")
        normalized = np.ascontiguousarray(
            np.clip(
                np.nan_to_num(normalized, nan=1.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            ).astype("<f4", copy=False)
        )
        payload = BytesIO(normalized.tobytes(order="C"))
        size = payload.getbuffer().nbytes
        height, width = normalized.shape[1:]
        return StreamingResponse(
            _stream_file(payload),
            media_type="application/octet-stream",
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "ETag": f'"{descriptor.sha256}-depth-f32-policy-v1"',
                "Content-Length": str(size),
                "X-Depth-Dtype": "float32",
                "X-Depth-Width": str(width),
                "X-Depth-Height": str(height),
                "X-Depth-Count": str(descriptor.count),
                "X-Depth-Frame-Start": str(descriptor.start),
                "X-Depth-Representation": "policy-normalized-linear",
                "X-Depth-Normalization": "linear-0-1-near-to-far",
                "X-Depth-Min": repr(depth_min),
                "X-Depth-Max": repr(depth_max),
            },
        )

    @app.get("/api/runs/{run_id}/assets")
    async def assets(run_id: str) -> dict[str, Any]:
        try:
            run = replay_store.get(run_id)
        except (KeyError, ReplayStoreError, ReplaySchemaError):
            raise not_found("rollout", run_id) from None
        return {
            "run_id": run_id,
            "assets": [
                {
                    "path": asset.path,
                    "bytes": asset.bytes,
                    "sha256": asset.sha256,
                    "media_type": asset.media_type,
                    "url": f"/api/runs/{run_id}/assets/{asset.path}",
                }
                for asset in run.manifest.assets
            ],
        }

    @app.get("/api/runs/{run_id}/assets/{asset_path:path}")
    async def asset(run_id: str, asset_path: str) -> Any:
        try:
            run = replay_store.get(run_id)
            descriptor = next(item for item in run.manifest.assets if item.path == asset_path)
            path = replay_store.asset_path(run_id, asset_path)
        except (KeyError, StopIteration, ReplayStoreError, ReplaySchemaError):
            raise not_found("asset", asset_path) from None
        return StreamingResponse(
            _stream_path(path),
            media_type=descriptor.media_type or mimetypes.guess_type(path.name)[0],
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "ETag": f'"{descriptor.sha256}"',
                "Content-Length": str(descriptor.bytes),
            },
        )

    @app.get("/api/runs/{run_id}/download")
    async def download(run_id: str) -> Any:
        try:
            archive, size = _zip_stream(replay_store, run_id)
        except (KeyError, OSError, ReplayStoreError, ReplaySchemaError):
            raise not_found("rollout", run_id) from None
        return StreamingResponse(
            _stream_file(archive),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{run_id}.zip"',
                "Content-Length": str(size),
            },
        )

    if not STATIC_DIR.is_dir():  # pragma: no cover - packaging failure guard
        raise RuntimeError(f"replay frontend assets are missing: {STATIC_DIR}")
    static_root = STATIC_DIR.resolve()

    @app.get("/static/{asset_path:path}", include_in_schema=False)
    async def static_asset(asset_path: str) -> Any:
        path = (static_root / asset_path).resolve()
        if not path.is_relative_to(static_root) or not path.is_file():
            raise not_found("static asset", asset_path)
        return StreamingResponse(
            _stream_path(path),
            media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "Content-Length": str(path.stat().st_size),
            },
        )

    @app.get("/", include_in_schema=False)
    async def index() -> Any:
        path = STATIC_DIR / "index.html"
        return StreamingResponse(
            _stream_path(path),
            media_type="text/html",
            headers={"Content-Length": str(path.stat().st_size)},
        )

    return app


def serve(
    root: str | os.PathLike[str] | None = None,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    reload: bool = False,
) -> None:
    """Run the local viewer. The default host is loopback-only."""

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ViewerDependencyError(
            "Serving replays requires Uvicorn; install the viewer extra."
        ) from exc
    uvicorn.run(create_app(root), host=host, port=port, reload=reload)


def prune_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="roboracer-viewer prune",
        description="Keep only the newest completed runs of each track (dry run by default)",
    )
    parser.add_argument("--root", help="rollout store root (defaults to environment/data dir)")
    parser.add_argument("--keep", type=int, default=5, help="runs kept per track (default 5)")
    parser.add_argument("--yes", action="store_true", help="actually delete the listed runs")
    arguments = parser.parse_args(argv)
    store = RolloutStore(arguments.root)
    doomed = store.prune(keep_per_track=arguments.keep, dry_run=not arguments.yes)
    verb = "deleted" if arguments.yes else "would delete"
    for run in doomed:
        manifest = run.manifest
        print(f"{verb} {manifest.run_id}  ({manifest.track.id}, {manifest.created_at})")
    print(
        f"{verb} {len(doomed)} run(s); kept the newest {arguments.keep} per track"
        + ("" if arguments.yes else ". Re-run with --yes to delete.")
    )


def main(argv: list[str] | None = None) -> None:
    import sys

    arguments_in = sys.argv[1:] if argv is None else argv
    if arguments_in[:1] == ["prune"]:
        prune_main(arguments_in[1:])
        return
    parser = argparse.ArgumentParser(description="Serve local RoboRacer rollouts")
    parser.add_argument("--root", help="rollout store root (defaults to environment/data dir)")
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"bind address (default: {DEFAULT_HOST}, local machine only)",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    arguments = parser.parse_args(arguments_in)
    serve(arguments.root, host=arguments.host, port=arguments.port)


if __name__ == "__main__":  # pragma: no cover
    main()
