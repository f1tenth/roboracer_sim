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
        from fastapi import FastAPI, HTTPException, Query, Request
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
        "Request": Request,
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
    allow_imports: bool = False,
    track_root: str | os.PathLike[str] | None = None,
    path_root: str | os.PathLike[str] | None = None,
    on_props_applied: Any = None,
) -> Any:
    """Create the replay application.

    Replay endpoints are read-only. With ``allow_imports``, the app also accepts
    OBJ uploads at ``/api/maps/import`` and converts them into custom maps in the
    background (see :mod:`roboracer_sim.tracks.obj_import`).

    Importing the storage package does not import FastAPI; the optional dependency
    is required only when this factory is called.
    """

    dependencies = _require_fastapi()
    FastAPI = dependencies["FastAPI"]
    HTTPException = dependencies["HTTPException"]
    Query = dependencies["Query"]
    JSONResponse = dependencies["JSONResponse"]
    StreamingResponse = dependencies["StreamingResponse"]
    Request = dependencies["Request"]

    replay_store = store or RolloutStore(root)
    app = FastAPI(
        title="RoboRacer Sim",
        version="1.0.0",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.rollout_store = replay_store

    def not_found(kind: str, identifier: Any) -> Any:
        return HTTPException(status_code=404, detail=f"{kind} {identifier!r} not found")

    from .imports import MAX_UPLOAD_BYTES, ImportJobs

    jobs = (
        ImportJobs(
            replay_store.root,
            track_root=Path(track_root).expanduser() if track_root is not None else None,
        )
        if allow_imports
        else None
    )
    app.state.import_jobs = jobs

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "read_only": jobs is None, "imports": jobs is not None}

    async def import_map(
        request: Any,
        name: str = Query(min_length=1, max_length=64),
        up: str = Query(default="auto", pattern="^(auto|y|z)$"),
        units: str = Query(default="m", pattern="^(m|cm|mm)$"),
        route: str = Query(default="auto", pattern="^(auto|path-colour|drivable|corridor)$"),
        overwrite: bool = False,
        unique: bool = False,
    ) -> dict[str, Any]:
        if jobs is None:
            raise HTTPException(
                status_code=403,
                detail="map import is disabled on this server (start it with --allow-imports)",
            )
        from ..tracks.obj_import import track_id_from

        try:
            track_id_from(name)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        job_id, path = jobs.upload_path()
        received = 0
        head = b""
        try:
            with path.open("wb") as handle:
                async for block in request.stream():  # type: ignore[attr-defined]
                    received += len(block)
                    if received > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="mesh exceeds 1 GiB")
                    if len(head) < 65536:
                        head += block[: 65536 - len(head)]
                    handle.write(block)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        if received == 0 or b"\nv " not in b"\n" + head:
            path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422, detail="upload is not an OBJ mesh with vertices"
            )
        options = {
            "up": up,
            "units": units,
            "route": route,
            "overwrite": str(overwrite).lower(),
            "unique": str(unique).lower(),
        }
        return jobs.submit(job_id, path, name, options).public()

    # FastAPI injects the raw request by annotation; this module uses postponed
    # annotations and imports FastAPI lazily, so attach the real class here.
    import_map.__annotations__["request"] = Request
    app.post("/api/maps/import", status_code=202)(import_map)

    def require_imports() -> ImportJobs:
        if jobs is None:
            raise HTTPException(status_code=403, detail="map import is disabled on this server")
        return jobs

    @app.get("/api/maps")
    async def list_custom_maps() -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from .imports import custom_maps

        active = require_imports()
        return {"maps": await run_in_threadpool(custom_maps, active.track_root, replay_store)}

    @app.post("/api/maps/{track_id}/preview")
    async def preview_custom_map(track_id: str) -> dict[str, Any]:
        """Record a map-preview run for a custom map that has none yet."""

        from starlette.concurrency import run_in_threadpool

        from ..tracks.loader import user_track_dir
        from .preview import record_map_preview

        active = require_imports()
        root = active.track_root if active.track_root is not None else user_track_dir()
        bundle = (root / track_id).resolve()
        if bundle.parent != root.resolve() or not (bundle / "manifest.toml").is_file():
            raise not_found("custom map", track_id)
        run_id = await run_in_threadpool(record_map_preview, bundle, replay_store.root)
        return {"run_id": run_id}

    async def erase_custom_map(track_id: str, request: Any) -> dict[str, Any]:
        """Flatten circles (``{"circles": [[x, y, r], ...]}``) on a custom map.

        The edited map gets a fresh map-preview run, returned as ``run_id``.
        """

        from starlette.concurrency import run_in_threadpool

        from ..tracks.loader import user_track_dir
        from ..tracks.terrain_edit import erase_terrain
        from .preview import record_map_preview

        active = require_imports()
        root = active.track_root if active.track_root is not None else user_track_dir()
        bundle = (root / track_id).resolve()
        if bundle.parent != root.resolve() or not (bundle / "manifest.toml").is_file():
            raise not_found("custom map", track_id)
        try:
            body = await request.json()  # type: ignore[attr-defined]
            circles = body["circles"]
        except (ValueError, KeyError, TypeError):
            raise HTTPException(
                status_code=422, detail='expected {"circles": [[x, y, r], ...]}'
            ) from None

        def edit() -> tuple[int, str]:
            changed = erase_terrain(bundle, circles)
            return changed, record_map_preview(bundle, replay_store.root)

        try:
            changed, run_id = await run_in_threadpool(edit)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        return {"track_id": track_id, "cells": changed, "run_id": run_id}

    erase_custom_map.__annotations__["request"] = Request
    app.post("/api/maps/{track_id}/erase")(erase_custom_map)

    def custom_bundle(track_id: str) -> Path:
        from ..tracks.loader import user_track_dir

        active = require_imports()
        root = active.track_root if active.track_root is not None else user_track_dir()
        bundle = (root / track_id).resolve()
        if bundle.parent != root.resolve() or not (bundle / "manifest.toml").is_file():
            raise not_found("custom map", track_id)
        return bundle

    @app.get("/api/maps/{track_id}/friction")
    async def friction_zones(track_id: str) -> dict[str, Any]:
        """The friction zones of a custom map (rectangles with tyre friction)."""

        import tomllib

        from ..tracks.friction_zones import MAX_FRICTION, MIN_FRICTION, load_friction_zones

        bundle = custom_bundle(track_id)
        document = tomllib.loads((bundle / "manifest.toml").read_text(encoding="utf-8"))
        return {
            "track_id": track_id,
            "zones": [zone.as_json() for zone in load_friction_zones(bundle)],
            "friction_range": [MIN_FRICTION, MAX_FRICTION],
            # The drivable mask's extent: centres of its first and last cells.
            "bounds": {"x": document["bounds"]["x"], "y": document["bounds"]["y"]},
        }

    @app.get("/api/maps/{track_id}/drivable.png")
    async def drivable_mask(track_id: str) -> Any:
        """Where friction zones take effect: the map's on-track cells (white)."""

        from fastapi import Response
        from starlette.concurrency import run_in_threadpool

        from ..tracks.friction_zones import drivable_mask_png, saved_path_points

        bundle = custom_bundle(track_id)
        paths = saved_path_points(paths_root, track_id)  # as saving now would use
        png, _ = await run_in_threadpool(drivable_mask_png, bundle, paths)
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})

    async def set_friction_zones(track_id: str, request: Any) -> dict[str, Any]:
        """Replace a custom map's friction zones (``{"zones": [...]}``; [] clears).

        The map gets a fresh map-preview run, returned as ``run_id``.
        """

        from starlette.concurrency import run_in_threadpool

        from ..tracks.friction_zones import apply_friction_zones, saved_path_points
        from .preview import record_map_preview

        bundle = custom_bundle(track_id)
        try:
            body = await request.json()  # type: ignore[attr-defined]
            zones = body["zones"]
            if not isinstance(zones, list):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            raise HTTPException(
                status_code=422,
                detail='expected {"zones": [{"x0", "y0", "x1", "y1", "friction"}, ...]}',
            ) from None

        def edit() -> tuple[dict[str, int], str]:
            # Zones also reach the ground along the map's saved waypoint paths.
            paths = saved_path_points(paths_root, track_id)
            result = apply_friction_zones(bundle, zones, paths)
            return result, record_map_preview(bundle, replay_store.root)

        try:
            result, run_id = await run_in_threadpool(edit)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        return {"track_id": track_id, **result, "run_id": run_id}

    set_friction_zones.__annotations__["request"] = Request
    app.put("/api/maps/{track_id}/friction")(set_friction_zones)

    @app.get("/api/maps/{track_id}/export")
    async def export_custom_map(track_id: str) -> Any:
        """The custom map, with all edits, as a reloadable .zip download."""

        from starlette.concurrency import run_in_threadpool
        from starlette.responses import Response

        from ..tracks.bundle_archive import export_map

        data = await run_in_threadpool(export_map, custom_bundle(track_id))
        return Response(
            data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{track_id}.zip"'},
        )

    async def restore_custom_map(
        request: Any,
        name: str | None = Query(default=None, max_length=64),
        overwrite: bool = False,
        unique: bool = False,
    ) -> dict[str, Any]:
        """Load an exported map .zip (raw body) and record its preview."""

        from starlette.concurrency import run_in_threadpool

        from ..tracks.bundle_archive import MAX_ARCHIVE_BYTES, restore_map
        from .preview import record_map_preview

        active = require_imports()
        body = bytearray()
        async for block in request.stream():  # type: ignore[attr-defined]
            body += block
            if len(body) > MAX_ARCHIVE_BYTES:
                raise HTTPException(status_code=413, detail="map archive exceeds 2 GiB")

        def restore() -> tuple[Path, str]:
            destination = restore_map(
                bytes(body),
                name=name or None,
                output_root=active.track_root,
                overwrite=overwrite,
                unique=unique,
            )
            return destination, record_map_preview(destination, replay_store.root)

        try:
            destination, run_id = await run_in_threadpool(restore)
        except FileExistsError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except (ValueError, OSError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        except Exception as error:  # noqa: BLE001 - zipfile and loader errors vary
            detail = f"not a valid map archive: {error}"
            raise HTTPException(status_code=422, detail=detail) from None
        return {"track_id": destination.name, "run_id": run_id}

    restore_custom_map.__annotations__["request"] = Request
    app.post("/api/maps/restore")(restore_custom_map)

    from .paths import default_path_root, list_paths, load_checkpoints, load_path, save_path

    paths_root = Path(path_root).expanduser() if path_root is not None else default_path_root()

    @app.get("/api/tracks/{track_id}/paths")
    async def track_paths(track_id: str) -> dict[str, Any]:
        try:
            return {"paths": list_paths(paths_root, track_id)}
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None

    @app.get("/api/tracks/{track_id}/paths/{name}")
    async def track_path(track_id: str, name: str) -> dict[str, Any]:
        try:
            return {
                "name": name,
                "points": load_path(paths_root, track_id, name),
                "checkpoints": load_checkpoints(paths_root, track_id, name),
            }
        except (ValueError, FileNotFoundError):
            raise not_found("path", name) from None

    async def save_track_path(track_id: str, request: Any) -> dict[str, Any]:
        """Save an edited waypoint loop (local servers only)."""

        if jobs is None:
            raise HTTPException(
                status_code=403, detail="saving paths is disabled on this server"
            )
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(status_code=422, detail="expected a JSON body") from None
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="expected a JSON object")
        try:
            return save_path(
                paths_root,
                track_id,
                str(body.get("name", "")),
                body.get("points"),
                kind=str(body.get("kind", "raceline")),
                overwrite=bool(body.get("overwrite", False)),
                checkpoints=body.get("checkpoints"),
            )
        except FileExistsError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from None

    save_track_path.__annotations__["request"] = Request
    app.post("/api/tracks/{track_id}/paths")(save_track_path)

    # -- trackside props: any map, saved beside (not inside) its bundle ------
    from ..props import (
        CAR_CLEARANCE,
        PROP_TYPES,
        catalog_json,
        load_placements,
        parse_placements,
        save_placements,
        spawn_conflicts,
    )

    props_assets = (Path(__file__).resolve().parent.parent / "props" / "assets").resolve()
    track_grounds: dict[str, Any] = {}

    def track_ground(track_id: str) -> Any:
        """(heights, bounds, spawn xy) of a map for keep-clear checks, or None."""

        if track_id not in track_grounds:
            try:
                from ..tracks import load_track

                track = load_track(track_id, props=False)
                track_grounds[track_id] = (
                    np.asarray(track.heightfield_m),
                    track.bounds,
                    [(float(sp.position[0]), float(sp.position[1])) for sp in track.spawns],
                )
            except Exception:  # an unknown or unreadable map: nothing to keep clear
                track_grounds[track_id] = None
        return track_grounds[track_id]

    @app.get("/api/props/catalog")
    async def props_catalog() -> dict[str, Any]:
        return {**catalog_json(), "live_apply": on_props_applied is not None}

    @app.get("/api/props/assets/{name}")
    async def props_asset(name: str) -> Any:
        """A prop's mesh (``<id>.glb``) or its library thumbnail (``<id>.png``)."""

        prop_id, _, suffix = name.rpartition(".")
        media = {"glb": "model/gltf-binary", "png": "image/png"}.get(suffix)
        path = props_assets / f"{prop_id}.{suffix}"
        if prop_id not in PROP_TYPES or media is None or not path.is_file():
            raise not_found("prop asset", name)
        return StreamingResponse(
            _stream_path(path),
            media_type=media,
            headers={
                "Cache-Control": "public, max-age=3600",
                "Content-Length": str(path.stat().st_size),
            },
        )

    @app.get("/api/tracks/{track_id}/props")
    async def track_props(track_id: str) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        try:
            placements = load_placements(track_id)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        ground = await run_in_threadpool(track_ground, track_id)
        return {
            "track_id": track_id,
            "props": [placement.as_json() for placement in placements],
            "editable": jobs is not None,
            # Spawn spots props must keep clear of, so no car starts inside one.
            "keep_clear": [
                {"x": x, "y": y, "radius": CAR_CLEARANCE}
                for x, y in (ground[2] if ground else [])
            ],
        }

    async def save_track_props(track_id: str, request: Any) -> dict[str, Any]:
        """Replace a map's props (local servers only)."""

        if jobs is None:
            raise HTTPException(
                status_code=403, detail="editing props is disabled on this server"
            )
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(status_code=422, detail="expected a JSON body") from None
        from starlette.concurrency import run_in_threadpool

        try:
            placements = parse_placements(body)
            ground = await run_in_threadpool(track_ground, track_id)
            if ground is not None:
                blocked = spawn_conflicts(placements, ground[2], ground[0], ground[1])
                if blocked:
                    name = PROP_TYPES[placements[blocked[0]].type].name
                    raise ValueError(
                        f"the {name.lower()} sits where a car starts; move it clear of the "
                        "start grid"
                    )
            placements = save_placements(track_id, body)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        return {"track_id": track_id, "props": [p.as_json() for p in placements]}

    save_track_props.__annotations__["request"] = Request
    app.put("/api/tracks/{track_id}/props")(save_track_props)

    @app.post("/api/tracks/{track_id}/props/apply")
    async def apply_track_props(track_id: str) -> dict[str, Any]:
        """Rebuild the live sim's physics with the saved props (teleop or live policy)."""

        if jobs is None or on_props_applied is None:
            raise HTTPException(status_code=409, detail="no live sim to apply props to")
        return dict(on_props_applied(track_id))

    @app.get("/api/maps/import/{job_id}")
    async def import_status(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id) if jobs is not None else None
        if job is None:
            raise not_found("import job", job_id)
        return job.public()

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
    allow_imports: bool | None = None,
) -> None:
    """Run the local viewer. The default host is loopback-only.

    Map import defaults to on for loopback hosts and off for network-facing
    hosts, where it must be enabled explicitly.
    """

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ViewerDependencyError(
            "Serving replays requires Uvicorn; install the viewer extra."
        ) from exc
    from .imports import LOOPBACK_HOSTS

    if allow_imports is None:
        allow_imports = host in LOOPBACK_HOSTS
    uvicorn.run(
        create_app(root, allow_imports=allow_imports), host=host, port=port, reload=reload
    )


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
    imports = parser.add_mutually_exclusive_group()
    imports.add_argument(
        "--allow-imports",
        dest="allow_imports",
        action="store_true",
        default=None,
        help="accept OBJ map uploads (default: only when bound to loopback)",
    )
    imports.add_argument("--no-imports", dest="allow_imports", action="store_false")
    arguments = parser.parse_args(arguments_in)
    serve(
        arguments.root,
        host=arguments.host,
        port=arguments.port,
        allow_imports=arguments.allow_imports,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
