"""Atomic, chunked local persistence for RoboRacer rollouts."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import secrets
import shutil
from collections.abc import Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .schema import (
    AssetDescriptor,
    ChunkDescriptor,
    ReplaySchemaError,
    RolloutManifest,
    RolloutSummary,
    TrackIdentity,
    ensure_json_value,
    utc_now_iso,
    validate_asset_path,
    validate_run_id,
)

DEFAULT_CHUNK_SIZE = 256
ROLLOUT_ROOT_ENV = "ROBORACER_SIM_ROLLOUT_DIR"
_FIELD_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,127}$")


class ReplayStoreError(RuntimeError):
    """Raised for storage failures and attempts to mutate finalized runs."""


def default_rollout_root() -> Path:
    configured = os.environ.get(ROLLOUT_ROOT_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local" / "share" / "roboracer_sim" / "rollouts"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayStoreError(f"could not read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReplayStoreError(f"expected a JSON object in {path}")
    return value


RUN_KINDS = ("teleop", "live", "drive", "race", "eval", "preview", "run")
"""What made a run; the first part of its ID (see :func:`make_run_id`)."""


def make_run_id(
    kind: str, track_id: str, root: Path | None = None, when: datetime | None = None
) -> str:
    """A readable, sortable run ID: ``<kind>-<track>-<YYYYMMDD>-<HHMMSS>`` in local time.

    For example ``teleop-pumptrack_3_groundnew-20261208-203141``. A ``-2``,
    ``-3``, ... suffix keeps it unique when another run under ``root`` (finished
    or still recording) started in the same second.
    """

    kind = kind if kind in RUN_KINDS else "run"
    track = re.sub(r"[^A-Za-z0-9._]+", "_", track_id).strip("._") or "track"
    stamp = (when or datetime.now()).astimezone().strftime("%Y%m%d-%H%M%S")
    base = f"{kind}-{track[:96]}-{stamp}"
    candidate, number = base, 1
    while root is not None and (
        (root / candidate).exists() or any(root.glob(f".tmp-{candidate}-*"))
    ):
        number += 1
        candidate = f"{base}-{number}"
    return candidate


def _coerce_frame(fields: Mapping[str, Any]) -> dict[str, np.ndarray]:
    if not fields:
        raise ReplaySchemaError("a replay frame must contain at least one field")
    result: dict[str, np.ndarray] = {}
    for name, value in fields.items():
        if not isinstance(name, str) or not _FIELD_NAME.fullmatch(name):
            raise ReplaySchemaError(
                f"invalid frame field {name!r}; use alphanumeric snake_case names"
            )
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            raise ReplaySchemaError(
                f"field {name!r} must be boolean, integer, or floating point, not {array.dtype}"
            )
        if array.ndim > 4:
            raise ReplaySchemaError(f"field {name!r} may have at most four dimensions")
        # Copy device-backed or caller-owned arrays at the recording boundary.
        result[name] = np.array(array, copy=True)
    return result


@dataclass(frozen=True, slots=True)
class StoredRun:
    path: Path
    manifest: RolloutManifest
    summary: RolloutSummary

    def discovery_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.manifest.run_id,
            "created_at": self.manifest.created_at,
            "track": self.manifest.track.id,
            "track_version": self.manifest.track.version,
            # Content hash: rebuilt tracks keep their ID/version but change this.
            "track_hash": self.manifest.track.hash,
            "policy": str(
                self.manifest.policy.get("name") or self.manifest.policy.get("algorithm") or ""
            ),
            "frame_count": self.manifest.frame_count,
            "duration_seconds": self.summary.duration_seconds,
            "return": self.summary.return_,
            "completed_laps": self.summary.completed_laps,
            "best_lap_time": self.summary.best_lap_time,
            "termination_reason": self.summary.termination_reason,
        }


class RolloutWriter:
    """Incrementally record one rollout and publish it with an atomic rename.

    The first appended frame establishes field names, shapes, and dtypes.  Every
    later frame must match exactly.  Finalization creates an immutable-by-contract
    run directory: writers never reopen or overwrite a completed run.
    """

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        track_id: str,
        timestep: float,
        track_version: str = "1",
        track_hash: str = "",
        seed: int = 0,
        policy: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        kind: str = "run",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        if timestep <= 0 or not np.isfinite(timestep):
            raise ReplaySchemaError("timestep must be finite and positive")
        if chunk_size <= 0:
            raise ReplaySchemaError("chunk_size must be positive")
        self.root = Path(root) if root is not None else default_rollout_root()
        self.root = self.root.expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = validate_run_id(run_id or make_run_id(kind, track_id, self.root))
        self.track = TrackIdentity(track_id, track_version, track_hash)
        self.timestep = float(timestep)
        self.seed = int(seed)
        self.policy = ensure_json_value(dict(policy or {}), where="policy")
        self.config = ensure_json_value(dict(config or {}), where="config")
        self.chunk_size = int(chunk_size)
        self.created_at = utc_now_iso()

        self._final_path = self.root / self.run_id
        if self._final_path.exists():
            raise ReplayStoreError(f"completed run {self.run_id!r} already exists")
        self._work_path = self.root / f".tmp-{self.run_id}-{secrets.token_hex(6)}"
        self._work_path.mkdir(mode=0o700)
        (self._work_path / "chunks").mkdir()
        (self._work_path / "assets").mkdir()

        self._field_schema: dict[str, dict[str, Any]] | None = None
        self._pending: dict[str, list[np.ndarray]] = {}
        self._chunks: list[ChunkDescriptor] = []
        # Chunks are compressed and written on a background thread: done on
        # the caller's thread (a live sim's), each one stalled it for a
        # quarter of a second or more (fsync is slow on Windows).
        self._chunk_jobs: list[Future[ChunkDescriptor]] = []
        self._chunk_writer: ThreadPoolExecutor | None = None
        self._signature: tuple[Any, ...] | None = None
        self._assets: dict[str, AssetDescriptor] = {}
        self._frame_count = 0
        self._finalized = False
        self._aborted = False
        self._reward_total = 0.0
        self._distance = 0.0
        self._last_position: np.ndarray | None = None
        self._max_laps = 0
        self._collision_count = 0
        self._rollover_count = 0
        self._offroad_frames = 0
        self._previous_flags = {"collision": False, "rollover": False}
        self._last_scalars: dict[str, float] = {}

    @property
    def work_path(self) -> Path:
        return self._work_path

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def _ensure_open(self) -> None:
        if self._finalized:
            raise ReplayStoreError("this rollout has already been finalized")
        if self._aborted:
            raise ReplayStoreError("this rollout has been aborted")

    def append(self, frame: Mapping[str, Any] | None = None, /, **fields: Any) -> None:
        """Append one control-frequency frame.

        Pass either a mapping, keyword fields, or both (provided keys do not
        overlap).  Standard viewer fields are documented in ``replay/README.md``;
        arbitrary numeric fields are retained for custom metrics.
        """

        self._ensure_open()
        merged = dict(frame or {})
        overlap = merged.keys() & fields.keys()
        if overlap:
            raise ReplaySchemaError(f"duplicate frame fields: {sorted(overlap)}")
        merged.update(fields)
        arrays = _coerce_frame(merged)
        # Every frame must match the first; compare a cheap signature, not the
        # schema mapping rebuilt per frame.
        signature = tuple(
            (name, array.dtype.str, array.shape) for name, array in sorted(arrays.items())
        )
        if self._field_schema is None:
            self._field_schema = {
                name: {"dtype": dtype, "shape": list(shape)} for name, dtype, shape in signature
            }
            self._signature = signature
            self._pending = {name: [] for name in self._field_schema}
        elif signature != self._signature:
            raise ReplaySchemaError(
                "frame schema changed; every frame must use identical keys, shapes, and dtypes"
            )
        for name in self._pending:
            self._pending[name].append(arrays[name])
        self._update_summary_accumulators(arrays)
        self._frame_count += 1
        if len(next(iter(self._pending.values()))) >= self.chunk_size:
            self._flush_chunk()

    append_frame = append

    def extend(
        self,
        frames: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    ) -> None:
        """Append a time-major field mapping or an iterable of frame mappings."""

        if isinstance(frames, Mapping):
            arrays = {name: np.asarray(value) for name, value in frames.items()}
            if not arrays:
                raise ReplaySchemaError("a rollout batch must contain at least one field")
            lengths = {array.shape[0] for array in arrays.values() if array.ndim >= 1}
            if len(lengths) != 1 or any(array.ndim == 0 for array in arrays.values()):
                raise ReplaySchemaError(
                    "time-major rollout fields must share one non-scalar leading dimension"
                )
            for index in range(next(iter(lengths))):
                self.append({name: array[index] for name, array in arrays.items()})
            return
        for frame in frames:
            self.append(frame)

    append_frames = extend

    def _update_summary_accumulators(self, fields: Mapping[str, np.ndarray]) -> None:
        reward = fields.get("reward")
        if reward is not None and reward.size == 1 and np.isfinite(reward).all():
            self._reward_total += float(reward.reshape(()))
        position = fields.get("position")
        if position is not None and position.shape == (3,) and np.isfinite(position).all():
            position64 = position.astype(np.float64)
            if self._last_position is not None:
                self._distance += float(np.linalg.norm(position64 - self._last_position))
            self._last_position = position64
        lap_count = fields.get("lap_count")
        if lap_count is not None and lap_count.size == 1:
            self._max_laps = max(self._max_laps, int(lap_count.reshape(())))
        for field_name in ("current_lap_time", "last_lap_time", "best_lap_time"):
            metric = fields.get(field_name)
            if metric is not None and metric.size == 1 and np.isfinite(metric).all():
                self._last_scalars[field_name] = float(metric.reshape(()))
        for field_name, accumulator_name in (
            ("collision", "_collision_count"),
            ("rollover", "_rollover_count"),
        ):
            event = fields.get(field_name)
            active = bool(event.reshape(())) if event is not None and event.size == 1 else False
            if active and not self._previous_flags[field_name]:
                setattr(self, accumulator_name, getattr(self, accumulator_name) + 1)
            self._previous_flags[field_name] = active
        offroad = fields.get("offroad", fields.get("off_track"))
        if offroad is not None and offroad.size == 1 and bool(offroad.reshape(())):
            self._offroad_frames += 1

    def _flush_chunk(self) -> None:
        if not self._pending or not next(iter(self._pending.values())):
            return
        index = len(self._chunk_jobs)
        count = len(next(iter(self._pending.values())))
        start = self._frame_count - count
        arrays = {name: np.stack(values, axis=0) for name, values in self._pending.items()}
        for values in self._pending.values():
            values.clear()
        if self._chunk_writer is None:
            self._chunk_writer = ThreadPoolExecutor(1, thread_name_prefix="replay-chunks")
        self._chunk_jobs.append(
            self._chunk_writer.submit(self._write_chunk, index, start, count, arrays)
        )

    def _write_chunk(
        self, index: int, start: int, count: int, arrays: dict[str, np.ndarray]
    ) -> ChunkDescriptor:
        relative = f"chunks/frames-{index:06d}.npz"
        target = self._work_path / relative
        temporary = target.with_suffix(".npz.tmp")
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        return ChunkDescriptor(
            index=index,
            file=relative,
            start=start,
            count=count,
            bytes=target.stat().st_size,
            sha256=_sha256(target),
        )

    def _finish_chunks(self, *, raise_errors: bool = True) -> None:
        """Wait for every chunk to be written (in order); stop the writer thread."""

        try:
            for job in self._chunk_jobs[len(self._chunks) :]:
                try:
                    self._chunks.append(job.result())
                except Exception:
                    if raise_errors:
                        raise
        finally:
            if self._chunk_writer is not None:
                self._chunk_writer.shutdown(wait=True)
                self._chunk_writer = None

    def add_asset(
        self,
        source: str | os.PathLike[str],
        relative_path: str | None = None,
    ) -> AssetDescriptor:
        """Snapshot a browser/track asset into this run before finalization."""

        self._ensure_open()
        source_path = Path(source)
        if not source_path.is_file():
            raise ReplayStoreError(f"asset does not exist or is not a file: {source_path}")
        relative = validate_asset_path(relative_path or source_path.name)
        if relative in self._assets:
            raise ReplayStoreError(f"asset {relative!r} was already added")
        target = self._work_path / "assets" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
        shutil.copyfile(source_path, temporary)
        os.replace(temporary, target)
        descriptor = AssetDescriptor(
            path=relative,
            bytes=target.stat().st_size,
            sha256=_sha256(target),
            media_type=mimetypes.guess_type(relative)[0],
        )
        self._assets[relative] = descriptor
        return descriptor

    def _inferred_summary(self, termination_reason: str) -> RolloutSummary:
        def last_scalar(name: str) -> float | None:
            return self._last_scalars.get(name)

        return RolloutSummary(
            run_id=self.run_id,
            return_=self._reward_total,
            distance=self._distance,
            completed_laps=self._max_laps,
            duration_seconds=max(0, self._frame_count - 1) * self.timestep,
            termination_reason=termination_reason,
            current_lap_time=last_scalar("current_lap_time"),
            last_lap_time=last_scalar("last_lap_time"),
            best_lap_time=last_scalar("best_lap_time"),
            collisions=self._collision_count,
            offroad_frames=self._offroad_frames,
            rollovers=self._rollover_count,
        )

    def finalize(
        self,
        summary: RolloutSummary | Mapping[str, Any] | None = None,
        *,
        termination_reason: str = "completed",
    ) -> StoredRun:
        """Flush metadata and atomically publish the completed run directory."""

        self._ensure_open()
        if self._frame_count == 0 or self._field_schema is None:
            raise ReplayStoreError("cannot finalize an empty rollout")
        if summary is None:
            resolved_summary = self._inferred_summary(termination_reason)
        elif isinstance(summary, RolloutSummary):
            resolved_summary = summary
        else:
            value = dict(summary)
            value.setdefault("run_id", self.run_id)
            value.setdefault("schema_version", 1)
            resolved_summary = RolloutSummary.from_dict(value)
        if resolved_summary.run_id != self.run_id:
            raise ReplaySchemaError("summary run_id does not match writer run_id")

        self._flush_chunk()
        self._finish_chunks()
        manifest = RolloutManifest(
            run_id=self.run_id,
            created_at=self.created_at,
            track=self.track,
            timestep=self.timestep,
            frame_count=self._frame_count,
            chunk_size=self.chunk_size,
            fields=self._field_schema,
            chunks=tuple(self._chunks),
            seed=self.seed,
            policy=self.policy,
            config=self.config,
            assets=tuple(self._assets[path] for path in sorted(self._assets)),
        )
        _write_json_atomic(self._work_path / "summary.json", resolved_summary.to_dict())
        _write_json_atomic(self._work_path / "manifest.json", manifest.to_dict())

        # Rename is atomic because temporary and final directories share a parent.
        # os.rename intentionally refuses to replace an existing non-empty run.
        try:
            os.rename(self._work_path, self._final_path)
        except OSError as exc:
            raise ReplayStoreError(f"could not finalize rollout {self.run_id}: {exc}") from exc
        self._finalized = True
        return StoredRun(self._final_path, manifest, resolved_summary)

    def abort(self) -> None:
        """Remove only this writer's unpublished temporary directory."""

        if self._finalized:
            raise ReplayStoreError("a finalized rollout cannot be aborted")
        if not self._aborted:
            self._finish_chunks(raise_errors=False)
            shutil.rmtree(self._work_path, ignore_errors=True)
            self._aborted = True

    def __enter__(self) -> RolloutWriter:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is not None or not self._finalized:
            self.abort()


class RolloutStore:
    """Read-only discovery and access facade for completed rollout directories."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = (Path(root) if root is not None else default_rollout_root()).expanduser()

    def create_writer(self, **kwargs: Any) -> RolloutWriter:
        return RolloutWriter(self.root, **kwargs)

    def _run_path(self, run_id: str) -> Path:
        return self.root / validate_run_id(run_id)

    @staticmethod
    def _verify_file(
        path: Path,
        *,
        expected_bytes: int,
        expected_sha256: str,
        label: str,
        verify_hash: bool,
    ) -> None:
        try:
            stat = path.stat()
        except OSError as exc:
            raise ReplayStoreError(f"missing {label}: {path}") from exc
        if not path.is_file():
            raise ReplayStoreError(f"missing {label}: {path}")
        if stat.st_size != expected_bytes:
            raise ReplayStoreError(
                f"{label} size mismatch: expected {expected_bytes} bytes, found {stat.st_size}"
            )
        if verify_hash:
            try:
                actual_sha256 = _sha256(path)
            except OSError as exc:
                raise ReplayStoreError(f"could not read {label}: {path}") from exc
            if actual_sha256 != expected_sha256:
                raise ReplayStoreError(f"{label} SHA-256 mismatch")

    def get(self, run_id: str) -> StoredRun:
        path = self._run_path(run_id)
        if not path.is_dir() or path.name.startswith(".tmp-"):
            raise KeyError(run_id)
        try:
            manifest = RolloutManifest.from_dict(_read_json(path / "manifest.json"))
            summary = RolloutSummary.from_dict(_read_json(path / "summary.json"))
        except (ReplaySchemaError, ReplayStoreError) as exc:
            raise ReplayStoreError(f"invalid rollout {run_id!r}: {exc}") from exc
        if manifest.run_id != run_id or summary.run_id != run_id:
            raise ReplayStoreError(f"rollout directory identity mismatch for {run_id!r}")
        for descriptor in manifest.chunks:
            self._verify_file(
                path / descriptor.file,
                expected_bytes=descriptor.bytes,
                expected_sha256=descriptor.sha256,
                label=f"chunk {descriptor.index} for rollout {run_id!r}",
                verify_hash=False,
            )
        for descriptor in manifest.assets:
            self._verify_file(
                path / "assets" / descriptor.path,
                expected_bytes=descriptor.bytes,
                expected_sha256=descriptor.sha256,
                label=f"asset {descriptor.path!r} for rollout {run_id!r}",
                verify_hash=False,
            )
        return StoredRun(path, manifest, summary)

    def list_runs(
        self,
        *,
        track_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[StoredRun]:
        if offset < 0 or (limit is not None and limit < 0):
            raise ValueError("offset and limit must be non-negative")
        if not self.root.is_dir():
            return []
        runs: list[StoredRun] = []
        for child in self.root.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            try:
                run = self.get(child.name)
            except (KeyError, ReplayStoreError, ReplaySchemaError):
                # Incomplete/corrupt runs are deliberately invisible to discovery.
                continue
            if track_id is None or run.manifest.track.id == track_id:
                runs.append(run)
        runs.sort(key=lambda run: (run.manifest.created_at, run.manifest.run_id), reverse=True)
        selected = runs[offset:]
        return selected if limit is None else selected[:limit]

    def prune(self, *, keep_per_track: int, dry_run: bool = True) -> list[StoredRun]:
        """Delete all but the newest ``keep_per_track`` completed runs of each track.

        Returns the runs selected for deletion; nothing is removed unless
        ``dry_run`` is false. Each run is first renamed to a hidden sibling so
        discovery never sees a half-deleted directory.
        """

        if keep_per_track < 0:
            raise ValueError("keep_per_track must be non-negative")
        kept: dict[str, int] = {}
        doomed = []
        for run in self.list_runs():
            track = run.manifest.track.id
            kept[track] = kept.get(track, 0) + 1
            if kept[track] > keep_per_track:
                doomed.append(run)
        if not dry_run:
            for run in doomed:
                hidden = run.path.with_name(f".deleting-{run.path.name}-{secrets.token_hex(4)}")
                run.path.rename(hidden)
                shutil.rmtree(hidden)
        return doomed

    def latest(self, *, track_id: str | None = None) -> StoredRun | None:
        runs = self.list_runs(track_id=track_id, limit=1)
        return runs[0] if runs else None

    def chunk_path(self, run_id: str, index: int) -> Path:
        run = self.get(run_id)
        if index < 0 or index >= len(run.manifest.chunks):
            raise IndexError(index)
        descriptor = run.manifest.chunks[index]
        path = run.path / descriptor.file
        self._verify_file(
            path,
            expected_bytes=descriptor.bytes,
            expected_sha256=descriptor.sha256,
            label=f"chunk {index} for rollout {run_id!r}",
            verify_hash=True,
        )
        return path

    def load_chunk_fields(
        self,
        run_id: str,
        index: int,
        field_names: Iterable[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Load and validate selected arrays from one compressed frame chunk.

        Selecting fields matters for image observations: NumPy's NPZ reader
        decompresses members lazily, so the telemetry JSON endpoint can avoid
        materializing a multi-megabyte depth tensor while the dedicated binary
        endpoint reads only that tensor.  ``None`` retains the established
        all-fields behavior used by :meth:`load_chunk`.
        """

        run = self.get(run_id)
        if index < 0 or index >= len(run.manifest.chunks):
            raise IndexError(index)
        descriptor = run.manifest.chunks[index]
        requested = (
            tuple(run.manifest.fields)
            if field_names is None
            else tuple(dict.fromkeys(field_names))
        )
        unknown = set(requested) - set(run.manifest.fields)
        if unknown:
            raise KeyError(f"unknown replay fields: {sorted(unknown)}")
        path = run.path / descriptor.file
        self._verify_file(
            path,
            expected_bytes=descriptor.bytes,
            expected_sha256=descriptor.sha256,
            label=f"chunk {index} for rollout {run_id!r}",
            verify_hash=True,
        )
        try:
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != set(run.manifest.fields):
                    raise ReplayStoreError(
                        f"chunk {index} fields do not match the rollout manifest"
                    )
                arrays = {name: np.array(archive[name], copy=True) for name in requested}
        except (OSError, ValueError) as exc:
            raise ReplayStoreError(f"could not decode replay chunk {path}: {exc}") from exc
        for name, array in arrays.items():
            field = run.manifest.fields[name]
            expected_shape = (descriptor.count, *field["shape"])
            if array.shape != expected_shape or array.dtype != np.dtype(field["dtype"]):
                raise ReplayStoreError(
                    f"chunk {index} field {name!r} does not match manifest dtype/shape"
                )
        return arrays

    def load_chunk(self, run_id: str, index: int) -> dict[str, np.ndarray]:
        """Load and validate every field from one compressed frame chunk."""

        return self.load_chunk_fields(run_id, index)

    def asset_path(self, run_id: str, relative_path: str) -> Path:
        run = self.get(run_id)
        relative = validate_asset_path(relative_path)
        known = {asset.path: asset for asset in run.manifest.assets}
        descriptor = known.get(relative)
        if descriptor is None:
            raise KeyError(relative)
        path = run.path / "assets" / relative
        try:
            path.resolve().relative_to((run.path / "assets").resolve())
        except ValueError as exc:
            raise ReplayStoreError("asset path escaped the rollout directory") from exc
        self._verify_file(
            path,
            expected_bytes=descriptor.bytes,
            expected_sha256=descriptor.sha256,
            label=f"asset {relative!r} for rollout {run_id!r}",
            verify_hash=True,
        )
        return path

    def iter_files(self, run_id: str) -> Iterable[tuple[str, Path]]:
        run = self.get(run_id)
        yield "manifest.json", run.path / "manifest.json"
        yield "summary.json", run.path / "summary.json"
        for chunk in run.manifest.chunks:
            path = run.path / chunk.file
            self._verify_file(
                path,
                expected_bytes=chunk.bytes,
                expected_sha256=chunk.sha256,
                label=f"chunk {chunk.index} for rollout {run_id!r}",
                verify_hash=True,
            )
            yield chunk.file, path
        for asset in run.manifest.assets:
            path = run.path / "assets" / asset.path
            self._verify_file(
                path,
                expected_bytes=asset.bytes,
                expected_sha256=asset.sha256,
                label=f"asset {asset.path!r} for rollout {run_id!r}",
                verify_hash=True,
            )
            yield f"assets/{asset.path}", path
