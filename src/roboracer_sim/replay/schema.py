"""Versioned, JSON-serializable schemas for recorded RoboRacer rollouts.

The replay format deliberately has no dependency on JAX, MuJoCo, or FastAPI.  A
completed run can therefore be inspected with only Python and NumPy installed.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

SCHEMA_VERSION = 1
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ReplaySchemaError(ValueError):
    """Raised when replay metadata does not conform to the on-disk schema."""


def utc_now_iso() -> str:
    """Return a stable, lexicographically sortable UTC timestamp."""

    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise ReplaySchemaError(
            "run_id must start with an alphanumeric character and contain only "
            "letters, digits, '.', '_', or '-' (maximum 128 characters)"
        )
    return run_id


def validate_asset_path(path: str) -> str:
    """Validate a portable relative asset path and return its normalized form."""

    candidate = PurePosixPath(path.replace("\\", "/"))
    if candidate.is_absolute() or not candidate.parts:
        raise ReplaySchemaError("asset path must be a non-empty relative path")
    if any(part in {"", ".", ".."} for part in candidate.parts):
        raise ReplaySchemaError("asset path may not contain '.', '..', or empty parts")
    return candidate.as_posix()


def ensure_json_value(value: Any, *, where: str = "value") -> Any:
    """Return a JSON-safe copy, rejecting silent lossy conversions and NaNs."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReplaySchemaError(f"{where} must not contain NaN or infinity")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ReplaySchemaError(f"{where} keys must be strings")
            result[key] = ensure_json_value(item, where=f"{where}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            ensure_json_value(item, where=f"{where}[{index}]")
            for index, item in enumerate(value)
        ]
    # NumPy scalar support without importing NumPy into the metadata module.
    if hasattr(value, "item"):
        try:
            return ensure_json_value(value.item(), where=where)
        except (TypeError, ValueError):
            pass
    raise ReplaySchemaError(f"{where} contains unsupported JSON value {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class TrackIdentity:
    """Identity of the exact track bundle used for a rollout."""

    id: str
    version: str = "1"
    hash: str = ""

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ReplaySchemaError("track id must be a non-empty string")
        if not isinstance(self.version, str):
            raise ReplaySchemaError("track version must be a string")
        if not isinstance(self.hash, str):
            raise ReplaySchemaError("track hash must be a string")


@dataclass(frozen=True, slots=True)
class ChunkDescriptor:
    index: int
    file: str
    start: int
    count: int
    bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if self.index < 0 or self.start < 0 or self.count <= 0 or self.bytes <= 0:
            raise ReplaySchemaError("invalid chunk descriptor bounds")
        validate_asset_path(self.file)


@dataclass(frozen=True, slots=True)
class AssetDescriptor:
    path: str
    bytes: int
    sha256: str
    media_type: str | None = None

    def __post_init__(self) -> None:
        validate_asset_path(self.path)
        if self.bytes < 0:
            raise ReplaySchemaError("asset byte count must be non-negative")


@dataclass(frozen=True, slots=True)
class RolloutManifest:
    """Metadata required to discover and decode a completed run."""

    run_id: str
    created_at: str
    track: TrackIdentity
    timestep: float
    frame_count: int
    chunk_size: int
    fields: Mapping[str, Mapping[str, Any]]
    chunks: tuple[ChunkDescriptor, ...]
    seed: int = 0
    policy: Mapping[str, Any] = field(default_factory=dict)
    config: Mapping[str, Any] = field(default_factory=dict)
    assets: tuple[AssetDescriptor, ...] = ()
    status: str = "complete"
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_run_id(self.run_id)
        if not isinstance(self.created_at, str) or not self.created_at.endswith("Z"):
            raise ReplaySchemaError("created_at must be an ISO-8601 UTC timestamp ending in Z")
        try:
            datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ReplaySchemaError("created_at is not a valid ISO-8601 timestamp") from exc
        if self.schema_version != SCHEMA_VERSION:
            raise ReplaySchemaError(
                f"unsupported schema version {self.schema_version}; expected {SCHEMA_VERSION}"
            )
        if self.status != "complete":
            raise ReplaySchemaError("only completed manifests are discoverable")
        if self.timestep <= 0 or not math.isfinite(self.timestep):
            raise ReplaySchemaError("timestep must be finite and positive")
        if self.frame_count <= 0 or self.chunk_size <= 0:
            raise ReplaySchemaError("frame_count and chunk_size must be positive")
        if sum(chunk.count for chunk in self.chunks) != self.frame_count:
            raise ReplaySchemaError("chunk frame counts do not match frame_count")
        expected_start = 0
        for expected_index, chunk in enumerate(self.chunks):
            if chunk.index != expected_index or chunk.start != expected_start:
                raise ReplaySchemaError("chunks must be contiguous and ordered")
            expected_start += chunk.count
        if not isinstance(self.fields, Mapping) or not self.fields:
            raise ReplaySchemaError("manifest fields must be a non-empty mapping")
        for name, spec in self.fields.items():
            if not isinstance(name, str) or not isinstance(spec, Mapping):
                raise ReplaySchemaError("invalid manifest field descriptor")
            dtype = spec.get("dtype")
            shape = spec.get("shape")
            if not isinstance(dtype, str) or not isinstance(shape, list):
                raise ReplaySchemaError(f"field {name!r} requires dtype and shape")
            if any(not isinstance(size, int) or size < 0 for size in shape):
                raise ReplaySchemaError(f"field {name!r} has an invalid shape")
        ensure_json_value(dict(self.fields), where="fields")
        ensure_json_value(dict(self.policy), where="policy")
        ensure_json_value(dict(self.config), where="config")
        asset_paths = [asset.path for asset in self.assets]
        if len(asset_paths) != len(set(asset_paths)):
            raise ReplaySchemaError("manifest asset paths must be unique")

    def to_dict(self) -> dict[str, Any]:
        return ensure_json_value(asdict(self), where="manifest")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RolloutManifest:
        try:
            track = TrackIdentity(**value["track"])
            chunks = tuple(ChunkDescriptor(**chunk) for chunk in value["chunks"])
            assets = tuple(AssetDescriptor(**asset) for asset in value.get("assets", ()))
            return cls(
                run_id=value["run_id"],
                created_at=value["created_at"],
                track=track,
                timestep=value["timestep"],
                frame_count=value["frame_count"],
                chunk_size=value["chunk_size"],
                fields=value["fields"],
                chunks=chunks,
                seed=value.get("seed", 0),
                policy=value.get("policy", {}),
                config=value.get("config", {}),
                assets=assets,
                status=value.get("status", "complete"),
                schema_version=value.get("schema_version", 0),
            )
        except (KeyError, TypeError) as exc:
            raise ReplaySchemaError(f"invalid manifest: {exc}") from exc


@dataclass(frozen=True, slots=True)
class RolloutSummary:
    """Small discovery/index record for a completed run."""

    run_id: str
    return_: float
    distance: float
    completed_laps: int
    duration_seconds: float
    termination_reason: str
    current_lap_time: float | None = None
    last_lap_time: float | None = None
    best_lap_time: float | None = None
    collisions: int = 0
    offroad_frames: int = 0
    rollovers: int = 0
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_run_id(self.run_id)
        if self.schema_version != SCHEMA_VERSION:
            raise ReplaySchemaError("unsupported summary schema version")
        for name in ("return_", "distance", "duration_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ReplaySchemaError(f"{name} must be finite")
        for name in ("current_lap_time", "last_lap_time", "best_lap_time"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ReplaySchemaError(f"{name} must be finite when provided")
        if min(self.completed_laps, self.collisions, self.offroad_frames, self.rollovers) < 0:
            raise ReplaySchemaError("summary counts must be non-negative")
        if self.distance < 0 or self.duration_seconds < 0:
            raise ReplaySchemaError("summary distance and duration must be non-negative")
        if not isinstance(self.termination_reason, str) or not self.termination_reason:
            raise ReplaySchemaError("termination_reason must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["return"] = value.pop("return_")
        return ensure_json_value(value, where="summary")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RolloutSummary:
        try:
            return cls(
                run_id=value["run_id"],
                return_=value.get("return", value.get("return_", 0.0)),
                distance=value.get("distance", 0.0),
                completed_laps=value.get("completed_laps", 0),
                duration_seconds=value.get("duration_seconds", 0.0),
                termination_reason=value.get("termination_reason", "unknown"),
                current_lap_time=value.get("current_lap_time"),
                last_lap_time=value.get("last_lap_time"),
                best_lap_time=value.get("best_lap_time"),
                collisions=value.get("collisions", 0),
                offroad_frames=value.get("offroad_frames", 0),
                rollovers=value.get("rollovers", 0),
                schema_version=value.get("schema_version", 0),
            )
        except (KeyError, TypeError) as exc:
            raise ReplaySchemaError(f"invalid summary: {exc}") from exc
