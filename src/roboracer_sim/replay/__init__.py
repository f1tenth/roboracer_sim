"""Rollout persistence and local web replay for :mod:`roboracer_sim`."""

from .depth_camera import DepthCamera, DepthCameraConfig, open_depth_camera
from .schema import (
    SCHEMA_VERSION,
    AssetDescriptor,
    ChunkDescriptor,
    ReplaySchemaError,
    RolloutManifest,
    RolloutSummary,
    TrackIdentity,
)
from .server import DEFAULT_HOST, DEFAULT_PORT, create_app, serve
from .store import (
    DEFAULT_CHUNK_SIZE,
    ROLLOUT_ROOT_ENV,
    ReplayStoreError,
    RolloutStore,
    RolloutWriter,
    StoredRun,
    default_rollout_root,
)
from .track_snapshot import TrackReplaySnapshot, snapshot_track_assets
from .vehicle_snapshot import (
    VehicleReplaySnapshot,
    snapshot_vehicle_asset,
    vehicle_glb_bytes,
)

__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_CHUNK_SIZE",
    "ROLLOUT_ROOT_ENV",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "AssetDescriptor",
    "ChunkDescriptor",
    "DepthCamera",
    "DepthCameraConfig",
    "ReplaySchemaError",
    "ReplayStoreError",
    "RolloutManifest",
    "RolloutStore",
    "RolloutSummary",
    "RolloutWriter",
    "StoredRun",
    "TrackIdentity",
    "TrackReplaySnapshot",
    "VehicleReplaySnapshot",
    "create_app",
    "default_rollout_root",
    "open_depth_camera",
    "serve",
    "snapshot_track_assets",
    "snapshot_vehicle_asset",
    "vehicle_glb_bytes",
]
