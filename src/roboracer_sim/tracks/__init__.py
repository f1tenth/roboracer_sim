"""Versioned track bundles and geometry helpers for RoboRacer Sim."""

from .geometry import (
    LapProgress,
    Projection,
    advance_lap_progress,
    crosses_gate,
    project_to_reference,
)
from .loader import (
    MANIFEST_NAME,
    TRACK_PATH_ENV,
    TRACK_SCHEMA_VERSION,
    list_tracks,
    load_track,
)
from .model import (
    CoordinateFrame,
    GateSpec,
    ReferenceLine,
    SpawnPose,
    SurfaceMaterial,
    TrackArrays,
    TrackBounds,
    TrackSpec,
)

__all__ = [
    "MANIFEST_NAME",
    "TRACK_PATH_ENV",
    "TRACK_SCHEMA_VERSION",
    "CoordinateFrame",
    "GateSpec",
    "LapProgress",
    "Projection",
    "ReferenceLine",
    "SpawnPose",
    "SurfaceMaterial",
    "TrackArrays",
    "TrackBounds",
    "TrackSpec",
    "advance_lap_progress",
    "crosses_gate",
    "list_tracks",
    "load_track",
    "project_to_reference",
]
