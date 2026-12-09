"""Record a physics-free replay that shows a track with the car at its start."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .store import RolloutWriter
from .track_snapshot import snapshot_track_assets
from .vehicle_snapshot import snapshot_vehicle_asset

PREVIEW_POLICY = "map-preview"


def record_map_preview(
    track: Any,
    root: str | os.PathLike[str],
    *,
    frames: int = 2,
    timestep: float = 0.5,
) -> str:
    """Write a short rollout parked at the first spawn and return its run ID.

    The viewer lists completed runs only, so a freshly imported map becomes
    viewable immediately through this preview, without compiling or stepping
    an environment. Only the native MuJoCo vehicle model is compiled, to export
    the car's visual asset.
    """

    from ..model import load_mujoco_model
    from ..tracks import load_track

    spec = load_track(track)
    spawn = spec.spawns[0]
    writer = RolloutWriter(
        Path(root).expanduser(),
        track_id=spec.track_id,
        track_version=spec.version,
        track_hash=spec.content_hash,
        timestep=timestep,
        seed=0,
        policy={"name": PREVIEW_POLICY, "algorithm": "none"},
        kind="preview",
        config={"preview": True},
    )
    try:
        snapshot_track_assets(writer, spec)
        try:
            snapshot_vehicle_asset(writer, load_mujoco_model(track=spec))
        except Exception:  # noqa: BLE001 - the viewer falls back to a simple car
            pass
        position = np.asarray(spawn.position, dtype=np.float32)
        orientation = np.asarray(spawn.quaternion_wxyz, dtype=np.float32)
        for _ in range(max(1, frames)):
            writer.append(
                {
                    "position": position,
                    "orientation": orientation,
                    "speed": np.float32(0.0),
                    "progress": np.float32(0.0),
                }
            )
        stored = writer.finalize(termination_reason="map_preview")
    except BaseException:
        writer.abort()
        raise
    return stored.manifest.run_id
