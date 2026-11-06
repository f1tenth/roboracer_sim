"""Named waypoint paths (racelines or centre lines) edited in the replay viewer.

Each path is stored per track as ``<root>/<track_id>/<name>.csv`` (``x,y,z``
rows in metres, the same columns ``roboracer-add-map --route`` reads) plus a
``<name>.json`` summary, which also keeps any checkpoints edited with the path
(lap fractions along the track's reference line). The default root is
``~/.local/share/roboracer_sim/paths`` (``ROBORACER_SIM_PATH_DIR`` overrides).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

PATH_ROOT_ENV = "ROBORACER_SIM_PATH_DIR"
PATH_KINDS = ("raceline", "centerline")
MAX_WAYPOINTS = 5000
_SAFE_TRACK = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def default_path_root() -> Path:
    configured = os.environ.get(PATH_ROOT_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local" / "share" / "roboracer_sim" / "paths"


def path_name(name: str) -> str:
    """A safe file name: lowercase letters, digits, and underscores."""

    slug = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")[:64]
    if not slug:
        raise ValueError("the path name must contain letters or digits")
    return slug


def _track_folder(root: Path, track_id: str) -> Path:
    if not _SAFE_TRACK.match(track_id) or track_id in {".", ".."}:
        raise ValueError(f"invalid track id {track_id!r}")
    return root / track_id


def _closed_length(points: list[list[float]]) -> float:
    total = 0.0
    for index, point in enumerate(points):
        following = points[(index + 1) % len(points)]
        total += math.dist(point[:2], following[:2])
    return total


def save_path(
    root: Path,
    track_id: str,
    name: str,
    points: Any,
    *,
    kind: str = "raceline",
    overwrite: bool = False,
    checkpoints: Any = None,
) -> dict[str, Any]:
    """Validate and store a closed waypoint loop; return its summary.

    ``checkpoints`` optionally lists lap fractions in ``(0, 1)`` along the
    track's reference line, as edited beside the path.
    """

    if kind not in PATH_KINDS:
        raise ValueError(f"kind must be one of {PATH_KINDS}")
    if not isinstance(points, list) or not 3 <= len(points) <= MAX_WAYPOINTS:
        raise ValueError(f"a path needs between 3 and {MAX_WAYPOINTS} waypoints")
    cleaned: list[list[float]] = []
    for point in points:
        if not isinstance(point, list | tuple) or len(point) not in (2, 3):
            raise ValueError("each waypoint must be [x, y] or [x, y, z]")
        values = [float(value) for value in point]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("waypoints must be finite numbers")
        cleaned.append(values if len(values) == 3 else [*values, 0.0])
    fractions: list[float] | None = None
    if checkpoints is not None:
        if not isinstance(checkpoints, list) or not 1 <= len(checkpoints) <= 100:
            raise ValueError("checkpoints must be a list of 1 to 100 lap fractions")
        fractions = sorted({round(float(value), 6) for value in checkpoints})
        if any(not 0.0 < value < 1.0 for value in fractions):
            raise ValueError("checkpoint fractions must lie strictly between 0 and 1")
    slug = path_name(name)
    folder = _track_folder(root, track_id)
    csv_path = folder / f"{slug}.csv"
    if csv_path.exists() and not overwrite:
        raise FileExistsError(f"a path named {slug!r} already exists for {track_id}")
    folder.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(f"{x:.4f},{y:.4f},{z:.4f}" for x, y, z in cleaned)
    temporary = csv_path.with_suffix(".csv.partial")
    temporary.write_text(f"# x_m,y_m,z_m ({kind}, closed loop)\n{rows}\n", encoding="utf-8")
    temporary.replace(csv_path)
    summary = {
        "name": slug,
        "kind": kind,
        "track_id": track_id,
        "waypoints": len(cleaned),
        "length_m": round(_closed_length(cleaned), 2),
        "saved": time.time(),
        "file": str(csv_path),
    }
    if fractions is not None:
        summary["checkpoints"] = fractions
    (folder / f"{slug}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def list_paths(root: Path, track_id: str) -> list[dict[str, Any]]:
    """Saved path summaries for a track, newest first."""

    folder = _track_folder(root, track_id)
    if not folder.is_dir():
        return []
    summaries = []
    for meta in folder.glob("*.json"):
        try:
            summary = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (folder / f"{meta.stem}.csv").is_file():
            summaries.append(summary)
    return sorted(summaries, key=lambda item: -float(item.get("saved", 0)))


def load_path(root: Path, track_id: str, name: str) -> list[list[float]]:
    csv_path = _track_folder(root, track_id) / f"{path_name(name)}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(name)
    points = []
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            points.append([float(value) for value in line.split(",")[:3]])
    return points


def load_checkpoints(root: Path, track_id: str, name: str) -> list[float] | None:
    """Checkpoint lap fractions saved with a path, or None if it has none."""

    meta = _track_folder(root, track_id) / f"{path_name(name)}.json"
    try:
        values = json.loads(meta.read_text(encoding="utf-8")).get("checkpoints")
    except (OSError, ValueError):
        return None
    return [float(value) for value in values] if values else None
