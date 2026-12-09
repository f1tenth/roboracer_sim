"""Props placed on a map: where they are saved, and what the physics makes of them.

A map's props live in ``<props dir>/<track id>.json`` (``~/.local/share/
roboracer_sim/props`` unless ``ROBORACER_SIM_PROPS_DIR`` says otherwise), so any
map can have them, packaged and built-in ones included, without touching the
map itself. Each placement is a prop type, a ground position (map metres), a
heading, and a scale.

:func:`roboracer_sim.tracks.load_track` attaches a map's props to its
``TrackSpec``; the scene then gets each prop's collision boxes as static
MuJoCo boxes standing on the terrain, and the lidar and the wall-strike rule
see them as raised ground (:func:`prop_heights`).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import PROP_TYPES

__all__ = [
    "CAR_CLEARANCE",
    "MAX_PROPS",
    "PROPS_DIR_ENV",
    "SCALE_RANGE",
    "PropPlacement",
    "WorldBox",
    "load_placements",
    "parse_placements",
    "prop_heights",
    "props_dir",
    "save_placements",
    "spawn_conflicts",
    "world_boxes",
]

PROPS_DIR_ENV = "ROBORACER_SIM_PROPS_DIR"
# Props keep this far (m) from each spawn pose's centre, so a car started,
# restarted, or gridded there never begins inside one.
CAR_CLEARANCE = 0.36
MAX_PROPS = 400
SCALE_RANGE = (0.25, 4.0)
_TRACK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


@dataclass(frozen=True, slots=True)
class PropPlacement:
    """Prop ``type`` at map ``(x, y)``, turned ``yaw`` rad, ``scale`` times its size."""

    type: str
    x: float
    y: float
    yaw: float = 0.0
    scale: float = 1.0

    def as_json(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "yaw": round(self.yaw, 4),
            "scale": round(self.scale, 4),
        }


@dataclass(frozen=True, slots=True)
class WorldBox:
    """A collision box in the world: centre, half extents (m), heading about z (rad)."""

    centre: tuple[float, float, float]
    half: tuple[float, float, float]
    yaw: float


def props_dir() -> Path:
    configured = os.environ.get(PROPS_DIR_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local" / "share" / "roboracer_sim" / "props"


def _props_file(track_id: str) -> Path:
    if not _TRACK_ID.fullmatch(str(track_id)):
        raise ValueError(f"invalid track id {track_id!r}")
    return props_dir() / f"{track_id}.json"


def parse_placements(items: Any) -> tuple[PropPlacement, ...]:
    """Validate placements (a list of dicts); raises ``ValueError`` on bad input."""

    if isinstance(items, Mapping):
        items = items.get("props", [])
    if not isinstance(items, Sequence) or isinstance(items, str | bytes):
        raise ValueError("props must be a list")
    if len(items) > MAX_PROPS:
        raise ValueError(f"at most {MAX_PROPS} props per map")
    placements = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"prop {index} must be an object")
        kind = item.get("type")
        if kind not in PROP_TYPES:
            raise ValueError(f"prop {index}: unknown type {kind!r}")
        try:
            x, y = float(item["x"]), float(item["y"])
            yaw = float(item.get("yaw", 0.0))
            scale = float(item.get("scale", 1.0))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"prop {index}: x, y, yaw and scale must be numbers") from None
        if not all(math.isfinite(value) for value in (x, y, yaw, scale)):
            raise ValueError(f"prop {index}: values must be finite")
        if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
            raise ValueError(f"prop {index}: scale must be within {SCALE_RANGE}")
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        placements.append(PropPlacement(str(kind), x, y, yaw, scale))
    return tuple(placements)


def load_placements(track_id: str) -> tuple[PropPlacement, ...]:
    """The props saved for ``track_id`` (none if it has no file, or it is unreadable)."""

    try:
        path = _props_file(track_id)
        if not path.is_file():
            return ()
        return parse_placements(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return ()


def save_placements(track_id: str, items: Any) -> tuple[PropPlacement, ...]:
    """Validate and save ``track_id``'s props (an empty list removes its file)."""

    placements = parse_placements(items)
    path = _props_file(track_id)
    if not placements:
        path.unlink(missing_ok=True)
        return placements
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    document = {"version": 1, "track_id": track_id, "props": [p.as_json() for p in placements]}
    temporary.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)
    # What is on disk (rounded), so a save and a later load agree exactly.
    return parse_placements(document)


def ground_height(heights: np.ndarray, bounds: Any, x: float, y: float) -> float:
    """Bilinear terrain height (m) at map ``(x, y)``; clamped at the map's edge."""

    rows, columns = heights.shape
    column = (x - bounds.x_min) * (columns - 1) / max(bounds.x_max - bounds.x_min, 1e-9)
    row = (y - bounds.y_min) * (rows - 1) / max(bounds.y_max - bounds.y_min, 1e-9)
    column = min(max(column, 0.0), columns - 1.0)
    row = min(max(row, 0.0), rows - 1.0)
    c0, r0 = int(math.floor(column)), int(math.floor(row))
    c1, r1 = min(c0 + 1, columns - 1), min(r0 + 1, rows - 1)
    wc, wr = column - c0, row - r0
    return float(
        heights[r0, c0] * (1 - wr) * (1 - wc)
        + heights[r1, c0] * wr * (1 - wc)
        + heights[r0, c1] * (1 - wr) * wc
        + heights[r1, c1] * wr * wc
    )


def footprint_points(prop: Any) -> list[tuple[float, float]]:
    """Where a prop meets the ground (its frame, scale 1): grounded box corners and centres."""

    points = []
    for box in prop.boxes:
        if box.centre[2] - box.half[2] > 0.02:
            continue  # overhead parts do not stand on the ground
        cx, cy, _ = box.centre
        hx, hy, _ = box.half
        points.append((cx, cy))
        points += [(cx + sx * hx, cy + sy * hy) for sx in (-1, 1) for sy in (-1, 1)]
    return points or [(0.0, 0.0)]


def world_boxes(
    placements: Iterable[PropPlacement], heights: np.ndarray, bounds: Any
) -> list[WorldBox]:
    """Every placed prop's collision boxes, standing on the terrain under its origin."""

    boxes = []
    for placement in placements:
        prop = PROP_TYPES[placement.type]
        cosine, sine, scale = math.cos(placement.yaw), math.sin(placement.yaw), placement.scale
        # Stand on the highest ground under the footprint (as the viewer
        # draws it), so no part of the prop sinks into a slope or bump.
        base = max(
            ground_height(
                heights,
                bounds,
                placement.x + scale * (cosine * px - sine * py),
                placement.y + scale * (sine * px + cosine * py),
            )
            for px, py in footprint_points(prop)
        )
        for box in prop.boxes:
            cx, cy, cz = (value * scale for value in box.centre)
            boxes.append(
                WorldBox(
                    (
                        placement.x + cosine * cx - sine * cy,
                        placement.y + sine * cx + cosine * cy,
                        base + cz,
                    ),
                    tuple(value * scale for value in box.half),  # type: ignore[arg-type]
                    placement.yaw,
                )
            )
    return boxes


def prop_heights(
    placements: Sequence[PropPlacement], heights: np.ndarray, bounds: Any
) -> np.ndarray:
    """How far props rise above the terrain at each heightfield cell (m; 0 where none).

    A cell counts when its centre falls inside a box's footprint, and every box
    covers at least the cell nearest its centre, so a thin pole still reads as
    an obstacle to the lidar and the wall-strike rule.
    """

    raised = np.zeros(heights.shape, dtype=np.float32)
    if not placements:
        return raised
    rows, columns = heights.shape
    xs = np.linspace(bounds.x_min, bounds.x_max, columns)
    ys = np.linspace(bounds.y_min, bounds.y_max, rows)
    cell = max((bounds.x_max - bounds.x_min) / max(columns - 1, 1), 1e-9)
    for box in world_boxes(placements, heights, bounds):
        cx, cy, cz = box.centre
        hx, hy, hz = box.half
        top = cz + hz - ground_height(heights, bounds, cx, cy)
        if top <= 0:
            continue
        reach = math.hypot(hx, hy)
        c0 = max(int(np.searchsorted(xs, cx - reach)) - 1, 0)
        c1 = min(int(np.searchsorted(xs, cx + reach)) + 1, columns)
        r0 = max(int(np.searchsorted(ys, cy - reach)) - 1, 0)
        r1 = min(int(np.searchsorted(ys, cy + reach)) + 1, rows)
        if c0 < c1 and r0 < r1:
            gx, gy = np.meshgrid(xs[c0:c1] - cx, ys[r0:r1] - cy)
            cosine, sine = math.cos(box.yaw), math.sin(box.yaw)
            along = cosine * gx + sine * gy
            across = -sine * gx + cosine * gy
            inside = (np.abs(along) <= hx) & (np.abs(across) <= hy)
            window = raised[r0:r1, c0:c1]
            np.maximum(window, np.where(inside, top, 0.0), out=window)
        if hx < cell or hy < cell:
            column = int(round((cx - bounds.x_min) / cell))
            row = int(
                round((cy - bounds.y_min) * (rows - 1) / max(bounds.y_max - bounds.y_min, 1e-9))
            )
            if 0 <= row < rows and 0 <= column < columns:
                raised[row, column] = max(raised[row, column], top)
    return raised


def spawn_conflicts(
    placements: Sequence[PropPlacement],
    spawns: Iterable[tuple[float, float]],
    heights: np.ndarray,
    bounds: Any,
    clearance: float = CAR_CLEARANCE,
) -> list[int]:
    """Indices of placements whose collision boxes come within ``clearance`` of a spawn."""

    spawns = [(float(x), float(y)) for x, y in spawns]
    conflicts = []
    for index, placement in enumerate(placements):
        for box in world_boxes([placement], heights, bounds):
            cosine, sine = math.cos(box.yaw), math.sin(box.yaw)
            hx, hy = box.half[0], box.half[1]
            hit = False
            for sx, sy in spawns:
                dx, dy = sx - box.centre[0], sy - box.centre[1]
                along, across = cosine * dx + sine * dy, -sine * dx + cosine * dy
                gap = math.hypot(max(abs(along) - hx, 0.0), max(abs(across) - hy, 0.0))
                if gap < clearance:
                    hit = True
                    break
            if hit:
                conflicts.append(index)
                break
    return conflicts
