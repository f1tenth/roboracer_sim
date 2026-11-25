"""Friction zones on a custom map: parts of the track with their own grip.

A zone is an axis-aligned rectangle in map metres with a friction
coefficient. Applying zones gives every distinct coefficient its own surface
(``traction_scale`` = the coefficient) and relabels the editable cells inside
each zone with it, so the physics picks the grip up exactly as for any other
surface: every wheel samples the surface under it each control step and its
tyre friction becomes that surface's coefficient (MJX, Warp, and multi-car
races alike), and rolling resistance and the off-track rule are unchanged.

Editable cells are the map's track, plus the ground along any waypoint path
saved for the map, as far either side as the track's own half-width at the
nearest point of its route (so a path driven off the detected track can have
its grip set too). Steep ground (walls) never is. A zone only changes grip:
each cell keeps whether it counts as off the track.

The bundle keeps its labels and surfaces from before the first zone
(``surface_labels_base.npy``, and the surface count in ``friction_zones.json``),
so zones can be changed or removed any number of times without loss.

Example::

    uv run python -m roboracer_sim.tracks.friction_zones hallwaytest 0,-1,4,1,0.3
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "FrictionZone",
    "MAX_ZONES",
    "apply_friction_zones",
    "drivable_mask_png",
    "friction_colour",
    "load_friction_zones",
    "saved_path_points",
]

ZONES_FILE = "friction_zones.json"
BASE_LABELS = "surface_labels_base.npy"
MAX_ZONES = 64
MIN_FRICTION, MAX_FRICTION = 0.05, 3.0


@dataclass(frozen=True, slots=True)
class FrictionZone:
    """Rectangle ``[x0, x1] x [y0, y1]`` (map metres) with tyre friction ``friction``."""

    x0: float
    y0: float
    x1: float
    y1: float
    friction: float

    @classmethod
    def parse(cls, value: Mapping[str, Any]) -> FrictionZone:
        try:
            x0, y0, x1, y1, friction = (
                float(value[key]) for key in ("x0", "y0", "x1", "y1", "friction")
            )
        except (KeyError, TypeError, ValueError):
            raise ValueError("a zone needs numeric x0, y0, x1, y1 and friction") from None
        if not all(np.isfinite((x0, y0, x1, y1, friction))):
            raise ValueError("zone values must be finite")
        if not MIN_FRICTION <= friction <= MAX_FRICTION:
            raise ValueError(f"friction must be between {MIN_FRICTION} and {MAX_FRICTION}")
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        if x1 - x0 < 1e-3 or y1 - y0 < 1e-3:
            raise ValueError("a zone must have some width and length")
        return cls(x0, y0, x1, y1, round(friction, 4))

    def as_json(self) -> dict[str, float]:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "friction": self.friction,
        }


def friction_colour(friction: float) -> tuple[int, int, int]:
    """Low grip blue, ordinary grip green, high grip red (as the viewer draws zones)."""

    t = float(np.clip((friction - 0.1) / 1.4, 0.0, 1.0))
    stops = np.array([[60, 140, 255], [70, 220, 200], [190, 230, 60], [255, 120, 60]], float)
    position = t * (len(stops) - 1)
    k = min(int(position), len(stops) - 2)
    mixed = stops[k] + (stops[k + 1] - stops[k]) * (position - k)
    return tuple(int(round(channel)) for channel in mixed)  # type: ignore[return-value]


def load_friction_zones(bundle: str | Path) -> list[FrictionZone]:
    """The zones saved with a bundle (none if it has never had any)."""

    path = Path(bundle).expanduser() / ZONES_FILE
    if not path.is_file():
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    return [FrictionZone.parse(zone) for zone in document.get("zones", [])]


# Ground steeper than this (60 degrees) is a wall: zones never change it.
_STEEP_GRADIENT = float(np.tan(np.radians(60.0)))


def saved_path_points(path_root: str | Path | None, track_id: str) -> list[np.ndarray]:
    """The waypoints (x, y) of every path saved for ``track_id``."""

    if path_root is None:
        return []
    folder = Path(path_root).expanduser() / track_id
    paths = []
    for csv in sorted(folder.glob("*.csv")) if folder.is_dir() else []:
        try:
            table = np.loadtxt(csv, delimiter=",", comments="#", ndmin=2)
        except (OSError, ValueError):
            continue
        if table.shape[0] >= 2 and table.shape[1] >= 2 and np.isfinite(table[:, :2]).all():
            paths.append(table[:, :2].astype(np.float64))
    return paths


def _base_state(bundle: Path, document: Mapping[str, Any]) -> tuple[np.ndarray, int, dict]:
    """The labels and surface count from before any zone, and the saved zone state."""

    base_path, zones_path = bundle / BASE_LABELS, bundle / ZONES_FILE
    if base_path.is_file() and zones_path.is_file():
        state = json.loads(zones_path.read_text(encoding="utf-8"))
        return np.load(base_path), int(state["base_surface_count"]), state
    labels = np.load(bundle / document["assets"]["surface_labels"])
    return labels, len(document["surfaces"]), {}


def _editable_cells(
    bundle: Path,
    document: Mapping[str, Any],
    base: np.ndarray,
    off_track: np.ndarray,
    paths: Sequence[np.ndarray],
) -> np.ndarray:
    """Cells zones may change: track, plus ground along the saved paths; never walls."""

    (x_lo, x_hi), (y_lo, y_hi) = document["bounds"]["x"], document["bounds"]["y"]
    rows, columns = base.shape
    xs, ys = np.linspace(x_lo, x_hi, columns), np.linspace(y_lo, y_hi, rows)
    editable = ~off_track[np.clip(base, 0, len(off_track) - 1)]
    if paths:
        from scipy.spatial import cKDTree

        with np.load(bundle / document["assets"]["reference_line"]) as reference:
            route, widths = reference["points"][:, :2], np.max(reference["widths"], axis=1)
        cell = min(float(xs[1] - xs[0]), float(ys[1] - ys[0]))
        dense = []
        for path in paths:
            closed = np.vstack((path, path[:1]))
            for a, b in zip(closed[:-1], closed[1:], strict=True):
                steps = max(1, int(np.ceil(np.linalg.norm(b - a) / cell)))
                dense.append(a + (b - a) * (np.arange(steps)[:, None] / steps))
        points = np.vstack(dense)
        # How far either side of a waypoint counts: the track's own half-width
        # at the nearest point of its route.
        _, nearest = cKDTree(route).query(points)
        reach = widths[nearest]
        xx, yy = np.meshgrid(xs, ys)
        distance, which = cKDTree(points).query(np.column_stack((xx.ravel(), yy.ravel())))
        editable |= (distance <= reach[which]).reshape(base.shape)
    heights = np.load(bundle / document["assets"]["heightfield"])
    if heights.shape == base.shape:
        gy, gx = np.gradient(heights, ys, xs)
        editable &= np.hypot(gx, gy) <= _STEEP_GRADIENT
    return editable


def drivable_mask_png(
    bundle: str | Path, paths: Sequence[np.ndarray] | None = None
) -> tuple[bytes, dict[str, list[float]]]:
    """Where zones take effect, as a PNG, with the map bounds.

    White is editable: the track, plus the ground along ``paths`` (default:
    those the zones were last saved with). Image rows run north first, one
    pixel per grid cell; the bounds are those of the cell centres.
    """

    import io

    from PIL import Image

    bundle = Path(bundle).expanduser()
    document = tomllib.loads((bundle / "manifest.toml").read_text(encoding="utf-8"))
    labels, count, state = _base_state(bundle, document)
    if paths is None:
        paths = [np.asarray(path, dtype=np.float64) for path in state.get("paths", [])]
    off_track = np.array([bool(s["off_track"]) for s in document["surfaces"][:count]])
    editable = _editable_cells(bundle, document, labels, off_track, paths)
    image = Image.fromarray(np.flipud(editable).astype(np.uint8) * 255)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    bounds = {"x": list(document["bounds"]["x"]), "y": list(document["bounds"]["y"])}
    return buffer.getvalue(), bounds


def _surface_blocks(surfaces: Sequence[Mapping[str, Any]]) -> str:
    blocks = []
    for surface in surfaces:
        colour = ", ".join(str(int(channel)) for channel in surface["color_rgb"])
        blocks.append(
            "[[surfaces]]\n"
            f"id = {int(surface['id'])}\n"
            f"name = {json.dumps(str(surface['name']))}\n"
            f"traction_scale = {float(surface['traction_scale'])!r}\n"
            f"rolling_resistance = {float(surface['rolling_resistance'])!r}\n"
            f"off_track = {'true' if surface['off_track'] else 'false'}\n"
            f"color_rgb = [{colour}]\n"
        )
    return "\n".join(blocks)


def _replace_surfaces(text: str, surfaces: Sequence[Mapping[str, Any]]) -> str:
    """The manifest with its ``[[surfaces]]`` tables replaced by ``surfaces``."""

    pattern = re.compile(r"^\[\[surfaces\]\]\n(?:(?!^\[).*\n?)*", re.M)
    matches = list(pattern.finditer(text))
    if not matches:
        raise ValueError("the map manifest lists no surfaces")
    start, end = matches[0].start(), matches[-1].end()
    replacement = _surface_blocks(surfaces) + "\n"
    return text[:start] + replacement + text[end:]


def apply_friction_zones(
    bundle: str | Path,
    zones: Sequence[Mapping[str, Any] | FrictionZone],
    paths: Sequence[np.ndarray] | None = None,
) -> dict[str, int]:
    """Replace the bundle's friction zones with ``zones`` (empty clears them).

    ``paths`` are waypoint paths (``(N, 2)`` map metres) whose ground zones may
    also change, besides the track; by default those last saved with the
    zones. Returns the number of zones and of cells whose grip they set.
    """

    bundle = Path(bundle).expanduser()
    parsed = [
        zone if isinstance(zone, FrictionZone) else FrictionZone.parse(zone) for zone in zones
    ]
    if len(parsed) > MAX_ZONES:
        raise ValueError(f"at most {MAX_ZONES} friction zones")
    manifest_path = bundle / "manifest.toml"
    text = manifest_path.read_text(encoding="utf-8")
    document = tomllib.loads(text)
    labels_name = document["assets"]["surface_labels"]
    labels_path = bundle / labels_name
    base_path = bundle / BASE_LABELS
    zones_path = bundle / ZONES_FILE

    # The map as it was before any zone: kept the first time, reused after.
    base, base_count, state = _base_state(bundle, document)
    if not state:
        np.save(base_path, base)
    if paths is None:
        paths = [np.asarray(path, dtype=np.float64) for path in state.get("paths", [])]
    paths = [np.asarray(path, dtype=np.float64)[:, :2] for path in paths]
    surfaces = [dict(surface) for surface in document["surfaces"][:base_count]]
    off_track = np.array([bool(surface["off_track"]) for surface in surfaces])
    if base.max() >= len(surfaces):
        raise ValueError("the saved base surface labels do not match the map's surfaces")
    if len(surfaces) + 2 * len({zone.friction for zone in parsed}) > 256:
        raise ValueError("too many surfaces for the label grid")

    (x_lo, x_hi), (y_lo, y_hi) = document["bounds"]["x"], document["bounds"]["y"]
    rows, columns = base.shape
    xs = np.linspace(x_lo, x_hi, columns)
    ys = np.linspace(y_lo, y_hi, rows)
    labels = base.copy()
    editable = _editable_cells(bundle, document, base, off_track, paths)
    base_off = off_track[base]
    ids: dict[tuple[float, bool], int] = {}
    changed = np.zeros(base.shape, dtype=bool)
    for zone in parsed:  # later zones paint over earlier ones
        columns_in = (xs >= zone.x0) & (xs <= zone.x1)
        rows_in = (ys >= zone.y0) & (ys <= zone.y1)
        inside = rows_in[:, None] & columns_in[None, :] & editable
        # One surface per grip and off-track flag: a zone changes grip only.
        for off in (False, True):
            cells = inside & (base_off == off)
            if not cells.any():
                continue
            key = (zone.friction, off)
            if key not in ids:
                # Rolling resistance from the surface the zone mostly covers.
                under = np.bincount(base[cells], minlength=len(off_track)).argmax()
                ids[key] = len(surfaces)
                surfaces.append(
                    {
                        "id": len(surfaces),
                        "name": f"friction {zone.friction:g}" + (" (off track)" if off else ""),
                        "traction_scale": float(zone.friction),
                        "rolling_resistance": float(surfaces[under]["rolling_resistance"]),
                        "off_track": off,
                        "color_rgb": list(friction_colour(zone.friction)),
                    }
                )
            labels[cells] = ids[key]
        changed |= inside
    np.save(labels_path, labels.astype(base.dtype))

    text = _replace_surfaces(text, surfaces)
    digest = sha256(labels_path.read_bytes()).hexdigest()
    text = re.sub(r'("surface_labels" = )"[0-9a-f]+"', rf'\g<1>"{digest}"', text)
    manifest_path.write_text(text, encoding="utf-8")
    zones_path.write_text(
        json.dumps(
            {
                "base_surface_count": base_count,
                "zones": [zone.as_json() for zone in parsed],
                # Saved so later re-applies (after erasing, say) match.
                "paths": [np.round(path, 4).tolist() for path in paths],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"zones": len(parsed), "cells": int(changed.sum())}


def main(argv: Sequence[str] | None = None) -> None:
    from .loader import user_track_dir

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("map", help="custom map ID (user track folder) or bundle path")
    parser.add_argument(
        "zones", nargs="*", help="x0,y0,x1,y1,friction in map metres (none: clear every zone)"
    )
    args = parser.parse_args(argv)
    bundle = Path(args.map).expanduser()
    if not (bundle / "manifest.toml").is_file():
        bundle = user_track_dir() / args.map
    zones = []
    for item in args.zones:
        x0, y0, x1, y1, friction = (float(value) for value in item.split(","))
        zones.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "friction": friction})
    from ..replay.paths import default_path_root

    track_id = tomllib.loads((bundle / "manifest.toml").read_text(encoding="utf-8"))["id"]
    paths = saved_path_points(default_path_root(), track_id)
    result = apply_friction_zones(bundle, zones, paths)
    print(f"{result['zones']} friction zone(s) cover {result['cells']} cells in {bundle}")


if __name__ == "__main__":
    main()
