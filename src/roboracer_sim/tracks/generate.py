"""Materialize a configured track as a portable, asset-backed bundle.

Examples:
    python -m roboracer_sim.tracks.generate offroad_3d /tmp/offroad_bundle
"""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .loader import load_track
from .model import TrackSpec


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("portable manifests cannot contain non-finite values")
        return repr(value)
    return json.dumps(value)


def _array_line(name: str, values: Any) -> str:
    return f"{name} = " + json.dumps(np.asarray(values).tolist(), separators=(",", ":"))


def _render_manifest(track: TrackSpec, hashes: dict[str, str]) -> str:
    frame = track.coordinate_frame
    lines = [
        "schema_version = 1",
        f"id = {_toml_value(track.track_id)}",
        f"version = {_toml_value(track.version)}",
        f"display_name = {_toml_value(track.display_name)}",
        f"description = {_toml_value(track.metadata.get('description', ''))}",
        f"license = {_toml_value(track.metadata.get('license', ''))}",
        f"tags = {_toml_value(list(track.metadata.get('tags', ())))}",
        "",
        "[coordinate]",
        f"handedness = {_toml_value(frame.handedness)}",
        f"up_axis = {_toml_value(frame.up_axis)}",
        f"forward_axis = {_toml_value(frame.forward_axis)}",
        f"quaternion_order = {_toml_value(frame.quaternion_order)}",
        f"grid_origin = {_toml_value(frame.grid_origin)}",
        f"row_axis = {_toml_value(frame.row_axis)}",
        f"column_axis = {_toml_value(frame.column_axis)}",
        f"length_unit = {_toml_value(frame.length_unit)}",
        "",
        "[bounds]",
        _array_line("x", (track.bounds.x_min, track.bounds.x_max)),
        _array_line("y", (track.bounds.y_min, track.bounds.y_max)),
        _array_line("z", (track.bounds.z_min, track.bounds.z_max)),
        "",
        "[grid]",
        _array_line("shape", track.shape),
        "",
        "[assets]",
        'heightfield = "heightfield.npy"',
        'albedo = "albedo.npy"',
        'surface_labels = "surface_labels.npy"',
        'reference_line = "reference_line.npz"',
        "",
        "[start_gate]",
        f"name = {_toml_value(track.start_gate.name)}",
        f"reference_fraction = {track.start_gate.reference_fraction!r}",
        _array_line("center", track.start_gate.center),
        _array_line("normal", track.start_gate.normal),
        f"half_width = {track.start_gate.half_width!r}",
        f"half_height = {track.start_gate.half_height!r}",
    ]
    for checkpoint in track.checkpoints:
        lines.extend(
            (
                "",
                "[[checkpoints]]",
                f"name = {_toml_value(checkpoint.name)}",
                f"reference_fraction = {checkpoint.reference_fraction!r}",
                _array_line("center", checkpoint.center),
                _array_line("normal", checkpoint.normal),
                f"half_width = {checkpoint.half_width!r}",
                f"half_height = {checkpoint.half_height!r}",
            )
        )
    for spawn in track.spawns:
        lines.extend(
            (
                "",
                "[[spawns]]",
                f"name = {_toml_value(spawn.name)}",
                _array_line("position", spawn.position),
                _array_line("quaternion_wxyz", spawn.quaternion_wxyz),
            )
        )
    for surface in track.surfaces:
        lines.extend(
            (
                "",
                "[[surfaces]]",
                f"id = {surface.id}",
                f"name = {_toml_value(surface.name)}",
                f"traction_scale = {surface.traction_scale!r}",
                f"rolling_resistance = {surface.rolling_resistance!r}",
                f"off_track = {_toml_value(surface.off_track)}",
                _array_line("color_rgb", surface.color_rgb),
            )
        )
    lines.extend(
        (
            "",
            "[generator]",
            'kind = "assets"',
            "browser_full_resolution = "
            + _toml_value(bool(track.metadata.get("browser_full_resolution", False))),
            "browser_grid_stride = "
            + _toml_value(int(track.metadata.get("browser_grid_stride", 0))),
        )
    )
    lines.extend(
        ("", "[browser]", 'terrain_glb = "terrain.glb"', 'albedo_texture = "albedo.png"')
    )
    lines.append("")
    lines.append("[hashes]")
    lines.extend(
        f"{_toml_value(name)} = {_toml_value(value)}" for name, value in sorted(hashes.items())
    )
    lines.append("")
    return "\n".join(lines)


def export_bundle(
    source: str | Path | TrackSpec,
    destination: str | Path,
) -> Path:
    """Write an immutable snapshot bundle to a new destination directory."""

    track = load_track(source)
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    np.save(destination / "heightfield.npy", track.heightfield_m, allow_pickle=False)
    np.save(destination / "albedo.npy", track.albedo_rgb, allow_pickle=False)
    np.save(destination / "surface_labels.npy", track.surface_labels, allow_pickle=False)
    np.savez_compressed(
        destination / "reference_line.npz",
        points=track.reference_line.points,
        widths=track.reference_line.widths,
        target_speeds=track.reference_line.target_speeds,
    )
    (destination / "heightfield.png").write_bytes(track.heightfield_png_bytes())
    (destination / "albedo.png").write_bytes(track.albedo_png_bytes())
    (destination / "terrain.glb").write_bytes(track.terrain_glb_bytes())
    hashes = {
        name: sha256((destination / filename).read_bytes()).hexdigest()
        for name, filename in (
            ("heightfield", "heightfield.npy"),
            ("albedo", "albedo.npy"),
            ("surface_labels", "surface_labels.npy"),
            ("reference_line", "reference_line.npz"),
            ("browser.terrain_glb", "terrain.glb"),
            ("browser.albedo_texture", "albedo.png"),
        )
    }
    (destination / "manifest.toml").write_text(
        _render_manifest(track, hashes), encoding="utf-8"
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", help="built-in ID or source bundle path")
    parser.add_argument("output", type=Path, help="new output bundle directory")
    arguments = parser.parse_args()
    print(export_bundle(arguments.track, arguments.output))


if __name__ == "__main__":  # pragma: no cover - exercised as a CLI
    main()
