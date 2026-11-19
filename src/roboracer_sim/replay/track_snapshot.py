"""Snapshot TrackSpec browser assets into an immutable rollout."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Any

from .schema import AssetDescriptor, ensure_json_value, validate_asset_path
from .store import RolloutWriter


@dataclass(frozen=True, slots=True)
class TrackReplaySnapshot:
    """Assets and viewer metadata added for one TrackSpec."""

    terrain: AssetDescriptor
    surface_labels: AssetDescriptor
    albedo: AssetDescriptor
    metadata: AssetDescriptor
    source_manifest: AssetDescriptor | None
    viewer_config: Mapping[str, Any]


def _coordinate_metadata(track: Any) -> dict[str, str]:
    coordinate = track.coordinate_frame
    names = (
        "handedness",
        "up_axis",
        "forward_axis",
        "quaternion_order",
        "grid_origin",
        "row_axis",
        "column_axis",
        "length_unit",
    )
    return {name: str(getattr(coordinate, name)) for name in names}


def _gate_metadata(gate: Any) -> dict[str, Any]:
    return {
        "name": str(gate.name),
        "position": [float(value) for value in gate.center],
        "normal": [float(value) for value in gate.normal],
        "half_width": float(gate.half_width),
        "half_height": float(gate.half_height),
        "reference_fraction": float(gate.reference_fraction),
        # Road-aligned gate axes, so viewers can draw the gate on banked road.
        **{
            name: [float(value) for value in axis]
            for name, axis in (("lateral_axis", gate.lateral_axis), ("up_axis", gate.up_axis))
            if axis is not None
        },
    }


def _browser_asset_or_generated(
    track: Any,
    name: str,
    generated: str,
) -> bytes:
    """Resolve an authored browser asset, falling back for programmatic tracks.

    Bundle-backed ``TrackSpec`` instances retain the exact assets declared by
    their manifest.  In particular, those assets may intentionally contain a
    denser display mesh than the compact mesh generated at runtime.  Tracks
    constructed directly from arrays normally have no declared browser asset,
    so they keep the existing deterministic generation path.
    """

    browser_assets = getattr(track, "browser_assets", {})
    if isinstance(browser_assets, Mapping) and name in browser_assets:
        resolver = getattr(track, "browser_asset_bytes", None)
        if not callable(resolver):
            raise TypeError(
                f"track declares browser asset {name!r} but cannot resolve its bytes"
            )
        return bytes(resolver(name))
    generator = getattr(track, generated)
    return bytes(generator())


def _track_metadata(
    track: Any,
    *,
    terrain_path: str,
    surface_path: str,
    albedo_path: str,
) -> dict[str, Any]:
    bounds = track.bounds
    reference = track.reference_line
    surfaces = [
        {
            "id": int(surface.id),
            "name": str(surface.name),
            "traction_scale": float(surface.traction_scale),
            "rolling_resistance": float(surface.rolling_resistance),
            "off_track": bool(surface.off_track),
            "color_rgb": [int(value) for value in surface.color_rgb],
        }
        for surface in track.surfaces
    ]
    return ensure_json_value(
        {
            "schema_version": 1,
            "track": {
                "id": str(track.track_id),
                "version": str(track.version),
                "display_name": str(track.display_name),
                "content_hash": str(track.content_hash),
            },
            "coordinate": _coordinate_metadata(track),
            "bounds": {
                "x": [float(bounds.x_min), float(bounds.x_max)],
                "y": [float(bounds.y_min), float(bounds.y_max)],
                "z": [float(bounds.z_min), float(bounds.z_max)],
            },
            "reference_line": reference.points.tolist(),
            "reference_widths": reference.widths.tolist(),
            "target_speeds": reference.target_speeds.tolist(),
            "start_gate": _gate_metadata(track.start_gate),
            "checkpoints": [_gate_metadata(gate) for gate in track.checkpoints],
            "spawns": [
                {
                    "name": str(spawn.name),
                    "position": [float(value) for value in spawn.position],
                    "quaternion_wxyz": [float(value) for value in spawn.quaternion_wxyz],
                }
                for spawn in track.spawns
            ],
            "surfaces": surfaces,
            "surface_names": [surface["name"] for surface in surfaces],
            "assets": {
                "terrain": terrain_path,
                "surface_labels": surface_path,
                "albedo": albedo_path,
            },
        },
        where="track replay metadata",
    )


def snapshot_track_assets(
    writer: RolloutWriter,
    track: Any,
    *,
    prefix: str = "track",
) -> TrackReplaySnapshot:
    """Add a TrackSpec's generated browser assets to an open rollout writer.

    The conventional paths are auto-discovered by the packaged viewer, so the
    helper can be called after writer creation and any time before ``finalize``.
    The returned ``viewer_config`` is also merged into the writer manifest so
    every caller gets named surfaces and explicit asset paths without an extra
    bookkeeping step.
    """

    prefix = validate_asset_path(prefix).rstrip("/")
    terrain_path = f"{prefix}/terrain.glb"
    surface_path = f"{prefix}/surface_labels.glb"
    albedo_path = f"{prefix}/albedo.png"
    metadata_path = f"{prefix}/metadata.json"
    source_manifest_path = f"{prefix}/manifest.toml"
    metadata = _track_metadata(
        track,
        terrain_path=terrain_path,
        surface_path=surface_path,
        albedo_path=albedo_path,
    )
    with TemporaryDirectory(prefix="roboracer-track-replay-") as temporary:
        temporary_path = Path(temporary)
        terrain_source = temporary_path / "terrain.glb"
        surface_source = temporary_path / "surface_labels.glb"
        albedo_source = temporary_path / "albedo.png"
        metadata_source = temporary_path / "metadata.json"
        terrain_source.write_bytes(
            _browser_asset_or_generated(track, "terrain_glb", "terrain_glb_bytes")
        )
        surface_source.write_bytes(
            _browser_asset_or_generated(
                track,
                "surface_labels_glb",
                "surface_glb_bytes",
            )
        )
        albedo_source.write_bytes(
            _browser_asset_or_generated(track, "albedo_texture", "albedo_png_bytes")
        )
        metadata_source.write_text(
            json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        terrain = writer.add_asset(terrain_source, terrain_path)
        surface_labels = writer.add_asset(surface_source, surface_path)
        albedo = writer.add_asset(albedo_source, albedo_path)
        metadata_asset = writer.add_asset(metadata_source, metadata_path)

    # Optional photorealistic Gaussian-splat view (visual only), with the
    # ceiling kept separate so overhead cameras can see in.
    splat_assets: dict[str, str] = {}
    browser_assets = getattr(track, "browser_assets", {})
    if isinstance(browser_assets, Mapping):
        for key, stem, viewer_key in (
            ("splat", "scene", "splat_asset"),
            ("splat_ceiling", "ceiling", "splat_ceiling_asset"),
        ):
            if key not in browser_assets:
                continue
            suffix = Path(str(browser_assets[key])).suffix.lower()
            path = f"{prefix}/{stem}{suffix if suffix in ('.ply', '.splat') else '.splat'}"
            with TemporaryDirectory(prefix="roboracer-track-splat-") as temporary:
                source = Path(temporary) / Path(path).name
                source.write_bytes(track.browser_asset_bytes(key))
                writer.add_asset(source, path)
            splat_assets[viewer_key] = path

    source_manifest: AssetDescriptor | None = None
    source_path = getattr(track, "source_path", None)
    if source_path is not None:
        source = Path(source_path)
        if source.is_dir():
            source = source / "manifest.toml"
        if source.is_file():
            source_manifest = writer.add_asset(source, source_manifest_path)

    viewer_config = MappingProxyType(
        {
            "viewer": {
                "track_asset": terrain_path,
                "surface_asset": surface_path,
                "albedo_asset": albedo_path,
                "track_metadata": metadata_path,
                "reference_line": metadata["reference_line"],
                "checkpoints": metadata["checkpoints"],
                **splat_assets,
            },
            "surface_names": metadata["surface_names"],
        }
    )
    merged_config = dict(writer.config)
    merged_viewer = dict(merged_config.get("viewer", {}))
    merged_viewer.update(viewer_config["viewer"])
    merged_config.update(viewer_config)
    merged_config["viewer"] = merged_viewer
    writer.config = ensure_json_value(merged_config, where="config")
    return TrackReplaySnapshot(
        terrain=terrain,
        surface_labels=surface_labels,
        albedo=albedo,
        metadata=metadata_asset,
        source_manifest=source_manifest,
        viewer_config=viewer_config,
    )
