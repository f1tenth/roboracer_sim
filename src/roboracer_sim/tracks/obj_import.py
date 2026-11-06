"""Turn one coloured OBJ mesh or a Gaussian-splat capture into a custom track.

This is the single entry point for custom maps. It converts the mesh into a
schema-v1 bundle (physics heightfield, surfaces, a verified route, and a
photorealistic viewer texture), saves it under the user track folder, which
``load_track`` searches by default, and can record a map-preview replay for
the web viewer.

Gaussian splats (OpenUSD scenes or folders, and 3DGS ``.ply`` files) go through
``splat_import``; USD needs ``uv sync --extra splat``.

Examples:
    roboracer-add-map ~/scans/mesh.obj --name pump_track
    roboracer-add-map ~/scans/hallway --name hallway        # USD Gaussian splats
    roboracer-add-map model.obj --name yard --up z --units cm --route drivable
    uv run python examples/run_pure_pursuit.py --track pump_track
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .loader import USER_TRACK_ENV, user_track_dir

__all__ = ["USER_TRACK_ENV", "ImportedMap", "import_obj_map", "track_id_from", "user_track_dir"]

UNIT_SCALES = {"m": 1.0, "cm": 0.01, "mm": 0.001}
ROUTE_MODES = ("auto", "path-colour", "drivable")
_HALF_WIDTHS = (0.6, 0.45, 0.35)

Progress = Callable[[str, float], None]


def track_id_from(name: str) -> str:
    """A safe track ID: lowercase letters, digits, and underscores."""

    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError("the map name must contain letters or digits")
    if slug[0].isdigit():
        slug = f"map_{slug}"
    return slug[:64]


@dataclass(frozen=True, slots=True)
class ImportedMap:
    track_id: str
    path: Path
    route_mode: str
    half_width: float
    lap_length: float
    route_elevation_span: float
    preview_run: str | None = None


def looks_like_path(
    terrain: object,
    loop: np.ndarray,
    widths: np.ndarray,
    *,
    min_drivable: float = 0.97,
    max_width_spread: float = 0.3,
    max_slope_deg: float = 35.0,
) -> bool:
    """Whether a colour-detected path is plausible as the route.

    Real paths keep a steady half width (coefficient of variation at most
    ``max_width_spread``) and are drivable along their band at a slope limit
    that admits banked berms (``max_slope_deg``). Fake rings on uniformly grey
    ground (concrete plazas) vary in width and clip ledges.
    """

    from .mesh_import import _band, drivable_mask

    widths = np.asarray(widths, dtype=np.float64)
    if widths.mean() <= 0 or widths.std() / widths.mean() > max_width_spread:
        return False
    band = _band(terrain, loop, widths)  # type: ignore[arg-type]
    if not band.any():
        return False
    drive = drivable_mask(terrain, max_slope_deg=max_slope_deg, clearance=0.0)  # type: ignore[arg-type]
    return bool((band & drive).sum() / band.sum() >= min_drivable)


def import_obj_map(
    obj_path: str | Path,
    *,
    name: str | None = None,
    up: str = "y",
    units: str = "m",
    route: str = "auto",
    output_root: str | Path | None = None,
    overwrite: bool = False,
    unique: bool = False,
    cell_size: float = 0.08,
    texture_resolution: float = 0.02,
    maximum_speed: float = 3.0,
    progress: Progress | None = None,
) -> ImportedMap:
    """Convert one OBJ mesh into a track bundle under ``output_root``.

    ``route`` chooses the reference loop: ``path-colour`` follows a visibly
    distinct grey path (dirt or asphalt through grass), ``drivable`` traces the
    largest verified loop on gentle ground, and ``auto`` tries the first and
    falls back to the second, narrowing the track until a loop fits. With
    ``unique``, an existing name gets a numeric suffix instead of an error.
    """

    from .centerline_import import CenterlineImportConfig, write_bundle
    from .loader import _BUILTIN_ORDER
    from .mesh_import import (
        Pose,
        auto_loop,
        build_scan_circuit,
        fuse_heightfield,
        path_loop,
        read_obj,
    )

    def step(stage: str, fraction: float) -> None:
        if progress is not None:
            progress(stage, fraction)

    if units not in UNIT_SCALES:
        raise ValueError(f"units must be one of {sorted(UNIT_SCALES)}")
    if route not in ROUTE_MODES:
        raise ValueError(f"route must be one of {ROUTE_MODES}")
    obj_path = Path(obj_path).expanduser()
    track_id = track_id_from(name or obj_path.stem)
    if track_id in _BUILTIN_ORDER:
        raise ValueError(f"{track_id!r} is a built-in map; choose another name")
    root = Path(output_root).expanduser() if output_root is not None else user_track_dir()
    destination = root / track_id
    if unique and not overwrite:
        base, suffix = track_id, 2
        while destination.exists():
            track_id = f"{base}_{suffix}"[:64]
            destination, suffix = root / track_id, suffix + 1
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"a map named {track_id!r} already exists at {destination}")
        if not (destination / "manifest.toml").is_file():
            raise FileExistsError(f"{destination} exists and is not a track bundle")
        shutil.rmtree(destination)

    step("Reading mesh", 0.05)
    section = read_obj(obj_path, up=up, name=track_id, unit_scale=UNIT_SCALES[units])
    poses = {track_id: Pose()}
    step("Building elevation map", 0.25)
    terrain = fuse_heightfield([section], poses, cell=cell_size)

    step("Finding a route", 0.5)
    loop: np.ndarray | None = None
    half_width: float | np.ndarray = _HALF_WIDTHS[0]
    used = route
    if route in ("auto", "path-colour"):
        try:
            candidate, widths = path_loop(terrain)
            # In automatic mode, accept a grey "path" only if it really looks
            # like one: drivable along its whole band and of steady width. All-
            # grey surfaces (concrete plazas) otherwise produce fake rings.
            if route == "path-colour" or looks_like_path(terrain, candidate, widths):
                loop, half_width, used = candidate, widths, "path-colour"
        except ValueError:
            if route == "path-colour":
                raise
    if loop is None:
        for width in _HALF_WIDTHS:
            try:
                loop = auto_loop(terrain, half_width=width)
                half_width, used = width, "drivable"
                break
            except ValueError:
                continue
    if loop is None:
        raise ValueError(
            "no drivable closed loop fits this mesh; check --up and --units, or scan a "
            "larger flat area"
        )

    step("Rendering photorealistic texture", 0.65)
    config = CenterlineImportConfig(
        track_id=track_id,
        display_name=(name or obj_path.stem).strip() or track_id,
        description=f"Custom map imported from {obj_path.name} ({used} route).",
        scale=1.0,
        cell_size=cell_size,
        maximum_speed=maximum_speed,
        minimum_speed=min(1.0, maximum_speed),
        checkpoints=6,
        browser_grid_stride=1,
    )
    circuit = build_scan_circuit(
        terrain,
        loop,
        config,
        half_width=half_width,
        sections=[section],
        poses=poses,
        texture_resolution=texture_resolution,
    )
    step("Writing track bundle", 0.85)
    provenance = {
        "source_mesh": obj_path.name,
        "up_axis": up,
        "units": units,
        "route": used,
        "fusion": terrain.stats,
    }
    root.mkdir(parents=True, exist_ok=True)
    write_bundle(circuit, config, destination, provenance=provenance, browser_mesh=False)
    widths = np.asarray(circuit.reference_widths)[:, 0]
    return ImportedMap(
        track_id=track_id,
        path=destination,
        route_mode=used,
        half_width=float(np.median(widths)),
        lap_length=circuit.length,
        route_elevation_span=float(np.ptp(circuit.reference_points[:, 2])),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="roboracer-add-map",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "mesh",
        type=Path,
        help="coloured .obj mesh, or Gaussian splats (USD file or folder, 3DGS .ply)",
    )
    parser.add_argument("--name", help="map name / track ID (default: file name)")
    parser.add_argument(
        "--up", choices=("y", "z"), default="y", help="mesh up axis (ZED, Blender: y)"
    )
    parser.add_argument("--units", choices=sorted(UNIT_SCALES), default="m")
    parser.add_argument(
        "--route",
        choices=(*ROUTE_MODES, "camera"),
        default="auto",
        help="auto picks the best; camera follows a splat capture path",
    )
    parser.add_argument("--output-root", type=Path, help=f"default: {user_track_dir()}")
    parser.add_argument("--overwrite", action="store_true", help="replace a map with this name")
    parser.add_argument(
        "--unique", action="store_true", help="add a numeric suffix if the name is taken"
    )
    parser.add_argument(
        "--preview-root",
        type=Path,
        help="also record a map-preview replay into this rollout root",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON progress lines")
    args = parser.parse_args(argv)

    def report(stage: str, fraction: float) -> None:
        if args.json:
            print(json.dumps({"stage": stage, "progress": fraction}), flush=True)
        else:
            print(f"[{int(100 * fraction):3d}%] {stage}", flush=True)

    try:
        from .splat_import import import_splat_map, is_splat_source

        if is_splat_source(args.mesh):
            result = import_splat_map(
                args.mesh,
                name=args.name,
                route=args.route,
                ply_up=args.up,
                output_root=args.output_root,
                overwrite=args.overwrite,
                unique=args.unique,
                progress=report,
            )
        else:
            if args.route == "camera":
                parser.error("--route camera applies to Gaussian-splat captures")
            result = import_obj_map(
                args.mesh,
                name=args.name,
                up=args.up,
                units=args.units,
                route=args.route,
                output_root=args.output_root,
                overwrite=args.overwrite,
                unique=args.unique,
                progress=report,
            )
        preview_run = None
        if args.preview_root is not None:
            from ..replay.preview import record_map_preview

            report("Recording map preview", 0.95)
            preview_run = record_map_preview(result.path, args.preview_root)
    except (ValueError, FileExistsError, OSError) as error:
        if args.json:
            print(json.dumps({"error": str(error)}), flush=True)
        else:
            print(f"error: {error}", flush=True)
        raise SystemExit(1) from None

    if args.json:
        print(
            json.dumps(
                {
                    "done": True,
                    "track_id": result.track_id,
                    "path": str(result.path),
                    "route": result.route_mode,
                    "lap_length_m": round(result.lap_length, 1),
                    "run_id": preview_run,
                }
            ),
            flush=True,
        )
        return
    in_user_dir = result.path.parent.resolve() == user_track_dir().expanduser().resolve()
    track_argument = result.track_id if in_user_dir else str(result.path)
    print(
        f"\nMap '{result.track_id}' saved to {result.path}\n"
        f"  {result.route_mode} route, lap {result.lap_length:.1f} m, track half width "
        f"{result.half_width:.2f} m, route elevation change "
        f"{result.route_elevation_span:.2f} m\n"
        f"Run it like any other map:\n"
        f"  uv run python examples/run_pure_pursuit.py --track {track_argument}"
    )
    if preview_run:
        print(f"Preview replay: {preview_run}")


if __name__ == "__main__":  # pragma: no cover - exercised as a CLI
    main()
