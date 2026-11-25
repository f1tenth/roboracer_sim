"""Turn coloured OBJ meshes or a Gaussian-splat capture into a custom track.

This is the single entry point for custom maps. It converts the mesh into a
schema-v1 bundle (physics heightfield, surfaces, a verified route, and a
photorealistic viewer texture), saves it under the user track folder, which
``load_track`` searches by default, and can record a map-preview replay for
the web viewer.

Several OBJ files that share one coordinate frame (for example a floor and
its walls exported separately) are fused into one map; walls and other
geometry standing on the floor become solid obstacles.

Gaussian splats (OpenUSD scenes or folders, and 3DGS ``.ply`` files) go through
``splat_import``; USD needs ``uv sync --extra splat``.

Examples:
    roboracer-add-map ~/scans/mesh.obj --name pump_track
    roboracer-add-map ~/scans/hallway --name hallway        # USD Gaussian splats
    roboracer-add-map model.obj --name yard --up z --units cm --route drivable
    roboracer-add-map floor.obj walls.obj --name office        # stitched, same frame
    roboracer-add-map floor.obj walls.obj hallway.ply --name office   # coloured by splats
    roboracer-add-map office.zip --name office_copy            # an exported map
    uv run python examples/run_pure_pursuit.py --track pump_track
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .loader import USER_TRACK_ENV, user_track_dir

__all__ = ["USER_TRACK_ENV", "ImportedMap", "import_obj_map", "track_id_from", "user_track_dir"]

UNIT_SCALES = {"m": 1.0, "cm": 0.01, "mm": 0.001}
ROUTE_MODES = ("auto", "path-colour", "drivable", "corridor")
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


_UP_HINT = re.compile(rb"\b([yz])[\s_-]*up\b|\bup[\s_-]*(?:axis)?[\s:=_-]*\+?([yz])\b", re.I)


def detect_up_axis(paths: Sequence[Path], sections: Sequence[object]) -> str:
    """``"y"`` or ``"z"``: which file axis points up.

    A header comment such as ``# ... Z up, meters`` decides first. Otherwise
    the axis that most of the surface area faces wins, since floors and
    terrain dominate a drivable scan. ``sections`` are read as stored (Z-up).
    """

    for path in paths:
        with Path(path).open("rb") as handle:
            for _, line in zip(range(40), handle, strict=False):
                if not line.startswith(b"#"):
                    continue
                match = _UP_HINT.search(line)
                if match:
                    return (match.group(1) or match.group(2)).decode().lower()
    facing = np.zeros(3)
    for section in sections:
        vertices = section.vertices  # type: ignore[attr-defined]
        faces = section.faces  # type: ignore[attr-defined]
        a, b, c = (vertices[faces[:, k]] for k in range(3))
        # Each triangle's area-weighted normal, summed by absolute axis.
        facing += np.abs(np.cross(b - a, c - a)).sum(axis=0)
    return "y" if facing[1] > facing[2] else "z"


def flat_floor_under(sections: Sequence[object], *, spacing: float = 0.5) -> object | None:
    """A flat grey floor at the walls' base when the meshes contain no floor.

    Wall-only exports (floor plans) have almost no upward-facing surface;
    without a floor there is nothing to drive on. Returns None when the meshes
    already have one.
    """

    from .mesh_import import MeshSection

    up_area = total_area = 0.0
    lowest: list[np.ndarray] = []
    for section in sections:
        vertices, faces = section.vertices, section.faces  # type: ignore[attr-defined]
        a, b, c = (vertices[faces[:, k]] for k in range(3))
        normals = np.cross(b - a, c - a)
        total_area += float(np.linalg.norm(normals, axis=1).sum())
        up_area += float(np.abs(normals[:, 2]).sum())
        lowest.append(vertices)
    if total_area <= 0 or up_area > 0.05 * total_area:
        return None
    vertices = np.vstack(lowest)
    (x0, y0), (x1, y1) = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    xs = np.linspace(x0, x1, max(2, int(np.ceil((x1 - x0) / spacing)) + 1))
    ys = np.linspace(y0, y1, max(2, int(np.ceil((y1 - y0) / spacing)) + 1))
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack(
        (xx.ravel(), yy.ravel(), np.full(xx.size, float(np.percentile(vertices[:, 2], 2))))
    )
    rows, columns = xx.shape
    index = np.arange(rows * columns).reshape(rows, columns)
    a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
    c, d = index[1:, :-1].ravel(), index[1:, 1:].ravel()
    faces = np.concatenate((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    # Only floor the area the walls enclose (doorways up to about 1.5 m wide
    # are bridged), so routes stay indoors.
    inside = _enclosed_by_walls(sections, x0, y0, x1, y1)
    if inside is not None:
        centres = grid[faces].mean(axis=1)[:, :2]
        faces = faces[inside(centres)]
    return MeshSection("added_floor", grid, faces, np.full((grid.shape[0], 3), 0.6))


def _enclosed_by_walls(
    sections: Sequence[object], x0: float, y0: float, x1: float, y1: float, cell: float = 0.1
) -> Callable[[np.ndarray], np.ndarray] | None:
    from scipy import ndimage

    from .mesh_import import _surface_samples

    columns = int(np.ceil((x1 - x0) / cell)) + 1
    rows = int(np.ceil((y1 - y0) / cell)) + 1
    walls = np.zeros((rows, columns), dtype=bool)
    for section in sections:
        points, _ = _surface_samples(section, 1, spacing=0.5 * cell)  # type: ignore[arg-type]
        ix = np.clip(np.rint((points[:, 0] - x0) / cell).astype(int), 0, columns - 1)
        iy = np.clip(np.rint((points[:, 1] - y0) / cell).astype(int), 0, rows - 1)
        walls[iy, ix] = True
    closed = ndimage.binary_closing(np.pad(walls, 10), iterations=8)[10:-10, 10:-10]
    inside = ndimage.binary_fill_holes(closed)
    if inside.sum() <= walls.sum() * 1.5:
        return None  # the walls enclose nothing; floor everything

    def test(xy: np.ndarray) -> np.ndarray:
        ix = np.clip(np.rint((xy[:, 0] - x0) / cell).astype(int), 0, columns - 1)
        iy = np.clip(np.rint((xy[:, 1] - y0) / cell).astype(int), 0, rows - 1)
        return inside[iy, ix]

    return test


def floor_drift(terrain: object, *, scale: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    """The slow height drift of a scanned floor, as a function of ``(x, y)``.

    Handheld scans of a flat indoor floor accumulate tracking drift: a long
    hallway comes out tilted or bowed by a hand-width or more. The floor height
    (walls and gaps filled from the nearest open floor) is smoothed over
    ``scale`` metres, so slopes and bows spanning metres are measured while
    real local features such as door sills, cables, and bumps are kept.
    Subtracting it levels the floor at height zero.
    """

    from scipy import ndimage

    heights = terrain.heights  # type: ignore[attr-defined]
    rows, columns = heights.shape
    cell, origin = terrain.cell, terrain.origin  # type: ignore[attr-defined]
    yy, xx = np.mgrid[0:rows, 0:columns]
    grid = np.column_stack((origin[0] + xx.ravel() * cell, origin[1] + yy.ravel() * cell))
    floor = floor_height(terrain, grid).reshape(rows, columns)
    drift = ndimage.gaussian_filter(floor, sigma=scale / cell, mode="nearest")

    def at(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        coords = ((xy[:, 1] - origin[1]) / cell, (xy[:, 0] - origin[0]) / cell)
        return ndimage.map_coordinates(drift, coords, order=1, mode="nearest")

    return at


def level_floor(
    terrain: object, sections: Sequence[object], drift: Callable[[np.ndarray], np.ndarray]
) -> tuple[object, list[object]]:
    """Remove ``drift`` from the heightfield and from every mesh vertex."""

    grid = terrain.grid_xy()  # type: ignore[attr-defined]
    heights = terrain.heights - drift(grid).reshape(terrain.heights.shape)  # type: ignore[attr-defined]
    levelled = replace(terrain, heights=heights.astype(np.float32))  # type: ignore[type-var]
    flattened = []
    for section in sections:
        vertices = np.array(section.vertices, dtype=np.float64)  # type: ignore[attr-defined]
        vertices[:, 2] -= drift(vertices[:, :2])
        flattened.append(replace(section, vertices=vertices.astype(section.vertices.dtype)))  # type: ignore[type-var, attr-defined]
    return levelled, flattened


def aligned_splats(
    source: Path,
    terrain: object,
    up: str,
    route: np.ndarray | None = None,
    drift: Callable[[np.ndarray], np.ndarray] | None = None,
) -> object:
    """Read Gaussian splats and lift or lower them onto the mesh floor.

    The splats must share the meshes' horizontal frame. Their floor often sits
    a few centimetres above or below the mesh floor, so the most common height
    gap over open floor is measured and removed. With a ``route``, only the
    floor along it is measured: that is the floor the car drives on and its
    cameras see, while baseboards and wall feet elsewhere form dense layers of
    splats a hand-width up that would otherwise be taken for the floor.
    """

    from scipy import ndimage

    from .splat_import import read_gaussians

    gaussians = read_gaussians(source, ply_up=up)
    xy = gaussians.positions[:, :2]
    if drift is not None:
        # The capture drifted with the meshes; level it the same way.
        gaussians.positions[:, 2] -= drift(xy).astype(gaussians.positions.dtype)
    # Measure against the bare floor, over open floor away from walls.
    gap = gaussians.positions[:, 2] - floor_height(terrain, xy)
    open_floor = terrain.scanned.copy()  # type: ignore[attr-defined]
    blocked = getattr(terrain, "blocked", None)
    if blocked is not None:
        margin = max(1, int(round(0.3 / terrain.cell)))  # type: ignore[attr-defined]
        open_floor &= ~ndimage.binary_dilation(blocked, iterations=margin)
        if open_floor.sum() < 50:
            open_floor = terrain.scanned & ~blocked  # type: ignore[attr-defined]
    cell, origin = terrain.cell, terrain.origin  # type: ignore[attr-defined]
    rows, columns = open_floor.shape
    column = np.clip(np.rint((xy[:, 0] - origin[0]) / cell).astype(int), 0, columns - 1)
    row = np.clip(np.rint((xy[:, 1] - origin[1]) / cell).astype(int), 0, rows - 1)
    solid = (gaussians.opacities > 0.2) & open_floor[row, column]
    near = solid & (np.abs(gap) < 0.6)
    if route is not None and len(route) > 1:
        from scipy.spatial import cKDTree

        distance, _ = cKDTree(np.asarray(route)[:, :2]).query(xy)
        on_route = near & (distance < 0.3)
        if on_route.sum() >= 100:
            near = on_route
    if near.sum() < 100:
        raise ValueError(
            f"{source.name} does not overlap the meshes; it must share their coordinate frame"
        )
    counts, edges = np.histogram(
        gap[near], bins=np.arange(-0.6, 0.62, 0.02), weights=gaussians.opacities[near]
    )
    peak = int(counts.argmax())
    gaussians.positions[:, 2] -= 0.5 * (edges[peak] + edges[peak + 1])
    return gaussians


def splat_colours(
    gaussians: object, sections: Sequence[object], poses: dict
) -> Callable[[object, np.ndarray, float], np.ndarray]:
    """A texture renderer that colours the map from aligned Gaussian splats.

    Areas the capture never saw keep the mesh's own colours.
    """

    from .mesh_import import render_orthophoto
    from .splat_import import splat_texture_renderer

    def mesh_colours(ground: object, bounds: np.ndarray, resolution: float) -> np.ndarray:
        return render_orthophoto(sections, poses, ground, bounds, resolution=resolution)  # type: ignore[arg-type]

    return splat_texture_renderer(gaussians, background=mesh_colours)  # type: ignore[arg-type]


def floor_height(terrain: object, xy: np.ndarray) -> np.ndarray:
    """Floor height under each point, ignoring walls and other obstacles.

    The collision heightfield raises walls to their tops and guesses outside
    the scan; both would make floor splats look far below the floor. Open,
    scanned floor cells are used, and every other cell takes the height of
    the nearest one.
    """

    from scipy import ndimage

    heights = terrain.heights  # type: ignore[attr-defined]
    valid = terrain.scanned.copy()  # type: ignore[attr-defined]
    blocked = getattr(terrain, "blocked", None)
    if blocked is not None:
        valid &= ~blocked
    if valid.any() and not valid.all():
        _, (rows, columns) = ndimage.distance_transform_edt(~valid, return_indices=True)
        heights = heights[rows, columns]
    cell, origin = terrain.cell, terrain.origin  # type: ignore[attr-defined]
    coords = ((xy[:, 1] - origin[1]) / cell, (xy[:, 0] - origin[0]) / cell)
    return ndimage.map_coordinates(heights, coords, order=1, mode="nearest")


def add_splat_view(
    destination: Path,
    gaussians: object,
    terrain: object,
    *,
    source: Path | None = None,
    up: str = "z",
    ceiling: float = 1.6,
) -> None:
    """Store the splats as the map's photorealistic 3-D view (visual only).

    Every splat is kept and only lifted or lowered onto the bundle's floor.
    Splats more than ``ceiling`` metres above the floor go into a separate
    ceiling file, which the viewer hides for overhead cameras and shows for
    ground-level ones. A ``.ply`` source keeps its original records
    (view-dependent colour included); USD sources use the ``.splat`` format.
    Physics keeps using the heightfield.
    """

    from hashlib import sha256

    from numpy.lib.recfunctions import repack_fields

    from .loader import load_track
    from .splat_import import read_ply_records, splat_file_bytes, write_ply_records

    track = load_track(destination)
    route = np.asarray(track.reference_line.points)
    # The bundle stores heights relative to the route's lowest point.
    shift = float(np.median(terrain.sample(route[:, :2]) - route[:, 2]))  # type: ignore[attr-defined]

    positions = gaussians.positions  # type: ignore[attr-defined]
    rise = positions[:, 2] - floor_height(terrain, positions[:, :2])
    upper = rise > ceiling

    records = None
    if source is not None and source.suffix.lower() == ".ply" and up in ("y", "z"):
        records = read_ply_records(source)
        if len(records) != len(positions):
            records = None
    files: dict[str, bytes] = {}
    if records is not None:
        # Same splats in the same order: each splat's height in the file is
        # moved to its aligned (and, indoors, levelled) height in the bundle.
        # Normals are unused by splat renderers. A Y-up file stays in its own
        # frame (rotating it would also mean rotating its view-dependent
        # colour); a header comment tells the viewer, and its up axis takes
        # the height offset.
        vertical = "z" if up == "z" else "y"
        offset = positions[:, 2] - records[vertical].astype(np.float64) - shift
        kept = [name for name in records.dtype.names or () if name not in ("nx", "ny", "nz")]
        records = repack_fields(records[kept])
        records[vertical] += offset.astype(np.float32)
        comments = (f"roboracer_up {up}",)
        files["splat"] = write_ply_records(
            destination / "scene.ply", records[~upper], comments=comments
        )
        if upper.any():
            files["splat_ceiling"] = write_ply_records(
                destination / "ceiling.ply", records[upper], comments=comments
            )
        names = {"splat": "scene.ply", "splat_ceiling": "ceiling.ply"}
    else:
        moved = replace(gaussians, positions=positions - np.array((0.0, 0.0, shift)))
        for key, mask, name in (
            ("splat", ~upper, "scene.splat"),
            ("splat_ceiling", upper, "ceiling.splat"),
        ):
            if mask.any():
                files[key] = splat_file_bytes(moved.subset(mask))  # type: ignore[attr-defined]
                (destination / name).write_bytes(files[key])
        names = {"splat": "scene.splat", "splat_ceiling": "ceiling.splat"}

    manifest = destination / "manifest.toml"
    text = manifest.read_text(encoding="utf-8")
    entries = "".join(f'{key} = "{names[key]}"\n' for key in files)
    hashes = "".join(
        f'"browser.{key}" = "{sha256(data).hexdigest()}"\n' for key, data in files.items()
    )
    text = text.replace("[browser]\n", f"[browser]\n{entries}", 1)
    text = text.replace("[hashes]\n", f"[hashes]\n{hashes}", 1)
    manifest.write_text(text, encoding="utf-8")


def _length(loop: np.ndarray) -> float:
    closed = np.vstack((loop, loop[:1]))
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def import_obj_map(
    obj_path: str | Path | Sequence[str | Path],
    *,
    name: str | None = None,
    up: str = "auto",
    units: str = "m",
    route: str = "auto",
    output_root: str | Path | None = None,
    overwrite: bool = False,
    unique: bool = False,
    cell_size: float = 0.08,
    texture_resolution: float = 0.02,
    maximum_speed: float = 3.0,
    colour_from: str | Path | None = None,
    level: bool | None = None,
    progress: Progress | None = None,
) -> ImportedMap:
    """Convert one OBJ mesh, or several in one shared frame, into a track bundle.

    Several files are stitched as they are, with no alignment, so they must
    share one coordinate frame (for example a floor and its walls). Geometry
    standing on the ground, such as walls, becomes solid obstacles.

    ``route`` chooses the reference loop: ``path-colour`` follows a visibly
    distinct grey path (dirt or asphalt through grass), ``drivable`` traces the
    largest verified loop on gentle ground, ``corridor`` follows the middle of
    hallways around rooms, and ``auto`` tries a path colour first, then keeps
    the longer of the other two. With ``unique``, an existing name gets a
    numeric suffix instead of an error.

    ``colour_from`` paints the viewer texture from a Gaussian-splat capture
    (3DGS ``.ply`` or USD) of the same place, in the meshes' frame; a small
    height offset between the two is found and removed automatically.

    ``level`` removes slow scan drift from the floor (see :func:`floor_drift`)
    so it is flat; by default it is on for hallway (``corridor``) maps, which
    are indoors, and off elsewhere, where slopes are usually real.
    """

    from .centerline_import import CenterlineImportConfig, write_bundle
    from .loader import _BUILTIN_ORDER
    from .mesh_import import (
        Pose,
        auto_loop,
        build_scan_circuit,
        corridor_loop,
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
    paths = (
        [Path(obj_path).expanduser()]
        if isinstance(obj_path, str | Path)
        else [Path(path).expanduser() for path in obj_path]
    )
    if not paths:
        raise ValueError("give at least one .obj file")
    obj_path = paths[0]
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

    step("Reading mesh" if len(paths) == 1 else f"Reading {len(paths)} meshes", 0.05)
    if up not in ("auto", "y", "z"):
        raise ValueError("up must be 'auto', 'y', or 'z'")
    # Read as stored (Z-up), then turn Y-up files upright once the axis is known.
    sections = [
        read_obj(path, up="z", name=f"{index}_{path.stem}", unit_scale=UNIT_SCALES[units])
        for index, path in enumerate(paths)
    ]
    if up == "auto":
        up = detect_up_axis(paths, sections)
    if up == "y":
        sections = [
            replace(
                section,
                vertices=np.column_stack(
                    (section.vertices[:, 0], -section.vertices[:, 2], section.vertices[:, 1])
                ),
            )
            for section in sections
        ]
    floor = flat_floor_under(sections)
    if floor is not None:
        sections.append(floor)
    poses = {section.name: Pose() for section in sections}
    step("Building elevation map", 0.25)
    terrain = fuse_heightfield(sections, poses, cell=cell_size, obstacles=True)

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
    if loop is None and route in ("auto", "drivable"):
        for width in _HALF_WIDTHS:
            try:
                loop = auto_loop(terrain, half_width=width)
                half_width, used = width, "drivable"
                break
            except ValueError:
                continue
    if route in ("auto", "corridor") and used != "path-colour":
        # Hallways are too narrow for the open-area loop; keep the longer route.
        try:
            hall, hall_widths = corridor_loop(terrain)
        except ValueError:
            if route == "corridor":
                raise
        else:
            if loop is None or _length(hall) > _length(loop):
                loop, half_width, used = hall, hall_widths, "corridor"
    if loop is None:
        raise ValueError(
            f"no drivable closed loop fits this mesh (read as {up.upper()}-up); check "
            "--up and --units, include the floor, or scan a larger flat area"
        )

    drift = None
    levelled = level if level is not None else used == "corridor"
    if levelled:
        # Indoor floors are flat; what rises and falls is scan drift.
        step("Levelling the floor", 0.55)
        drift = floor_drift(terrain)
        terrain, sections = level_floor(terrain, sections, drift)

    texture_renderer = None
    gaussians = None
    if colour_from is not None:
        step("Reading Gaussian splats for colour", 0.6)
        gaussians = aligned_splats(
            Path(colour_from).expanduser(), terrain, up, route=loop, drift=drift
        )
        texture_renderer = splat_colours(gaussians, sections, poses)

    step("Rendering photorealistic texture", 0.65)
    config = CenterlineImportConfig(
        track_id=track_id,
        display_name=(name or obj_path.stem).strip() or track_id,
        description=(
            f"Custom map imported from {', '.join(path.name for path in paths)} ({used} route)."
        ),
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
        sections=sections,
        poses=poses,
        texture_resolution=texture_resolution,
        # Indoors, all floor clear of walls is on-track: hallway corners are
        # tighter than a fixed band around the route.
        drivable_track=used == "corridor",
        texture_renderer=texture_renderer,
    )
    step("Writing track bundle", 0.85)
    provenance = {
        "source_mesh": ", ".join(path.name for path in paths),
        "up_axis": up,
        "units": units,
        "route": used,
        "fusion": terrain.stats,
        "colour_source": Path(colour_from).name if colour_from is not None else "mesh",
        "floor_levelled": levelled,
    }
    root.mkdir(parents=True, exist_ok=True)
    write_bundle(circuit, config, destination, provenance=provenance, browser_mesh=False)
    if gaussians is not None:
        step("Adding the photorealistic splat view", 0.9)
        add_splat_view(
            destination, gaussians, terrain, source=Path(colour_from).expanduser(), up=up
        )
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
        nargs="+",
        help=(
            "coloured .obj mesh(es) sharing one coordinate frame, or Gaussian splats "
            "(USD file or folder, 3DGS .ply)"
        ),
    )
    parser.add_argument("--name", help="map name / track ID (default: file name)")
    parser.add_argument(
        "--up",
        choices=("auto", "y", "z"),
        default="auto",
        help="mesh up axis; auto reads the file header or the floor (ZED, Blender: y)",
    )
    parser.add_argument("--units", choices=sorted(UNIT_SCALES), default="m")
    parser.add_argument(
        "--route",
        choices=(*ROUTE_MODES, "camera"),
        default="auto",
        help=(
            "auto picks the best; corridor follows hallways; camera follows a splat "
            "capture path"
        ),
    )
    parser.add_argument(
        "--colour-from",
        type=Path,
        help="colour the map from a Gaussian splat (.ply or USD) in the meshes' frame",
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
    parser.add_argument(
        "--level-floor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="remove scan drift so the floor is flat (default: on for hallway/corridor maps)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON progress lines")
    args = parser.parse_args(argv)

    def report(stage: str, fraction: float) -> None:
        if args.json:
            print(json.dumps({"stage": stage, "progress": fraction}), flush=True)
        else:
            print(f"[{int(100 * fraction):3d}%] {stage}", flush=True)

    try:
        from .bundle_archive import is_map_archive, restore_map
        from .splat_import import import_splat_map, is_splat_source

        # One standard entry for every file mix: an exported map .zip is
        # restored; OBJ files are the geometry, and a splat given with them
        # colours it; a splat alone is the map.
        if len(args.mesh) == 1 and is_map_archive(args.mesh[0]):
            restored = restore_map(
                args.mesh[0],
                name=args.name,
                output_root=args.output_root,
                overwrite=args.overwrite,
                unique=args.unique,
            )
            run = None
            if args.preview_root is not None:
                from ..replay.preview import record_map_preview

                run = record_map_preview(restored, args.preview_root)
            if args.json:
                done = {"done": True, "track_id": restored.name, "path": str(restored)}
                done |= {"route": "restored", "lap_length_m": None, "run_id": run}
                print(json.dumps(done), flush=True)
            else:
                print(f"Map {restored.name!r} restored to {restored}")
            return
        splats = [path for path in args.mesh if is_splat_source(path)]
        meshes = [path for path in args.mesh if path not in splats]
        colour_from = args.colour_from
        if meshes and splats:
            if len(splats) > 1 or colour_from is not None:
                parser.error("give one Gaussian splat to colour the meshes")
            colour_from = splats[0]
        elif len(splats) > 1:
            parser.error("Gaussian splats are imported one capture at a time")
        if not meshes:
            result = import_splat_map(
                splats[0],
                name=args.name,
                route=args.route,
                ply_up="y" if args.up == "auto" else args.up,  # as before: 3DGS PLY is Y-up
                output_root=args.output_root,
                overwrite=args.overwrite,
                unique=args.unique,
                progress=report,
            )
        else:
            if args.route == "camera":
                parser.error("--route camera applies to Gaussian-splat captures")
            result = import_obj_map(
                meshes,
                name=args.name,
                up=args.up,
                units=args.units,
                route=args.route,
                output_root=args.output_root,
                overwrite=args.overwrite,
                unique=args.unique,
                colour_from=colour_from,
                level=args.level_floor,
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
