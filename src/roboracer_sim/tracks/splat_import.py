"""Turn a 3D Gaussian-splat capture into a custom track.

Supported inputs:

* OpenUSD ``ParticleField3DGaussianSplat`` scenes (``.usd``, ``.usda``,
  ``.usdc``, ``.usdz``, or a folder containing them), such as NVIDIA NuRec /
  3DGRUT exports. Reading USD needs the ``splat`` extra (``usd-core``).
  Animated cameras in the scene give the capture path.
* Standard 3DGS ``.ply`` files (``x y z``, ``f_dc_*``, ``opacity`` logits,
  ``scale_*`` logs, ``rot_*`` quaternions), with no extra dependency.

The pipeline:

1. Drop faint and oversized splats.
2. Crop to the captured area: near the capture path when there is one,
   otherwise the dense core of the scene.
3. Find the floor and cut the mirror-image "reflection" splats below it.
4. Fuse splat footprints into a ground heightfield in which walls become
   obstacles and ceilings are removed.
5. Take the route from one lap of the capture path, or the largest drivable
   loop.
6. Render a photorealistic floor texture by splatting each Gaussian's
   footprint.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
SPLAT_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz", ".ply")
Progress = Callable[[str, float], None]


@dataclass(frozen=True, slots=True)
class Gaussians:
    """Gaussian splats in Z-up metres."""

    positions: np.ndarray  # [N, 3]
    rotations: np.ndarray  # [N, 3, 3] local-to-world splat axes (columns)
    scales: np.ndarray  # [N, 3] standard deviations along the axes (m)
    opacities: np.ndarray  # [N] in [0, 1]
    colors: np.ndarray  # [N, 3] base (view-independent) colour in [0, 1]
    path: np.ndarray | None = None  # [T, 3] capture path, if recorded

    def subset(self, mask: np.ndarray) -> Gaussians:
        return Gaussians(
            self.positions[mask],
            self.rotations[mask],
            self.scales[mask],
            self.opacities[mask],
            self.colors[mask],
            self.path,
        )


def _quaternion_matrices(wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (wxyz / np.linalg.norm(wxyz, axis=1, keepdims=True)).T
    return np.stack(
        (
            np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
            np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
            np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1),
        ),
        axis=1,
    )


def _base_color(dc: np.ndarray) -> np.ndarray:
    return np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)


def is_splat_source(path: str | os.PathLike[str]) -> bool:
    """True for USD scenes, splat folders, and 3DGS-style PLY files."""

    path = Path(path).expanduser()
    if path.is_dir():
        return any(child.suffix.lower() in SPLAT_SUFFIXES for child in path.iterdir())
    suffix = path.suffix.lower()
    if suffix in (".usd", ".usda", ".usdc", ".usdz"):
        return True
    if suffix == ".ply":
        with path.open("rb") as handle:
            header = handle.read(4096)
        return b"f_dc_0" in header
    return False


_PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}


def read_ply_records(path: str | os.PathLike[str]) -> np.ndarray:
    """The vertex records of a binary little-endian PLY, every property kept."""

    with Path(path).expanduser().open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fields: list[tuple[str, str]] = []
        count = 0
        in_vertex = False
        while True:
            line = handle.readline().decode("ascii", "replace").strip()
            if line.startswith("format") and "binary_little_endian" not in line:
                raise ValueError("only binary little-endian 3DGS PLY files are supported")
            if line.startswith("element"):
                _, name, size = line.split()
                in_vertex = name == "vertex"
                if in_vertex:
                    count = int(size)
            elif line.startswith("property") and in_vertex:
                _, kind, name = line.split()[:3]
                fields.append((name, _PLY_TYPES[kind]))
            elif line == "end_header":
                break
        return np.fromfile(handle, dtype=np.dtype(fields), count=count)


def write_ply_records(
    path: str | os.PathLike[str], records: np.ndarray, *, comments: Sequence[str] = ()
) -> bytes:
    """Write vertex records as a binary little-endian PLY; return the file bytes."""

    from numpy.lib.recfunctions import repack_fields

    names = {np.dtype(v).str: k for k, v in _PLY_TYPES.items() if k != "float32"}
    records = repack_fields(records)  # field subsets keep padding otherwise
    dtype = records.dtype
    header = ["ply", "format binary_little_endian 1.0"]
    header += [f"comment {comment}" for comment in comments]
    header.append(f"element vertex {len(records)}")
    header += [f"property {names[dtype[name].str]} {name}" for name in dtype.names or ()]
    header.append("end_header")
    data = ("\n".join(header) + "\n").encode("ascii") + records.tobytes()
    Path(path).write_bytes(data)
    return data


def read_ply_gaussians(path: str | os.PathLike[str], *, up: str = "z") -> Gaussians:
    """Read a standard binary little-endian 3DGS ``.ply`` (``up`` is its up axis)."""

    data = read_ply_records(path)
    names = set(data.dtype.names or ())
    if not {"x", "f_dc_0", "opacity", "scale_0", "rot_0"} <= names:
        raise ValueError(f"{path} is not a Gaussian-splat PLY (missing 3DGS properties)")
    positions = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float64)
    quaternions = np.column_stack([data[f"rot_{k}"] for k in range(4)]).astype(np.float64)
    scales = np.exp(np.column_stack([data[f"scale_{k}"] for k in range(3)]).astype(np.float64))
    opacities = 1.0 / (1.0 + np.exp(-data["opacity"].astype(np.float64)))
    dc = np.column_stack([data[f"f_dc_{k}"] for k in range(3)]).astype(np.float64)
    rotations = _quaternion_matrices(quaternions)
    if up == "y":
        to_z_up = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))
        positions, rotations = positions @ to_z_up.T, to_z_up @ rotations
    elif up != "z":
        raise ValueError("up must be 'y' or 'z'")
    return Gaussians(positions, rotations, scales, opacities, _base_color(dc))


def _usd_root(path: Path) -> Path:
    if not path.is_dir():
        return path
    candidates = sorted(
        (child for child in path.iterdir() if child.suffix.lower() in SPLAT_SUFFIXES[:4]),
        # Prefer the top-level text layer (it references the binary splats and
        # holds the cameras), then any other USD layer.
        key=lambda child: (child.suffix.lower() != ".usda", child.stat().st_size),
    )
    if not candidates:
        raise ValueError(f"no USD scene found in {path}")
    return candidates[0]


def read_usd_gaussians(path: str | os.PathLike[str]) -> Gaussians:
    """Read every ParticleField Gaussian-splat prim (and the capture path) from USD."""

    try:
        from pxr import Usd, UsdGeom
    except ImportError as error:  # pragma: no cover - depends on the optional extra
        raise ImportError(
            "reading USD Gaussian splats needs usd-core: uv sync --extra splat"
        ) from error

    stage = Usd.Stage.Open(str(_usd_root(Path(path).expanduser())))
    if stage is None:
        raise ValueError(f"could not open USD scene {path}")
    up = UsdGeom.GetStageUpAxis(stage)
    meters = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    to_z_up = (
        np.eye(3) if up == UsdGeom.Tokens.z else np.array(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
    )

    def world_matrix(prim: object, time: object) -> np.ndarray:
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
        return np.array(matrix, dtype=np.float64).T  # USD is row-vector

    parts = []
    for prim in stage.Traverse():
        positions = prim.GetAttribute("positions")
        coefficients = prim.GetAttribute("radiance:sphericalHarmonicsCoefficients")
        if not positions or not coefficients or not prim.GetAttribute("scales"):
            continue
        local = np.asarray(positions.Get(), dtype=np.float64)
        count = local.shape[0]
        raw = np.asarray(coefficients.Get(), dtype=np.float64).reshape(count, -1, 3)
        quats = prim.GetAttribute("orientations").Get()
        wxyz = np.array([[q.GetReal(), *q.GetImaginary()] for q in quats], dtype=np.float64)
        transform = world_matrix(prim, Usd.TimeCode.Default())
        linear = transform[:3, :3]
        stretch = np.cbrt(abs(np.linalg.det(linear))) or 1.0
        rotation = to_z_up @ (linear / stretch)
        parts.append(
            (
                (local @ linear.T + transform[:3, 3]) @ to_z_up.T * meters,
                rotation @ _quaternion_matrices(wxyz),
                np.asarray(prim.GetAttribute("scales").Get(), dtype=np.float64)
                * stretch
                * meters,
                np.asarray(prim.GetAttribute("opacities").Get(), dtype=np.float64),
                _base_color(raw[:, 0, :]),
            )
        )
    if not parts:
        raise ValueError(f"{path} contains no ParticleField Gaussian-splat prims")

    path_points = None
    cameras = [prim for prim in stage.Traverse() if prim.GetTypeName() == "Camera"]
    sampled = [(prim, UsdGeom.Xformable(prim).GetTimeSamples()) for prim in cameras]
    sampled = [(prim, times) for prim, times in sampled if len(times) > 2]
    if sampled:
        camera, times = max(sampled, key=lambda item: len(item[1]))
        points = np.array([world_matrix(camera, time)[:3, 3] for time in times])
        path_points = points @ to_z_up.T * meters
    return Gaussians(
        *(np.concatenate(values) for values in zip(*parts, strict=True)), path_points
    )


def read_gaussians(path: str | os.PathLike[str], *, ply_up: str = "z") -> Gaussians:
    """Read splats; USD scenes declare their own up axis, PLY files use ``ply_up``."""

    path = Path(path).expanduser()
    if path.suffix.lower() == ".ply":
        return read_ply_gaussians(path, up=ply_up)
    return read_usd_gaussians(path)


def clean_gaussians(
    gaussians: Gaussians,
    *,
    min_opacity: float = 0.02,
    max_scale: float = 0.6,
    path_margin: float = 2.0,
) -> tuple[Gaussians, float]:
    """Drop faint, huge, distant, and below-floor splats; return them and the floor height."""

    from scipy.spatial import cKDTree

    keep = (gaussians.opacities >= min_opacity) & (gaussians.scales.max(axis=1) <= max_scale)
    if gaussians.path is not None and len(gaussians.path) > 1:
        path = gaussians.path
        steps = np.linspace(0.0, 1.0, 6)[:-1, None, None]
        dense = (path[:-1] + steps * (path[1:] - path[:-1])).reshape(-1, 3)
        distance, _ = cKDTree(dense[:, :2]).query(gaussians.positions[:, :2])
        keep &= distance <= path_margin
    else:
        core = gaussians.positions[keep & (gaussians.opacities > 0.5)]
        if len(core) < 100:
            raise ValueError("too few opaque splats to find the scene")
        low, high = np.percentile(core[:, :2], [1, 99], axis=0)
        span = high - low
        keep &= np.all(
            (gaussians.positions[:, :2] >= low - 0.05 * span)
            & (gaussians.positions[:, :2] <= high + 0.05 * span),
            axis=1,
        )
    kept = gaussians.subset(keep)
    if len(kept.positions) < 100:
        raise ValueError("too few splats remain after cleaning")

    # The floor is the lowest strong layer of flat, horizontal splats; mirror
    # reflections below a glossy floor are much sparser.
    thinnest = np.argmin(kept.scales, axis=1)
    normals = kept.rotations[np.arange(len(thinnest)), :, thinnest]
    flat = np.abs(normals[:, 2]) > 0.8
    heights = kept.positions[flat, 2] if flat.sum() > 100 else kept.positions[:, 2]
    weights = kept.opacities[flat] if flat.sum() > 100 else kept.opacities
    low, high = np.percentile(heights, [0.5, 99.5])
    bins = max(10, int(np.ceil((high - low) / 0.05)))
    histogram, edges = np.histogram(heights, bins=bins, range=(low, high), weights=weights)
    strong = np.nonzero(histogram >= 0.25 * histogram.max())[0]
    floor = float(0.5 * (edges[strong[0]] + edges[strong[0] + 1]))
    near = np.abs(heights - floor) < 0.1
    if near.any():
        floor = float(np.median(heights[near]))
    above = kept.positions[:, 2] >= floor - 0.12
    return kept.subset(above), floor


def splat_terrain(
    gaussians: Gaussians,
    floor: float,
    *,
    cell: float = 0.05,
    floor_band: float = 0.1,
    floor_smoothing: float = 0.25,
    obstacle_opacity: float = 0.15,
    obstacle_low: float = 0.08,
    obstacle_high: float = 1.8,
    min_obstacle_area: float = 0.02,
    close_gaps: float = 0.2,
) -> object:
    """A 2.5-D map from splats: a smooth floor plus solid obstacles.

    Floors are often captured as many faint splats, so the floor surface uses
    every splat near floor level. Obstacles (walls, door frames, furniture)
    are cells with confident splats between ``obstacle_low`` and
    ``obstacle_high`` above the local floor; ceilings above that are ignored.
    """

    from scipy import ndimage

    from .mesh_import import FusedTerrain

    points, colors = gaussian_points(gaussians)
    opacity = np.tile(gaussians.opacities, len(points) // len(gaussians.opacities))
    lower = points[:, :2].min(axis=0) - 2 * cell
    upper = points[:, :2].max(axis=0) + 2 * cell
    columns, rows = (np.ceil((upper - lower) / cell).astype(int) + 1).tolist()
    ix = np.rint((points[:, 0] - lower[0]) / cell).astype(np.int64)
    iy = np.rint((points[:, 1] - lower[1]) / cell).astype(np.int64)
    flat = iy * columns + ix
    size = rows * columns

    def per_cell(mask: np.ndarray, values: np.ndarray, reducer: str) -> np.ndarray:
        out = np.full(size, np.nan)
        if not mask.any():
            return out
        cells, values = flat[mask], values[mask]
        order = np.lexsort((values, cells))
        cells, values = cells[order], values[order]
        unique, first, counts = np.unique(cells, return_index=True, return_counts=True)
        if reducer == "median":
            out[unique] = values[first + counts // 2]
        else:  # high: the 90th percentile within each cell
            out[unique] = values[first + np.minimum(counts - 1, (counts * 9) // 10)]
        return out

    scanned = np.zeros(size, dtype=bool)
    scanned[flat] = True
    scanned = scanned.reshape(rows, columns)
    gap = max(1, int(round(close_gaps / cell)))
    scanned = ndimage.binary_closing(scanned, structure=np.ones((3, 3)), iterations=gap)
    labels, count = ndimage.label(scanned)
    if count:
        sizes = ndimage.sum(scanned, labels, range(1, count + 1))
        scanned = labels == 1 + int(np.argmax(sizes))

    near_floor = np.abs(points[:, 2] - floor) <= floor_band
    ground = per_cell(near_floor, points[:, 2], "median").reshape(rows, columns)
    known = np.isfinite(ground)
    # Floors are smooth; obstacles are applied afterwards, so walls stay sharp.
    sigma = max(1.0, floor_smoothing / cell)
    weight = ndimage.gaussian_filter(known.astype(float), sigma)
    smooth = ndimage.gaussian_filter(np.where(known, ground, 0.0), sigma)
    ground = np.where(weight > 0.02, smooth / np.maximum(weight, 1e-9), floor)

    local_ground = ground.ravel()[np.clip(flat, 0, size - 1)]
    rise = points[:, 2] - local_ground
    slab = (opacity >= obstacle_opacity) & (rise >= obstacle_low) & (rise <= obstacle_high)
    support = np.bincount(flat[slab], weights=opacity[slab], minlength=size).reshape(
        rows, columns
    )
    obstacle = support >= 0.5
    obstacle_labels, obstacle_count = ndimage.label(obstacle, structure=np.ones((3, 3)))
    if obstacle_count:
        areas = (
            ndimage.sum(obstacle, obstacle_labels, range(1, obstacle_count + 1)) * cell * cell
        )
        obstacle = np.isin(obstacle_labels, 1 + np.nonzero(areas >= min_obstacle_area)[0])
    tops = per_cell(slab, points[:, 2], "high").reshape(rows, columns)
    heights = np.where(
        obstacle & np.isfinite(tops), np.maximum(tops, ground + obstacle_low), ground
    )

    floor_colours = (
        np.stack(
            [
                np.bincount(flat[near_floor], weights=colors[near_floor, k], minlength=size)
                for k in range(3)
            ],
            axis=-1,
        )
        / np.maximum(np.bincount(flat[near_floor], minlength=size), 1)[:, None]
    )
    colours = floor_colours.reshape(rows, columns, 3)
    stats = {
        "floor_height_m": float(floor),
        "obstacle_area_m2": float(obstacle.sum() * cell * cell),
        "scanned_area_m2": float(scanned.sum() * cell * cell),
    }
    return FusedTerrain(
        heights.astype(np.float32), colours, scanned, lower, cell, stats, blocked=obstacle
    )


def splat_file_bytes(gaussians: Gaussians) -> bytes:
    """Gaussians in the compact ``.splat`` format (32 bytes each), Z-up metres.

    Per splat: position (3 x float32), scale (3 x float32, standard
    deviations), colour RGBA (4 x uint8, alpha is opacity), and the rotation
    quaternion w, x, y, z (4 x uint8, mapped from [-1, 1]). Viewers such as
    Spark read it directly. Larger, more opaque splats come first.
    """

    from scipy.spatial.transform import Rotation

    quaternions = Rotation.from_matrix(gaussians.rotations).as_quat()  # x, y, z, w
    wxyz = np.column_stack((quaternions[:, 3], quaternions[:, :3]))
    order = np.argsort(-(np.prod(gaussians.scales, axis=1) * gaussians.opacities))
    record = np.zeros(
        len(order),
        dtype=[
            ("position", "<f4", 3),
            ("scale", "<f4", 3),
            ("rgba", "u1", 4),
            ("rot", "u1", 4),
        ],
    )
    record["position"] = gaussians.positions[order]
    record["scale"] = gaussians.scales[order]
    colour = np.column_stack((gaussians.colors[order], gaussians.opacities[order]))
    record["rgba"] = np.clip(np.rint(colour * 255.0), 0, 255)
    record["rot"] = np.clip(np.rint(wxyz[order] * 128.0 + 128.0), 0, 255)
    return record.tobytes()


def gaussian_points(gaussians: Gaussians) -> tuple[np.ndarray, np.ndarray]:
    """Centres plus ±1σ along each splat's two largest axes, with colours."""

    order = np.argsort(gaussians.scales, axis=1)
    index = np.arange(len(order))
    points = [gaussians.positions]
    for column in (order[:, 2], order[:, 1]):
        axis = gaussians.rotations[index, :, column] * gaussians.scales[index, column][:, None]
        points += [gaussians.positions + axis, gaussians.positions - axis]
    colors = np.tile(gaussians.colors, (len(points), 1))
    return np.vstack(points), colors


def drop_upper_only_cells(
    points: np.ndarray, colors: np.ndarray, floor: float, cell: float, clearance: float = 0.4
) -> tuple[np.ndarray, np.ndarray]:
    """Remove points in cells that never reach near the floor (ceilings, overhangs).

    Walls reach the floor and stay obstacles. Cells seen only from above (bare
    floor under a ceiling) become gaps that the fusion fills from the floor.
    """

    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    lowest = np.full(inverse.max() + 1, np.inf)
    np.minimum.at(lowest, inverse, points[:, 2])
    keep = lowest[inverse] <= floor + clearance
    return points[keep], colors[keep]


def splat_texture_renderer(
    gaussians: Gaussians,
    *,
    band: float = 0.15,
    samples: int = 5,
    spread: float = 2.0,
    background: Callable[[object, np.ndarray, float], np.ndarray] | None = None,
) -> Callable[[object, np.ndarray, float], np.ndarray]:
    """Render the visible top surface by splatting each Gaussian's footprint.

    On blocked cells (walls, furniture) every splat up to the obstacle's top
    counts, so walls take the colour of their faces. Areas no splat covers come
    from ``background`` when given (for example the mesh's own colours), and
    are neutral grey otherwise.
    """

    def render(terrain: object, bounds: np.ndarray, resolution: float) -> np.ndarray:
        from scipy import ndimage

        (x0, x1), (y0, y1) = bounds
        width = int(round((x1 - x0) / resolution)) + 1
        height = int(round((y1 - y0) / resolution)) + 1
        step_x, step_y = (x1 - x0) / (width - 1), (y1 - y0) / (height - 1)
        surface = terrain.sample(gaussians.positions[:, :2])  # type: ignore[attr-defined]
        rise = gaussians.positions[:, 2] - surface
        visible = np.abs(rise) <= band
        blocked = getattr(terrain, "blocked", None)
        if blocked is not None:
            origin, cell = terrain.origin, terrain.cell  # type: ignore[attr-defined]
            column = np.rint((gaussians.positions[:, 0] - origin[0]) / cell).astype(np.int64)
            row = np.rint((gaussians.positions[:, 1] - origin[1]) / cell).astype(np.int64)
            ok = (row >= 0) & (row < blocked.shape[0]) & (column >= 0)
            ok &= column < blocked.shape[1]
            on_obstacle = np.zeros(len(rise), dtype=bool)
            on_obstacle[ok] = blocked[row[ok], column[ok]]
            visible |= on_obstacle & (rise <= band) & (rise >= -2.0)
        visible &= gaussians.opacities > 0.05
        g = gaussians.subset(visible)
        # Tiny splats still cover about a pixel and a half, so sparse floors
        # render as continuous surfaces rather than isolated dots.
        footprint = (1.5 * resolution) ** 2
        covariance = np.einsum("nij,nj,nkj->nik", g.rotations, g.scales**2, g.rotations)[
            :, :2, :2
        ] + footprint * np.eye(2)
        lower = np.linalg.cholesky(covariance)
        offsets = np.linspace(-spread, spread, samples)
        grid = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
        kernel = np.exp(-0.5 * np.sum(grid**2, axis=1))
        total = np.zeros((height * width, 3))
        weight = np.zeros(height * width)
        for start in range(0, len(g.positions), 50_000):
            stop = start + 50_000
            centres = g.positions[start:stop, :2]
            spots = centres[:, None, :] + np.einsum("nij,kj->nki", lower[start:stop], grid)
            w = (g.opacities[start:stop, None] * kernel[None, :]).ravel()
            ix = np.rint((spots[..., 0].ravel() - x0) / step_x).astype(np.int64)
            iy = np.rint((spots[..., 1].ravel() - y0) / step_y).astype(np.int64)
            inside = (ix >= 0) & (iy >= 0) & (ix < width) & (iy < height)
            flat = iy[inside] * width + ix[inside]
            weight += np.bincount(flat, weights=w[inside], minlength=weight.size)
            colours = np.repeat(g.colors[start:stop], len(grid), axis=0)[inside]
            for k in range(3):
                total[:, k] += np.bincount(
                    flat, weights=w[inside] * colours[:, k], minlength=weight.size
                )
        image = (total / np.maximum(weight, 1e-9)[:, None]).reshape(height, width, 3)
        covered = (weight > 1e-3).reshape(height, width)
        # Fill small gaps from nearby colour; leave large unseen areas neutral.
        known = covered.copy()
        for sigma in (2.0, 5.0, 10.0):
            density = ndimage.gaussian_filter(known.astype(float), sigma)
            reach = ~known & (density > 0.1)
            for k in range(3):
                blurred = ndimage.gaussian_filter(np.where(known, image[..., k], 0.0), sigma)
                image[..., k] = np.where(
                    reach, blurred / np.maximum(density, 1e-9), image[..., k]
                )
            known |= reach
        if background is not None:
            image[~known] = background(terrain, bounds, resolution)[~known]
        else:
            image[~known] = 0.2
        return image

    return render


def path_lap(
    path: np.ndarray, *, min_away: float = 5.0, close: float = 1.0
) -> np.ndarray | None:
    """The first closed lap of a capture path, or None if it never returns."""

    xy = path[:, :2]
    away = np.linalg.norm(xy - xy[0], axis=1)
    first_far = np.argmax(away > min_away)
    if away[first_far] <= min_away:
        return None
    returned = np.nonzero(away[first_far:] < close)[0]
    if not len(returned):
        return None
    end = first_far + int(returned[0])
    # Finish at the closest approach within that return.
    window = end + int(np.argmin(away[end : end + 50]))
    return xy[:window]


def minimum_turning_radius() -> float:
    """Rear-axle turning radius of the default vehicle at full steering lock."""

    from ..config import VehicleConfig

    vehicle = VehicleConfig()
    return vehicle.wheelbase / np.tan(vehicle.steering_limit)


def car_half_diagonal() -> float:
    """Distance from the default car's centre to its outer wheel corners."""

    from ..config import VehicleConfig

    vehicle = VehicleConfig()
    half_length = 0.5 * vehicle.wheelbase + vehicle.wheel_radius
    half_width = 0.5 * vehicle.track_width + 0.0235 * vehicle.body_scale  # half tyre width
    return float(np.hypot(half_length, half_width))


def relax_curvature(
    loop: np.ndarray,
    clearance_at: Callable[[np.ndarray], np.ndarray],
    *,
    max_curvature: float,
    min_clearance: float,
    iterations: int = 400,
    step: float = 0.02,
) -> np.ndarray:
    """Push too-tight bends outward until the car can steer them.

    Points whose curvature exceeds ``max_curvature`` move away from their
    turning centre in small steps, but only to places that keep at least
    ``min_clearance`` from obstacles, with light smoothing between steps.
    """

    from .centerline_import import _periodic_smooth
    from .mesh_import import _closed_resample

    for _ in range(iterations):
        forward = np.roll(loop, -1, axis=0) - loop
        backward = loop - np.roll(loop, 1, axis=0)
        spacing = 0.5 * (np.linalg.norm(forward, axis=1) + np.linalg.norm(backward, axis=1))
        cross = backward[:, 0] * forward[:, 1] - backward[:, 1] * forward[:, 0]
        turn = np.arctan2(cross, np.sum(backward * forward, axis=1))
        curvature = _periodic_smooth(turn / np.maximum(spacing, 1e-9), 2.0)
        excess = np.clip(np.abs(curvature) - max_curvature, 0.0, None)
        if not excess.any():
            break
        tangent = forward + backward
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        left = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        # Left turns curve about a centre on the left, so outward is right.
        outward = -np.sign(curvature)[:, None] * left
        amount = step * np.minimum(excess / max_curvature, 1.0)
        candidate = loop + amount[:, None] * outward
        ok = clearance_at(candidate) >= min_clearance
        loop = np.where(ok[:, None], candidate, loop)
        loop = _closed_resample(_periodic_smooth(loop, 1.0), 0.25)
    return loop


def route_from_path(
    terrain: object,
    path: np.ndarray,
    *,
    max_slope_deg: float = 12.0,
    clearance: float = 0.05,
    margin: float = 0.03,
    search: float = 0.5,
) -> tuple[np.ndarray, np.ndarray] | None:
    """A closed route along one lap of the capture path, centred in free space.

    ``search`` bounds how far (m) each point may move sideways toward the
    middle of its corridor. Widths are the remaining clearance minus ``margin``.
    """

    from scipy import ndimage

    from .centerline_import import _periodic_smooth
    from .mesh_import import _closed_resample, drivable_mask

    lap = path_lap(path)
    if lap is None or len(lap) < 8:
        return None
    loop = _closed_resample(_periodic_smooth(_closed_resample(lap, 0.1), 5.0), 0.25)
    drive = drivable_mask(terrain, max_slope_deg=max_slope_deg, clearance=clearance)  # type: ignore[arg-type]
    edge = ndimage.distance_transform_edt(drive) * terrain.cell  # type: ignore[attr-defined]

    def clearance_at(points: np.ndarray) -> np.ndarray:
        coords = (
            (points[..., 1] - terrain.origin[1]) / terrain.cell,  # type: ignore[attr-defined]
            (points[..., 0] - terrain.origin[0]) / terrain.cell,  # type: ignore[attr-defined]
        )
        return ndimage.map_coordinates(edge, coords, order=1, mode="nearest")

    # Capture paths hug one side of a corridor at times; slide each point
    # sideways to where it is farthest from obstacles, then smooth the offsets
    # so the route stays gentle.
    tangent = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    offsets = np.linspace(-search, search, int(round(2 * search / 0.02)) + 1)
    candidates = loop[:, None, :] + offsets[None, :, None] * normal[:, None, :]
    shift = offsets[np.argmax(clearance_at(candidates), axis=1)]
    loop = loop + _periodic_smooth(shift, 8.0)[:, None] * normal
    loop = _closed_resample(_periodic_smooth(loop, 3.0), 0.25)
    # Keep every bend within the car's steering limit (10 % margin), as long
    # as the car body still clears the walls.

    loop = relax_curvature(
        loop,
        clearance_at,
        max_curvature=1.0 / (1.1 * minimum_turning_radius()),
        # The car's corners sweep wider than its wheels through a bend.
        min_clearance=car_half_diagonal(),
    )
    widths = clearance_at(loop)
    widths = np.clip(_periodic_smooth(widths, 4.0) - margin, 0.2, 1.0)
    signed_area = 0.5 * np.sum(
        loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]
    )
    if signed_area < 0:
        loop, widths = loop[::-1], widths[::-1]
    return loop, widths


def _loop_length(loop: np.ndarray) -> float:
    closed = np.vstack((loop, loop[:1]))
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def import_splat_map(
    source: str | os.PathLike[str],
    *,
    name: str | None = None,
    route: str = "auto",
    ply_up: str = "z",
    output_root: str | os.PathLike[str] | None = None,
    overwrite: bool = False,
    unique: bool = False,
    cell_size: float = 0.05,
    texture_resolution: float = 0.02,
    maximum_speed: float = 3.0,
    progress: Progress | None = None,
) -> object:
    """Convert a Gaussian-splat capture into a track bundle (see module docs).

    ``route``: ``camera`` follows one lap of the capture path, ``drivable``
    traces the largest verified loop, and ``auto`` tries them in that order.
    """

    from .centerline_import import CenterlineImportConfig, write_bundle
    from .loader import _BUILTIN_ORDER, user_track_dir
    from .mesh_import import auto_loop, build_scan_circuit, corridor_loop
    from .obj_import import ImportedMap, add_splat_view, track_id_from

    def step(stage: str, fraction: float) -> None:
        if progress is not None:
            progress(stage, fraction)

    if route not in ("auto", "camera", "drivable", "path-colour"):
        raise ValueError("route must be auto, camera, or drivable for splat maps")
    source = Path(source).expanduser()
    track_id = track_id_from(name or (source.stem if source.is_file() else source.name))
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

    step("Reading Gaussian splats", 0.05)
    raw = read_gaussians(source, ply_up=ply_up)
    step("Cleaning splats and finding the floor", 0.2)
    gaussians, floor = clean_gaussians(raw)
    step("Building elevation map", 0.35)
    terrain = splat_terrain(gaussians, floor, cell=cell_size)

    step("Finding a route", 0.55)
    loop = widths = None
    used = route
    if route in ("auto", "camera") and gaussians.path is not None:
        found = route_from_path(terrain, gaussians.path)
        if found is not None:
            (loop, widths), used = found, "camera"
    if loop is None:
        if route == "camera":
            raise ValueError("the capture path does not form a closed lap")
        for width in (0.5, 0.4, 0.3, 0.25):
            try:
                loop, widths, used = auto_loop(terrain, half_width=width), width, "drivable"
                break
            except ValueError:
                continue
    if route == "auto" and used != "camera":
        # Hallways are too narrow for the open-area loop; keep the longer route.
        try:
            hall, hall_widths = corridor_loop(terrain)
        except ValueError:
            pass
        else:
            if loop is None or _loop_length(hall) > _loop_length(loop):
                loop, widths, used = hall, hall_widths, "corridor"
    if loop is None:
        raise ValueError("no drivable closed loop fits this capture")

    step("Rendering photorealistic texture", 0.7)
    config = CenterlineImportConfig(
        track_id=track_id,
        display_name=(name or track_id).strip() or track_id,
        description=f"Custom map from Gaussian splats {source.name} ({used} route).",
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
        half_width=widths,
        texture_resolution=texture_resolution,
        texture_renderer=splat_texture_renderer(gaussians),
        drivable_track=True,
    )
    step("Writing track bundle", 0.88)
    provenance = {
        "source_splats": source.name,
        "splat_count": int(len(raw.positions)),
        "splats_used": int(len(gaussians.positions)),
        "floor_height_m": round(floor, 3),
        "route": used,
        "fusion": terrain.stats,
    }
    root.mkdir(parents=True, exist_ok=True)
    write_bundle(circuit, config, destination, provenance=provenance, browser_mesh=False)
    step("Adding the photorealistic splat view", 0.94)
    # Every splat of the capture, in file order, so .ply records stay lossless.
    add_splat_view(
        destination, raw, terrain, source=source if source.is_file() else None, up=ply_up
    )
    reference_widths = np.asarray(circuit.reference_widths)[:, 0]
    return ImportedMap(
        track_id=track_id,
        path=destination,
        route_mode=used,
        half_width=float(np.median(reference_widths)),
        lap_length=circuit.length,
        route_elevation_span=float(np.ptp(circuit.reference_points[:, 2])),
    )


__all__: Sequence[str] = (
    "Gaussians",
    "read_ply_records",
    "write_ply_records",
    "clean_gaussians",
    "import_splat_map",
    "is_splat_source",
    "read_gaussians",
    "read_ply_gaussians",
    "read_usd_gaussians",
)
