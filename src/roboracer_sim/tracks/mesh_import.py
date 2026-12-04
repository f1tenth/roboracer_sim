"""Stitch scanned mesh sections into a heightfield track bundle.

Input sections are coloured triangle meshes such as ZED SDK spatial-mapping
exports (``.obj`` with ``v x y z r g b`` vertices). Each section may come from
a separate recording with its own origin and heading, but every section must be
gravity-aligned, so sections differ only by a yaw rotation and a 3-D
translation.

The pipeline:

1. ``read_obj`` loads each section and converts it to the track's Z-up frame.
2. ``register_sections`` estimates the yaw/translation between every pair:
   a coarse search over yaw and shift correlates height-gradient, luminance
   texture, and chroma rasters; trimmed ICP refines each candidate; candidates
   are scored by the colour agreement of matched 3-D points. Only pairs with
   strong geometric *and* colour agreement are accepted, and sections that
   cannot be connected to the reference are reported rather than guessed.
3. ``fuse_heightfield`` keeps the lowest continuous surface per cell (dropping
   tree canopy over scanned ground), merges sections, trims the long-range
   fringe, and fills holes.
4. ``auto_loop`` traces a closed, verified-drivable loop when no route is given;
   ``path_loop`` instead follows a visibly distinct path (for example a grey
   dirt or asphalt loop through grass) and measures its width.
5. ``build_scan_circuit`` labels surfaces and produces the arrays that
   ``centerline_import.write_bundle`` writes as a schema-v1 bundle.

Example:
    python -m roboracer_sim.tracks.mesh_import external_tracks/skatepark \\
        ~/scans/*/mesh.obj --id skatepark --display-name "Skatepark"
"""

from __future__ import annotations

import argparse
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .centerline_import import (
    CenterlineImportConfig,
    ImportedCircuit,
    _periodic_smooth,
    _speed_profile,
    write_bundle,
)

TRACK, GROUND, STEEP, GRASS, UNSCANNED = 0, 1, 2, 3, 4
SCAN_SURFACES = (
    # id, name, traction_scale, rolling_resistance, off_track, color_rgb
    (TRACK, "track", 1.0, 0.015, False, (230, 196, 64)),
    (GROUND, "ground", 0.95, 0.02, True, (150, 150, 155)),
    (STEEP, "steep_ground", 0.9, 0.02, True, (205, 90, 60)),
    (GRASS, "grass", 0.40, 0.12, True, (70, 130, 60)),
    (UNSCANNED, "unscanned", 0.5, 0.10, True, (40, 40, 48)),
)


@dataclass(frozen=True, slots=True)
class MeshSection:
    """A gravity-aligned mesh in Z-up metres with optional per-vertex colour."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray


def read_obj(
    path: str | Path, *, up: str = "y", name: str | None = None, unit_scale: float = 1.0
) -> MeshSection:
    """Read a triangle/polygon OBJ with optional ``v x y z r g b`` vertex colours.

    ``unit_scale`` converts file units to metres (0.01 for centimetres).
    """

    path = Path(path).expanduser()
    vertex_lines: list[str] = []
    faces: list[list[int]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                vertex_lines.append(line[2:])
            elif line.startswith("f "):
                corners = [int(token.split("/")[0]) for token in line.split()[1:]]
                # Fan-triangulate polygons.
                faces.extend(
                    [corners[0], corners[k], corners[k + 1]] for k in range(1, len(corners) - 1)
                )
    if not vertex_lines or not faces:
        raise ValueError(f"{path} contains no vertices or faces")
    table = np.loadtxt(vertex_lines, dtype=np.float64, ndmin=2)
    count = table.shape[0]
    face_array = np.asarray(faces, dtype=np.int64)
    face_array = np.where(face_array < 0, face_array + count, face_array - 1)
    if face_array.min() < 0 or face_array.max() >= count:
        raise ValueError(f"{path} has face indices outside its vertex list")
    if not unit_scale > 0:
        raise ValueError("unit_scale must be positive")
    xyz = table[:, :3] * unit_scale
    if up == "y":
        # Right-handed Y-up (ZED, glTF) to right-handed Z-up.
        xyz = np.column_stack((xyz[:, 0], -xyz[:, 2], xyz[:, 1]))
    elif up != "z":
        raise ValueError("up must be 'y' or 'z'")
    colors = table[:, 3:6] if table.shape[1] >= 6 else np.full((count, 3), 0.6)
    if colors.max() > 1.0:
        colors = colors / 255.0
    return MeshSection(name or path.stem, xyz, face_array, np.clip(colors, 0.0, 1.0))


def _surface_samples(
    section: MeshSection, subdivisions: int, spacing: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric samples on every triangle, with interpolated colour.

    With ``spacing`` (metres), large triangles are subdivided further so no
    two neighbouring samples are farther apart than that; ``subdivisions`` is
    then the minimum. Coarse CAD-style meshes need this to cover a fine grid.
    """

    a, b, c = (section.vertices[section.faces[:, k]] for k in range(3))
    ca, cb, cc = (section.colors[section.faces[:, k]] for k in range(3))
    if spacing is None:
        levels = np.full(a.shape[0], subdivisions)
    else:
        longest = np.maximum.reduce(
            [
                np.linalg.norm(b - a, axis=1),
                np.linalg.norm(c - b, axis=1),
                np.linalg.norm(a - c, axis=1),
            ]
        )
        levels = np.clip(np.ceil(longest / spacing), subdivisions, 128).astype(int)
    points, colors = [], []
    for level in np.unique(levels):
        chosen = levels == level
        ta, tb, tc = a[chosen], b[chosen], c[chosen]
        qa, qb, qc = ca[chosen], cb[chosen], cc[chosen]
        for i in range(level + 1):
            for j in range(level + 1 - i):
                u, v = i / level, j / level
                w = 1.0 - u - v
                points.append((w * ta + u * tb + v * tc).astype(np.float32))
                colors.append((w * qa + u * qb + v * qc).astype(np.float32))
    return np.vstack(points), np.vstack(colors)


def _voxel(
    points: np.ndarray, colors: np.ndarray, size: float
) -> tuple[np.ndarray, np.ndarray]:
    keys = np.floor(points / size).astype(np.int64)
    _, index = np.unique(keys, axis=0, return_index=True)
    return points[index], colors[index]


def _rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True, slots=True)
class Pose:
    """Yaw about +Z followed by a translation: ``p' = R(yaw) p_xy + t, z + tz``."""

    yaw: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0

    def apply(self, points: np.ndarray) -> np.ndarray:
        xy = points[:, :2] @ _rotation(self.yaw).T + (self.tx, self.ty)
        return np.column_stack((xy, points[:, 2] + self.tz))

    def compose(self, inner: Pose) -> Pose:
        """``self.apply(inner.apply(p))`` as one pose."""

        t = np.array((inner.tx, inner.ty)) @ _rotation(self.yaw).T + (self.tx, self.ty)
        return Pose(self.yaw + inner.yaw, float(t[0]), float(t[1]), self.tz + inner.tz)

    def inverse(self) -> Pose:
        t = -np.array((self.tx, self.ty)) @ _rotation(-self.yaw).T
        return Pose(-self.yaw, float(t[0]), float(t[1]), -self.tz)

    def as_dict(self) -> dict[str, float]:
        return {
            "yaw_degrees": float(np.degrees(self.yaw) % 360.0),
            "tx": self.tx,
            "ty": self.ty,
            "tz": self.tz,
        }


@dataclass(frozen=True, slots=True)
class PairMatch:
    """Best alignment of ``source`` into ``target`` and its evidence."""

    target: str
    source: str
    pose: Pose
    matched_area_m2: float
    luminance_correlation: float
    chroma_correlation: float
    runner_up_ratio: float

    @property
    def score(self) -> float:
        return (
            self.matched_area_m2
            * max(self.luminance_correlation, 0.0) ** 2
            * max(self.chroma_correlation, 0.0)
        )

    def accepted(self, thresholds: RegistrationThresholds) -> bool:
        return bool(
            self.matched_area_m2 >= thresholds.matched_area_m2
            and self.luminance_correlation >= thresholds.luminance_correlation
            and self.chroma_correlation >= thresholds.chroma_correlation
        )


@dataclass(frozen=True, slots=True)
class RegistrationThresholds:
    """Evidence required before two sections are stitched together.

    Concrete floors and walls repeat, so geometry alone can produce confident
    false matches; colour (graffiti, paint, vegetation) must agree as well.
    """

    matched_area_m2: float = 30.0
    luminance_correlation: float = 0.65
    chroma_correlation: float = 0.60


class _SectionIndex:
    """Downsampled clouds, rasters, and search structures for one section."""

    CELL = 0.1

    def __init__(self, section: MeshSection) -> None:
        from scipy.spatial import cKDTree

        points, colors = _voxel(section.vertices, section.colors, 0.05)
        self.points, self.colors = points, colors
        self.fine_points, self.fine_colors = _voxel(points, colors, 0.08)
        self.tree = cKDTree(self.fine_points)
        self.lower = points[:, :2].min(axis=0) - 1.0
        self.features, self.mask = self.rasterize(points, colors, self.lower)
        # Exposure-normalized colour, for colour-aware refinement.
        self.colour_mean = colors.mean(axis=0)
        self.colour_spread = np.maximum(colors.std(axis=0), 1e-3)
        self.standard_colors = (colors - self.colour_mean) / self.colour_spread
        self._section = section
        self._dense: tuple[float, np.ndarray, object] | None = None

    def dense_joint_tree(self, weight: float) -> tuple[np.ndarray, object]:
        """Dense surface samples and a KD-tree over position plus colour.

        Matching against a near-continuous 2 cm sampling of the triangles,
        rather than the vertices, avoids ICP snapping onto the vertex lattice.
        Colour adds ``weight`` metres per standard deviation.
        """

        from scipy.spatial import cKDTree

        if self._dense is None or self._dense[0] != weight:
            points, colors = _surface_samples(self._section, 3)
            points, colors = _voxel(points.astype(np.float64), colors, 0.02)
            standard = (colors - self.colour_mean) / self.colour_spread
            tree = cKDTree(np.hstack((points, weight * standard)))
            self._dense = (weight, points, tree)
        return self._dense[1], self._dense[2]

    @classmethod
    def rasterize(
        cls, points: np.ndarray, colors: np.ndarray, lower: np.ndarray
    ) -> tuple[list[np.ndarray], np.ndarray]:
        from scipy import ndimage

        cell = cls.CELL
        upper = points[:, :2].max(axis=0) + 1.0
        columns, rows = (np.ceil((upper - lower) / cell).astype(int) + 1).tolist()
        ix = ((points[:, 0] - lower[0]) / cell).astype(int)
        iy = ((points[:, 1] - lower[1]) / cell).astype(int)
        order = np.argsort(points[:, 2])
        height = np.full((rows, columns), np.nan)
        height[iy[order], ix[order]] = points[order, 2]
        color = np.zeros((rows, columns, 3))
        color[iy[order], ix[order]] = colors[order]
        mask = np.isfinite(height)
        for _ in range(2):
            grown = ndimage.binary_dilation(mask)
            height = np.where(
                mask, height, ndimage.maximum_filter(np.where(mask, height, -1e9), 3)
            )
            for k in range(3):
                color[..., k] = np.where(
                    mask,
                    color[..., k],
                    ndimage.maximum_filter(np.where(mask, color[..., k], 0), 3),
                )
            mask = grown
        mask = ndimage.binary_erosion(mask, iterations=2)
        height = np.where(mask, height, 0.0)
        gy, gx = np.gradient(height, cell)
        relief = np.log1p(np.hypot(gx, gy))
        luminance = color.mean(axis=-1)
        mean = ndimage.uniform_filter(luminance, 15)
        spread = np.sqrt(np.maximum(ndimage.uniform_filter(luminance**2, 15) - mean**2, 0.0))
        texture = np.clip((luminance - mean) / (spread + 0.03), -3.0, 3.0)
        total = color.sum(axis=-1) + 1e-3
        features = [
            relief,
            0.5 * texture,
            6.0 * (color[..., 0] / total - 1.0 / 3.0),
            6.0 * (color[..., 2] / total - 1.0 / 3.0),
        ]
        return [np.where(mask, feature, 0.0) for feature in features], mask


def _correlate(
    target: _SectionIndex, features: list[np.ndarray], mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from numpy.fft import irfft2, rfft2

    shape = (target.mask.shape[0] + mask.shape[0], target.mask.shape[1] + mask.shape[1])

    def forward(x: np.ndarray) -> np.ndarray:
        return rfft2(x, shape)

    def flipped(x: np.ndarray) -> np.ndarray:
        return rfft2(x[::-1, ::-1], shape)

    numerator = 0.0
    energy_target = energy_source = 0.0
    for a, b in zip(target.features, features, strict=True):
        numerator = numerator + irfft2(forward(a) * flipped(b), shape)
        energy_target += float((a * a).sum())
        energy_source += float((b * b).sum())
    overlap = irfft2(forward(target.mask.astype(float)) * flipped(mask.astype(float)), shape)
    score = numerator / np.sqrt(max(energy_target * energy_source, 1e-12))
    score[overlap < 800] = 0.0  # at least 8 m^2 of shared footprint
    return score, overlap


def _coarse_candidates(
    target: _SectionIndex, source: _SectionIndex, yaw_step: float, count: int
) -> list[Pose]:
    cell = _SectionIndex.CELL
    centre = source.points[:, :2].mean(axis=0)
    found: list[tuple[float, Pose]] = []
    for degrees in np.arange(0.0, 360.0, yaw_step):
        rotation = _rotation(np.radians(degrees))
        xy = (source.points[:, :2] - centre) @ rotation.T
        lower = xy.min(axis=0) - 1.0
        features, mask = _SectionIndex.rasterize(
            np.column_stack((xy, source.points[:, 2])), source.colors, lower
        )
        score, _ = _correlate(target, features, mask)
        picked: list[tuple[int, int]] = []
        for flat in np.argsort(score.ravel())[::-1][:200]:
            row, col = np.unravel_index(flat, score.shape)
            if any(abs(row - r) + abs(col - c) <= 30 for r, c in picked):
                continue
            picked.append((row, col))
            shift = (
                target.lower
                + np.array((col - (mask.shape[1] - 1), row - (mask.shape[0] - 1))) * cell
            )
            translation = shift - lower - centre @ rotation.T
            found.append(
                (float(score[row, col]), Pose(np.radians(degrees), *translation.tolist(), 0.0))
            )
            if len(picked) == 3:
                break
    found.sort(key=lambda item: -item[0])
    return [pose for _, pose in found[:count]]


def _refine(target: _SectionIndex, source: _SectionIndex, pose: Pose) -> Pose:
    """Initial height offset, then trimmed point-to-point ICP in yaw/x/y/z."""

    from scipy.spatial import cKDTree

    moved = pose.apply(source.fine_points)
    planar = cKDTree(target.fine_points[:, :2])
    distance, index = planar.query(moved[:, :2], distance_upper_bound=0.2)
    near = np.isfinite(distance)
    if near.sum() > 50:
        dz = float(np.median(target.fine_points[index[near], 2] - moved[near, 2]))
        pose = Pose(pose.yaw, pose.tx, pose.ty, pose.tz + dz)
    for threshold in [0.5] * 4 + [0.25] * 6 + [0.12] * 10 + [0.07] * 10:
        moved = pose.apply(source.fine_points)
        distance, index = target.tree.query(moved, distance_upper_bound=threshold)
        keep = np.isfinite(distance)
        if keep.sum() < 100:
            return pose
        pose = _solve_step(moved[keep], target.fine_points[index[keep]]).compose(pose)
    return pose


def _solve_step(p: np.ndarray, q: np.ndarray) -> Pose:
    """Least-squares yaw/x/y plus median z moving points ``p`` onto ``q``."""

    p_mean, q_mean = p[:, :2].mean(axis=0), q[:, :2].mean(axis=0)
    cov = (p[:, :2] - p_mean).T @ (q[:, :2] - q_mean)
    dyaw = float(np.arctan2(cov[0, 1] - cov[1, 0], cov[0, 0] + cov[1, 1]))
    xy = q_mean - p_mean @ _rotation(dyaw).T
    return Pose(dyaw, float(xy[0]), float(xy[1]), float(np.median(q[:, 2] - p[:, 2])))


def _polish(
    target: _SectionIndex, source: _SectionIndex, pose: Pose, colour_weight: float = 0.2
) -> Pose:
    """Colour-aware ICP on the dense clouds.

    Correspondences are nearest neighbours in position plus standardized
    colour, so painted texture constrains yaw and shift on flat ground where
    geometry alone is ambiguous.
    """

    target_points, tree = target.dense_joint_tree(colour_weight)
    source_colour = colour_weight * source.standard_colors
    for threshold in [0.3] * 10 + [0.15] * 10 + [0.08] * 15 + [0.05] * 15:
        moved = pose.apply(source.points)
        distance, index = tree.query(
            np.hstack((moved, source_colour)), distance_upper_bound=threshold
        )
        keep = np.isfinite(distance)
        if keep.sum() < 100:
            break
        pose = _solve_step(moved[keep], target_points[index[keep]]).compose(pose)
    return pose


def _evaluate(
    target: _SectionIndex, source: _SectionIndex, pose: Pose
) -> tuple[float, float, float]:
    moved = pose.apply(source.fine_points)
    distance, index = target.tree.query(moved, distance_upper_bound=0.06)
    matched = np.isfinite(distance)
    if matched.sum() < 300:
        return float(matched.sum()) * 0.08**2, 0.0, 0.0
    a, b = target.fine_colors[index[matched]], source.fine_colors[matched]
    luminance = float(np.corrcoef(a.mean(axis=1), b.mean(axis=1))[0, 1])
    chroma = float(np.corrcoef(a[:, 2] - a[:, 0], b[:, 2] - b[:, 0])[0, 1])
    return float(matched.sum()) * 0.08**2, np.nan_to_num(luminance), np.nan_to_num(chroma)


def match_pair(
    target: MeshSection | _SectionIndex,
    source: MeshSection | _SectionIndex,
    *,
    target_name: str = "target",
    source_name: str = "source",
    yaw_step: float = 2.0,
    candidates: int = 20,
) -> PairMatch:
    """Best yaw/translation placing ``source`` in ``target``'s frame."""

    target_index = target if isinstance(target, _SectionIndex) else _SectionIndex(target)
    source_index = source if isinstance(source, _SectionIndex) else _SectionIndex(source)
    scored = []
    for pose in _coarse_candidates(target_index, source_index, yaw_step, candidates):
        refined = _refine(target_index, source_index, pose)
        area, luminance, chroma = _evaluate(target_index, source_index, refined)
        scored.append(
            PairMatch(
                target_name, source_name, refined, area, luminance, chroma, runner_up_ratio=0.0
            )
        )
    scored.sort(key=lambda match: -match.score)
    best = scored[0]
    # The strongest alternative that is a genuinely different placement.
    rival = next(
        (
            other.score
            for other in scored[1:]
            if abs((np.degrees(other.pose.yaw - best.pose.yaw) + 180.0) % 360.0 - 180.0) > 10.0
            or np.hypot(other.pose.tx - best.pose.tx, other.pose.ty - best.pose.ty) > 1.0
        ),
        0.0,
    )
    ratio = best.score / rival if rival > 0 else float("inf")
    pose = _polish(target_index, source_index, best.pose)
    area, luminance, chroma = _evaluate(target_index, source_index, pose)
    return PairMatch(best.target, best.source, pose, area, luminance, chroma, ratio)


@dataclass(frozen=True, slots=True)
class Registration:
    """Poses into the reference section's frame plus the pairwise evidence."""

    reference: str
    poses: dict[str, Pose]
    matches: tuple[PairMatch, ...]
    unplaced: tuple[str, ...]

    def report(self, thresholds: RegistrationThresholds) -> dict[str, object]:
        return {
            "reference": self.reference,
            "placed": {name: pose.as_dict() for name, pose in self.poses.items()},
            "unplaced": list(self.unplaced),
            "thresholds": {
                "matched_area_m2": thresholds.matched_area_m2,
                "luminance_correlation": thresholds.luminance_correlation,
                "chroma_correlation": thresholds.chroma_correlation,
            },
            "pairs": [
                {
                    "target": match.target,
                    "source": match.source,
                    "accepted": match.accepted(thresholds),
                    "matched_area_m2": round(match.matched_area_m2, 1),
                    "luminance_correlation": round(match.luminance_correlation, 3),
                    "chroma_correlation": round(match.chroma_correlation, 3),
                    "runner_up_ratio": round(match.runner_up_ratio, 2)
                    if np.isfinite(match.runner_up_ratio)
                    else None,
                    "pose": match.pose.as_dict(),
                }
                for match in self.matches
            ],
        }


def register_sections(
    sections: Sequence[MeshSection],
    *,
    reference: str | None = None,
    thresholds: RegistrationThresholds | None = None,
    yaw_step: float = 2.0,
    progress: bool = False,
) -> Registration:
    """Pairwise matching, then a maximum-score spanning tree from the reference.

    The reference defaults to the section with the largest surface area.
    """

    thresholds = thresholds or RegistrationThresholds()
    by_name = {section.name: section for section in sections}
    if len(by_name) != len(sections):
        raise ValueError("section names must be unique")
    if reference is None:
        reference = max(sections, key=_surface_area).name
    indexes = {section.name: _SectionIndex(section) for section in sections}
    matches = []
    for a, b in itertools.combinations(sorted(by_name), 2):
        match = match_pair(
            indexes[a], indexes[b], target_name=a, source_name=b, yaw_step=yaw_step
        )
        matches.append(match)
        if progress:
            print(
                f"  {a} <- {b}: matched {match.matched_area_m2:6.1f} m2, "
                f"luminance {match.luminance_correlation:.2f}, "
                f"chroma {match.chroma_correlation:.2f}"
                f" -> {'accepted' if match.accepted(thresholds) else 'rejected'}",
                flush=True,
            )
    poses = {reference: Pose()}
    edges = sorted((m for m in matches if m.accepted(thresholds)), key=lambda m: -m.score)
    grew = True
    while grew:
        grew = False
        for match in edges:
            if match.target in poses and match.source not in poses:
                poses[match.source] = poses[match.target].compose(match.pose)
                grew = True
            elif match.source in poses and match.target not in poses:
                poses[match.target] = poses[match.source].compose(match.pose.inverse())
                grew = True
    unplaced = tuple(sorted(set(by_name) - set(poses)))
    return Registration(reference, poses, tuple(matches), unplaced)


def _surface_area(section: MeshSection) -> float:
    a, b, c = (section.vertices[section.faces[:, k]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


@dataclass(frozen=True, slots=True)
class FusedTerrain:
    """A Z-up heightfield on a regular grid; row zero is ``origin[1]``."""

    heights: np.ndarray
    colors: np.ndarray
    scanned: np.ndarray
    origin: np.ndarray
    cell: float
    stats: dict[str, float] = field(default_factory=dict)
    # Cells known to be obstacles (walls, furniture), never drivable even
    # where their top happens to be flat. None when the source has no such map.
    blocked: np.ndarray | None = None

    def grid_xy(self) -> np.ndarray:
        rows, columns = self.heights.shape
        yy, xx = np.mgrid[0:rows, 0:columns]
        return np.column_stack(
            (self.origin[0] + xx.ravel() * self.cell, self.origin[1] + yy.ravel() * self.cell)
        )

    def sample(self, xy: np.ndarray) -> np.ndarray:
        from scipy import ndimage

        coords = (
            (xy[:, 1] - self.origin[1]) / self.cell,
            (xy[:, 0] - self.origin[0]) / self.cell,
        )
        return ndimage.map_coordinates(self.heights, coords, order=1, mode="nearest")


def _lowest_surface(
    points: np.ndarray,
    colors: np.ndarray,
    origin: np.ndarray,
    shape: tuple[int, int],
    cell: float,
    gap: float,
    statistic: str = "top",
) -> tuple[np.ndarray, np.ndarray]:
    """Height of the lowest cluster per cell; clusters split at ``gap`` metres.

    ``statistic`` is ``top`` (exact mesh surfaces) or ``median`` (robust to the
    soft, blobby edges of Gaussian splats).
    """

    # Cell (row, column) is centred on origin + (column, row) * cell.
    ix = np.rint((points[:, 0] - origin[0]) / cell).astype(np.int64)
    iy = np.rint((points[:, 1] - origin[1]) / cell).astype(np.int64)
    flat = iy * shape[1] + ix
    order = np.lexsort((points[:, 2], flat))
    flat, z, color = flat[order], points[order, 2], colors[order]
    starts = np.r_[True, flat[1:] != flat[:-1]]
    big_gap = np.r_[False, (np.diff(z) > gap) & (flat[1:] == flat[:-1])]
    cluster = np.cumsum(starts | big_gap)
    first = np.maximum.accumulate(np.where(starts, cluster, 0))
    keep = cluster == first
    size = shape[0] * shape[1]
    counts = np.bincount(flat[keep], minlength=size)
    if statistic == "median":
        # Kept points are sorted by cell then height, so each cell's median is
        # at its first index plus half its count.
        kept_cells, first_index = np.unique(flat[keep], return_index=True)
        top = np.full(size, np.nan)
        top[kept_cells] = z[keep][first_index + counts[kept_cells] // 2]
    elif statistic == "top":
        top = np.full(size, -np.inf)
        np.maximum.at(top, flat[keep], z[keep])
    else:
        raise ValueError("statistic must be 'top' or 'median'")
    mean_color = (
        np.stack(
            [np.bincount(flat[keep], weights=color[keep, k], minlength=size) for k in range(3)],
            axis=-1,
        )
        / np.maximum(counts, 1)[:, None]
    )
    top[counts == 0] = np.nan
    return top.reshape(shape), mean_color.reshape(shape + (3,))


def fuse_heightfield(
    sections: Sequence[MeshSection],
    poses: dict[str, Pose],
    *,
    cell: float = 0.08,
    layer_gap: float = 0.5,
    agreement: float = 0.15,
    fringe_trim: float = 0.32,
    obstacles: bool = False,
) -> FusedTerrain:
    """Merge placed sections into one ground-surface heightfield.

    With ``obstacles``, walls and other geometry standing on the ground become
    solid, blocked cells (see :func:`mark_obstacles`).
    """

    placed = [(s, poses[s.name]) for s in sections if s.name in poses]
    clouds = []
    for section, pose in placed:
        points, colors = _surface_samples(section, 3, spacing=0.5 * cell)
        clouds.append((pose.apply(points.astype(np.float64)), colors))
    terrain = fuse_point_clouds(
        clouds, cell=cell, layer_gap=layer_gap, agreement=agreement, fringe_trim=fringe_trim
    )
    return mark_obstacles(terrain, clouds) if obstacles else terrain


def mark_obstacles(
    terrain: FusedTerrain,
    clouds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    low: float = 0.1,
    high: float = 0.4,
    ceiling: float = 2.0,
    min_samples: int = 3,
    min_area: float = 0.02,
) -> FusedTerrain:
    """Turn geometry standing on the ground (walls, furniture) into solid terrain.

    The ground fusion keeps only the lowest surface, so a vertical wall whose
    base meets the floor would vanish. Cells with at least ``min_samples``
    samples between ``low`` and ``high`` metres above the ground (the height a
    car would hit) become obstacles: raised to the geometry's top below
    ``ceiling`` and marked ``blocked`` so routes avoid them. Overhangs above
    ``high`` with nothing beneath, such as table tops or canopy, stay open.
    """

    from scipy import ndimage

    rows, columns = terrain.heights.shape
    size = rows * columns
    hits = np.zeros(size)
    tops = np.full(size, -np.inf)
    for points, _ in clouds:
        ix = np.rint((points[:, 0] - terrain.origin[0]) / terrain.cell).astype(np.int64)
        iy = np.rint((points[:, 1] - terrain.origin[1]) / terrain.cell).astype(np.int64)
        inside = (ix >= 0) & (ix < columns) & (iy >= 0) & (iy < rows)
        flat = iy[inside] * columns + ix[inside]
        rise = points[inside, 2] - terrain.heights.ravel()[flat]
        body = (rise >= low) & (rise <= high)
        hits += np.bincount(flat[body], minlength=size)
        below = rise <= ceiling
        np.maximum.at(tops, flat[below], points[inside, 2][below])
    obstacle = (hits >= min_samples).reshape(rows, columns) & terrain.scanned
    labels, count = ndimage.label(obstacle, structure=np.ones((3, 3)))
    if count:
        areas = ndimage.sum(obstacle, labels, range(1, count + 1)) * terrain.cell**2
        obstacle = np.isin(labels, 1 + np.nonzero(areas >= min_area)[0])
    if not obstacle.any():
        return terrain
    tops = tops.reshape(rows, columns)
    heights = np.where(obstacle, np.maximum(tops, terrain.heights + low), terrain.heights)
    blocked = obstacle if terrain.blocked is None else (obstacle | terrain.blocked)
    stats = {**terrain.stats, "obstacle_area_m2": float(obstacle.sum() * terrain.cell**2)}
    return FusedTerrain(
        heights.astype(np.float32),
        terrain.colors,
        terrain.scanned,
        terrain.origin,
        terrain.cell,
        stats,
        blocked=blocked,
    )


def fuse_point_clouds(
    clouds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    cell: float = 0.08,
    layer_gap: float = 0.5,
    agreement: float = 0.15,
    fringe_trim: float = 0.32,
    close_gaps: float = 0.0,
    fill_enclosed: bool = True,
    statistic: str = "top",
) -> FusedTerrain:
    """Merge coloured Z-up point clouds (one per source) into a ground heightfield.

    Sparse sources such as Gaussian splats can ``close_gaps`` (metres) in the
    coverage mask before the fringe is trimmed, and skip ``fill_enclosed`` so
    unscanned rooms inside a loop stay unscanned.
    """

    from scipy import ndimage

    lower = np.min([p[:, :2].min(axis=0) for p, _ in clouds], axis=0)
    upper = np.max([p[:, :2].max(axis=0) for p, _ in clouds], axis=0)
    shape = tuple((np.ceil((upper - lower) / cell).astype(int) + 1)[::-1].tolist())
    heights = np.full(shape, np.nan)
    colors = np.zeros(shape + (3,))
    disagreed = overlap = 0
    for points, sample_colors in clouds:
        top, color = _lowest_surface(
            points, sample_colors, lower, shape, cell, layer_gap, statistic
        )
        new = np.isfinite(top)
        old = np.isfinite(heights)
        both = new & old
        agree = both & (np.abs(top - np.where(old, heights, 0)) < agreement)
        lower_new = both & ~agree & (top < heights)
        overlap += int(both.sum())
        disagreed += int((both & ~agree).sum())
        heights = np.where(new & ~old, top, heights)
        colors = np.where((new & ~old)[..., None], color, colors)
        heights = np.where(agree, 0.5 * (heights + top), heights)
        colors = np.where(agree[..., None], 0.5 * (colors + color), colors)
        heights = np.where(lower_new, top, heights)
        colors = np.where(lower_new[..., None], color, colors)
    valid = np.isfinite(heights)

    # Long-range fringe forms thin spikes: open the coverage, keep the main blob.
    scanned = valid
    if close_gaps > 0:
        gap = max(1, int(round(close_gaps / cell)))
        scanned = ndimage.binary_closing(scanned, structure=np.ones((3, 3)), iterations=gap)
    radius = max(1, int(round(fringe_trim / cell)))
    scanned = ndimage.binary_opening(scanned, structure=np.ones((3, 3)), iterations=radius)
    labels, count = ndimage.label(scanned)
    if count:
        sizes = ndimage.sum(scanned, labels, range(1, count + 1))
        scanned = labels == 1 + int(np.argmax(sizes))
        if fill_enclosed:
            scanned = ndimage.binary_fill_holes(scanned)

    # Canopy with no ground scanned beneath it: green and well above local ground.
    window = max(3, int(round(2.0 / cell)))
    ground = ndimage.minimum_filter(np.where(valid, heights, 1e9), size=window)
    r, g, b = colors[..., 0], colors[..., 1], colors[..., 2]
    canopy = valid & (g > r + 0.03) & (g > b + 0.03) & (heights - ground > 0.4)
    good = valid & scanned & ~canopy

    # Fill gaps by multi-scale normalized convolution, then nearest extension.
    known_h = np.where(good, heights, 0.0)
    known_c = np.where(good[..., None], colors, 0.0)
    weight = good.astype(float)
    filled = good.copy()
    out_h, out_c = known_h.copy(), known_c.copy()
    for sigma in (1, 2, 4, 8, 16):
        density = ndimage.gaussian_filter(weight, sigma)
        reach = ~filled & (density > 0.05)
        out_h[reach] = (ndimage.gaussian_filter(known_h, sigma) / np.maximum(density, 1e-9))[
            reach
        ]
        for k in range(3):
            smooth = ndimage.gaussian_filter(known_c[..., k], sigma) / np.maximum(density, 1e-9)
            out_c[..., k][reach] = smooth[reach]
        filled |= reach
    index = ndimage.distance_transform_edt(~filled, return_distances=False, return_indices=True)
    out_h = ndimage.median_filter(out_h[index[0], index[1]], 3)
    out_c = out_c[index[0], index[1]]
    stats = {
        "overlap_cells": float(overlap),
        "disagreeing_cells": float(disagreed),
        "canopy_cells_removed": float(canopy.sum()),
        "scanned_area_m2": float(scanned.sum() * cell * cell),
    }
    return FusedTerrain(out_h.astype(np.float32), out_c, scanned, lower, cell, stats)


def _slope_degrees(terrain: FusedTerrain) -> np.ndarray:
    from scipy import ndimage

    gy, gx = np.gradient(terrain.heights.astype(np.float64), terrain.cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    # Average over roughly a car footprint.
    return ndimage.uniform_filter(slope, max(1, int(round(0.32 / terrain.cell))))


def drivable_mask(
    terrain: FusedTerrain,
    *,
    max_slope_deg: float = 12.0,
    clearance: float = 0.35,
    largest: bool = True,
) -> np.ndarray:
    """Scanned, gentle cells at least ``clearance`` metres from anything steep.

    Only the largest connected area is kept unless ``largest`` is False.
    """

    from scipy import ndimage

    steep = (_slope_degrees(terrain) >= max_slope_deg) | ~terrain.scanned
    if terrain.blocked is not None:
        steep |= terrain.blocked
    radius = max(1, int(round(clearance / terrain.cell)))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    drive = ~ndimage.binary_dilation(steep, structure=(yy**2 + xx**2) <= radius**2)
    labels, count = ndimage.label(drive)
    if not count:
        raise ValueError("the scan has no drivable area at this slope limit")
    if not largest:
        return drive
    sizes = ndimage.sum(drive, labels, range(1, count + 1))
    return labels == 1 + int(np.argmax(sizes))


def _trace_boundary(mask: np.ndarray) -> np.ndarray:
    """Moore-neighbour trace of a blob's outer boundary as (row, column) points."""

    rows, cols = np.nonzero(mask)
    first = np.lexsort((cols, rows))[0]
    start = (int(rows[first]), int(cols[first]))
    neighbours = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
    points, current, direction = [start], start, 6
    for _ in range(4 * mask.size):
        for k in range(8):
            d = (direction + k) % 8
            r, c = current[0] + neighbours[d][0], current[1] + neighbours[d][1]
            if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and mask[r, c]:
                current, direction = (r, c), (d + 5) % 8
                break
        if current == start:
            break
        points.append(current)
    return np.asarray(points, dtype=np.float64)


def _closed_resample(points: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.vstack((points, points[:1]))
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    targets = np.arange(0.0, s[-1], spacing)
    return np.column_stack(
        [np.interp(targets, s, closed[:, k]) for k in range(points.shape[1])]
    )


def _band(
    terrain: FusedTerrain, loop: np.ndarray, half_width: float | np.ndarray
) -> np.ndarray:
    """Cells within the (optionally per-point) half width of a closed loop."""

    from scipy.spatial import cKDTree

    widths = np.broadcast_to(np.asarray(half_width, dtype=np.float64), (loop.shape[0],))
    dense = _closed_resample(np.column_stack((loop, widths)), terrain.cell / 2.0)
    distance, index = cKDTree(dense[:, :2]).query(terrain.grid_xy())
    return (distance <= dense[index, 2]).reshape(terrain.heights.shape)


def path_loop(
    terrain: FusedTerrain,
    *,
    max_saturation: float = 0.2,
    warmth: float = 0.02,
    edge_margin: float = 0.1,
    min_half_width: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Centre line and half widths of a distinct grey path forming a loop.

    The path is the largest connected region of low-saturation, neutral or
    cool colour (blue at least red minus ``warmth``) that encloses an infield,
    which separates grey dirt, gravel, or asphalt from green and brown ground.
    The route runs midway between its inner and outer edges; each half width
    is the distance to the nearer edge minus ``edge_margin``.
    """

    from scipy import ndimage

    colors = terrain.colors
    brightest, darkest = colors.max(axis=-1), colors.min(axis=-1)
    saturation = (brightest - darkest) / np.maximum(brightest, 1e-3)
    path = (
        terrain.scanned
        & (saturation < max_saturation)
        & (colors[..., 2] >= colors[..., 0] - warmth)
    )
    path = ndimage.binary_opening(ndimage.binary_closing(path, iterations=3), iterations=2)
    labels, count = ndimage.label(path)
    if not count:
        raise ValueError("no grey path found in the scan colours")
    ring = labels == 1 + int(np.argmax(ndimage.sum(path, labels, range(1, count + 1))))
    filled = ndimage.binary_fill_holes(ring)
    hole = filled & ~ring
    hole_labels, holes = ndimage.label(hole)
    if not holes:
        raise ValueError("the grey path does not form a closed loop")
    hole = hole_labels == 1 + int(
        np.argmax(ndimage.sum(hole, hole_labels, range(1, holes + 1)))
    )

    # Cells nearer the infield than the outside lie on the inner half of the
    # path; the outline of infield plus inner half is the centre line.
    to_hole = ndimage.distance_transform_edt(~hole)
    to_outside = ndimage.distance_transform_edt(filled)
    inner = hole | (ring & (to_hole < to_outside))
    inner = ndimage.binary_fill_holes(ndimage.binary_opening(inner, iterations=1))
    outline = _trace_boundary(inner)[:, ::-1] * terrain.cell + terrain.origin
    loop = _closed_resample(_periodic_smooth(_closed_resample(outline, 0.1), 5.0), 0.25)

    edge_distance = ndimage.distance_transform_edt(ring) * terrain.cell
    coords = (
        (loop[:, 1] - terrain.origin[1]) / terrain.cell,
        (loop[:, 0] - terrain.origin[0]) / terrain.cell,
    )
    widths = ndimage.map_coordinates(edge_distance, coords, order=1, mode="nearest")
    widths = np.maximum(_periodic_smooth(widths, 4.0) - edge_margin, min_half_width)
    signed_area = 0.5 * np.sum(
        loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]
    )
    if signed_area < 0:
        loop, widths = loop[::-1], widths[::-1]
    return loop, widths


def auto_loop(
    terrain: FusedTerrain,
    *,
    half_width: float = 0.6,
    max_slope_deg: float = 12.0,
    clearance: float = 0.35,
    min_lane_gap: float = 0.3,
) -> np.ndarray:
    """The longest verified loop inset from the drivable area's outline.

    For each inset margin, narrow necks are removed (so opposite lanes never
    touch), the remaining blob's outline is traced and smoothed, and the loop
    is kept only if the whole track band is drivable and separated from itself.
    Returns counter-clockwise ``[N, 2]`` points spaced 0.25 m apart.
    """

    from scipy import ndimage
    from scipy.spatial import cKDTree

    drive = drivable_mask(terrain, max_slope_deg=max_slope_deg, clearance=clearance)
    cell = terrain.cell

    def disk(metres: float) -> np.ndarray:
        r = max(1, int(round(metres / cell)))
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        return (yy**2 + xx**2) <= r**2

    best: tuple[float, np.ndarray] | None = None
    for margin in (0.15, 0.25, 0.35, 0.5, 0.75):
        core = ndimage.binary_erosion(drive, structure=disk(half_width + margin))
        core = ndimage.binary_opening(core, structure=disk(half_width + min_lane_gap / 2 + 0.5))
        labels, count = ndimage.label(core)
        if not count:
            continue
        core = labels == 1 + int(np.argmax(ndimage.sum(core, labels, range(1, count + 1))))
        outline = _trace_boundary(core)[:, ::-1] * cell + terrain.origin
        loop = _closed_resample(outline, 0.1)
        loop = _closed_resample(_periodic_smooth(loop, 10.0), 0.25)
        if loop.shape[0] < 16:
            continue
        band = _band(terrain, loop, half_width)
        pairs = cKDTree(loop).query_pairs(2 * half_width + min_lane_gap, output_type="ndarray")
        apart = np.abs(pairs[:, 0] - pairs[:, 1])
        apart = np.minimum(apart, loop.shape[0] - apart) * 0.25
        if (band & ~drive).any() or (apart > 4.0 * half_width + 2.0).any():
            continue
        length = float(
            np.linalg.norm(np.diff(np.vstack((loop, loop[:1])), axis=0), axis=1).sum()
        )
        if best is None or length > best[0]:
            best = (length, loop)
    if best is None:
        raise ValueError("no verified loop fits the drivable area; supply a route")
    loop = best[1]
    signed_area = 0.5 * np.sum(
        loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]
    )
    return loop if signed_area > 0 else loop[::-1]


def _thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: a one-pixel-wide skeleton of a binary mask."""

    image = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = image
            offsets = ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))
            n = [np.roll(np.roll(p, dy, 0), dx, 1) for dy, dx in offsets]
            # Neighbours clockwise from north: P2..P9.
            p2, p3, p4, p5, p6, p7, p8, p9 = n
            count = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            ring = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            pairs = zip(ring, ring[1:], strict=False)
            transitions = sum(((a == 0) & (b == 1)).astype(np.uint8) for a, b in pairs)
            if step == 0:
                gate = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                gate = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (p == 1) & (count >= 2) & (count <= 6) & (transitions == 1) & gate
            if remove.any():
                image = np.where(remove, 0, image).astype(np.uint8)
                changed = True
        if not changed:
            return image[1:-1, 1:-1].astype(bool)


def corridor_loop(
    terrain: FusedTerrain,
    *,
    max_slope_deg: float = 12.0,
    clearance: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """A verified loop through the middle of hallways, with its half widths.

    Free space narrower than the car is dropped, the rest is thinned to its
    centre lines, dead ends are pruned until only loops remain, and the outer
    boundary of everything those loops enclose is traced. In a corridor ring
    around rooms this is the corridor's centre line. Bends are then rounded as far as
    the walls allow, and the whole route is checked to keep the car body clear
    of walls.
    """

    from scipy import ndimage

    from ..config import VehicleConfig

    # Every free area counts: a closed room can be larger than the hallway.
    drive = drivable_mask(
        terrain, max_slope_deg=max_slope_deg, clearance=clearance, largest=False
    )
    edge = ndimage.distance_transform_edt(drive) * terrain.cell
    # Half the car's width over the tyres, plus a small margin to each wall.
    vehicle = VehicleConfig()
    body = 0.5 * vehicle.track_width + 0.0235 * vehicle.body_scale + 0.05

    def clearance_at(points: np.ndarray) -> np.ndarray:
        coords = (
            (points[..., 1] - terrain.origin[1]) / terrain.cell,
            (points[..., 0] - terrain.origin[0]) / terrain.cell,
        )
        return ndimage.map_coordinates(edge, coords, order=1, mode="nearest")

    def centre_loop(threshold: float) -> np.ndarray:
        """Trace the loop through free space at least ``threshold`` from walls."""

        core = edge >= threshold
        labels, count = ndimage.label(core)
        if not count:
            raise ValueError("no free space is wide enough for the car")
        skeleton = _thin(core)
        kernel = np.ones((3, 3))
        kernel[1, 1] = 0
        while True:
            neighbours = ndimage.convolve(skeleton.astype(np.int32), kernel, mode="constant")
            tips = skeleton & (neighbours <= 1)
            if not tips.any():
                break
            skeleton &= ~tips
        if not skeleton.any():
            raise ValueError("the free space has no loop to drive around")
        labels, count = ndimage.label(skeleton, structure=np.ones((3, 3)))
        sizes = ndimage.sum(skeleton, labels, range(1, count + 1))
        skeleton = labels == 1 + int(np.argmax(sizes))
        enclosed = ndimage.binary_fill_holes(skeleton)
        if (enclosed & ~skeleton).sum() * terrain.cell**2 < 1.0:
            raise ValueError("the free space has no loop to drive around")
        outline = _trace_boundary(enclosed)[:, ::-1] * terrain.cell + terrain.origin

        raw = _closed_resample(outline, 0.25)
        loop = _closed_resample(_periodic_smooth(_closed_resample(outline, 0.1), 3.0), 0.25)
        # Smoothing must never pull the route into a wall; keep the raw centre
        # line wherever the smoothed one loses clearance.
        nearest = cKDTree_query(raw, loop)
        loop = np.where((clearance_at(loop) >= body)[:, None], loop, raw[nearest])
        # Round the corners while staying near the middle: repeated smoothing cuts
        # each bend toward its inside, and any point that would come within
        # ``body`` plus a margin of a wall keeps its previous place. The margin
        # leaves room for controllers that cut corners further.
        for _ in range(300):
            candidate = _periodic_smooth(loop, 2.0)
            keep = clearance_at(candidate) >= body + 0.1
            loop = _closed_resample(np.where(keep[:, None], candidate, loop), 0.25)
        dense = _closed_resample(loop, 0.05)
        if dense.shape[0] < 64 or float(clearance_at(dense).min()) < body - 0.05:
            raise ValueError("no hallway loop keeps the car clear of the walls")
        return loop

    # A small car fits through doorways, which can pull the traced loop into
    # side rooms and against door frames. Trace with wider thresholds until
    # one gives a loop that keeps the actual car clear of the walls.
    failure: ValueError | None = None
    for extra in (0.0, 0.05, 0.1, 0.15, 0.2):
        try:
            loop = centre_loop(body + extra)
            break
        except ValueError as error:
            failure = failure or error
    else:
        assert failure is not None
        raise failure
    # Start (and so put the start/finish gate) in the middle of the straightest
    # stretch: cars cut hallway corners, which would miss a gate placed there.
    forward = np.roll(loop, -1, axis=0) - loop
    backward = loop - np.roll(loop, 1, axis=0)
    turn = np.abs(
        np.arctan2(
            backward[:, 0] * forward[:, 1] - backward[:, 1] * forward[:, 0],
            np.sum(backward * forward, axis=1),
        )
    )
    window = 12  # samples either side, about 3 m
    bend = sum(np.roll(turn, shift) for shift in range(-window, window + 1))
    loop = np.roll(loop, -int(np.argmin(bend)), axis=0)
    widths = np.clip(_periodic_smooth(clearance_at(loop), 4.0) - 0.03, 0.2, 1.0)
    signed_area = 0.5 * np.sum(
        loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]
    )
    if signed_area < 0:
        loop, widths = loop[::-1], widths[::-1]
    return loop, widths


def cKDTree_query(reference: np.ndarray, points: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    return cKDTree(reference).query(points)[1]


def render_orthophoto(
    sections: Sequence[MeshSection],
    poses: dict[str, Pose],
    ground: FusedTerrain,
    bounds: np.ndarray,
    *,
    resolution: float = 0.02,
    ground_band: float = 0.3,
    chunk: int = 50_000,
) -> np.ndarray:
    """A top-down colour image of the ground layer at ``resolution`` metres.

    Triangles are sampled densely in chunks and averaged per pixel, keeping
    only samples within ``ground_band`` of the fused ground surface so removed
    canopy does not paint over it. Returned rows start at ``bounds`` y_min;
    pixel centres lie on the bounds corners, matching the heightfield grid.
    """

    from scipy import ndimage

    (x0, x1), (y0, y1) = bounds
    width = int(round((x1 - x0) / resolution)) + 1
    height = int(round((y1 - y0) / resolution)) + 1
    step_x, step_y = (x1 - x0) / (width - 1), (y1 - y0) / (height - 1)
    total = np.zeros((height * width, 3))
    count = np.zeros(height * width)
    for section in sections:
        if section.name not in poses:
            continue
        pose = poses[section.name]
        edges = np.linalg.norm(
            section.vertices[section.faces[:, 1]] - section.vertices[section.faces[:, 0]],
            axis=1,
        )
        subdivisions = int(np.clip(np.ceil(np.percentile(edges, 90) / (resolution / 2)), 2, 12))
        for start in range(0, section.faces.shape[0], chunk):
            part = MeshSection(
                section.name,
                section.vertices,
                section.faces[start : start + chunk],
                section.colors,
            )
            points, colors = _surface_samples(part, subdivisions)
            points = pose.apply(points.astype(np.float64))
            near = np.abs(points[:, 2] - ground.sample(points[:, :2])) < ground_band
            ix = np.rint((points[near, 0] - x0) / step_x).astype(np.int64)
            iy = np.rint((points[near, 1] - y0) / step_y).astype(np.int64)
            inside = (ix >= 0) & (iy >= 0) & (ix < width) & (iy < height)
            flat = iy[inside] * width + ix[inside]
            count += np.bincount(flat, minlength=count.size)
            for k in range(3):
                total[:, k] += np.bincount(
                    flat, weights=colors[near][inside, k], minlength=count.size
                )
    covered = (count > 0).reshape(height, width)
    image = (total / np.maximum(count, 1)[:, None]).reshape(height, width, 3)
    # Fill pinholes between samples, then extend to any remaining gaps.
    weight = covered.astype(float)
    density = ndimage.gaussian_filter(weight, 1.5)
    for k in range(3):
        blurred = ndimage.gaussian_filter(np.where(covered, image[..., k], 0.0), 1.5)
        image[..., k] = np.where(covered, image[..., k], blurred / np.maximum(density, 1e-9))
    filled = covered | (density > 0.05)
    index = ndimage.distance_transform_edt(~filled, return_distances=False, return_indices=True)
    return image[index[0], index[1]]


def build_scan_circuit(
    terrain: FusedTerrain,
    loop_xy: np.ndarray,
    config: CenterlineImportConfig,
    *,
    half_width: float | np.ndarray = 0.6,
    steep_deg: float = 20.0,
    margin: float = 1.0,
    sections: Sequence[MeshSection] | None = None,
    poses: dict[str, Pose] | None = None,
    texture_resolution: float = 0.02,
    texture_renderer: Callable[[FusedTerrain, np.ndarray, float], np.ndarray] | None = None,
    drivable_track: bool = False,
    max_slope_deg: float = 12.0,
) -> ImportedCircuit:
    """Crop to the scan, label surfaces, and attach the route as the reference line.

    ``half_width`` is a constant or one value per ``loop_xy`` point. With the
    source ``sections`` and ``poses``, a ``texture_resolution`` orthophoto of
    the scan becomes the viewer texture, sharper than the heightfield grid.
    ``texture_renderer(terrain, bounds, resolution)`` replaces that renderer,
    for sources other than meshes (for example Gaussian splats); it returns
    an RGB image in [0, 1] whose row zero is ``bounds`` y_min. With
    ``drivable_track`` all drivable ground connected to the route is on-track
    (indoor corridors), not just the band around the route.
    """

    rows_any = np.nonzero(terrain.scanned.any(axis=1))[0]
    cols_any = np.nonzero(terrain.scanned.any(axis=0))[0]
    pad = int(round(margin / terrain.cell))
    r0, r1 = max(rows_any[0] - pad, 0), min(rows_any[-1] + pad + 1, terrain.heights.shape[0])
    c0, c1 = max(cols_any[0] - pad, 0), min(cols_any[-1] + pad + 1, terrain.heights.shape[1])
    origin = terrain.origin + np.array((c0, r0)) * terrain.cell
    cropped = FusedTerrain(
        terrain.heights[r0:r1, c0:c1],
        terrain.colors[r0:r1, c0:c1],
        terrain.scanned[r0:r1, c0:c1],
        origin,
        terrain.cell,
        blocked=None if terrain.blocked is None else terrain.blocked[r0:r1, c0:c1],
    )
    loop_xy = np.asarray(loop_xy, dtype=np.float64)
    widths = np.broadcast_to(np.asarray(half_width, dtype=np.float64), (loop_xy.shape[0],))
    resampled = _closed_resample(np.column_stack((loop_xy, widths)), config.reference_spacing)
    loop, widths = resampled[:, :2], resampled[:, 2]
    baseline = float(cropped.sample(loop).min())
    heights = (cropped.heights - baseline).astype(np.float32)
    shifted = FusedTerrain(
        heights, cropped.colors, cropped.scanned, origin, terrain.cell, blocked=cropped.blocked
    )

    slope = _slope_degrees(shifted)
    r, g, b = (cropped.colors[..., k] for k in range(3))
    labels = np.full(heights.shape, GROUND, dtype=np.uint8)
    labels[slope >= steep_deg] = STEEP
    labels[(g > r + 0.03) & (g > b + 0.03)] = GRASS
    band = _band(shifted, loop, widths)
    if drivable_track:
        # All connected drivable ground is track, and nothing else: obstacles
        # inside the route band stay off-track.
        from scipy import ndimage

        # Floor counts right up to the walls: the car-footprint slope average
        # used elsewhere would bleed each wall's slope onto nearby floor, which
        # leaves too little track in a narrow hallway.
        gy, gx = np.gradient(heights.astype(np.float64), terrain.cell)
        cell_slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        drive = shifted.scanned & (cell_slope < max_slope_deg)
        if shifted.blocked is not None:
            drive &= ~shifted.blocked

        # Keep the drivable areas the route runs through, not closed rooms.
        pieces, _ = ndimage.label(drive)
        drive = np.isin(pieces, np.unique(pieces[band & drive]))
        drive &= pieces > 0
        blocked = shifted.blocked if shifted.blocked is not None else np.zeros_like(band)
        labels[drive | (band & (labels != STEEP) & ~blocked)] = TRACK
    else:
        labels[band] = TRACK
    labels[~shifted.scanned] = UNSCANNED

    # Scan colours with gentle hillshade so relief reads in the viewer.
    gy, gx = np.gradient(heights.astype(np.float64), terrain.cell)
    normal = np.stack((-2.0 * gx, -2.0 * gy, np.ones_like(gx)))
    normal /= np.linalg.norm(normal, axis=0)
    light = np.array((-0.5, 0.5, np.sqrt(0.5)))
    shade = np.clip(np.einsum("k,kij->ij", light, normal) / np.sqrt(0.5), 0.55, 1.25)
    albedo = cropped.colors * shade[..., None]
    albedo[~shifted.scanned] = albedo[~shifted.scanned] * 0.35 + 0.05
    albedo = np.clip(albedo * 255.0, 0, 255).astype(np.uint8)

    points = np.column_stack((loop, shifted.sample(loop))).astype(np.float32)
    rows, columns = heights.shape
    bounds = np.array(
        (
            (origin[0], origin[0] + (columns - 1) * terrain.cell),
            (origin[1], origin[1] + (rows - 1) * terrain.cell),
        )
    )
    browser_albedo = None
    photo = None
    if texture_resolution > 0 and texture_renderer is not None:
        photo = texture_renderer(cropped, bounds, texture_resolution)
    elif texture_resolution > 0 and sections is not None and poses is not None:
        photo = render_orthophoto(
            sections, poses, cropped, bounds, resolution=texture_resolution
        )
    if photo is not None:
        from scipy import ndimage

        # Same light hillshade and unscanned dimming as the grid albedo.
        zoom = ((rows - 1) / (photo.shape[0] - 1), (columns - 1) / (photo.shape[1] - 1))
        grid_rows = np.arange(photo.shape[0]) * zoom[0]
        grid_cols = np.arange(photo.shape[1]) * zoom[1]
        rr, cc = np.meshgrid(grid_rows, grid_cols, indexing="ij")
        fine_shade = ndimage.map_coordinates(shade, (rr, cc), order=1, mode="nearest")
        fine_scanned = ndimage.map_coordinates(
            shifted.scanned.astype(float), (rr, cc), order=0, mode="nearest"
        ).astype(bool)
        photo = photo * fine_shade[..., None]
        photo[~fine_scanned] = photo[~fine_scanned] * 0.35 + 0.05
        browser_albedo = np.clip(photo * 255.0, 0, 255).astype(np.uint8)
    return ImportedCircuit(
        bounds_xy=bounds,
        heightfield_m=heights,
        albedo_rgb=albedo,
        surface_labels=labels,
        reference_points=points,
        reference_widths=np.repeat(widths[:, None], 2, axis=1).astype(np.float32),
        target_speeds=_speed_profile(loop, config),
        surfaces=SCAN_SURFACES,
        extra_tags=("scanned", "custom"),
        browser_albedo=browser_albedo,
    )


def _section_name(path: Path, used: set[str]) -> str:
    name = path.parent.name if path.stem in {"mesh", "mesh_raw", "model"} else path.stem
    base, k = name, 2
    while name in used:
        name, k = f"{base}_{k}", k + 1
    used.add(name)
    return name


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="new output bundle directory")
    parser.add_argument("meshes", nargs="+", type=Path, help="section .obj files")
    parser.add_argument("--id", dest="track_id")
    parser.add_argument("--display-name")
    parser.add_argument("--up", choices=("y", "z"), default="y", help="mesh up axis (ZED: y)")
    parser.add_argument("--reference", help="section name whose frame the map uses")
    parser.add_argument("--cell-size", type=float, default=0.08)
    parser.add_argument("--half-width", type=float, default=0.6, help="track half width (m)")
    parser.add_argument("--max-slope", type=float, default=12.0, help="drivable slope (deg)")
    parser.add_argument("--route", type=Path, help="closed route CSV with x,y in the map frame")
    parser.add_argument(
        "--route-mode",
        choices=("auto", "path-colour"),
        default="auto",
        help="auto: longest drivable loop; path-colour: follow a distinct grey path",
    )
    parser.add_argument(
        "--texture-resolution",
        type=float,
        default=0.02,
        help="viewer texture metres per pixel rendered from the mesh; 0 uses the grid",
    )
    parser.add_argument("--maximum-speed", type=float, default=3.0)
    parser.add_argument("--checkpoints", type=int, default=6)
    args = parser.parse_args(argv)

    used: set[str] = set()
    sections = []
    for path in args.meshes:
        section = read_obj(path, up=args.up, name=_section_name(path, used))
        sections.append(section)
        print(
            f"loaded {section.name}: {len(section.vertices)} vertices, "
            f"{len(section.faces)} faces"
        )
    thresholds = RegistrationThresholds()
    if len(sections) > 1:
        print("registering sections:")
        registration = register_sections(
            sections, reference=args.reference, thresholds=thresholds, progress=True
        )
    else:
        registration = Registration(sections[0].name, {sections[0].name: Pose()}, (), ())
    if registration.unplaced:
        print(
            "not stitched (no verified overlap with the placed sections): "
            + ", ".join(registration.unplaced)
        )
    terrain = fuse_heightfield(sections, registration.poses, cell=args.cell_size)
    half_width: float | np.ndarray = args.half_width
    if args.route is not None:
        loop = np.loadtxt(args.route, delimiter=",", comments="#", ndmin=2)[:, :2]
    elif args.route_mode == "path-colour":
        loop, half_width = path_loop(terrain)
    else:
        loop = auto_loop(terrain, half_width=args.half_width, max_slope_deg=args.max_slope)
    track_id = args.track_id or args.output.name
    config = CenterlineImportConfig(
        track_id=track_id,
        display_name=args.display_name or track_id,
        description=(
            f"Stitched from {len(registration.poses)} scanned mesh section(s): "
            + ", ".join(sorted(registration.poses))
        ),
        scale=1.0,
        cell_size=args.cell_size,
        maximum_speed=args.maximum_speed,
        minimum_speed=min(1.0, args.maximum_speed),
        checkpoints=args.checkpoints,
        browser_grid_stride=1,
    )
    circuit = build_scan_circuit(
        terrain,
        loop,
        config,
        half_width=half_width,
        sections=sections,
        poses=registration.poses,
        texture_resolution=args.texture_resolution,
    )
    provenance = {
        "sections": {
            s.name: str(p.expanduser().resolve())
            for s, p in zip(sections, args.meshes, strict=True)
        },
        "registration": registration.report(thresholds),
        "fusion": terrain.stats,
        "route": str(args.route) if args.route else args.route_mode,
    }
    destination = write_bundle(circuit, config, args.output, provenance=provenance)
    rows, columns = circuit.heightfield_m.shape
    print(
        f"{destination}\n  grid {rows}x{columns} at {args.cell_size} m, "
        f"loop {circuit.length:.1f} m, "
        f"route elevation span {np.ptp(circuit.reference_points[:, 2]):.2f} m, "
        f"terrain span {np.ptp(circuit.heightfield_m):.2f} m"
    )


if __name__ == "__main__":  # pragma: no cover - exercised as a CLI
    main()
