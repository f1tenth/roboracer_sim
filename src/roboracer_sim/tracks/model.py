"""Immutable track data shared by simulation, training, and replay code.

The public objects in this module deliberately contain plain NumPy arrays and
small Python values.  They can therefore be inspected without initializing JAX
or a GPU.  :meth:`TrackSpec.to_jax` performs the optional device conversion at
the boundary where it is needed.
"""

from __future__ import annotations

import io
import json
import struct
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from html import escape
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


def _encode_png(pixels: np.ndarray, *, bit_depth: int, color_type: int) -> bytes:
    """Encode preformatted rows as a compact non-interlaced PNG."""

    height, width = pixels.shape[:2]
    raw = b"".join(b"\x00" + np.ascontiguousarray(row).tobytes() for row in pixels)
    header = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=9))
        + _png_chunk(b"IEND", b"")
    )


def _array(
    value: Any,
    *,
    name: str,
    dtype: np.dtype[Any] | type[Any],
    ndim: int,
) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    if result.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {result.shape}")
    if np.issubdtype(result.dtype, np.floating) and not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    result.setflags(write=False)
    return result


def _hash_array(value: np.ndarray) -> str:
    """Hash an array's resolved value, shape, and dtype deterministically."""

    array = np.ascontiguousarray(value)
    digest = sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _vec(value: Any, *, name: str, size: int) -> tuple[float, ...]:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return tuple(float(item) for item in result)


@dataclass(frozen=True, slots=True)
class CoordinateFrame:
    """Coordinate convention for every first-release track bundle.

    Grid row zero is the lower (minimum-y) edge.  This differs from common
    image coordinates, so image encoders must vertically flip the array.
    """

    handedness: str = "right"
    up_axis: str = "+z"
    forward_axis: str = "+x"
    quaternion_order: str = "wxyz"
    grid_origin: str = "lower_left"
    row_axis: str = "+y"
    column_axis: str = "+x"
    length_unit: str = "m"

    def __post_init__(self) -> None:
        supported = (
            self.handedness == "right"
            and self.up_axis == "+z"
            and self.forward_axis == "+x"
            and self.quaternion_order == "wxyz"
            and self.grid_origin == "lower_left"
            and self.row_axis == "+y"
            and self.column_axis == "+x"
            and self.length_unit == "m"
        )
        if not supported:
            raise ValueError(
                "only right-handed, Z-up, metre, lower-left grids and wxyz "
                "quaternions are supported"
            )


@dataclass(frozen=True, slots=True)
class TrackBounds:
    """Axis-aligned physical bounds in metres."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def __post_init__(self) -> None:
        values = np.asarray(
            [self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max]
        )
        if not np.isfinite(values).all():
            raise ValueError("track bounds must be finite")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("x and y bounds must have positive extent")
        if self.z_max < self.z_min:
            raise ValueError("z_max must not be below z_min")

    @property
    def origin_xy(self) -> np.ndarray:
        value = np.asarray((self.x_min, self.y_min), dtype=np.float32)
        value.setflags(write=False)
        return value

    @property
    def center_xy(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) * 0.5, (self.y_min + self.y_max) * 0.5)


@dataclass(frozen=True, slots=True)
class SurfaceMaterial:
    """Physical and visual properties for one surface-label value."""

    id: int
    name: str
    traction_scale: float
    rolling_resistance: float
    off_track: bool
    color_rgb: tuple[int, int, int]

    def __post_init__(self) -> None:
        if self.id < 0 or self.id > 255:
            raise ValueError("surface id must fit in uint8")
        if not self.name:
            raise ValueError("surface name must not be empty")
        if not np.isfinite(self.traction_scale) or self.traction_scale <= 0:
            raise ValueError("traction_scale must be finite and positive")
        if not np.isfinite(self.rolling_resistance) or self.rolling_resistance < 0:
            raise ValueError("rolling_resistance must be finite and non-negative")
        color = tuple(int(channel) for channel in self.color_rgb)
        if len(color) != 3 or any(channel < 0 or channel > 255 for channel in color):
            raise ValueError("color_rgb must contain three values in [0, 255]")
        object.__setattr__(self, "color_rgb", color)


@dataclass(frozen=True, slots=True)
class SpawnPose:
    """Named vehicle spawn in MuJoCo world coordinates."""

    name: str
    position: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("spawn name must not be empty")
        position = _vec(self.position, name="spawn position", size=3)
        quaternion = np.asarray(
            _vec(self.quaternion_wxyz, name="spawn quaternion", size=4),
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(quaternion))
        if norm < 1e-9:
            raise ValueError("spawn quaternion must have non-zero norm")
        quaternion /= norm
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion_wxyz", tuple(float(item) for item in quaternion))


@dataclass(frozen=True, slots=True)
class GateSpec:
    """Directed checkpoint plane.

    ``normal`` points in the valid travel direction. ``reference_fraction`` is
    in ``[0, 1)`` and orders checkpoints around the closed reference line.
    ``lateral_axis`` and ``up_axis`` bound the finite gate in the local road
    frame.  Omitting them preserves the legacy Z-up construction.
    """

    name: str
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    half_width: float
    half_height: float
    reference_fraction: float
    lateral_axis: tuple[float, float, float] | None = None
    up_axis: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("gate name must not be empty")
        center = _vec(self.center, name=f"{self.name} center", size=3)
        normal = np.asarray(
            _vec(self.normal, name=f"{self.name} normal", size=3), dtype=np.float64
        )
        norm = float(np.linalg.norm(normal))
        if norm < 1e-9:
            raise ValueError("gate normal must have non-zero norm")
        normal /= norm
        if float(np.linalg.norm(normal[:2])) < 1e-6:
            raise ValueError("gate normal must have a horizontal racing direction")
        if (
            not np.isfinite(self.half_width)
            or not np.isfinite(self.half_height)
            or self.half_width <= 0
            or self.half_height <= 0
        ):
            raise ValueError("gate half extents must be finite and positive")
        if not 0 <= self.reference_fraction < 1:
            raise ValueError("gate reference_fraction must be in [0, 1)")

        lateral_value = self.lateral_axis
        up_value = self.up_axis
        if lateral_value is None and up_value is None:
            # This is exactly the old finite-gate convention for ordinary
            # racing directions, retained for programmatic GateSpec callers.
            up_hint = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
            lateral = np.cross(up_hint, normal)
            if float(np.linalg.norm(lateral)) < 1e-9:
                up_hint = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
                lateral = np.cross(up_hint, normal)
            lateral /= np.linalg.norm(lateral)
            gate_up = np.cross(normal, lateral)
        elif lateral_value is None:
            up_hint = np.asarray(
                _vec(up_value, name=f"{self.name} up_axis", size=3), dtype=np.float64
            )
            up_hint -= normal * float(np.dot(up_hint, normal))
            up_norm = float(np.linalg.norm(up_hint))
            if up_norm < 1e-9:
                raise ValueError("gate up_axis must not be parallel to its normal")
            up_hint /= up_norm
            lateral = np.cross(up_hint, normal)
            lateral /= np.linalg.norm(lateral)
            gate_up = np.cross(normal, lateral)
        else:
            lateral = np.asarray(
                _vec(lateral_value, name=f"{self.name} lateral_axis", size=3),
                dtype=np.float64,
            )
            lateral -= normal * float(np.dot(lateral, normal))
            lateral_norm = float(np.linalg.norm(lateral))
            if lateral_norm < 1e-9:
                raise ValueError("gate lateral_axis must not be parallel to its normal")
            lateral /= lateral_norm
            gate_up = np.cross(normal, lateral)
            if up_value is not None:
                up_hint = np.asarray(
                    _vec(up_value, name=f"{self.name} up_axis", size=3),
                    dtype=np.float64,
                )
                up_hint -= normal * float(np.dot(up_hint, normal))
                up_norm = float(np.linalg.norm(up_hint))
                if up_norm < 1e-9:
                    raise ValueError("gate up_axis must not be parallel to its normal")
                up_hint /= up_norm
                if float(np.dot(gate_up, up_hint)) < 0.0:
                    lateral = -lateral
                    gate_up = -gate_up

        gate_up /= np.linalg.norm(gate_up)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "normal", tuple(float(item) for item in normal))
        object.__setattr__(self, "lateral_axis", tuple(float(item) for item in lateral))
        object.__setattr__(self, "up_axis", tuple(float(item) for item in gate_up))


def _road_frames(
    points: np.ndarray, surface_normals: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Build terrain-anchored Darboux frames for closed reference segments.

    The exact segment direction is used for ``T``.  A smoothed terrain normal
    is projected into the segment-normal plane to define ``U`` and
    ``L = U x T``.  Projection of the preceding up vector is used as a
    Bishop/parallel-transport fallback near a degenerate terrain hint.  This
    avoids the normal flips of a curvature-derived Frenet frame on straights
    and inflection points while preserving the closed-loop seam.
    """

    segments = np.roll(points, -1, axis=0).astype(np.float64) - points.astype(np.float64)
    segment_norms = np.linalg.norm(segments, axis=1)
    tangents = segments / segment_norms[:, None]
    count = points.shape[0]

    if surface_normals is None:
        normals = np.repeat(np.asarray(((0.0, 0.0, 1.0),), dtype=np.float64), count, axis=0)
        stored_normals: np.ndarray | None = None
    else:
        normals = np.array(surface_normals, dtype=np.float64, copy=True)
        if normals.shape != points.shape or not np.isfinite(normals).all():
            raise ValueError("reference surface_normals must have shape (N, 3) and be finite")
        normal_norms = np.linalg.norm(normals, axis=1)
        if np.any(normal_norms <= 1e-9):
            raise ValueError("reference surface_normals must have non-zero norm")
        normals /= normal_norms[:, None]
        # Heightfield normals have a canonical upward sign.  Also canonicalize
        # programmatic hints so a single reversed sample cannot flip a frame.
        normals = np.where(normals[:, 2:3] < 0.0, -normals, normals)
        stored_normals = normals.astype(np.float32)

    # Associate each segment with both endpoint normals, using a normalized
    # circular average so the closing segment is treated exactly like the rest.
    hints = normals + np.roll(normals, -1, axis=0)
    hint_norms = np.linalg.norm(hints, axis=1)
    degenerate_hints = hint_norms <= 1e-9
    hints[~degenerate_hints] /= hint_norms[~degenerate_hints, None]
    hints[degenerate_hints] = normals[degenerate_hints]

    laterals = np.empty_like(tangents)
    ups = np.empty_like(tangents)
    previous_up = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    for index, (tangent, hint) in enumerate(zip(tangents, hints, strict=True)):
        up = hint - tangent * float(np.dot(hint, tangent))
        up_norm = float(np.linalg.norm(up))
        if up_norm <= 1e-9:
            up = previous_up - tangent * float(np.dot(previous_up, tangent))
            up_norm = float(np.linalg.norm(up))
        if up_norm <= 1e-9:
            basis = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(tangent)))]
            up = basis - tangent * float(np.dot(basis, tangent))
            up_norm = float(np.linalg.norm(up))
        up /= up_norm
        lateral = np.cross(up, tangent)
        lateral /= np.linalg.norm(lateral)
        up = np.cross(tangent, lateral)
        up /= np.linalg.norm(up)
        if float(np.dot(up, hint)) < 0.0:
            lateral = -lateral
            up = -up
        laterals[index] = lateral
        ups[index] = up
        previous_up = up

    outputs = (
        tangents.astype(np.float32),
        laterals.astype(np.float32),
        ups.astype(np.float32),
        stored_normals,
    )
    for value in outputs:
        if value is not None:
            value.setflags(write=False)
    return outputs


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceLine:
    """Closed, piecewise-linear 3D racing reference.

    The last point is connected to the first implicitly and must not duplicate
    it.  ``cumulative_s[i]`` is the distance at point ``i`` and has shape
    ``(N,)``; ``segment_lengths[i]`` covers point ``i`` to ``(i + 1) % N``.
    """

    points: np.ndarray
    widths: np.ndarray
    target_speeds: np.ndarray
    closed: bool = True
    surface_normals: np.ndarray | None = field(default=None, repr=False)
    segment_lengths: np.ndarray = field(init=False, repr=False)
    cumulative_s: np.ndarray = field(init=False, repr=False)
    tangents: np.ndarray = field(init=False, repr=False)
    lateral_axes: np.ndarray = field(init=False, repr=False)
    up_axes: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        points = _array(self.points, name="reference points", dtype=np.float32, ndim=2)
        widths = _array(self.widths, name="reference widths", dtype=np.float32, ndim=2)
        speeds = _array(
            self.target_speeds,
            name="reference target speeds",
            dtype=np.float32,
            ndim=1,
        )
        if not self.closed:
            raise ValueError("RoboRacer tracks require a closed reference line")
        if points.shape[0] < 4 or points.shape[1] != 3:
            raise ValueError("reference points must have shape (N, 3), N >= 4")
        if widths.shape != (points.shape[0], 2):
            raise ValueError("reference widths must have shape (N, 2)")
        if speeds.shape != (points.shape[0],):
            raise ValueError("target speeds must have shape (N,)")
        if np.any(widths <= 0):
            raise ValueError("reference corridor widths must be positive")
        if np.any(speeds <= 0):
            raise ValueError("reference target speeds must be positive")
        segments = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(segments, axis=1).astype(np.float32)
        if np.any(lengths <= 1e-6):
            raise ValueError(
                "adjacent reference points, including the closing pair, must differ"
            )
        cumulative = np.concatenate(
            (np.zeros(1, dtype=np.float32), np.cumsum(lengths[:-1], dtype=np.float32))
        )
        tangents, lateral_axes, up_axes, surface_normals = _road_frames(
            points, self.surface_normals
        )
        lengths.setflags(write=False)
        cumulative.setflags(write=False)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "widths", widths)
        object.__setattr__(self, "target_speeds", speeds)
        object.__setattr__(self, "surface_normals", surface_normals)
        object.__setattr__(self, "segment_lengths", lengths)
        object.__setattr__(self, "cumulative_s", cumulative)
        object.__setattr__(self, "tangents", tangents)
        object.__setattr__(self, "lateral_axes", lateral_axes)
        object.__setattr__(self, "up_axes", up_axes)

    @property
    def total_length(self) -> float:
        return float(np.sum(self.segment_lengths, dtype=np.float64))


class TrackArrays(NamedTuple):
    """Stable array-only view suitable for a JAX PyTree or NumPy kernels."""

    heightfield_m: Any
    albedo_rgb: Any
    surface_labels: Any
    bounds_xy: Any
    origin_xy: Any
    cell_size_xy: Any
    reference_points: Any
    reference_cumulative_s: Any
    reference_segment_lengths: Any
    reference_tangents: Any
    reference_lateral_axes: Any
    reference_up_axes: Any
    reference_widths: Any
    target_speeds: Any
    start_gate_center: Any
    start_gate_normal: Any
    start_gate_lateral_axis: Any
    start_gate_up_axis: Any
    start_gate_half_extents: Any
    checkpoint_centers: Any
    checkpoint_normals: Any
    checkpoint_lateral_axes: Any
    checkpoint_up_axes: Any
    checkpoint_half_extents: Any
    checkpoint_s: Any
    spawn_positions: Any
    spawn_quaternions_wxyz: Any
    surface_traction: Any
    surface_rolling_resistance: Any
    surface_off_track: Any


@dataclass(frozen=True, slots=True, eq=False)
class TrackSpec:
    """Fully materialized and validated track bundle."""

    schema_version: int
    track_id: str
    version: str
    display_name: str
    coordinate_frame: CoordinateFrame
    bounds: TrackBounds
    heightfield_m: np.ndarray
    albedo_rgb: np.ndarray
    surface_labels: np.ndarray
    reference_line: ReferenceLine
    start_gate: GateSpec
    checkpoints: tuple[GateSpec, ...]
    spawns: tuple[SpawnPose, ...]
    surfaces: tuple[SurfaceMaterial, ...]
    source_path: Path | None = None
    browser_assets: Mapping[str, str] = field(default_factory=dict)
    asset_hashes: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    # Placed trackside props (``roboracer_sim.props.PropPlacement``): static
    # collision boxes in the scene, raised ground for lidar and wall strikes.
    props: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"unsupported track schema version {self.schema_version}")
        if not self.track_id or not self.version or not self.display_name:
            raise ValueError("track id, version, and display name are required")
        heightfield = _array(self.heightfield_m, name="heightfield_m", dtype=np.float32, ndim=2)
        albedo = _array(self.albedo_rgb, name="albedo_rgb", dtype=np.uint8, ndim=3)
        labels = _array(self.surface_labels, name="surface_labels", dtype=np.uint8, ndim=2)
        if min(heightfield.shape) < 2:
            raise ValueError("heightfield must be at least 2x2")
        if albedo.shape != (*heightfield.shape, 3):
            raise ValueError("albedo_rgb must have shape (*heightfield.shape, 3)")
        if labels.shape != heightfield.shape:
            raise ValueError("surface_labels must match heightfield shape")
        surface_ids = tuple(surface.id for surface in self.surfaces)
        if surface_ids != tuple(range(len(self.surfaces))):
            raise ValueError("surface ids must be contiguous and ordered from zero")
        if not self.surfaces or int(labels.max()) >= len(self.surfaces):
            raise ValueError("surface_labels contains an undefined surface id")
        if not any(surface.off_track for surface in self.surfaces):
            raise ValueError("at least one surface must be marked off_track")
        if not self.spawns:
            raise ValueError("a track must provide at least one spawn pose")
        reference_xy = self.reference_line.points[:, :2]
        if (
            np.any(reference_xy[:, 0] < self.bounds.x_min)
            or np.any(reference_xy[:, 0] > self.bounds.x_max)
            or np.any(reference_xy[:, 1] < self.bounds.y_min)
            or np.any(reference_xy[:, 1] > self.bounds.y_max)
        ):
            raise ValueError("reference line leaves the declared x/y bounds")
        for spawn in self.spawns:
            if not (
                self.bounds.x_min <= spawn.position[0] <= self.bounds.x_max
                and self.bounds.y_min <= spawn.position[1] <= self.bounds.y_max
            ):
                raise ValueError(f"spawn {spawn.name!r} leaves the declared x/y bounds")
            columns = heightfield.shape[1]
            rows = heightfield.shape[0]
            column = (
                (spawn.position[0] - self.bounds.x_min)
                * (columns - 1)
                / (self.bounds.x_max - self.bounds.x_min)
            )
            row = (
                (spawn.position[1] - self.bounds.y_min)
                * (rows - 1)
                / (self.bounds.y_max - self.bounds.y_min)
            )
            r0 = int(np.clip(np.floor(row), 0, rows - 1))
            c0 = int(np.clip(np.floor(column), 0, columns - 1))
            r1 = min(r0 + 1, rows - 1)
            c1 = min(c0 + 1, columns - 1)
            wr, wc = row - r0, column - c0
            terrain_height = float(
                heightfield[r0, c0] * (1 - wr) * (1 - wc)
                + heightfield[r1, c0] * wr * (1 - wc)
                + heightfield[r0, c1] * (1 - wr) * wc
                + heightfield[r1, c1] * wr * wc
            )
            clearance = spawn.position[2] - terrain_height
            if not 0.02 <= clearance <= 1.0:
                raise ValueError(
                    f"spawn {spawn.name!r} must be 0.02 to 1.0 m above its terrain; "
                    f"got {clearance:.6g} m"
                )
            surface_id = int(labels[int(np.rint(row)), int(np.rint(column))])
            if self.surfaces[surface_id].off_track:
                raise ValueError(f"spawn {spawn.name!r} is on an off-track surface")
            _, x, y, _ = spawn.quaternion_wxyz
            up_z = 1.0 - 2.0 * (x * x + y * y)
            if up_z <= 0.35:
                raise ValueError(f"spawn {spawn.name!r} starts rolled over")
        if not self.checkpoints:
            raise ValueError("a track must provide at least one ordered checkpoint")
        fractions = [checkpoint.reference_fraction for checkpoint in self.checkpoints]
        if any(fraction <= 0 for fraction in fractions):
            raise ValueError("checkpoints must exclude the start fraction")
        if fractions != sorted(fractions) or len(set(fractions)) != len(fractions):
            raise ValueError("checkpoints must be unique and sorted by reference fraction")
        z_margin = max(0.05, abs(self.bounds.z_max - self.bounds.z_min) * 1e-4)
        if float(heightfield.min()) < self.bounds.z_min - z_margin:
            raise ValueError("heightfield falls below declared z bounds")
        if float(heightfield.max()) > self.bounds.z_max + z_margin:
            raise ValueError("heightfield exceeds declared z bounds")
        if self.source_path is not None:
            object.__setattr__(self, "source_path", Path(self.source_path).resolve())
        browser_assets = MappingProxyType(dict(self.browser_assets))
        asset_hashes = dict(self.asset_hashes)
        # Source-file hashes remain useful provenance after a programmatic
        # dataclasses.replace().  These resolved hashes identify the arrays the
        # simulator actually consumes and are therefore always refreshed.
        asset_hashes.update(
            {
                "resolved.heightfield_m": _hash_array(heightfield),
                "resolved.albedo_rgb": _hash_array(albedo),
                "resolved.surface_labels": _hash_array(labels),
                "resolved.reference_line": _hash_array(
                    np.column_stack(
                        (
                            self.reference_line.points,
                            self.reference_line.widths,
                            self.reference_line.target_speeds,
                        )
                    )
                ),
                "resolved.reference_frames": _hash_array(
                    np.column_stack(
                        (
                            self.reference_line.tangents,
                            self.reference_line.lateral_axes,
                            self.reference_line.up_axes,
                        )
                    )
                ),
            }
        )
        asset_hashes = MappingProxyType(asset_hashes)
        metadata = MappingProxyType(dict(self.metadata))
        object.__setattr__(self, "heightfield_m", heightfield)
        object.__setattr__(self, "albedo_rgb", albedo)
        object.__setattr__(self, "surface_labels", labels)
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))
        object.__setattr__(self, "spawns", tuple(self.spawns))
        object.__setattr__(self, "surfaces", tuple(self.surfaces))
        object.__setattr__(self, "browser_assets", browser_assets)
        object.__setattr__(self, "asset_hashes", asset_hashes)
        object.__setattr__(self, "metadata", metadata)
        # Never trust a supplied or dataclasses.replace()-carried hash.  Track
        # identity is derived from the fully validated, resolved specification.
        digest = sha256()

        def resolved_vector(value: Any) -> tuple[float, ...]:
            # Runtime track arrays are float32.  Canonicalizing identity at the
            # same boundary makes an exported/reloaded bundle hash-identical
            # despite harmless repeated float64 quaternion/frame normalization.
            return tuple(float(item) for item in np.asarray(value, dtype=np.float32))

        identity = {
            "schema_version": self.schema_version,
            "id": self.track_id,
            "version": self.version,
            "coordinate": {
                "handedness": self.coordinate_frame.handedness,
                "up_axis": self.coordinate_frame.up_axis,
                "forward_axis": self.coordinate_frame.forward_axis,
                "quaternion_order": self.coordinate_frame.quaternion_order,
                "grid_origin": self.coordinate_frame.grid_origin,
                "row_axis": self.coordinate_frame.row_axis,
                "column_axis": self.coordinate_frame.column_axis,
                "length_unit": self.coordinate_frame.length_unit,
            },
            "bounds": (
                self.bounds.x_min,
                self.bounds.x_max,
                self.bounds.y_min,
                self.bounds.y_max,
                self.bounds.z_min,
                self.bounds.z_max,
            ),
            "surfaces": [
                (
                    surface.id,
                    surface.name,
                    surface.traction_scale,
                    surface.rolling_resistance,
                    surface.off_track,
                    surface.color_rgb,
                )
                for surface in self.surfaces
            ],
            "start_gate": (
                self.start_gate.name,
                resolved_vector(self.start_gate.center),
                resolved_vector(self.start_gate.normal),
                resolved_vector(self.start_gate.lateral_axis),
                resolved_vector(self.start_gate.up_axis),
                self.start_gate.half_width,
                self.start_gate.half_height,
                self.start_gate.reference_fraction,
            ),
            "checkpoints": [
                (
                    gate.name,
                    resolved_vector(gate.center),
                    resolved_vector(gate.normal),
                    resolved_vector(gate.lateral_axis),
                    resolved_vector(gate.up_axis),
                    gate.half_width,
                    gate.half_height,
                    gate.reference_fraction,
                )
                for gate in self.checkpoints
            ],
            "spawns": [
                (
                    spawn.name,
                    resolved_vector(spawn.position),
                    resolved_vector(spawn.quaternion_wxyz),
                )
                for spawn in self.spawns
            ],
        }
        object.__setattr__(self, "props", tuple(self.props))
        if self.props:
            identity["props"] = [placement.as_json() for placement in self.props]
        digest.update(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())
        for array in (
            heightfield,
            albedo,
            labels,
            self.reference_line.points,
            self.reference_line.tangents,
            self.reference_line.lateral_axes,
            self.reference_line.up_axes,
            self.reference_line.widths,
            self.reference_line.target_speeds,
        ):
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(np.ascontiguousarray(array).view(np.uint8))
        object.__setattr__(self, "content_hash", digest.hexdigest())

    @property
    def shape(self) -> tuple[int, int]:
        return self.heightfield_m.shape

    @property
    def cell_size_xy(self) -> np.ndarray:
        rows, columns = self.shape
        result = np.asarray(
            (
                (self.bounds.x_max - self.bounds.x_min) / (columns - 1),
                (self.bounds.y_max - self.bounds.y_min) / (rows - 1),
            ),
            dtype=np.float32,
        )
        result.setflags(write=False)
        return result

    @property
    def checkpoint_s(self) -> np.ndarray:
        result = np.asarray(
            [
                checkpoint.reference_fraction * self.reference_line.total_length
                for checkpoint in self.checkpoints
            ],
            dtype=np.float32,
        )
        result.setflags(write=False)
        return result

    def world_to_grid(self, xy: Any, *, clip: bool = False) -> np.ndarray:
        """Map ``[..., (x, y)]`` metres to fractional ``[..., (row, column)]``."""

        points = np.asarray(xy, dtype=np.float64)
        if points.shape == () or points.shape[-1] != 2:
            raise ValueError("xy must end in a dimension of size two")
        rows, columns = self.shape
        column = (
            (points[..., 0] - self.bounds.x_min)
            * (columns - 1)
            / (self.bounds.x_max - self.bounds.x_min)
        )
        row = (
            (points[..., 1] - self.bounds.y_min)
            * (rows - 1)
            / (self.bounds.y_max - self.bounds.y_min)
        )
        result = np.stack((row, column), axis=-1)
        if clip:
            result = np.clip(result, (0.0, 0.0), (rows - 1.0, columns - 1.0))
        return result

    def grid_to_world(self, row_column: Any) -> np.ndarray:
        """Map fractional ``[..., (row, column)]`` to world ``[..., (x, y)]``."""

        points = np.asarray(row_column, dtype=np.float64)
        if points.shape == () or points.shape[-1] != 2:
            raise ValueError("row_column must end in a dimension of size two")
        rows, columns = self.shape
        x = self.bounds.x_min + points[..., 1] * (self.bounds.x_max - self.bounds.x_min) / (
            columns - 1
        )
        y = self.bounds.y_min + points[..., 0] * (self.bounds.y_max - self.bounds.y_min) / (
            rows - 1
        )
        return np.stack((x, y), axis=-1)

    def sample_height(self, xy: Any, *, clip: bool = True) -> np.ndarray:
        """Bilinearly sample terrain height in metres."""

        coordinates = self.world_to_grid(xy, clip=clip)
        rows, columns = self.shape
        r0 = np.floor(coordinates[..., 0]).astype(np.int64)
        c0 = np.floor(coordinates[..., 1]).astype(np.int64)
        r0 = np.clip(r0, 0, rows - 1)
        c0 = np.clip(c0, 0, columns - 1)
        r1 = np.minimum(r0 + 1, rows - 1)
        c1 = np.minimum(c0 + 1, columns - 1)
        wr = coordinates[..., 0] - r0
        wc = coordinates[..., 1] - c0
        return (
            self.heightfield_m[r0, c0] * (1 - wr) * (1 - wc)
            + self.heightfield_m[r1, c0] * wr * (1 - wc)
            + self.heightfield_m[r0, c1] * (1 - wr) * wc
            + self.heightfield_m[r1, c1] * wr * wc
        )

    def sample_surface(self, xy: Any, *, outside_id: int | None = None) -> np.ndarray:
        """Nearest-neighbour surface lookup at one or more world positions."""

        coordinates = self.world_to_grid(xy, clip=True)
        row = np.rint(coordinates[..., 0]).astype(np.int64)
        column = np.rint(coordinates[..., 1]).astype(np.int64)
        result = np.asarray(self.surface_labels[row, column]).copy()
        if outside_id is not None:
            points = np.asarray(xy)
            outside = (
                (points[..., 0] < self.bounds.x_min)
                | (points[..., 0] > self.bounds.x_max)
                | (points[..., 1] < self.bounds.y_min)
                | (points[..., 1] > self.bounds.y_max)
            )
            result = np.where(outside, outside_id, result)
        return result

    def to_numpy(self) -> TrackArrays:
        """Return the stable array-only public interface without copying data."""

        checkpoint_count = len(self.checkpoints)
        bounds_xy = np.asarray(
            (
                (self.bounds.x_min, self.bounds.x_max),
                (self.bounds.y_min, self.bounds.y_max),
            ),
            dtype=np.float32,
        )
        checkpoint_centers = np.asarray(
            [checkpoint.center for checkpoint in self.checkpoints], dtype=np.float32
        ).reshape(checkpoint_count, 3)
        checkpoint_normals = np.asarray(
            [checkpoint.normal for checkpoint in self.checkpoints], dtype=np.float32
        ).reshape(checkpoint_count, 3)
        checkpoint_lateral_axes = np.asarray(
            [checkpoint.lateral_axis for checkpoint in self.checkpoints],
            dtype=np.float32,
        ).reshape(checkpoint_count, 3)
        checkpoint_up_axes = np.asarray(
            [checkpoint.up_axis for checkpoint in self.checkpoints], dtype=np.float32
        ).reshape(checkpoint_count, 3)
        checkpoint_extents = np.asarray(
            [
                (checkpoint.half_width, checkpoint.half_height)
                for checkpoint in self.checkpoints
            ],
            dtype=np.float32,
        ).reshape(checkpoint_count, 2)
        result = TrackArrays(
            heightfield_m=self.heightfield_m,
            albedo_rgb=self.albedo_rgb,
            surface_labels=self.surface_labels,
            bounds_xy=bounds_xy,
            origin_xy=self.bounds.origin_xy,
            cell_size_xy=self.cell_size_xy,
            reference_points=self.reference_line.points,
            reference_cumulative_s=self.reference_line.cumulative_s,
            reference_segment_lengths=self.reference_line.segment_lengths,
            reference_tangents=self.reference_line.tangents,
            reference_lateral_axes=self.reference_line.lateral_axes,
            reference_up_axes=self.reference_line.up_axes,
            reference_widths=self.reference_line.widths,
            target_speeds=self.reference_line.target_speeds,
            start_gate_center=np.asarray(self.start_gate.center, dtype=np.float32),
            start_gate_normal=np.asarray(self.start_gate.normal, dtype=np.float32),
            start_gate_lateral_axis=np.asarray(self.start_gate.lateral_axis, dtype=np.float32),
            start_gate_up_axis=np.asarray(self.start_gate.up_axis, dtype=np.float32),
            start_gate_half_extents=np.asarray(
                (self.start_gate.half_width, self.start_gate.half_height),
                dtype=np.float32,
            ),
            checkpoint_centers=checkpoint_centers,
            checkpoint_normals=checkpoint_normals,
            checkpoint_lateral_axes=checkpoint_lateral_axes,
            checkpoint_up_axes=checkpoint_up_axes,
            checkpoint_half_extents=checkpoint_extents,
            checkpoint_s=self.checkpoint_s,
            spawn_positions=np.asarray(
                [spawn.position for spawn in self.spawns], dtype=np.float32
            ),
            spawn_quaternions_wxyz=np.asarray(
                [spawn.quaternion_wxyz for spawn in self.spawns], dtype=np.float32
            ),
            surface_traction=np.asarray(
                [surface.traction_scale for surface in self.surfaces], dtype=np.float32
            ),
            surface_rolling_resistance=np.asarray(
                [surface.rolling_resistance for surface in self.surfaces],
                dtype=np.float32,
            ),
            surface_off_track=np.asarray(
                [surface.off_track for surface in self.surfaces], dtype=np.bool_
            ),
        )
        for value in result:
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        return result

    def to_jax(self) -> TrackArrays:
        """Return the same named fields as JAX arrays, importing JAX lazily."""

        try:
            import jax.numpy as jnp
        except ImportError as error:  # pragma: no cover - depends on optional install
            raise ImportError("TrackSpec.to_jax() requires JAX") from error
        return TrackArrays(*(jnp.asarray(value) for value in self.to_numpy()))

    def normalized_heightfield(self) -> tuple[np.ndarray, float, float]:
        """Return MuJoCo-ready values plus physical minimum and elevation span."""

        minimum = float(self.heightfield_m.min())
        maximum = float(self.heightfield_m.max())
        elevation = maximum - minimum
        if elevation <= 1e-9:
            normalized = np.zeros_like(self.heightfield_m)
            elevation = 1e-6
        else:
            normalized = (self.heightfield_m - minimum) / elevation
        normalized = np.asarray(normalized, dtype=np.float32)
        normalized.setflags(write=False)
        return normalized, minimum, elevation

    def heightfield_png_bytes(
        self,
        *,
        max_rows: int | None = None,
        max_columns: int | None = None,
    ) -> bytes:
        """Encode the physical heightfield as a deterministic 16-bit PNG.

        The vertical flip converts the lower-left grid convention to the PNG
        top-left row convention.  Optional grid limits retain both physical
        bounds and are used by MuJoCo-Warp collision proxies when a very dense
        field would exceed MuJoCo's fixed per-pair heightfield contact limit.
        This helper avoids a runtime Pillow dependency.
        """

        normalized, _, _ = self.normalized_heightfield()
        row_count = self.shape[0] if max_rows is None else min(self.shape[0], max_rows)
        column_count = self.shape[1] if max_columns is None else min(self.shape[1], max_columns)
        if row_count < 2 or column_count < 2:
            raise ValueError("heightfield PNG grid limits must be at least two")
        if (row_count, column_count) != self.shape:
            rows = np.unique(
                np.rint(np.linspace(0, self.shape[0] - 1, row_count)).astype(np.int64)
            )
            columns = np.unique(
                np.rint(np.linspace(0, self.shape[1] - 1, column_count)).astype(np.int64)
            )
            normalized = normalized[np.ix_(rows, columns)]
        pixels = np.rint(np.flipud(normalized) * 65535.0).astype(">u2", copy=False)
        return _encode_png(pixels, bit_depth=16, color_type=0)

    def albedo_png_bytes(self) -> bytes:
        """Encode generated albedo as an RGB PNG using image row convention."""

        return _encode_png(np.flipud(self.albedo_rgb), bit_depth=8, color_type=2)

    def terrain_glb_bytes(
        self,
        *,
        max_rows: int | None = None,
        max_columns: int | None = None,
    ) -> bytes:
        """Generate a compact, vertex-colored glTF binary terrain mesh.

        The mesh remains in the track's documented Z-up coordinates. The web
        viewer performs the single Z-up to Three.js transform at its scene root.
        Large source fields are deterministically decimated only for display;
        simulation always consumes the full-resolution heightfield.
        """

        max_rows, max_columns = self._browser_grid_limits(max_rows, max_columns)
        return self._vertex_colored_terrain_glb_bytes(
            colors_rgb=self.albedo_rgb,
            max_rows=max_rows,
            max_columns=max_columns,
            visual_kind="terrain",
            material_name="track_surface",
            opacity=1.0,
        )

    def _browser_grid_limits(
        self, max_rows: int | None, max_columns: int | None
    ) -> tuple[int, int]:
        """Default browser display grid: full, every Nth sample, or at most 129."""

        if bool(self.metadata.get("browser_full_resolution", False)):
            defaults = self.shape
        elif (stride := int(self.metadata.get("browser_grid_stride", 0))) > 0:
            defaults = tuple(-(-(count - 1) // stride) + 1 for count in self.shape)
        else:
            defaults = (129, 129)
        return (
            defaults[0] if max_rows is None else max_rows,
            defaults[1] if max_columns is None else max_columns,
        )

    def surface_glb_bytes(
        self,
        *,
        max_rows: int | None = None,
        max_columns: int | None = None,
    ) -> bytes:
        """Generate a categorical surface-label overlay sharing terrain geometry.

        Every display vertex receives the :class:`SurfaceMaterial` color for
        the label at the same heightfield sample.  Geometry and decimation are
        intentionally identical to :meth:`terrain_glb_bytes`; the viewer adds
        only a small render-space offset to prevent z-fighting.
        """

        max_rows, max_columns = self._browser_grid_limits(max_rows, max_columns)
        palette = np.asarray([surface.color_rgb for surface in self.surfaces], dtype=np.uint8)
        colors = palette[self.surface_labels]
        return self._vertex_colored_terrain_glb_bytes(
            colors_rgb=colors,
            max_rows=max_rows,
            max_columns=max_columns,
            visual_kind="surface_labels",
            material_name="surface_labels",
            opacity=0.58,
        )

    def _vertex_colored_terrain_glb_bytes(
        self,
        *,
        colors_rgb: np.ndarray,
        max_rows: int,
        max_columns: int,
        visual_kind: str,
        material_name: str,
        opacity: float,
    ) -> bytes:
        """Encode one vertex-colored view of the terrain display grid."""

        if max_rows < 2 or max_columns < 2:
            raise ValueError("GLB display grid limits must be at least two")
        rows = np.unique(
            np.rint(np.linspace(0, self.shape[0] - 1, min(self.shape[0], max_rows))).astype(
                np.int64
            )
        )
        columns = np.unique(
            np.rint(np.linspace(0, self.shape[1] - 1, min(self.shape[1], max_columns))).astype(
                np.int64
            )
        )
        row_grid, column_grid = np.meshgrid(rows, columns, indexing="ij")
        xy = self.grid_to_world(np.stack((row_grid.ravel(), column_grid.ravel()), axis=-1))
        z = self.heightfield_m[row_grid, column_grid].ravel()
        positions = np.ascontiguousarray(np.column_stack((xy, z)).astype("<f4", copy=False))
        colors = np.ascontiguousarray(
            colors_rgb[row_grid, column_grid].reshape(-1, 3), dtype=np.uint8
        )
        column_count = len(columns)
        top_left = (
            np.arange(len(rows) - 1, dtype=np.uint32)[:, None] * column_count
            + np.arange(column_count - 1, dtype=np.uint32)[None, :]
        )
        top_right = top_left + 1
        bottom_left = top_left + column_count
        bottom_right = bottom_left + 1
        indices = np.stack(
            (
                top_left,
                top_right,
                bottom_right,
                top_left,
                bottom_right,
                bottom_left,
            ),
            axis=-1,
        ).reshape(-1)
        if positions.shape[0] <= np.iinfo(np.uint16).max:
            indices = indices.astype("<u2")
            index_component = 5123
        else:  # pragma: no cover - default display decimation stays below this
            indices = indices.astype("<u4")
            index_component = 5125

        binary = bytearray()

        def append_buffer(value: np.ndarray) -> tuple[int, int]:
            while len(binary) % 4:
                binary.append(0)
            offset = len(binary)
            payload = value.tobytes()
            binary.extend(payload)
            return offset, len(payload)

        position_offset, position_length = append_buffer(positions)
        color_offset, color_length = append_buffer(colors)
        index_offset, index_length = append_buffer(indices)
        document = {
            "asset": {"version": "2.0", "generator": "roboracer_sim.tracks"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": f"{self.track_id}_{visual_kind}", "mesh": 0}],
            "meshes": [
                {
                    "name": f"{self.track_id}_{visual_kind}",
                    "primitives": [
                        {
                            "attributes": {"POSITION": 0, "COLOR_0": 1},
                            "indices": 2,
                            "material": 0,
                            "mode": 4,
                        }
                    ],
                }
            ],
            "materials": [
                {
                    "name": material_name,
                    "doubleSided": True,
                    **({"alphaMode": "BLEND"} if opacity < 1.0 else {}),
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, opacity],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 1.0,
                    },
                }
            ],
            "buffers": [{"byteLength": len(binary)}],
            "bufferViews": [
                {
                    "buffer": 0,
                    "byteOffset": position_offset,
                    "byteLength": position_length,
                    "target": 34962,
                },
                {
                    "buffer": 0,
                    "byteOffset": color_offset,
                    "byteLength": color_length,
                    "target": 34962,
                },
                {
                    "buffer": 0,
                    "byteOffset": index_offset,
                    "byteLength": index_length,
                    "target": 34963,
                },
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": positions.shape[0],
                    "type": "VEC3",
                    "min": positions.min(axis=0).astype(float).tolist(),
                    "max": positions.max(axis=0).astype(float).tolist(),
                },
                {
                    "bufferView": 1,
                    "componentType": 5121,
                    "normalized": True,
                    "count": colors.shape[0],
                    "type": "VEC3",
                },
                {
                    "bufferView": 2,
                    "componentType": index_component,
                    "count": indices.size,
                    "type": "SCALAR",
                    "min": [int(indices.min())],
                    "max": [int(indices.max())],
                },
            ],
            "extras": {
                "coordinateConvention": "right-handed-z-up-wxyz",
                "trackContentHash": self.content_hash,
                "visualization": visual_kind,
            },
        }
        json_bytes = json.dumps(document, separators=(",", ":")).encode()
        json_bytes += b" " * (-len(json_bytes) % 4)
        binary.extend(b"\x00" * (-len(binary) % 4))
        total_length = 12 + 8 + len(json_bytes) + 8 + len(binary)
        return (
            struct.pack("<4sII", b"glTF", 2, total_length)
            + struct.pack("<I4s", len(json_bytes), b"JSON")
            + json_bytes
            + struct.pack("<II", len(binary), 0x004E4942)
            + bytes(binary)
        )

    def mujoco_visual_obj_bytes(
        self,
        *,
        max_rows: int | None = None,
        max_columns: int | None = None,
        z_offset: float = 0.003,
    ) -> bytes:
        """Generate a textured, non-colliding terrain mesh for renderers.

        MuJoCo-Warp does not derive UV coordinates for heightfield ray hits.
        The physical hfield therefore remains the sole collision surface while
        this closely aligned mesh supplies explicit OBJ texture coordinates to
        native and Warp cameras.  A small upward offset makes the visual
        triangle the first ray hit without affecting dynamics.
        """

        full_resolution = bool(self.metadata.get("browser_full_resolution", False))
        if max_rows is None:
            max_rows = self.shape[0] if full_resolution else 129
        if max_columns is None:
            max_columns = self.shape[1] if full_resolution else 129
        if max_rows < 2 or max_columns < 2:
            raise ValueError("OBJ display grid limits must be at least two")
        if not np.isfinite(z_offset) or z_offset < 0:
            raise ValueError("z_offset must be finite and non-negative")
        rows = np.unique(
            np.rint(np.linspace(0, self.shape[0] - 1, min(self.shape[0], max_rows))).astype(
                np.int64
            )
        )
        columns = np.unique(
            np.rint(
                np.linspace(
                    0,
                    self.shape[1] - 1,
                    min(self.shape[1], max_columns),
                )
            ).astype(np.int64)
        )
        center_x, center_y = self.bounds.center_xy
        _, minimum, _ = self.normalized_heightfield()
        stream = io.StringIO()
        stream.write("# generated by roboracer_sim; Z-up metres\n")
        for row in rows:
            y = self.bounds.y_min + float(row) * (self.bounds.y_max - self.bounds.y_min) / (
                self.shape[0] - 1
            )
            for column in columns:
                x = self.bounds.x_min + float(column) * (
                    self.bounds.x_max - self.bounds.x_min
                ) / (self.shape[1] - 1)
                z = float(self.heightfield_m[row, column]) - minimum + z_offset
                stream.write(f"v {x - center_x:.9g} {y - center_y:.9g} {z:.9g}\n")
        for row in rows:
            v = float(row) / (self.shape[0] - 1)
            for column in columns:
                u = float(column) / (self.shape[1] - 1)
                stream.write(f"vt {u:.9g} {v:.9g}\n")
        column_count = len(columns)
        for row_index in range(len(rows) - 1):
            for column_index in range(column_count - 1):
                lower_left = row_index * column_count + column_index + 1
                lower_right = lower_left + 1
                upper_left = lower_left + column_count
                upper_right = upper_left + 1
                stream.write(
                    f"f {lower_left}/{lower_left} "
                    f"{lower_right}/{lower_right} {upper_right}/{upper_right}\n"
                )
                stream.write(
                    f"f {lower_left}/{lower_left} "
                    f"{upper_right}/{upper_right} {upper_left}/{upper_left}\n"
                )
        return stream.getvalue().encode("ascii")

    def browser_asset_bytes(self, name: str) -> bytes:
        """Resolve one generated browser asset declared by the manifest."""

        value = self.browser_assets.get(name)
        if value == "generated://terrain.glb":
            return self.terrain_glb_bytes()
        if value == "generated://albedo.png":
            return self.albedo_png_bytes()
        if value is None:
            raise KeyError(f"unknown browser asset {name!r}")
        if "://" in value:
            raise ValueError(f"unsupported browser asset URI {value!r}")
        return Path(value).read_bytes()

    def scene_asset_xml(
        self,
        *,
        heightfield_file: str = "track_heightfield.png",
        hfield_name: str = "track_heightfield",
        visual_mesh_file: str = "track_visual.obj",
        visual_mesh_name: str = "track_visual_mesh",
        albedo_file: str = "track_albedo.png",
        texture_name: str = "track_albedo_texture",
        material_name: str = "track_albedo_material",
        base_depth: float = 0.1,
        heightfield_shape: tuple[int, int] | None = None,
    ) -> str:
        """Return MJCF physical-heightfield and textured-render-mesh assets.

        Pair these names with :meth:`heightfield_png_bytes`,
        :meth:`albedo_png_bytes`, and :meth:`mujoco_visual_obj_bytes` in
        MuJoCo's in-memory asset dictionary.
        """

        if not np.isfinite(base_depth) or base_depth <= 0:
            raise ValueError("base_depth must be finite and positive")
        _, _, elevation = self.normalized_heightfield()
        if heightfield_shape is None:
            heightfield_shape = self.shape
        if len(heightfield_shape) != 2 or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 2
            for value in heightfield_shape
        ):
            raise ValueError("heightfield_shape must contain two integers of at least two")
        row_count, column_count = (int(value) for value in heightfield_shape)
        half_x = (self.bounds.x_max - self.bounds.x_min) * 0.5
        half_y = (self.bounds.y_max - self.bounds.y_min) * 0.5
        hfield = (
            f'<hfield name="{escape(hfield_name, quote=True)}" '
            f'file="{escape(heightfield_file, quote=True)}" '
            f'nrow="{row_count}" ncol="{column_count}" '
            f'size="{half_x:.9g} {half_y:.9g} {elevation:.9g} {base_depth:.9g}"/>'
        )
        mesh = (
            f'<mesh name="{escape(visual_mesh_name, quote=True)}" '
            f'file="{escape(visual_mesh_file, quote=True)}" inertia="shell"/>'
        )
        texture = (
            f'<texture name="{escape(texture_name, quote=True)}" type="2d" '
            f'file="{escape(albedo_file, quote=True)}"/>'
        )
        material = (
            f'<material name="{escape(material_name, quote=True)}" '
            f'texture="{escape(texture_name, quote=True)}" '
            'texrepeat="1 1" texuniform="false" reflectance="0" '
            'metallic="0" roughness="1"/>'
        )
        return hfield + mesh + texture + material

    @property
    def mujoco_geom_position(self) -> tuple[float, float, float]:
        """World translation for a MuJoCo hfield geom using this track's asset."""

        _, minimum, _ = self.normalized_heightfield()
        center_x, center_y = self.bounds.center_xy
        return (center_x, center_y, minimum)
