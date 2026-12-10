"""Track registry and versioned TOML bundle loader."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .generators import GeneratedData, generate
from .model import (
    CoordinateFrame,
    GateSpec,
    ReferenceLine,
    SpawnPose,
    SurfaceMaterial,
    TrackBounds,
    TrackSpec,
)

TRACK_SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.toml"
TRACK_PATH_ENV = "ROBORACER_SIM_TRACK_DIR"
USER_TRACK_ENV = "ROBORACER_SIM_USER_TRACK_DIR"


def user_track_dir() -> Path:
    """Default folder for custom maps, searched after every configured root."""

    configured = os.environ.get(USER_TRACK_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local" / "share" / "roboracer_sim" / "tracks"


_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_BUILTIN_ROOT = Path(__file__).resolve().parent / "builtin"
_BUILTIN_ORDER = (
    "flat_debug",
    "repaired_terrain",
    "offroad_3d",
    "rock_garden",
    "rock_garden_v2",
)

# The packaged reusable vehicle is authored at these nominal dimensions.  They
# are used only to keep generated spawn poses conservatively above terrain at
# all four wheel footprints; runtime VehicleConfig remains authoritative.
# Default car footprint (``VehicleConfig``), for placing spawns on terrain.
_SPAWN_HALF_WHEELBASE_M = 0.5 * 0.325
_SPAWN_HALF_TRACK_M = 0.5 * 0.226
_SPAWN_WHEEL_RADIUS_M = 0.048
# Suspension roots above the chassis origin (``model.suspension_mount_height``).
_SPAWN_SUSPENSION_Z_M = 0.0
_SPAWN_CONTACT_MARGIN_M = 0.005


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except FileNotFoundError:
        raise FileNotFoundError(f"track manifest not found: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"invalid TOML in track manifest {path}: {error}") from error
    if int(document.get("schema_version", -1)) != TRACK_SCHEMA_VERSION:
        raise ValueError(
            f"{path} uses unsupported schema_version "
            f"{document.get('schema_version')!r}; expected {TRACK_SCHEMA_VERSION}"
        )
    track_id = document.get("id")
    if not isinstance(track_id, str) or not track_id:
        raise ValueError(f"{path} must define a non-empty string id")
    return document


def _manifest_path(source: Path) -> Path:
    source = source.expanduser().resolve()
    return source / MANIFEST_NAME if source.is_dir() else source


def _external_roots() -> tuple[Path, ...]:
    raw = os.environ.get(TRACK_PATH_ENV, "")
    roots: list[Path] = []
    for entry in raw.split(os.pathsep):
        if entry.strip():
            roots.append(Path(entry).expanduser().resolve())
    # The circuits shipped in the repository (assets/tracks) are found by ID
    # from a source checkout, so a fresh clone needs no environment setup.
    shipped = Path(__file__).resolve().parents[3] / "assets" / "tracks"
    if shipped.is_dir():
        roots.append(shipped)
    # Custom maps added with `roboracer-add-map` are found by ID with the
    # lowest priority, so explicit roots and the environment still win.
    roots.append(user_track_dir().resolve())
    return tuple(roots)


def _discover_external(
    search_paths: Iterable[str | os.PathLike[str]] = (),
) -> dict[str, Path]:
    discovered: dict[str, Path] = {}
    explicit_roots = tuple(Path(path).expanduser().resolve() for path in search_paths)
    for root in (*explicit_roots, *_external_roots()):
        if not root.exists():
            continue
        candidates: list[Path] = []
        direct = _manifest_path(root)
        if direct.is_file():
            candidates.append(direct)
        if root.is_dir():
            candidates.extend(
                child / MANIFEST_NAME
                for child in sorted(root.iterdir())
                if child.is_dir() and (child / MANIFEST_NAME).is_file()
            )
            candidates.extend(sorted(root.glob("*.toml")))
        for manifest in candidates:
            document = _read_manifest(manifest)
            track_id = str(document["id"])
            # Packaged IDs are intentionally stable and cannot be shadowed by
            # ambient environment configuration. An explicit path can still
            # load a bundle with any id.
            if track_id in _BUILTIN_ORDER:
                continue
            # Earlier search roots have higher priority. This lets an explicit
            # TrackConfig search path deterministically override an ambient env
            # root without allowing either to shadow a packaged built-in.
            discovered.setdefault(track_id, manifest)
    return discovered


def list_tracks(*, search_paths: Iterable[str | os.PathLike[str]] = ()) -> tuple[str, ...]:
    """Return deterministic built-in, explicit-search, and environment IDs."""

    return _BUILTIN_ORDER + tuple(sorted(_discover_external(search_paths)))


def _table(document: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = document.get(key, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"manifest field {key!r} must be a TOML table")
    return value


def _sequence(document: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    value = document.get(key, [])
    if not isinstance(value, list) or any(not isinstance(item, Mapping) for item in value):
        raise ValueError(f"manifest field {key!r} must be an array of TOML tables")
    return value


def _parse_bounds(document: Mapping[str, Any]) -> TrackBounds:
    table = _table(document, "bounds")

    def pair(name: str) -> tuple[float, float]:
        value = table.get(name)
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"bounds.{name} must contain [minimum, maximum]")
        return float(value[0]), float(value[1])

    x_min, x_max = pair("x")
    y_min, y_max = pair("y")
    z_min, z_max = pair("z")
    return TrackBounds(x_min, x_max, y_min, y_max, z_min, z_max)


def _parse_shape(document: Mapping[str, Any]) -> tuple[int, int]:
    value = _table(document, "grid").get("shape")
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("grid.shape must contain [rows, columns]")
    shape = int(value[0]), int(value[1])
    if min(shape) < 2:
        raise ValueError("grid.shape dimensions must be at least two")
    return shape


def _parse_surfaces(document: Mapping[str, Any]) -> tuple[SurfaceMaterial, ...]:
    surfaces = tuple(
        SurfaceMaterial(
            id=int(item["id"]),
            name=str(item["name"]),
            traction_scale=float(item["traction_scale"]),
            rolling_resistance=float(item["rolling_resistance"]),
            off_track=bool(item["off_track"]),
            color_rgb=tuple(item["color_rgb"]),  # type: ignore[arg-type]
        )
        for item in _sequence(document, "surfaces")
    )
    if not surfaces:
        raise ValueError("manifest must define at least one [[surfaces]] entry")
    return surfaces


def _resolve_asset(bundle_dir: Path, value: Any, allowed_root: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("asset path must be a non-empty string")
    path = (bundle_dir / value).resolve()
    try:
        path.relative_to(allowed_root.resolve())
    except ValueError as error:
        raise ValueError(f"asset path escapes its bundle root: {value}") from error
    if not path.is_file():
        raise FileNotFoundError(f"track asset not found: {path}")
    return path


def _load_array(path: Path, *, image_grid: bool = False) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".csv":
        return np.loadtxt(path, delimiter=",")
    if suffix in {".png", ".jpg", ".jpeg"}:
        try:
            from PIL import Image
        except ImportError as error:  # pragma: no cover - depends on optional input
            raise ImportError("loading image track assets requires Pillow") from error
        with Image.open(path) as image:
            result = np.asarray(image)
        # Track grids use row zero at y_min, while image files use row zero at
        # the top. Reference-line tables are not grids and must not be flipped.
        return np.flipud(result) if image_grid else result
    raise ValueError(f"unsupported track array format: {path.suffix}")


def _load_asset_data(
    document: Mapping[str, Any], bundle_dir: Path, allowed_root: Path
) -> tuple[GeneratedData, dict[str, Path]]:
    assets = _table(document, "assets")
    required = ("heightfield", "albedo", "surface_labels", "reference_line")
    missing = [key for key in required if key not in assets]
    if missing:
        raise ValueError(f"assets table is missing: {', '.join(missing)}")
    paths = {key: _resolve_asset(bundle_dir, assets[key], allowed_root) for key in required}
    heightfield = _load_array(paths["heightfield"], image_grid=True)
    height_scale = float(assets.get("height_scale", 1.0))
    height_offset = float(assets.get("height_offset", 0.0))
    if np.issubdtype(heightfield.dtype, np.integer):
        maximum = float(np.iinfo(heightfield.dtype).max)
        heightfield = heightfield.astype(np.float32) / maximum
    heightfield = np.asarray(heightfield, dtype=np.float32) * height_scale + height_offset
    if heightfield.ndim == 3:
        heightfield = heightfield[..., 0]
    albedo = _load_array(paths["albedo"], image_grid=True)
    if albedo.ndim == 2:
        albedo = np.repeat(albedo[..., None], 3, axis=-1)
    if albedo.shape[-1] == 4:
        albedo = albedo[..., :3]
    labels = _load_array(paths["surface_labels"], image_grid=True)
    if labels.ndim == 3:
        labels = labels[..., 0]

    reference_path = paths["reference_line"]
    if reference_path.suffix.lower() == ".npz":
        with np.load(reference_path, allow_pickle=False) as archive:
            try:
                points = archive["points"]
                widths = archive["widths"]
                target_speeds = archive["target_speeds"]
            except KeyError as error:
                raise ValueError(
                    "reference NPZ must contain points, widths, and target_speeds"
                ) from error
    else:
        reference = _load_array(reference_path)
        if reference.ndim != 2 or reference.shape[1] != 6:
            raise ValueError(
                "reference NPY/CSV must have columns x,y,z,left_width,right_width,target_speed"
            )
        points, widths, target_speeds = (
            reference[:, :3],
            reference[:, 3:5],
            reference[:, 5],
        )
    return (
        GeneratedData(heightfield, albedo, labels, points, widths, target_speeds),
        paths,
    )


def _sample_reference(
    reference: ReferenceLine, fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    if not 0 <= fraction < 1:
        raise ValueError("reference fraction must be in [0, 1)")
    distance = fraction * reference.total_length
    index = int(np.searchsorted(reference.cumulative_s, distance, side="right") - 1)
    index = max(0, min(index, reference.points.shape[0] - 1))
    local = (distance - float(reference.cumulative_s[index])) / float(
        reference.segment_lengths[index]
    )
    start = reference.points[index].astype(np.float64)
    end = reference.points[(index + 1) % reference.points.shape[0]].astype(np.float64)
    point = start + local * (end - start)
    return (
        point,
        reference.tangents[index].astype(np.float64),
        reference.lateral_axes[index].astype(np.float64),
        reference.up_axes[index].astype(np.float64),
        index,
    )


def _world_to_grid(
    points_xy: np.ndarray,
    bounds: TrackBounds,
    shape: tuple[int, int],
) -> np.ndarray:
    rows, columns = shape
    column = (points_xy[..., 0] - bounds.x_min) * (columns - 1) / (bounds.x_max - bounds.x_min)
    row = (points_xy[..., 1] - bounds.y_min) * (rows - 1) / (bounds.y_max - bounds.y_min)
    return np.stack((row, column), axis=-1)


def _bilinear_grid_sample(grid: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Sample an ``(R,C,...)`` lower-left grid at fractional row/column."""

    rows, columns = grid.shape[:2]
    clipped = np.clip(coordinates, (0.0, 0.0), (rows - 1.0, columns - 1.0))
    r0 = np.floor(clipped[..., 0]).astype(np.int64)
    c0 = np.floor(clipped[..., 1]).astype(np.int64)
    r1 = np.minimum(r0 + 1, rows - 1)
    c1 = np.minimum(c0 + 1, columns - 1)
    wr = clipped[..., 0] - r0
    wc = clipped[..., 1] - c0
    while wr.ndim < grid.ndim - 2 + coordinates.ndim - 1:
        wr = wr[..., None]
        wc = wc[..., None]
    return (
        grid[r0, c0] * (1.0 - wr) * (1.0 - wc)
        + grid[r1, c0] * wr * (1.0 - wc)
        + grid[r0, c1] * (1.0 - wr) * wc
        + grid[r1, c1] * wr * wc
    )


def _reference_surface_normals(
    heightfield_m: np.ndarray,
    bounds: TrackBounds,
    reference_points: np.ndarray,
) -> np.ndarray:
    """Sample circularly smoothed heightfield normals along a reference."""

    rows, columns = heightfield_m.shape
    dx = (bounds.x_max - bounds.x_min) / (columns - 1)
    dy = (bounds.y_max - bounds.y_min) / (rows - 1)
    edge_order = 2 if min(rows, columns) >= 3 else 1
    dz_dy, dz_dx = np.gradient(
        np.asarray(heightfield_m, dtype=np.float64), dy, dx, edge_order=edge_order
    )
    grid_normals = np.stack((-dz_dx, -dz_dy, np.ones_like(dz_dx)), axis=-1)
    grid_normals /= np.linalg.norm(grid_normals, axis=-1, keepdims=True)
    coordinates = _world_to_grid(
        np.asarray(reference_points[:, :2], dtype=np.float64),
        bounds,
        heightfield_m.shape,
    )
    normals = np.asarray(_bilinear_grid_sample(grid_normals, coordinates), dtype=np.float64)
    # A short, periodic binomial filter removes pixel-scale scan noise without
    # treating the closing reference seam as an endpoint.
    for _ in range(3):
        normals = (
            np.roll(normals, 1, axis=0) + 2.0 * normals + np.roll(normals, -1, axis=0)
        ) * 0.25
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals.astype(np.float32)


def _rotation_matrix_to_quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation to a normalized wxyz quaternion."""

    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion = np.asarray(
            (
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            )
        )
    else:
        diagonal = int(np.argmax(np.diag(matrix)))
        if diagonal == 0:
            scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
            quaternion = np.asarray(
                (
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                )
            )
        elif diagonal == 1:
            scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
            quaternion = np.asarray(
                (
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                )
            )
        else:
            scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
            quaternion = np.asarray(
                (
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                )
            )
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    return quaternion


def _parse_gate(
    item: Mapping[str, Any],
    reference: ReferenceLine,
    heightfield_m: np.ndarray,
    bounds: TrackBounds,
    *,
    default_name: str,
) -> GateSpec:
    name = str(item.get("name", default_name))
    fraction = float(item.get("reference_fraction", 0.0))
    point, tangent, lateral, up, index = _sample_reference(reference, fraction)
    half_height = float(item.get("half_height", 1.0))
    center_value = item.get("center")
    normal_value = item.get("normal")
    terrain_anchored = item.get("terrain_anchored", False)
    if not isinstance(terrain_anchored, bool):
        raise ValueError("gate terrain_anchored must be a boolean")
    if center_value is None:
        if terrain_anchored:
            # Some generated references intentionally omit obstacle-scale
            # relief so Frenet headings stay smooth.  An opted-in finite gate
            # still begins at the exact physical heightfield, preventing a low
            # rut from letting the vehicle pass underneath the checkpoint.
            physical_point = np.asarray(point, dtype=np.float64).copy()
            physical_point[2] = float(
                _bilinear_grid_sample(
                    heightfield_m,
                    _world_to_grid(physical_point[None, :2], bounds, heightfield_m.shape),
                )[0]
            )
            center = physical_point + half_height * up
        else:
            center = point + half_height * up
    else:
        center = np.asarray(center_value, dtype=np.float64)
    if normal_value is None:
        normal = tangent
    else:
        normal = np.asarray(normal_value, dtype=np.float64)
    half_width = float(item.get("half_width", np.max(reference.widths[index])))
    return GateSpec(
        name=name,
        center=tuple(center),
        normal=tuple(normal),
        half_width=half_width,
        half_height=half_height,
        reference_fraction=fraction,
        lateral_axis=tuple(item.get("lateral_axis", lateral)),
        up_axis=tuple(item.get("up_axis", up)),
    )


def _parse_spawn(
    item: Mapping[str, Any],
    reference: ReferenceLine,
    heightfield_m: np.ndarray,
    bounds: TrackBounds,
) -> SpawnPose:
    name = str(item.get("name", "default"))
    fraction = float(item.get("reference_fraction", 0.01))
    point, tangent, left, up, _ = _sample_reference(reference, fraction)
    if "position" in item:
        position = np.asarray(item["position"], dtype=np.float64)
    else:
        clearance = float(item.get("clearance", 0.42))
        base = point + float(item.get("lateral_offset", 0.0)) * left
        # ``clearance`` remains a vertical terrain clearance for manifest
        # compatibility.  Orientation and footprint offsets use the road
        # frame; only the final conservative lift is world-Z so it cannot move
        # the requested x/y spawn on a banked surface.
        position = base + np.asarray((0.0, 0.0, clearance), dtype=np.float64)

        wheel_offsets = np.asarray(
            (
                (_SPAWN_HALF_WHEELBASE_M, _SPAWN_HALF_TRACK_M),
                (_SPAWN_HALF_WHEELBASE_M, -_SPAWN_HALF_TRACK_M),
                (-_SPAWN_HALF_WHEELBASE_M, _SPAWN_HALF_TRACK_M),
                (-_SPAWN_HALF_WHEELBASE_M, -_SPAWN_HALF_TRACK_M),
            ),
            dtype=np.float64,
        )
        footprint = (
            position
            + wheel_offsets[:, :1] * tangent
            + wheel_offsets[:, 1:] * left
            + (_SPAWN_SUSPENSION_Z_M - _SPAWN_WHEEL_RADIUS_M) * up
        )
        terrain_z = _bilinear_grid_sample(
            heightfield_m,
            _world_to_grid(footprint[:, :2], bounds, heightfield_m.shape),
        )
        deficits = np.asarray(terrain_z) + _SPAWN_CONTACT_MARGIN_M - footprint[:, 2]
        # Shift both upward (to avoid penetration) and downward (to avoid a
        # settling drop) until the highest terrain sample sits at the desired
        # tire-bottom margin.  The other three wheels remain conservatively
        # above their local samples.
        position = position + np.asarray((0.0, 0.0, float(np.max(deficits))), dtype=np.float64)
    if "quaternion_wxyz" in item:
        quaternion = np.asarray(item["quaternion_wxyz"], dtype=np.float64)
    else:
        quaternion = _rotation_matrix_to_quaternion_wxyz(np.column_stack((tangent, left, up)))
    return SpawnPose(name, tuple(position), tuple(quaternion))


def _hash_array(value: np.ndarray) -> str:
    digest = sha256()
    array = np.ascontiguousarray(value)
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _load_from_manifest(manifest: Path, *, trusted_builtin: bool) -> TrackSpec:
    document = _read_manifest(manifest)
    bundle_dir = manifest.parent.resolve()
    allowed_root = _PACKAGE_ROOT if trusted_builtin else bundle_dir
    bounds = _parse_bounds(document)
    shape = _parse_shape(document)
    surfaces = _parse_surfaces(document)
    coordinate = CoordinateFrame(**dict(_table(document, "coordinate")))
    generator_config = _table(document, "generator")
    source_assets: dict[str, Path] = {}
    generator_kind = str(generator_config.get("kind", ""))
    if generator_config and generator_kind != "assets":
        data = generate(
            generator_config,
            _table(document, "reference"),
            bounds,
            shape,
            [surface.color_rgb for surface in surfaces],
            bundle_dir=bundle_dir,
            allowed_root=allowed_root,
        )
    else:
        data, source_assets = _load_asset_data(document, bundle_dir, allowed_root)
    if data.heightfield_m.shape != shape:
        raise ValueError(
            f"grid.shape {shape} does not match heightfield {data.heightfield_m.shape}"
        )
    surface_normals = _reference_surface_normals(
        np.asarray(data.heightfield_m), bounds, np.asarray(data.reference_points)
    )
    reference = ReferenceLine(
        data.reference_points,
        data.reference_widths,
        data.target_speeds,
        surface_normals=surface_normals,
    )
    heightfield_m = np.asarray(data.heightfield_m)
    start_gate = _parse_gate(
        _table(document, "start_gate"),
        reference,
        heightfield_m,
        bounds,
        default_name="start",
    )
    if start_gate.reference_fraction != 0.0:
        raise ValueError("start_gate.reference_fraction must be zero")
    checkpoints = tuple(
        _parse_gate(
            item,
            reference,
            heightfield_m,
            bounds,
            default_name=f"checkpoint_{index + 1}",
        )
        for index, item in enumerate(_sequence(document, "checkpoints"))
    )
    spawns = tuple(
        _parse_spawn(item, reference, np.asarray(data.heightfield_m), bounds)
        for item in _sequence(document, "spawns")
    )

    browser_assets: dict[str, str] = {}
    browser_table = _table(document, "browser")
    for key, raw_value in browser_table.items():
        value = str(raw_value)
        if "://" in value:
            browser_assets[key] = value
        else:
            path = _resolve_asset(bundle_dir, value, allowed_root)
            browser_assets[key] = str(path)
            source_assets[f"browser.{key}"] = path

    hashes = {
        "manifest": sha256(manifest.read_bytes()).hexdigest(),
        "heightfield_m": _hash_array(np.asarray(data.heightfield_m)),
        "albedo_rgb": _hash_array(np.asarray(data.albedo_rgb)),
        "surface_labels": _hash_array(np.asarray(data.surface_labels)),
        "reference_line": _hash_array(
            np.column_stack((data.reference_points, data.reference_widths, data.target_speeds))
        ),
        "reference_frames": _hash_array(
            np.column_stack((reference.tangents, reference.lateral_axes, reference.up_axes))
        ),
    }
    hashes.update(
        (name, sha256(path.read_bytes()).hexdigest()) for name, path in source_assets.items()
    )
    spec = TrackSpec(
        schema_version=TRACK_SCHEMA_VERSION,
        track_id=str(document["id"]),
        version=str(document.get("version", "")),
        display_name=str(document.get("display_name", "")),
        coordinate_frame=coordinate,
        bounds=bounds,
        heightfield_m=data.heightfield_m,
        albedo_rgb=data.albedo_rgb,
        surface_labels=data.surface_labels,
        reference_line=reference,
        start_gate=start_gate,
        checkpoints=checkpoints,
        spawns=spawns,
        surfaces=surfaces,
        source_path=manifest,
        browser_assets=browser_assets,
        asset_hashes=hashes,
        metadata={
            "description": str(document.get("description", "")),
            "license": str(document.get("license", "")),
            "tags": tuple(str(tag) for tag in document.get("tags", [])),
            "generator": str(generator_config.get("kind", "assets")),
            "browser_full_resolution": bool(
                generator_config.get("browser_full_resolution", False)
            ),
            "browser_grid_stride": int(generator_config.get("browser_grid_stride", 0)),
        },
    )
    for name, value in browser_assets.items():
        if value.startswith("generated://"):
            hashes[f"browser.{name}"] = sha256(spec.browser_asset_bytes(name)).hexdigest()
    declared_hashes = _table(document, "hashes")
    for key, expected in declared_hashes.items():
        actual = hashes.get(str(key))
        if actual is None:
            raise ValueError(f"manifest declares a hash for unknown asset {key!r}")
        if actual.lower() != str(expected).lower():
            raise ValueError(f"asset hash mismatch for {key!r}")
    return replace(spec, asset_hashes=hashes)


@lru_cache(maxsize=len(_BUILTIN_ORDER))
def _load_builtin(track_id: str) -> TrackSpec:
    if track_id not in _BUILTIN_ORDER:
        raise KeyError(track_id)
    manifest = _BUILTIN_ROOT / track_id / MANIFEST_NAME
    result = _load_from_manifest(manifest, trusted_builtin=True)
    if result.track_id != track_id:
        raise ValueError(
            f"built-in directory {track_id!r} contains track id {result.track_id!r}"
        )
    return result


def with_checkpoints(track: TrackSpec, fractions: Iterable[float]) -> TrackSpec:
    """A copy of ``track`` whose checkpoints sit at new lap ``fractions``.

    Fractions are positions along the reference line in ``(0, 1)``, such as
    checkpoints edited in the viewer. Gates keep the track's gate size.
    """

    values = sorted({round(float(value), 6) for value in fractions})
    if not values or any(not 0.0 < value < 1.0 for value in values):
        raise ValueError("checkpoint fractions must lie strictly between 0 and 1")
    template = track.checkpoints[0] if track.checkpoints else track.start_gate
    gates = tuple(
        _parse_gate(
            {
                "name": f"sector_{index}",
                "reference_fraction": value,
                "half_width": template.half_width,
                "half_height": template.half_height,
            },
            track.reference_line,
            np.asarray(track.heightfield_m),
            track.bounds,
            default_name=f"sector_{index}",
        )
        for index, value in enumerate(values, start=1)
    )
    return replace(track, checkpoints=gates)


def load_track(
    source: str | os.PathLike[str] | TrackSpec,
    *,
    search_paths: Iterable[str | os.PathLike[str]] = (),
    props: bool = True,
) -> TrackSpec:
    """Load a built-in ID, environment ID, explicit bundle, or existing spec.

    ``ROBORACER_SIM_TRACK_DIR`` accepts multiple roots separated by
    ``os.pathsep``. Each root may itself be a bundle, contain bundle
    subdirectories, or contain standalone TOML manifests.

    With ``props`` (the default), the trackside props saved for the map (see
    :mod:`roboracer_sim.props`) come with it: solid in the physics, seen by the
    lidar. A ``TrackSpec`` passed in is returned unchanged.
    """

    if isinstance(source, TrackSpec):
        return source
    track = _load_track_source(source, search_paths)
    if not props:
        return track
    from ..props.placements import load_placements

    placements = load_placements(track.track_id)
    return replace(track, props=placements) if placements else track


def _load_track_source(
    source: str | os.PathLike[str], search_paths: Iterable[str | os.PathLike[str]]
) -> TrackSpec:
    if isinstance(source, os.PathLike):
        return _load_from_manifest(_manifest_path(Path(source)), trusted_builtin=False)
    if not isinstance(source, str) or not source:
        raise TypeError("track source must be a non-empty ID, path, or TrackSpec")
    candidate = Path(source).expanduser()
    if candidate.exists():
        return _load_from_manifest(_manifest_path(candidate), trusted_builtin=False)
    if source in _BUILTIN_ORDER:
        return _load_builtin(source)
    external = _discover_external(search_paths)
    if source in external:
        return _load_from_manifest(external[source], trusted_builtin=False)
    has_path_separator = any(
        separator in source for separator in (os.sep, os.altsep) if separator
    )
    if has_path_separator or source.endswith(".toml"):
        raise FileNotFoundError(f"track bundle not found: {source}")
    available = ", ".join(list_tracks(search_paths=search_paths))
    raise KeyError(f"unknown track {source!r}; available tracks: {available}")
