"""Place a local-metre centerline on Earth and sample real terrain and land cover.

Circuit centerlines such as the TUMFTM racetrack-database are published in a
local metric frame without a geographic origin. This module recovers that frame
by registering the centerline against OpenStreetMap ``highway=raceway`` ways
around a user-supplied anchor, then samples SRTM 1-arc-second elevation tiles
at the aligned positions. Land cover combines OpenStreetMap polygons
(buildings, car parks, gravel, forest, ...) with the ESA WorldCover 10 m map
wherever OpenStreetMap has no polygon.

Downloads are cached under ``$XDG_CACHE_HOME/roboracer_sim/geodata`` (default
``~/.cache``). OpenStreetMap data is (c) OpenStreetMap contributors, ODbL.
SRTM elevation is public domain. ESA WorldCover is (c) ESA WorldCover project
2021, CC BY 4.0, and contains modified Copernicus Sentinel data (2021).
"""

from __future__ import annotations

import gzip
import json
import os
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EARTH_RADIUS_M = 6_371_008.8
OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
SRTM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{lat_tag}/{name}.hgt.gz"
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{name}_Map.tif"
)
_USER_AGENT = "roboracer-sim-track-import/1.0"
_SRTM_SAMPLES = 3601

LAND_COVER_CLASSES = (
    "grass",
    "forest",
    "shrub",
    "farmland",
    "paved",
    "building",
    "gravel",
    "water",
)
"""Land-cover classes returned by :class:`GeoreferencedLandCover`, by index."""
_LAND = {name: index for index, name in enumerate(LAND_COVER_CLASSES)}
# Later classes overwrite earlier ones where OpenStreetMap polygons overlap.
_OSM_DRAW_ORDER = (
    "grass",
    "farmland",
    "shrub",
    "forest",
    "water",
    "gravel",
    "paved",
    "building",
)
_WORLDCOVER_CLASSES = {
    10: "forest",
    20: "shrub",
    30: "grass",
    40: "farmland",
    50: "paved",
    60: "gravel",
    70: "gravel",
    80: "water",
    90: "water",
    95: "forest",
    100: "grass",
}


def default_cache_dir() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root) / "roboracer_sim" / "geodata"


def _download(
    url: str | tuple[str, ...],
    destination: Path,
    *,
    data: bytes | None = None,
    byte_range: tuple[int, int] | None = None,
    attempts: int = 3,
) -> Path:
    """Fetch into a cache file, retrying transient failures across mirror URLs."""

    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": _USER_AGENT}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1] - 1}"
    urls = (url,) if isinstance(url, str) else url
    payload = None
    failures = []
    for attempt in range(attempts):
        for candidate in urls:
            request = urllib.request.Request(candidate, data=data, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=180) as response:  # noqa: S310
                    payload = response.read()
                break
            except urllib.error.HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504}:
                    raise
                failures.append(f"{candidate}: HTTP {error.code}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                failures.append(f"{candidate}: {error}")
        if payload is not None:
            break
        time.sleep(5.0 * (attempt + 1))
    if payload is None:
        raise ConnectionError("download failed:\n  " + "\n  ".join(failures))
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.write_bytes(payload)
    partial.replace(destination)
    return destination


@dataclass(frozen=True, slots=True)
class LocalProjection:
    """Equirectangular east/north metres about an anchor; adequate for one circuit."""

    latitude: float
    longitude: float

    def to_local(self, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
        east = (
            EARTH_RADIUS_M
            * np.cos(np.radians(self.latitude))
            * np.radians(np.asarray(longitude) - self.longitude)
        )
        north = EARTH_RADIUS_M * np.radians(np.asarray(latitude) - self.latitude)
        return np.stack((east, north), axis=-1)

    def to_geographic(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.asarray(xy, dtype=np.float64)
        latitude = self.latitude + np.degrees(xy[..., 1] / EARTH_RADIUS_M)
        longitude = self.longitude + np.degrees(
            xy[..., 0] / (EARTH_RADIUS_M * np.cos(np.radians(self.latitude)))
        )
        return latitude, longitude


def fetch_osm_raceways(
    projection: LocalProjection,
    *,
    radius_m: float = 2000.0,
    cache_dir: Path | None = None,
) -> list[np.ndarray]:
    """Return every ``highway=raceway`` way near the anchor as local polylines."""

    ways = [
        line
        for line, _ in _overpass_ways(
            projection, '["highway"="raceway"]', "raceway", radius_m, cache_dir
        )
    ]
    if not ways:
        raise ValueError("no OpenStreetMap raceway found near the anchor")
    return ways


def _overpass_ways(
    projection: LocalProjection,
    selectors: str | tuple[str, ...],
    cache_label: str,
    radius_m: float,
    cache_dir: Path | None,
) -> list[tuple[np.ndarray, dict[str, str]]]:
    """Ways matching any selector within ``radius_m``, as local polylines and tags."""

    cache_dir = default_cache_dir() if cache_dir is None else cache_dir
    around = f"(around:{radius_m:.0f},{projection.latitude:.6f},{projection.longitude:.6f})"
    selectors = (selectors,) if isinstance(selectors, str) else selectors
    union = "".join(f"way{selector}{around};" for selector in selectors)
    query = f"[out:json][timeout:120];({union});out geom tags;"
    name = (
        f"osm_{cache_label}_{projection.latitude:.5f}_{projection.longitude:.5f}"
        f"_{radius_m:.0f}.json"
    )
    path = _download(
        OVERPASS_URLS,
        cache_dir / name,
        data=urllib.parse.urlencode({"data": query}).encode(),
    )
    try:
        elements = json.loads(path.read_text(encoding="utf-8"))["elements"]
    except (ValueError, KeyError):
        path.unlink(missing_ok=True)
        raise
    ways = []
    for element in elements:
        geometry = element.get("geometry") or []
        if len(geometry) < 2:
            continue
        latitude = np.array([node["lat"] for node in geometry])
        longitude = np.array([node["lon"] for node in geometry])
        ways.append((projection.to_local(latitude, longitude), element.get("tags", {})))
    return ways


def fetch_osm_centerline(
    projection: LocalProjection,
    *,
    name: str | None = None,
    radius_m: float = 1500.0,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """The longest closed ``highway=raceway`` way near the anchor, as local metres.

    The way's node order is kept, which is the travel direction for ways tagged
    ``oneway=yes``. ``name`` restricts the choice to ways with that exact name.
    The returned loop does not repeat its first point.
    """

    loops = [
        line
        for line, tags in _overpass_ways(
            projection, '["highway"="raceway"]', "raceway", radius_m, cache_dir
        )
        if line.shape[0] >= 4
        and np.allclose(line[0], line[-1])
        and (name is None or tags.get("name") == name)
    ]
    if not loops:
        raise ValueError("no closed OpenStreetMap raceway found near the anchor")

    def length(line: np.ndarray) -> float:
        return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())

    return max(loops, key=length)[:-1]


def _densify(polylines: list[np.ndarray], spacing: float) -> np.ndarray:
    points = []
    for line in polylines:
        for start, end in zip(line[:-1], line[1:], strict=True):
            count = max(1, int(np.linalg.norm(end - start) / spacing))
            points.append(
                start + np.linspace(0.0, 1.0, count, endpoint=False)[:, None] * (end - start)
            )
        points.append(line[-1:])
    return np.vstack(points)


@dataclass(frozen=True, slots=True)
class Alignment:
    """Rigid transform from the centerline's frame to anchor-local metres."""

    rotation: np.ndarray
    translation: np.ndarray
    median_residual_m: float
    p95_residual_m: float
    inlier_fraction: float

    def apply(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy, dtype=np.float64) @ self.rotation.T + self.translation

    @property
    def rotation_degrees(self) -> float:
        return float(np.degrees(np.arctan2(self.rotation[1, 0], self.rotation[0, 0])))


def _rotation(degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def align_centerline(
    centerline_xy: np.ndarray,
    reference_ways: list[np.ndarray],
    *,
    search_radius_m: float = 400.0,
    inlier_m: float = 8.0,
) -> Alignment:
    """Register a closed centerline to nearby mapped ways.

    Mapped circuits often contain pit lanes, alternative layouts, and kart
    tracks, so the coarse stage maximizes the number of centerline points that
    fall near any mapped way (via a distance transform) over rotation and
    translation, rather than matching centroids. Trimmed point-to-point ICP then
    refines the rigid transform using only nearby correspondences.
    """

    from scipy import ndimage
    from scipy.spatial import cKDTree

    source = np.asarray(centerline_xy, dtype=np.float64)
    cloud = _densify(reference_ways, 1.0)
    tree = cKDTree(cloud)

    cell = 4.0
    extent = float(np.linalg.norm(source - source.mean(axis=0), axis=1).max())
    lower = cloud.min(axis=0) - extent - search_radius_m
    upper = cloud.max(axis=0) + extent + search_radius_m
    columns, rows = (np.ceil((upper - lower) / cell).astype(int) + 1).tolist()
    free = np.ones((rows, columns), dtype=bool)
    occupied = np.round((cloud - lower) / cell).astype(int)
    free[occupied[:, 1], occupied[:, 0]] = False
    distance = ndimage.distance_transform_edt(free) * cell

    centred = source - source.mean(axis=0)
    subset = centred[:: max(1, centred.shape[0] // 256)]
    offsets = np.arange(-search_radius_m, search_radius_m + 1e-9, 2.0 * cell)
    grid_offsets = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    origin = cloud.mean(axis=0)
    best = (-1, 0.0, np.zeros(2))
    for degrees in np.arange(0.0, 360.0, 2.0):
        rotated = subset @ _rotation(degrees).T + origin
        for start in range(0, grid_offsets.shape[0], 512):
            shifts = grid_offsets[start : start + 512]
            index = np.round((rotated[None] + shifts[:, None] - lower) / cell).astype(int)
            index[..., 0] = np.clip(index[..., 0], 0, columns - 1)
            index[..., 1] = np.clip(index[..., 1], 0, rows - 1)
            score = (distance[index[..., 1], index[..., 0]] < inlier_m).sum(axis=1)
            k = int(score.argmax())
            if score[k] > best[0]:
                best = (int(score[k]), float(degrees), shifts[k])

    rotation = _rotation(best[1])
    translation = origin + best[2] - source.mean(axis=0) @ rotation.T
    for threshold in (2.0 * inlier_m, inlier_m, *([inlier_m / 2.0] * 8)):
        _, index = tree.query(source @ rotation.T + translation)
        residual = np.linalg.norm(source @ rotation.T + translation - cloud[index], axis=1)
        keep = residual < threshold
        if keep.sum() < 3:
            raise ValueError("centerline could not be aligned to the mapped raceways")
        a, b = source[keep], cloud[index[keep]]
        a_mean, b_mean = a.mean(axis=0), b.mean(axis=0)
        u, _, vt = np.linalg.svd((a - a_mean).T @ (b - b_mean))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1
            rotation = vt.T @ u.T
        translation = b_mean - a_mean @ rotation.T

    residual, _ = tree.query(source @ rotation.T + translation)
    return Alignment(
        rotation=rotation,
        translation=translation,
        median_residual_m=float(np.median(residual)),
        p95_residual_m=float(np.percentile(residual, 95)),
        inlier_fraction=float(np.mean(residual < inlier_m)),
    )


class SrtmElevation:
    """Bilinear SRTM 1-arc-second elevation from cached AWS Terrain Tiles."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = default_cache_dir() if cache_dir is None else cache_dir
        self._tiles: dict[tuple[int, int], np.ndarray] = {}

    def _tile(self, south: int, west: int) -> np.ndarray:
        key = (south, west)
        if key not in self._tiles:
            lat_tag = f"{'N' if south >= 0 else 'S'}{abs(south):02d}"
            name = f"{lat_tag}{'E' if west >= 0 else 'W'}{abs(west):03d}"
            path = _download(
                SRTM_URL.format(lat_tag=lat_tag, name=name),
                self._cache_dir / "srtm" / f"{name}.hgt.gz",
            )
            raw = np.frombuffer(gzip.decompress(path.read_bytes()), dtype=">i2")
            tile = raw.reshape(_SRTM_SAMPLES, _SRTM_SAMPLES).astype(np.float64)
            if np.any(tile <= -32768):
                raise ValueError(f"SRTM tile {name} contains voids")
            self._tiles[key] = tile
        return self._tiles[key]

    def sample(self, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
        latitude = np.asarray(latitude, dtype=np.float64)
        longitude = np.asarray(longitude, dtype=np.float64)
        south = np.floor(latitude).astype(int)
        west = np.floor(longitude).astype(int)
        result = np.empty(latitude.shape)
        for s, w in set(zip(south.ravel().tolist(), west.ravel().tolist(), strict=True)):
            mask = (south == s) & (west == w)
            tile = self._tile(s, w)
            # Row zero is the tile's northern edge.
            row = (s + 1 - latitude[mask]) * (_SRTM_SAMPLES - 1)
            column = (longitude[mask] - w) * (_SRTM_SAMPLES - 1)
            r0 = np.clip(np.floor(row).astype(int), 0, _SRTM_SAMPLES - 2)
            c0 = np.clip(np.floor(column).astype(int), 0, _SRTM_SAMPLES - 2)
            fr, fc = row - r0, column - c0
            result[mask] = (
                tile[r0, c0] * (1 - fr) * (1 - fc)
                + tile[r0 + 1, c0] * fr * (1 - fc)
                + tile[r0, c0 + 1] * (1 - fr) * fc
                + tile[r0 + 1, c0 + 1] * fr * fc
            )
        return result


@dataclass(frozen=True, slots=True)
class GeoreferencedTerrain:
    """Elevation in metres for points in the centerline's own source frame."""

    projection: LocalProjection
    alignment: Alignment
    elevation: SrtmElevation

    def __call__(self, source_xy: np.ndarray) -> np.ndarray:
        latitude, longitude = self.projection.to_geographic(self.alignment.apply(source_xy))
        return self.elevation.sample(latitude, longitude)

    def describe(self) -> dict[str, object]:
        return {
            "anchor_lat_lon": [self.projection.latitude, self.projection.longitude],
            "rotation_degrees": self.alignment.rotation_degrees,
            "translation_m": self.alignment.translation.tolist(),
            "median_residual_m": self.alignment.median_residual_m,
            "p95_residual_m": self.alignment.p95_residual_m,
            "inlier_fraction": self.alignment.inlier_fraction,
            "elevation_source": "SRTM 1 arc-second (AWS Terrain Tiles, public domain)",
            "alignment_source": (
                "OpenStreetMap highway=raceway (c) OpenStreetMap contributors, ODbL"
            ),
        }


IDENTITY_ALIGNMENT = Alignment(
    rotation=np.eye(2),
    translation=np.zeros(2),
    median_residual_m=0.0,
    p95_residual_m=0.0,
    inlier_fraction=1.0,
)
"""For centerlines already in anchor-local metres, such as an OSM centerline."""


def srtm_terrain_for(
    centerline_xy: np.ndarray,
    latitude: float,
    longitude: float,
    *,
    cache_dir: Path | None = None,
    already_local: bool = False,
) -> GeoreferencedTerrain:
    """Align a centerline near ``(latitude, longitude)`` and return its terrain sampler.

    ``already_local`` skips alignment for a centerline that is already in
    east/north metres about the anchor.
    """

    projection = LocalProjection(latitude, longitude)
    if already_local:
        alignment = IDENTITY_ALIGNMENT
    else:
        ways = fetch_osm_raceways(projection, cache_dir=cache_dir)
        alignment = align_centerline(centerline_xy, ways)
    return GeoreferencedTerrain(projection, alignment, SrtmElevation(cache_dir))


def _osm_land_cover(tags: dict[str, str]) -> str | None:
    """Map OpenStreetMap area tags to a land-cover class name."""

    landuse = tags.get("landuse", "")
    natural = tags.get("natural", "")
    surface = tags.get("surface", "")
    if tags.get("building", "no") != "no":
        return "building"
    if (
        tags.get("amenity") == "parking"
        or "area:highway" in tags
        or landuse in {"industrial", "commercial", "retail", "garages", "construction"}
        or surface in {"asphalt", "concrete", "paved", "paving_stones"}
    ):
        return "paved"
    if natural in {"shingle", "sand", "bare_rock", "scree"} or landuse == "quarry":
        return "gravel"
    if surface in {"gravel", "fine_gravel", "sand", "pebblestone"}:
        return "gravel"
    if natural == "water" or landuse in {"reservoir", "basin"}:
        return "water"
    if landuse == "forest" or natural == "wood":
        return "forest"
    if natural in {"scrub", "heath"}:
        return "shrub"
    if landuse in {"farmland", "orchard", "vineyard", "allotments"}:
        return "farmland"
    if (
        landuse in {"grass", "meadow", "recreation_ground", "village_green"}
        or natural == "grassland"
        or tags.get("leisure") == "park"
    ):
        return "grass"
    return None


def fetch_osm_land_cover(
    projection: LocalProjection,
    *,
    radius_m: float,
    cache_dir: Path | None = None,
) -> list[tuple[int, np.ndarray]]:
    """Closed OpenStreetMap area ways near the anchor as ``(class, polygon)`` pairs."""

    selectors = (
        '["building"]',
        '["amenity"="parking"]',
        '["landuse"]',
        '["natural"]',
        '["leisure"="park"]',
        '["area:highway"]',
        '["surface"]["area"="yes"]',
    )
    polygons = []
    for line, tags in _overpass_ways(projection, selectors, "landcover", radius_m, cache_dir):
        name = _osm_land_cover(tags)
        if name is None or line.shape[0] < 4 or not np.allclose(line[0], line[-1]):
            continue
        polygons.append((_LAND[name], line))
    return polygons


def _tiff_entries(header: bytes) -> dict[int, tuple[int, int, int]]:
    """First-IFD tags of a little-endian classic TIFF as ``tag -> (type, count, field)``."""

    if header[:4] != b"II*\x00":
        raise ValueError("expected a little-endian classic TIFF")
    offset = struct.unpack_from("<I", header, 4)[0]
    (count,) = struct.unpack_from("<H", header, offset)
    entries = {}
    for index in range(count):
        tag, kind, values, field = struct.unpack_from("<HHII", header, offset + 2 + 12 * index)
        entries[tag] = (kind, values, field)
    return entries


def _tiff_values(header: bytes, entry: tuple[int, int, int]) -> tuple[float, ...]:
    kind, count, field = entry
    code, size = {3: ("H", 2), 4: ("I", 4), 12: ("d", 8), 16: ("Q", 8)}[kind]
    if size * count <= 4:
        return struct.unpack_from(f"<{count}{code}", struct.pack("<I", field))
    if field + size * count > len(header):
        raise ValueError("TIFF tag data lies outside the fetched header")
    return struct.unpack_from(f"<{count}{code}", header, field)


class WorldCover:
    """Nearest-pixel ESA WorldCover 2021 classes via HTTP range requests.

    Each 3x3-degree WorldCover file is a tiled, deflate-compressed GeoTIFF.
    Only its header and the 1024-pixel tiles that are sampled are downloaded.
    """

    _HEADER_BYTES = 1 << 17

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = (
            default_cache_dir() if cache_dir is None else cache_dir
        ) / "worldcover"
        self._files: dict[str, dict[str, object]] = {}
        self._tiles: dict[tuple[str, int], np.ndarray] = {}

    @staticmethod
    def _name(south: int, west: int) -> str:
        return (
            f"{'N' if south >= 0 else 'S'}{abs(south):02d}"
            f"{'E' if west >= 0 else 'W'}{abs(west):03d}"
        )

    def _layout(self, name: str) -> dict[str, object]:
        if name not in self._files:
            url = WORLDCOVER_URL.format(name=name)
            path = _download(
                url, self._cache_dir / f"{name}.header", byte_range=(0, self._HEADER_BYTES)
            )
            header = path.read_bytes()
            tags = _tiff_entries(header)
            compression = _tiff_values(header, tags[259])[0]
            bits = _tiff_values(header, tags[258])[0]
            predictor = _tiff_values(header, tags[317])[0] if 317 in tags else 1
            if (compression, bits, predictor) != (8, 8, 1):
                raise ValueError(f"unsupported WorldCover TIFF layout in {name}")
            scale = _tiff_values(header, tags[33550])
            tiepoint = _tiff_values(header, tags[33922])
            self._files[name] = {
                "url": url,
                "width": int(_tiff_values(header, tags[256])[0]),
                "tile": int(_tiff_values(header, tags[322])[0]),
                "offsets": _tiff_values(header, tags[324]),
                "counts": _tiff_values(header, tags[325]),
                "origin": (tiepoint[3], tiepoint[4]),
                "pixel": (scale[0], scale[1]),
            }
        return self._files[name]

    def _tile(self, name: str, index: int) -> np.ndarray:
        key = (name, index)
        if key not in self._tiles:
            layout = self._layout(name)
            start = int(layout["offsets"][index])  # type: ignore[index]
            length = int(layout["counts"][index])  # type: ignore[index]
            path = _download(
                str(layout["url"]),
                self._cache_dir / f"{name}.tile{index}",
                byte_range=(start, start + length),
            )
            size = int(layout["tile"])  # type: ignore[arg-type]
            raw = np.frombuffer(zlib.decompress(path.read_bytes()), dtype=np.uint8)
            self._tiles[key] = raw.reshape(size, size)
        return self._tiles[key]

    def sample(self, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
        latitude = np.asarray(latitude, dtype=np.float64)
        longitude = np.asarray(longitude, dtype=np.float64)
        south = (np.floor(latitude / 3.0) * 3).astype(int)
        west = (np.floor(longitude / 3.0) * 3).astype(int)
        result = np.zeros(latitude.shape, dtype=np.uint8)
        for s, w in set(zip(south.ravel().tolist(), west.ravel().tolist(), strict=True)):
            mask = (south == s) & (west == w)
            name = self._name(s, w)
            layout = self._layout(name)
            origin_lon, origin_lat = layout["origin"]  # type: ignore[misc]
            pixel_lon, pixel_lat = layout["pixel"]  # type: ignore[misc]
            width = int(layout["width"])  # type: ignore[arg-type]
            size = int(layout["tile"])  # type: ignore[arg-type]
            row = np.clip(((origin_lat - latitude[mask]) / pixel_lat).astype(int), 0, width - 1)
            column = np.clip(
                ((longitude[mask] - origin_lon) / pixel_lon).astype(int), 0, width - 1
            )
            across = -(-width // size)
            tile_index = (row // size) * across + column // size
            values = np.empty(row.shape, dtype=np.uint8)
            for index in np.unique(tile_index).tolist():
                chosen = tile_index == index
                tile = self._tile(name, index)
                values[chosen] = tile[row[chosen] % size, column[chosen] % size]
            result[mask] = values
        return result


@dataclass(frozen=True, slots=True)
class GeoreferencedLandCover:
    """Land-cover class indices for points in the centerline's own source frame."""

    projection: LocalProjection
    alignment: Alignment
    worldcover: WorldCover
    cache_dir: Path | None = None
    resolution_m: float = 1.0

    def __call__(self, source_xy: np.ndarray) -> np.ndarray:
        from PIL import Image, ImageDraw

        local = self.alignment.apply(source_xy)
        latitude, longitude = self.projection.to_geographic(local)
        lookup = np.zeros(256, dtype=np.uint8)
        for code, name in _WORLDCOVER_CLASSES.items():
            lookup[code] = _LAND[name]
        classes = lookup[self.worldcover.sample(latitude, longitude)]

        reach = float(np.linalg.norm(local, axis=1).max())
        radius = 250.0 * np.ceil((reach + 100.0) / 250.0)
        polygons = fetch_osm_land_cover(
            self.projection, radius_m=radius, cache_dir=self.cache_dir
        )
        if not polygons:
            return classes
        lower = local.min(axis=0) - self.resolution_m
        size = np.ceil((local.max(axis=0) - lower) / self.resolution_m).astype(int) + 2
        canvas = Image.new("L", (int(size[0]), int(size[1])), 255)
        draw = ImageDraw.Draw(canvas)
        for name in _OSM_DRAW_ORDER:
            for land, polygon in polygons:
                if land == _LAND[name]:
                    pixels = (polygon - lower) / self.resolution_m
                    draw.polygon([tuple(point) for point in pixels.tolist()], fill=land)
        raster = np.asarray(canvas)
        pixel = np.floor((local - lower) / self.resolution_m).astype(int)
        mapped = raster[pixel[:, 1], pixel[:, 0]]
        return np.where(mapped == 255, classes, mapped).astype(np.uint8)


def georeference_centerline(
    centerline_xy: np.ndarray,
    latitude: float,
    longitude: float,
    *,
    cache_dir: Path | None = None,
    already_local: bool = False,
) -> tuple[GeoreferencedTerrain, GeoreferencedLandCover]:
    """Align a centerline near ``(latitude, longitude)``; return terrain and land cover."""

    terrain = srtm_terrain_for(
        centerline_xy, latitude, longitude, cache_dir=cache_dir, already_local=already_local
    )
    land_cover = GeoreferencedLandCover(
        terrain.projection, terrain.alignment, WorldCover(cache_dir), cache_dir
    )
    return terrain, land_cover


_MERCATOR_RADIUS = 6_378_137.0


@dataclass(frozen=True, slots=True)
class ImageryProvider:
    """An open aerial-orthophoto service queried in Web Mercator (EPSG:3857)."""

    name: str
    kind: str  # "xyz" tiles, "wms" GetMap, or "arcgis" ImageServer exportImage
    url: str
    native_m: float
    attribution: str
    license: str
    max_zoom: int = 19
    layers: str = ""


IMAGERY_PROVIDERS = {
    "basemap-at": ImageryProvider(
        "basemap-at",
        "xyz",
        "https://maps.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg",
        native_m=0.3,
        attribution="Datenquelle: basemap.at (orthophoto, resampled and composited)",
        license="CC BY 4.0",
        max_zoom=19,
    ),
    "wallonia": ImageryProvider(
        "wallonia",
        "wms",
        "https://geoservices.wallonie.be/arcgis/services/IMAGERIE/ORTHO_LAST/MapServer/WMSServer",
        native_m=0.25,
        attribution=(
            "Service public de Wallonie (SPW) - Orthophotos - Vues aériennes les plus récentes"
            " (resampled and composited)"
        ),
        license="CC BY 4.0",
        layers="0",
    ),
    "usgs-naip": ImageryProvider(
        "usgs-naip",
        "arcgis",
        "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage",
        native_m=0.6,
        attribution="USDA NAIP imagery via USGS The National Map",
        license="Public domain",
    ),
}


def _to_mercator(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    x = _MERCATOR_RADIUS * np.radians(longitude)
    y = _MERCATOR_RADIUS * np.log(np.tan(np.pi / 4.0 + np.radians(latitude) / 2.0))
    return np.stack((x, y), axis=-1)


def _read_image(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


@dataclass(frozen=True, slots=True)
class _Mosaic:
    pixels: np.ndarray  # [rows, columns, 3], row zero at the northern edge
    left: float  # Web Mercator x of the first column's left edge
    top: float  # Web Mercator y of the first row's top edge
    pixel: float  # Web Mercator metres per pixel

    def sample(self, mercator: np.ndarray) -> np.ndarray:
        from scipy import ndimage

        column = (mercator[:, 0] - self.left) / self.pixel - 0.5
        row = (self.top - mercator[:, 1]) / self.pixel - 0.5
        return np.stack(
            [
                ndimage.map_coordinates(
                    self.pixels[..., k], (row, column), order=1, mode="nearest"
                )
                for k in range(3)
            ],
            axis=-1,
        )


def fetch_mosaic(
    provider: ImageryProvider,
    mercator_lower: np.ndarray,
    mercator_upper: np.ndarray,
    ground_resolution_m: float,
    latitude: float,
    *,
    cache_dir: Path | None = None,
) -> _Mosaic:
    """Fetch and stitch imagery covering a Web Mercator box at about the given resolution."""

    import hashlib

    cache = (default_cache_dir() if cache_dir is None else cache_dir) / "aerial" / provider.name
    scale = 1.0 / np.cos(np.radians(latitude))  # Mercator metres per ground metre
    if provider.kind == "xyz":
        world = 2.0 * np.pi * _MERCATOR_RADIUS
        wanted = max(ground_resolution_m, provider.native_m) * scale
        zoom = int(min(provider.max_zoom, np.ceil(np.log2(world / (256.0 * wanted)))))
        pixel = world / (256.0 * 2**zoom)
        x0 = int((mercator_lower[0] + world / 2) // (256 * pixel))
        x1 = int((mercator_upper[0] + world / 2) // (256 * pixel))
        y0 = int((world / 2 - mercator_upper[1]) // (256 * pixel))
        y1 = int((world / 2 - mercator_lower[1]) // (256 * pixel))
        rows = []
        for ty in range(y0, y1 + 1):
            row = []
            for tx in range(x0, x1 + 1):
                url = provider.url.format(z=zoom, x=tx, y=ty)
                path = _download(url, cache / str(zoom) / str(ty) / f"{tx}.img")
                row.append(_read_image(path))
            rows.append(np.concatenate(row, axis=1))
        pixels = np.concatenate(rows, axis=0)
        return _Mosaic(
            pixels, x0 * 256 * pixel - world / 2, world / 2 - y0 * 256 * pixel, pixel
        )

    pixel = max(ground_resolution_m, provider.native_m) * scale
    width = int(np.ceil((mercator_upper[0] - mercator_lower[0]) / pixel))
    height = int(np.ceil((mercator_upper[1] - mercator_lower[1]) / pixel))
    block = 2048
    rows = []
    for r in range(0, height, block):
        row = []
        for c in range(0, width, block):
            w, h = min(block, width - c), min(block, height - r)
            left = mercator_lower[0] + c * pixel
            top = mercator_upper[1] - r * pixel
            box = (left, top - h * pixel, left + w * pixel, top)
            bbox = ",".join(f"{value:.3f}" for value in box)
            if provider.kind == "wms":
                query = {
                    "SERVICE": "WMS",
                    "VERSION": "1.3.0",
                    "REQUEST": "GetMap",
                    "LAYERS": provider.layers,
                    "STYLES": "",
                    "CRS": "EPSG:3857",
                    "BBOX": bbox,
                    "WIDTH": str(w),
                    "HEIGHT": str(h),
                    "FORMAT": "image/png",
                }
            else:
                query = {
                    "bbox": bbox,
                    "bboxSR": "3857",
                    "imageSR": "3857",
                    "size": f"{w},{h}",
                    "format": "jpgpng",
                    "f": "image",
                }
            url = provider.url + "?" + urllib.parse.urlencode(query)
            key = hashlib.sha1(url.encode()).hexdigest()[:20]
            image = _read_image(_download(url, cache / f"{key}.img"))
            if image.shape[:2] != (h, w):
                raise ValueError(
                    f"{provider.name} returned {image.shape[:2]}, expected {(h, w)}"
                )
            row.append(image)
        rows.append(np.concatenate(row, axis=1))
    return _Mosaic(np.concatenate(rows, axis=0), mercator_lower[0], mercator_upper[1], pixel)


@dataclass
class AerialImagery:
    """RGB aerial-photo colour in [0, 1] for points in the centerline's source frame."""

    projection: LocalProjection
    alignment: Alignment
    provider: ImageryProvider
    ground_resolution_m: float = 0.3
    cache_dir: Path | None = None

    _mosaic: _Mosaic | None = None
    _covered: tuple[np.ndarray, np.ndarray, float] | None = None

    def __call__(
        self, source_xy: np.ndarray, ground_resolution_m: float | None = None
    ) -> np.ndarray:
        """Colour at each point; the stitched mosaic is reused while it covers them."""

        if ground_resolution_m is not None:
            self.ground_resolution_m = ground_resolution_m
        latitude, longitude = self.projection.to_geographic(self.alignment.apply(source_xy))
        mercator = _to_mercator(latitude, longitude)
        lower, upper = mercator.min(axis=0), mercator.max(axis=0)
        covered = self._covered
        if (
            covered is None
            or covered[2] != self.ground_resolution_m
            or np.any(lower < covered[0])
            or np.any(upper > covered[1])
        ):
            margin = 20.0
            self._mosaic = fetch_mosaic(
                self.provider,
                lower - margin,
                upper + margin,
                self.ground_resolution_m,
                self.projection.latitude,
                cache_dir=self.cache_dir,
            )
            self._covered = (lower - margin, upper + margin, self.ground_resolution_m)
        return self._mosaic.sample(mercator)

    def describe(self) -> dict[str, object]:
        return {
            "provider": self.provider.name,
            "attribution": self.provider.attribution,
            "license": self.provider.license,
            "ground_resolution_m": self.ground_resolution_m,
        }
