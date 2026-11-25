"""A planar 2-D laser scanner simulated exactly as the F1TENTH gym does.

This reproduces ``f1tenth_gym``'s ``laser_models.py`` (MIT licence, (c) 2020
Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng):

* ``ScanSimulator2D``: an occupancy map's Euclidean distance transform (metres
  to the nearest obstacle cell); each beam marches along its direction by the
  distance to the nearest obstacle until that distance falls to ``eps`` or the
  travelled range exceeds ``max_range`` (then capped at ``max_range``). Beam
  directions come from a ``theta_dis``-entry sine/cosine table over
  ``linspace(0, 2*pi, theta_dis)``, starting at ``heading - fov/2`` and stepping
  ``fov / (num_beams - 1)``; table indices are truncated, as in the gym.
  Gaussian noise ``N(0, std_dev)`` is then added to every range, unclipped.
* ``ray_cast``: in races, each beam is shortened to the nearest crossing of
  another car's footprint rectangle (``get_range`` against its four edges),
  after the noise, as ``RaceCar.update_scan`` does.

The gym's occupancy map is a PNG; here it comes from the track's terrain: a
heightfield cell is an obstacle when it rises more than ``obstacle_height``
above its lowest neighbour (walls, posts, barriers, steps the beam plane would
strike). Points off the map have nothing to hit, so a beam leaving the map
returns ``max_range`` (the gym reads an arbitrary corner cell there). The scan
originates at the scanner's mounting point on the chassis, using the car's
heading, like the gym's ``scan_pose`` with ``lidar_dist``; its 3-D position
follows the car over hills and banking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import LidarConfig

__all__ = [
    "LidarTables",
    "add_lidar_arguments",
    "lidar_config_from_args",
    "build_lidar_tables",
    "car_vertices",
    "lidar_scan",
    "obstacle_cells",
    "ray_cast_cars",
    "scan_angles",
    "vehicle_footprint",
]


def obstacle_cells(heights: np.ndarray, obstacle_height: float) -> np.ndarray:
    """Cells rising more than ``obstacle_height`` above their lowest neighbour."""

    heights = np.asarray(heights, dtype=np.float64)
    padded = np.pad(heights, 1, mode="edge")
    rows, columns = heights.shape
    lowest = np.min(
        [padded[r : r + rows, c : c + columns] for r in range(3) for c in range(3)], axis=0
    )
    return heights - lowest > obstacle_height


def scan_angles(config: LidarConfig) -> np.ndarray:
    """Beam angles relative to the heading: ``-fov/2 + i * fov / (num_beams - 1)``."""

    return -config.fov / 2.0 + np.arange(config.num_beams) * config.angle_increment


@dataclass(frozen=True)
class LidarTables:
    """Everything a scan needs, precomputed once per track (device arrays)."""

    distance: jax.Array  # (rows, columns) metres to the nearest obstacle cell
    origin_xy: jax.Array  # world xy of cell (0, 0)'s centre
    cell_xy: jax.Array  # cell size along x (columns) and y (rows)
    sines: jax.Array
    cosines: jax.Array
    max_steps: int


def build_lidar_tables(
    heights: np.ndarray,
    origin_xy: np.ndarray,
    cell_size_xy: np.ndarray,
    config: LidarConfig,
) -> LidarTables:
    """The distance transform of the terrain's obstacles and the gym's angle tables."""

    from scipy.ndimage import distance_transform_edt

    obstacles = obstacle_cells(heights, config.obstacle_height)
    cell_x, cell_y = (float(value) for value in np.asarray(cell_size_xy).reshape(2))
    if obstacles.any():
        # As the gym's get_dt: free cells hold the distance to the nearest
        # obstacle cell (sampling gives metres along each axis).
        distance = distance_transform_edt(~obstacles, sampling=(cell_y, cell_x))
    else:
        distance = np.full(obstacles.shape, 2.0 * config.max_range + 1.0)
    theta = np.linspace(0.0, 2.0 * np.pi, num=config.theta_dis)
    # Every step advances at least one cell (free cells sit a cell or more
    # from an obstacle), so this bounds the gym's uncapped while-loop.
    max_steps = int(math.ceil(config.max_range / max(min(cell_x, cell_y), 1e-6))) + 4
    return LidarTables(
        distance=jnp.asarray(distance, dtype=jnp.float32),
        origin_xy=jnp.asarray(np.asarray(origin_xy).reshape(2), dtype=jnp.float32),
        cell_xy=jnp.asarray((cell_x, cell_y), dtype=jnp.float32),
        sines=jnp.asarray(np.sin(theta), dtype=jnp.float32),
        cosines=jnp.asarray(np.cos(theta), dtype=jnp.float32),
        max_steps=max_steps,
    )


def lidar_scan(
    tables: LidarTables,
    config: LidarConfig,
    x: jax.Array,
    y: jax.Array,
    heading: jax.Array,
    key: jax.Array | None,
) -> jax.Array:
    """One scan (``num_beams`` ranges, metres) from world ``(x, y)`` facing ``heading``."""

    distance = tables.distance
    rows, columns = distance.shape
    far = jnp.float32(2.0 * config.max_range + 1.0)
    max_range = jnp.float32(config.max_range)
    eps = jnp.float32(config.eps)

    def nearest(px: jax.Array, py: jax.Array) -> jax.Array:
        # The gym's distance_transform(): the distance at the cell under (x, y).
        column = jnp.rint((px - tables.origin_xy[0]) / tables.cell_xy[0]).astype(jnp.int32)
        row = jnp.rint((py - tables.origin_xy[1]) / tables.cell_xy[1]).astype(jnp.int32)
        inside = (row >= 0) & (row < rows) & (column >= 0) & (column < columns)
        value = distance[jnp.clip(row, 0, rows - 1), jnp.clip(column, 0, columns - 1)]
        return jnp.where(inside, value, far)

    # get_scan(): the first beam's table index, wrapped into [0, theta_dis).
    theta_dis = jnp.float32(config.theta_dis)
    first = theta_dis * (heading - config.fov / 2.0) / (2.0 * jnp.pi)
    first = jnp.fmod(first, theta_dis)
    first = jnp.where(first < 0.0, first + theta_dis, first)
    increment = config.theta_dis * config.angle_increment / (2.0 * math.pi)
    index = jnp.fmod(
        first + jnp.arange(config.num_beams, dtype=jnp.float32) * increment, theta_dis
    )
    index = jnp.clip(index.astype(jnp.int32), 0, config.theta_dis - 1)
    sines, cosines = tables.sines[index], tables.cosines[index]

    def trace_ray(s: jax.Array, c: jax.Array) -> jax.Array:
        start = nearest(x, y)

        def keep_going(state: tuple) -> jax.Array:
            _, _, step, total, count = state
            return (step > eps) & (total <= max_range) & (count < tables.max_steps)

        def march(state: tuple) -> tuple:
            px, py, step, total, count = state
            px = px + step * c
            py = py + step * s
            step = nearest(px, py)
            return px, py, step, total + step, count + 1

        initial = (x, y, start, start, jnp.int32(0))
        _, _, _, total, _ = jax.lax.while_loop(keep_going, march, initial)
        return jnp.minimum(total, max_range)

    ranges = jax.vmap(trace_ray)(sines, cosines)
    if key is not None and config.std_dev > 0.0:
        ranges = ranges + config.std_dev * jax.random.normal(
            key, (config.num_beams,), dtype=jnp.float32
        )
    return ranges


def car_vertices(x: float, y: float, heading: float, length: float, width: float) -> np.ndarray:
    """Footprint corners: rear-left, rear-right, front-right, front-left (as the gym)."""

    c, s = math.cos(heading), math.sin(heading)
    local = np.array(
        [
            [-length / 2, width / 2],
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
            [length / 2, width / 2],
        ]
    )
    return np.column_stack(
        (x + local[:, 0] * c - local[:, 1] * s, y + local[:, 0] * s + local[:, 1] * c)
    )


def ray_cast_cars(
    pose: np.ndarray,
    scan: np.ndarray,
    angles: np.ndarray,
    footprints: list[np.ndarray],
) -> np.ndarray:
    """Shorten beams that meet another car's footprint first (the gym's ``ray_cast``).

    ``pose`` is the scanner's ``(x, y, heading)``; each footprint is four
    corners from :func:`car_vertices`. Ranges are the gym's ``get_range``:
    the beam's distance to each edge it crosses.
    """

    scan = np.asarray(scan, dtype=np.float64).copy()
    origin = np.asarray(pose[:2], dtype=np.float64)
    theta = float(pose[2]) + np.asarray(angles, dtype=np.float64)
    normal = np.column_stack((np.cos(theta + np.pi / 2.0), np.sin(theta + np.pi / 2.0)))
    for vertices in footprints:
        looped = np.vstack((vertices, vertices[:1]))
        for va, vb in zip(looped[:-1], looped[1:], strict=True):
            v1 = origin - va
            v2 = vb - va
            denom = normal @ v2
            with np.errstate(divide="ignore", invalid="ignore"):
                d1 = (v2[0] * v1[1] - v2[1] * v1[0]) / denom
                d2 = (normal @ v1) / denom
            crossing = (np.abs(denom) > 0.0) & (d1 >= 0.0) & (d2 >= 0.0) & (d2 <= 1.0)
            distance = np.where(crossing, d1, np.inf)
            # A beam running along the edge itself: the nearer corner.
            collinear = (np.abs(denom) == 0.0) & (
                abs(float((vb - va)[0] * (va - origin)[1] - (vb - va)[1] * (va - origin)[0]))
                < 1e-8
            )
            if np.any(collinear):
                corner = min(np.linalg.norm(va - origin), np.linalg.norm(vb - origin))
                distance = np.where(collinear, corner, distance)
            scan = np.minimum(scan, distance)
    return scan


def vehicle_footprint(model: Any, chassis_body: int) -> tuple[float, float, float, float]:
    """The car's footprint rectangle from its collision geometry, at rest.

    Returns ``(length, width, centre_x, centre_y)`` in the chassis frame: what
    the gym's ``params['length']`` and ``params['width']`` describe, measured
    from this car's own geoms (bodies other than the world).
    """

    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    origin = data.xpos[chassis_body]
    rotation = data.xmat[chassis_body].reshape(3, 3)
    corners = []
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        collides = model.geom_contype[geom] != 0 or model.geom_conaffinity[geom] != 0
        if body == 0 or not collides:
            continue
        centre, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        local = centre + signs * half
        world = data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T
        corners.append((world - origin) @ rotation)
    if not corners:
        raise ValueError("the vehicle has no collision geometry")
    points = np.vstack(corners)
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    length, width = (high - low).tolist()
    centre_x, centre_y = ((high + low) / 2.0).tolist()
    return length, width, centre_x, centre_y


def add_lidar_arguments(parser: Any) -> None:
    """``--lidar`` and its settings, for command-line tools."""

    group = parser.add_argument_group("2-D lidar (F1TENTH gym scan model)")
    group.add_argument("--lidar", action="store_true", help="simulate the 2-D lidar")
    group.add_argument(
        "--lidar-preset",
        choices=("f1tenth", "sick_tim5xx"),
        default="f1tenth",
        help="f1tenth: 1080 beams over 4.7 rad (the gym); sick_tim5xx: 270-degree view",
    )
    group.add_argument("--lidar-beams", type=int, help="number of beams (default 1080)")
    group.add_argument("--lidar-range", type=float, help="maximum range in metres (default 30)")
    group.add_argument("--lidar-noise", type=float, help="range noise std in metres (0.01)")


def lidar_config_from_args(args: Any) -> LidarConfig:
    """The lidar asked for on the command line (off unless ``--lidar``)."""

    if not getattr(args, "lidar", False):
        return LidarConfig()
    settings: dict[str, Any] = {"enabled": True, "preset": args.lidar_preset}
    for flag, name in (
        ("lidar_beams", "num_beams"),
        ("lidar_range", "max_range"),
        ("lidar_noise", "std_dev"),
    ):
        value = getattr(args, flag, None)
        if value is not None:
            settings[name] = value
    return LidarConfig(**settings)
