"""The lidar against a direct port of the F1TENTH gym's laser model.

``_gym_*`` below is ``f1tenth_gym``'s ``laser_models.py`` (MIT licence, (c) 2020
Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng) with numba
removed: the scan simulator must agree with it beam for beam.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

from roboracer_sim.config import LidarConfig  # noqa: E402
from roboracer_sim.lidar import (  # noqa: E402
    build_lidar_tables,
    car_vertices,
    lidar_scan,
    obstacle_cells,
    ray_cast_cars,
    scan_angles,
)


# -- the gym's code (laser_models.py), unchanged but for numba ------------------
def _gym_xy_2_rc(x, y, orig_x, orig_y, orig_c, orig_s, height, width, resolution):
    x_trans = x - orig_x
    y_trans = y - orig_y
    x_rot = x_trans * orig_c + y_trans * orig_s
    y_rot = -x_trans * orig_s + y_trans * orig_c
    if x_rot < 0 or x_rot >= width * resolution or y_rot < 0 or y_rot >= height * resolution:
        c = -1
        r = -1
    else:
        c = int(x_rot / resolution)
        r = int(y_rot / resolution)
    return r, c


def _gym_trace_ray(
    x, y, theta_index, sines, cosines, eps, origin, height, width, res, dt, max_range
):
    theta_index_ = int(theta_index)
    s = sines[theta_index_]
    c = cosines[theta_index_]
    r, col = _gym_xy_2_rc(x, y, origin[0], origin[1], 1.0, 0.0, height, width, res)
    dist_to_nearest = dt[r, col]
    total_dist = dist_to_nearest
    while dist_to_nearest > eps and total_dist <= max_range:
        x += dist_to_nearest * c
        y += dist_to_nearest * s
        r, col = _gym_xy_2_rc(x, y, origin[0], origin[1], 1.0, 0.0, height, width, res)
        dist_to_nearest = dt[r, col]
        total_dist += dist_to_nearest
    if total_dist > max_range:
        total_dist = max_range
    return total_dist


def _gym_get_scan(
    pose,
    theta_dis,
    fov,
    num_beams,
    increment,
    sines,
    cosines,
    eps,
    origin,
    height,
    width,
    res,
    dt,
    max_range,
):
    scan = np.empty((num_beams,))
    theta_index = theta_dis * (pose[2] - fov / 2.0) / (2.0 * np.pi)
    theta_index = np.fmod(theta_index, theta_dis)
    while theta_index < 0:
        theta_index += theta_dis
    for i in range(num_beams):
        scan[i] = _gym_trace_ray(
            pose[0],
            pose[1],
            theta_index,
            sines,
            cosines,
            eps,
            origin,
            height,
            width,
            res,
            dt,
            max_range,
        )
        theta_index += increment
        while theta_index >= theta_dis:
            theta_index -= theta_dis
    return scan


def _gym_get_range(pose, beam_theta, va, vb):
    o = pose[0:2]
    v1 = o - va
    v2 = vb - va
    v3 = np.array([np.cos(beam_theta + np.pi / 2.0), np.sin(beam_theta + np.pi / 2.0)])
    denom = v2.dot(v3)
    distance = np.inf
    if np.fabs(denom) > 0.0:
        d1 = (v2[0] * v1[1] - v2[1] * v1[0]) / denom
        d2 = v1.dot(v3) / denom
        if d1 >= 0.0 and d2 >= 0.0 and d2 <= 1.0:
            distance = d1
    return distance


# -- a test map: a 12 x 8 m walled room with a pillar ----------------------------
RES = 0.05


def _room() -> np.ndarray:
    heights = np.zeros((160, 240))
    heights[:2, :] = heights[-2:, :] = heights[:, :2] = heights[:, -2:] = 1.0
    heights[70:90, 150:170] = 1.0  # a 1 x 1 m pillar
    return heights


def _gym_scan(heights: np.ndarray, pose, config: LidarConfig) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    free = ~obstacle_cells(heights, config.obstacle_height)
    dt = RES * distance_transform_edt(free)  # the gym's get_dt
    theta = np.linspace(0.0, 2 * np.pi, num=config.theta_dis)
    increment = config.theta_dis * (config.fov / (config.num_beams - 1)) / (2.0 * np.pi)
    # The gym's map origin is the corner of cell (0, 0); ours is its centre.
    origin = (-RES / 2, -RES / 2)
    return _gym_get_scan(
        np.asarray(pose, float),
        config.theta_dis,
        config.fov,
        config.num_beams,
        increment,
        np.sin(theta),
        np.cos(theta),
        config.eps,
        origin,
        *heights.shape,
        RES,
        dt,
        config.max_range,
    )


@pytest.mark.parametrize("pose", [(3.0, 4.0, 0.0), (9.1, 2.3, 2.4), (1.2, 6.5, -1.1)])
def test_scan_matches_the_gym_beam_for_beam(pose) -> None:
    config = LidarConfig(enabled=True, std_dev=0.0, surface_hits=False)
    heights = _room()
    tables = build_lidar_tables(heights, np.zeros(2), np.array([RES, RES]), config)
    ours = np.asarray(jax.jit(lambda x, y, h: lidar_scan(tables, config, x, y, h, None))(*pose))
    gym = _gym_scan(heights, pose, config)
    assert ours.shape == (1080,)
    close = np.abs(ours - gym) < 2e-3
    # float32 here, float64 in the gym: a beam whose table index sits within
    # rounding of an integer may pick the neighbouring 0.18-degree entry.
    assert close.mean() > 0.995, np.abs(ours - gym).max()
    assert np.all(ours <= config.max_range) and np.all(ours >= 0)


def test_known_ranges_and_noise() -> None:
    config = LidarConfig(enabled=True, std_dev=0.0)
    heights = _room()
    tables = build_lidar_tables(heights, np.zeros(2), np.array([RES, RES]), config)
    scan = np.asarray(lidar_scan(tables, config, 3.0, 4.0, 0.0, None))
    middle = config.num_beams // 2  # straight ahead (heading 0, the +x wall)
    angles = scan_angles(config)
    assert abs(angles[middle]) < config.angle_increment
    # Straight ahead is the pillar's near face: cell 150's edge at 7.5 - 0.025 m.
    assert scan[middle] == pytest.approx(7.5 - 0.025 - 3.0, abs=0.06)
    # Straight behind (beam angle pi is outside the 4.7 rad view), so check
    # the -y wall to the right: its inner face at 2 * 0.05 - 0.025 m.
    right = int(np.argmin(np.abs(angles + np.pi / 2)))
    assert scan[right] == pytest.approx(4.0 - 0.075, abs=0.06)
    noisy = LidarConfig(enabled=True, std_dev=0.01)
    a = np.asarray(lidar_scan(tables, noisy, 3.0, 4.0, 0.0, jax.random.PRNGKey(1)))
    assert 0.007 < float(np.std(a - scan)) < 0.013  # N(0, 0.01), unclipped


def test_surface_hits_put_a_straight_wall_on_its_face() -> None:
    """The gym's march stops up to a cell inside the wall; surface hits do not."""

    heights = _room()
    pose = (3.0, 4.0, 0.3)
    face = 160 * RES - 2 * RES - RES / 2  # inner face of the +y wall (rows 158-159)
    spread = {}
    for surface in (False, True):
        config = LidarConfig(enabled=True, std_dev=0.0, surface_hits=surface)
        tables = build_lidar_tables(heights, np.zeros(2), np.array([RES, RES]), config)
        scan = np.asarray(lidar_scan(tables, config, *pose, None))
        # The beams' real directions: the gym's angle table entries.
        bins = config.theta_dis
        first = np.fmod(bins * (pose[2] - config.fov / 2) / (2 * np.pi), bins) % bins
        step = bins * config.angle_increment / (2 * np.pi)
        index = np.fmod(first + np.arange(config.num_beams) * step, bins).astype(int)
        angles = np.linspace(0.0, 2 * np.pi, bins)[index]
        hit_y = pose[1] + scan * np.sin(angles)
        hit_x = pose[0] + scan * np.cos(angles)
        on_wall = (hit_y > face - 0.2) & (hit_x > 0.5) & (hit_x < 7.0)  # left of the pillar
        assert on_wall.sum() > 100
        spread[surface] = np.abs(hit_y[on_wall] - face)
    assert spread[False].max() > 0.02  # the ripple: up to a cell (5 cm) deep
    assert spread[True].max() < 1e-3  # on the face, to float precision


def test_open_ground_reads_max_range_and_presets() -> None:
    config = LidarConfig(enabled=True, std_dev=0.0, max_range=10.0)
    tables = build_lidar_tables(np.zeros((50, 50)), np.zeros(2), np.array([RES, RES]), config)
    scan = np.asarray(lidar_scan(tables, config, 1.0, 1.0, 0.3, None))
    np.testing.assert_allclose(scan, 10.0)
    assert LidarConfig().fov == 4.7 and LidarConfig().num_beams == 1080  # the gym's defaults
    assert LidarConfig(preset="sick_tim5xx").fov == pytest.approx(1.5 * math.pi)
    with pytest.raises(ValueError):
        LidarConfig(num_beams=1)


def test_other_cars_shorten_beams_like_the_gym() -> None:
    config = LidarConfig(enabled=True)
    angles = scan_angles(config)
    pose = np.array([0.0, 0.0, 0.3])
    scan = np.full(config.num_beams, 30.0)
    opponent = car_vertices(2.0, 0.8, 1.0, 0.58, 0.31)
    ours = ray_cast_cars(pose, scan, angles, [opponent])
    looped = np.vstack((opponent, opponent[:1]))
    gym = scan.copy()
    for i, angle in enumerate(angles):
        for j in range(4):
            gym[i] = min(
                gym[i], _gym_get_range(pose, pose[2] + angle, looped[j], looped[j + 1])
            )
    np.testing.assert_allclose(ours, gym)
    hit = ours < 30.0
    assert 10 < hit.sum() < 200  # the car blocks a band of beams ahead-left


def _env(lidar: LidarConfig):
    from roboracer_sim import ActionConfig, EnvConfig, EpisodeConfig, TrackConfig, make

    return make(
        EnvConfig(
            backend="mjx",
            track=TrackConfig(track="flat_debug"),
            action=ActionConfig(mode="physical"),
            episode=EpisodeConfig(duration_seconds=3600, offroad_grace_seconds=3600),
            lidar=lidar,
        )
    )


def test_the_env_scans_only_when_the_lidar_is_on() -> None:
    import jax.numpy as jnp

    off = _env(LidarConfig())
    _, state = off.reset(jax.random.PRNGKey(0))
    _, _, _, _, info = off.step(jax.random.PRNGKey(0), state, jnp.zeros(2))
    assert np.asarray(info.lidar_scan).shape == (0,)

    lidar = LidarConfig(enabled=True, in_observation=True, max_range=12.0)
    on = _env(lidar)
    observation, state = on.reset(jax.random.PRNGKey(0))
    assert observation.shape == (on.observation_size,)
    assert on.observation_size == off.observation_size + 1080
    observation, _, _, _, info = on.step(jax.random.PRNGKey(0), state, jnp.zeros(2))
    scan = np.asarray(info.lidar_scan)
    assert scan.shape == (1080,) and observation.shape == (on.observation_size,)
    # flat_debug is open ground: nothing in range, so max range plus noise.
    assert abs(float(np.median(scan)) - 12.0) < 0.02
    pose = np.asarray(info.lidar_pose)
    assert pose.shape == (4,) and np.isfinite(pose).all()


def test_in_a_race_the_car_behind_sees_the_car_ahead() -> None:
    from roboracer_sim.multi import MultiCarWorld

    # The gym's way: the leader as its footprint rectangle.
    lidar = LidarConfig(enabled=True, std_dev=0.0, surface_hits=False)
    env = _env(lidar)
    world = MultiCarWorld([env, env], lanes=[0.0, 0.0])  # one lane: car 1 right behind car 0
    world.reset()
    steps = world.step([np.zeros(2, np.float32), np.zeros(2, np.float32)])
    behind, ahead = np.asarray(steps[1].info.lidar_scan), np.asarray(steps[0].info.lidar_scan)
    middle = lidar.num_beams // 2  # straight ahead
    # The leader's footprint where it actually stands (the cars sit on a
    # curve, so it is not dead ahead): car 1's centre beam meets it where the
    # gym's get_range says.
    pose = np.asarray(steps[1].info.lidar_pose, dtype=np.float64)[:3]
    qpos = world.data.qpos[world._qpos[0]]
    w, x, y, z = qpos[3:7]
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    length, width = world._footprints[0][:2]
    corners = car_vertices(qpos[0], qpos[1], heading, length, width)
    looped = np.vstack((corners, corners[:1]))
    expected = min(_gym_get_range(pose, pose[2], looped[j], looped[j + 1]) for j in range(4))
    assert np.isfinite(expected) and 0.2 < expected < 1.5
    assert behind[middle] == pytest.approx(expected, abs=0.02)
    assert ahead[middle] == pytest.approx(lidar.max_range)  # the leader sees open track


def test_in_a_race_the_lidar_sees_the_other_car_as_the_car_itself() -> None:
    from roboracer_sim.multi import MultiCarWorld

    def blocked_by_car(surface: bool) -> tuple[np.ndarray, np.ndarray]:
        lidar = LidarConfig(enabled=True, std_dev=0.0, surface_hits=surface)
        env = _env(lidar)
        world = MultiCarWorld([env, env], lanes=[0.0, 0.0])
        world.reset()
        steps = world.step([np.zeros(2, np.float32), np.zeros(2, np.float32)])
        return np.asarray(steps[1].info.lidar_scan), np.asarray(steps[0].info.lidar_scan)

    footprint, _ = blocked_by_car(False)
    shape, leader = blocked_by_car(True)
    far = LidarConfig().max_range - 1e-3
    # flat_debug is open ground: every return here is the other car.
    assert (leader >= far).all()  # the leader sees nothing behind it in its view
    footprint_hits, shape_hits = footprint < far, shape < far
    # At the scanner's height (15 cm) the beam crosses the leader's upper body,
    # not the full rectangle: fewer beams, none nearer than the rectangle.
    assert 3 < shape_hits.sum() < footprint_hits.sum()
    assert np.all(
        shape_hits <= footprint_hits | (np.abs(np.arange(shape.size) - shape.size // 2) < 200)
    )
    assert shape[shape_hits].min() >= footprint[footprint_hits].min() - 0.02
    # Not a flat line: the returns vary with the car's outline.
    assert np.ptp(shape[shape_hits]) > 0.02
