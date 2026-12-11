"""ZED depth images rendered by MuJoCo for replays of state policies."""

from __future__ import annotations

import base64

import numpy as np
import pytest

from roboracer_sim.replay.depth_camera import DepthCameraConfig, open_depth_camera
from roboracer_sim.replay.teleop import depth_json, frame_json


def test_config_describes_the_recording_for_the_viewer() -> None:
    manifest = DepthCameraConfig().manifest()
    assert manifest["camera"] == "zed"
    assert (manifest["width"], manifest["height"]) == (128, 72)
    assert manifest["stored_representation"] == "policy_normalized_linear"
    assert manifest["source_depth_max"] == 10.0
    with pytest.raises(ValueError):
        DepthCameraConfig(depth_min=5.0, depth_max=1.0)


def test_live_depth_is_sent_as_compact_levels() -> None:
    depth = np.array([[0.0, 0.2], [1.0, 2.0]], dtype=np.float16)
    levels = np.frombuffer(base64.b64decode(depth_json(depth)), dtype=np.uint8)
    assert levels.tolist() == [0, 51, 255, 255]
    payload = frame_json({"depth": depth, "speed": np.float32(1.5)})
    assert isinstance(payload["depth"], str)
    assert payload["speed"] == 1.5


def test_zed_sees_the_floor_ahead_and_not_the_car() -> None:
    import mujoco

    from roboracer_sim.model import load_mujoco_model
    from roboracer_sim.tracks import load_track

    model = load_mujoco_model(track=load_track("flat_debug"))
    camera = open_depth_camera(model)
    if camera is None:
        pytest.skip("no OpenGL context for offscreen rendering here")
    with camera:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        depth = camera.render(data.qpos).astype(np.float32) * camera.config.depth_max
    assert depth.shape == (72, 128) and depth.dtype == np.float32
    # Level camera 16 cm up: the bottom rows see the floor a few car lengths
    # ahead; nothing is closer than the floor (the car's own shell is hidden).
    bottom = depth[-1]
    assert np.all(bottom > 0.15)
    assert np.median(bottom) < 1.0
    # Floor distance grows towards the horizon.
    assert np.median(depth[-10]) > np.median(bottom)


def test_other_cars_appear_as_the_car_itself_not_a_box() -> None:
    import mujoco

    from roboracer_sim.model import load_mujoco_model
    from roboracer_sim.replay.depth_camera import DepthCamera
    from roboracer_sim.tracks import load_track

    model = load_mujoco_model(track=load_track("flat_debug"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    try:
        camera = DepthCamera(model, DepthCameraConfig(), others=1)
    except Exception as error:  # noqa: BLE001 - no OpenGL here
        pytest.skip(f"no OpenGL context for offscreen rendering here: {error}")
    ahead = np.array(data.qpos, dtype=np.float64)
    w, x, y, z = ahead[3:7]
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    ahead[:2] += 1.2 * np.array((np.cos(heading), np.sin(heading)))  # 1.2 m in front
    with camera:
        alone = camera.render(data.qpos).astype(np.float32) * 10.0
        with_car = camera.render(data.qpos, [ahead]).astype(np.float32) * 10.0
        # The joints matter: a steered car's front wheels turn in view.
        steered = ahead.copy()
        steered[7:] += 0.3
        turned = camera.render(data.qpos, [steered]).astype(np.float32) * 10.0
    car = with_car < alone - 0.05  # pixels the other car hides
    assert 100 < car.sum() < 0.5 * car.size
    assert np.median(with_car[car]) == pytest.approx(1.2, abs=0.5)
    rows, columns = np.nonzero(car)
    box = car[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    # A car's silhouette has gaps (between wheels, around the frame) that a
    # box would fill.
    assert box.mean() < 0.85
    assert np.any(np.abs(turned - with_car) > 0.01)


def test_windowed_terrain_renders_what_the_whole_terrain_does() -> None:
    """A big track draws only the terrain near the camera, with the same image."""

    import jax

    from roboracer_sim import EnvConfig, TrackConfig, make
    from roboracer_sim.replay import depth_camera
    from roboracer_sim.replay.depth_camera import DepthCamera

    env = make(EnvConfig(backend="mjx", track=TrackConfig(track="red_bull_ring")))
    model = env.model_mujoco
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    start = np.asarray(state.data.qpos, dtype=np.float64)
    reference = env.track_spec.reference_line
    points = np.asarray(reference.points)
    tangents = np.asarray(reference.tangents)
    poses = []
    # Along the track (the window follows) and across it (it jumps).
    for index in [*range(0, 120, 6), *np.linspace(0, len(points) - 1, 8).astype(int)]:
        qpos = start.copy()
        qpos[:3] = points[index] + (0.0, 0.0, 0.05)
        yaw = np.arctan2(tangents[index, 1], tangents[index, 0])
        qpos[3:7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        poses.append(qpos)
    try:
        windowed = DepthCamera(model, others=1)
    except Exception as error:  # noqa: BLE001 - no OpenGL here
        pytest.skip(f"no OpenGL context for offscreen rendering here: {error}")
    with windowed:
        assert windowed._terrain is not None, "a big track should be windowed"
        images = [windowed.render(qpos, [poses[0]]) for qpos in poses]
    whole_scene = depth_camera._build_scene
    depth_camera._build_scene = lambda model, **options: whole_scene(
        model, **{**options, "window": None}
    )
    try:
        with DepthCamera(model, others=1) as whole:
            assert whole._terrain is None
            expected = [whole.render(qpos, [poses[0]]) for qpos in poses]
    finally:
        depth_camera._build_scene = whole_scene
    difference = np.abs(np.asarray(images, np.float32) - np.asarray(expected, np.float32))
    # Identical but for float rounding at a quantisation step (1/2048).
    assert difference.max() <= 1.0 / 1024.0
    assert np.mean(difference > 0) < 1e-3


def test_renderer_holds_every_geom_of_a_large_scene() -> None:
    """MuJoCo silently drops geoms past the buffer: walls would vanish from depth."""

    mujoco = pytest.importorskip("mujoco")
    from roboracer_sim.replay.depth_camera import _offscreen_renderer

    boxes = "".join(
        f'<geom type="box" size="0.1 0.1 0.1" pos="{i % 120} {i // 120} 0"/>'
        for i in range(12_000)
    )
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{boxes}</worldbody></mujoco>")
    try:
        renderer = _offscreen_renderer(mujoco, model, 8, 8)
    except Exception as error:  # no GL on this machine
        pytest.skip(f"no offscreen GL: {error}")
    try:
        assert renderer.scene.maxgeom >= model.ngeom
    finally:
        renderer.close()
