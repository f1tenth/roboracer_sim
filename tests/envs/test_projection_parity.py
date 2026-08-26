from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from roboracer_sim import EnvConfig, TrackConfig, VehicleConfig, list_tracks, load_track, make
from roboracer_sim.racing import (
    make_jax_track,
    project_reference,
    quaternion_to_matrix,
)
from roboracer_sim.tracks import project_to_reference


def _circular_index_distance(left: int, right: int, count: int) -> int:
    direct = abs(left - right)
    return min(direct, count - direct)


@pytest.mark.parametrize("track_id", list_tracks()[:3])
def test_every_builtin_spawn_globally_projects_near_its_reference(track_id: str) -> None:
    spec = load_track(track_id)
    track = make_jax_track(spec)
    count = spec.reference_line.points.shape[0]

    for spawn in spec.spawns:
        quaternion = jnp.asarray(spawn.quaternion_wxyz, dtype=jnp.float32)
        forward = quaternion_to_matrix(quaternion)[:, 0]
        jax_projection = jax.jit(
            lambda position, heading: project_reference(
                track, position, heading, None, window=24
            )
        )(jnp.asarray(spawn.position, dtype=jnp.float32), forward)
        numpy_projection = project_to_reference(
            spec.reference_line,
            spawn.position,
            previous_segment=None,
            heading=np.asarray(forward),
        )

        distance = np.linalg.norm(np.asarray(spawn.position) - np.asarray(jax_projection.point))
        assert distance < 0.15
        assert numpy_projection.distance < 0.15
        assert (
            _circular_index_distance(
                int(jax_projection.index), numpy_projection.segment_index, count
            )
            <= 1
        )
        np.testing.assert_allclose(
            jax_projection.progress,
            numpy_projection.progress_s,
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("heading_offset", (-0.35, 0.0, 0.27))
def test_jax_and_numpy_projection_match_including_heading_sign(
    heading_offset: float,
) -> None:
    spec = load_track("offroad_3d")
    track = make_jax_track(spec)
    reference = spec.reference_line
    index = 83
    start = reference.points[index]
    segment = reference.points[(index + 1) % len(reference.points)] - start
    tangent = segment / np.linalg.norm(segment)
    tangent_xy = tangent[:2] / np.linalg.norm(tangent[:2])
    left = np.asarray((-tangent_xy[1], tangent_xy[0], 0.0), dtype=np.float32)
    query = start + 0.37 * segment + 0.31 * left + np.asarray((0.0, 0.0, 0.08))
    cosine, sine = np.cos(heading_offset), np.sin(heading_offset)
    heading = np.asarray(
        (
            cosine * tangent_xy[0] - sine * tangent_xy[1],
            sine * tangent_xy[0] + cosine * tangent_xy[1],
            0.0,
        ),
        dtype=np.float32,
    )

    numpy_projection = project_to_reference(
        reference,
        query,
        previous_segment=index,
        window=2,
        heading=heading,
    )
    jax_projection = jax.jit(
        lambda position, forward: project_reference(
            track,
            position,
            forward,
            jnp.asarray(index, dtype=jnp.int32),
            window=2,
        )
    )(jnp.asarray(query), jnp.asarray(heading))

    assert int(jax_projection.index) == numpy_projection.segment_index == index
    np.testing.assert_allclose(jax_projection.point, numpy_projection.point, atol=2e-5)
    np.testing.assert_allclose(jax_projection.progress, numpy_projection.progress_s, atol=2e-5)
    np.testing.assert_allclose(
        jax_projection.lateral_error,
        numpy_projection.signed_lateral_error,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        jax_projection.vertical_error, numpy_projection.vertical_error, atol=2e-5
    )
    np.testing.assert_allclose(
        jax_projection.heading_error, numpy_projection.heading_error, atol=2e-5
    )
    if heading_offset:
        assert np.sign(float(jax_projection.heading_error)) == np.sign(heading_offset)


@pytest.mark.slow
def test_offroad_reset_keys_cover_every_spawn_and_initialize_global_projection() -> None:
    spec = load_track("offroad_3d")
    config = EnvConfig(
        track=TrackConfig(track=spec),
        vehicle=VehicleConfig(
            control_decimation=1,
            settling_steps=0,
            spawn_xy_noise=0.0,
            spawn_yaw_noise=0.0,
        ),
    )
    env = make(config)
    keys_by_spawn: dict[int, jax.Array] = {}
    for seed in range(100):
        key = jax.random.key(seed)
        spawn_key = jax.random.split(key, 3)[0]
        spawn_index = int(jax.random.randint(spawn_key, (), 0, len(spec.spawns)))
        keys_by_spawn.setdefault(spawn_index, key)
        if len(keys_by_spawn) == len(spec.spawns):
            break
    assert set(keys_by_spawn) == set(range(len(spec.spawns)))

    ordered_keys = jnp.stack([keys_by_spawn[index] for index in range(len(spec.spawns))])
    observations, states = jax.jit(jax.vmap(env.reset))(ordered_keys)
    observations.block_until_ready()

    for spawn_index, spawn in enumerate(spec.spawns):
        projection = project_to_reference(
            spec.reference_line,
            spawn.position,
            previous_segment=None,
        )
        assert (
            _circular_index_distance(
                int(states.reference_index[spawn_index]),
                projection.segment_index,
                spec.reference_line.points.shape[0],
            )
            <= 1
        )
        np.testing.assert_allclose(states.data.qpos[spawn_index, :3], spawn.position, atol=1e-5)
    assert np.isfinite(np.asarray(observations)).all()
