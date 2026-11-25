"""Indoor scans: slow floor drift is removed, local features and walls are kept."""

from __future__ import annotations

import numpy as np

from roboracer_sim.tracks.mesh_import import FusedTerrain, MeshSection
from roboracer_sim.tracks.obj_import import floor_drift, level_floor


def _drifted_hallway() -> tuple[FusedTerrain, np.ndarray]:
    # A 20 x 4 m floor whose scan drifted 16 cm up and back down along x,
    # with a 3 cm sill at x = 5 m and a 1 m wall along y = 0.
    cell = 0.08
    rows, columns = 51, 251
    yy, xx = np.mgrid[0:rows, 0:columns]
    x = xx * cell
    drift = 0.16 * np.sin(np.pi * x / 20.0)
    heights = drift.copy()
    sill = np.abs(x - 5.0) < 0.06
    heights[sill] += 0.03
    blocked = yy < 3
    heights[blocked] += 1.0
    terrain = FusedTerrain(
        heights=heights.astype(np.float32),
        colors=np.zeros((rows, columns, 3), np.uint8),
        scanned=np.ones((rows, columns), bool),
        origin=np.zeros(2),
        cell=cell,
        blocked=blocked,
    )
    return terrain, drift


def test_levelling_flattens_drift_and_keeps_sills_and_walls() -> None:
    terrain, drift = _drifted_hallway()
    vertex = np.array([[10.0, 2.0, 0.16]])
    section = MeshSection(
        name="floor", vertices=vertex, faces=np.zeros((0, 3), int), colors=np.zeros((1, 3))
    )

    levelled, (flattened,) = level_floor(terrain, [section], floor_drift(terrain))

    open_floor = ~terrain.blocked
    sill = np.abs(np.arange(terrain.heights.shape[1]) * terrain.cell - 5.0) < 0.06
    plain = open_floor & ~sill[None, :]
    assert np.ptp(terrain.heights[plain]) > 0.15
    assert np.ptp(levelled.heights[plain]) < 0.02  # was 16 cm of drift
    sill_rise = levelled.heights[25, sill].mean() - levelled.heights[25, ~sill].mean()
    assert 0.02 < sill_rise < 0.04  # the 3 cm sill survives
    assert levelled.heights[terrain.blocked].min() > 0.9  # walls stay walls
    assert abs(float(flattened.vertices[0, 2])) < 0.02  # meshes move with the floor
