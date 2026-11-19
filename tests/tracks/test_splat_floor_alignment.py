"""Splat floor alignment follows the driven floor, not wall-foot layers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from roboracer_sim.tracks.obj_import import aligned_splats
from roboracer_sim.tracks.splat_import import write_ply_records

_FIELDS = (
    "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
    "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
)  # fmt: skip


def _splats(xyz: np.ndarray) -> np.ndarray:
    records = np.zeros(len(xyz), dtype=[(name, "<f4") for name in _FIELDS])
    records["x"], records["y"], records["z"] = xyz.T
    records["opacity"] = 4.0  # sigmoid ~ 0.98
    records["scale_0"] = records["scale_1"] = records["scale_2"] = np.log(0.02)
    records["rot_0"] = 1.0
    return records


def test_route_floor_wins_over_denser_wall_foot_layer(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    # A flat 10 x 4 m floor at z = 0; the route runs along y = 2.
    cell = 0.1
    heights = np.zeros((41, 101))
    terrain = SimpleNamespace(
        heights=heights,
        scanned=np.ones_like(heights, dtype=bool),
        blocked=np.zeros_like(heights, dtype=bool),
        cell=cell,
        origin=np.zeros(2),
        sample=lambda xy: np.zeros(len(xy)),
    )
    route = np.column_stack((np.linspace(0.5, 9.5, 50), np.full(50, 2.0), np.zeros(50)))
    floor = np.column_stack(
        (rng.uniform(0.5, 9.5, 300), rng.uniform(1.85, 2.15, 300), np.zeros(300))
    )
    # Many more splats 17 cm up along both sides (baseboards, wall feet).
    side = rng.uniform(0.5, 9.5, 3000)
    lateral = np.where(rng.random(3000) < 0.5, 0.6, 3.4)
    wall_foot = np.column_stack((side, lateral, np.full(3000, 0.17)))
    path = tmp_path / "capture.ply"
    write_ply_records(path, _splats(np.vstack((floor, wall_foot))))

    without_route = aligned_splats(path, terrain, "z")
    with_route = aligned_splats(path, terrain, "z", route=route)

    assert np.median(without_route.positions[:300, 2]) < -0.1  # the old bug
    assert abs(float(np.median(with_route.positions[:300, 2]))) < 0.02
