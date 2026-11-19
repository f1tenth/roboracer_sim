"""Lossless PLY record round trips for the photorealistic splat view."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roboracer_sim.tracks.splat_import import read_ply_records, write_ply_records


def _records(count: int) -> np.ndarray:
    names = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_rest_0",
        "opacity",
        "scale_0",
        "rot_0",
    ]
    records = np.zeros(count, dtype=[(name, "<f4") for name in names])
    for index, name in enumerate(names):
        records[name] = np.arange(count, dtype=np.float32) + 100.0 * index
    return records


def test_field_subset_round_trips_without_padding(tmp_path: Path) -> None:
    records = _records(5)
    kept = [name for name in records.dtype.names or () if name not in ("nx", "ny", "nz")]
    path = tmp_path / "subset.ply"
    write_ply_records(path, records[kept][1:4])

    loaded = read_ply_records(path)

    assert list(loaded.dtype.names or ()) == kept
    for name in kept:
        np.testing.assert_array_equal(loaded[name], records[name][1:4])
