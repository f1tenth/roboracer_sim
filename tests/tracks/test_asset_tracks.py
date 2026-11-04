"""The real-world track bundles shipped in assets/tracks stay loadable."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.tracks import load_track

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "tracks"
EXPECTED = {
    # id: (approximate lap length in metres, tags that must be present)
    "red_bull_ring": (431.7, {"elevation"}),
    "spa_francorchamps": (700.3, {"elevation"}),
    "bristol_motor_speedway": (84.5, {"banked"}),
}


@pytest.mark.parametrize("track_id", sorted(EXPECTED))
def test_shipped_bundle_loads_with_verified_hashes(track_id: str) -> None:
    bundle = ASSETS / track_id
    track = load_track(bundle)  # verifies every declared SHA-256
    length, tags = EXPECTED[track_id]
    assert track.track_id == track_id
    assert track.reference_line.total_length == pytest.approx(length, rel=0.01)
    assert tags <= set(track.metadata["tags"])
    assert track.metadata["license"]
    # The photo texture is finer than the physics grid; the mesh is generated.
    assert "albedo_texture" in track.browser_assets
    assert "terrain_glb" not in track.browser_assets
    from PIL import Image

    with Image.open(bundle / "albedo.png") as texture:
        assert max(texture.size) > max(track.shape)
    assert np.isfinite(track.heightfield_m).all()


def test_shipped_bundles_are_documented() -> None:
    readme = (ASSETS / "README.md").read_text(encoding="utf-8")
    for track_id in EXPECTED:
        assert f"`{track_id}/`" in readme
    assert (ASSETS / "licenses" / "LGPL-3.0.txt").is_file()
