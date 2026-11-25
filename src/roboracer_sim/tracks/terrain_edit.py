"""Edit a custom map in place: erase unwanted bumps, poles, or scan debris.

Each erased circle is flattened to the floor around it, given the surface of
that floor, and repainted in the viewer texture from the surrounding colour.
The bundle's heightfield, surface labels, albedo, texture, reference heights,
and manifest hashes are rewritten together, so the map loads exactly like a
freshly imported one. Only bundles in the user track folder should be edited;
packaged maps are read-only.

Example::

    uv run python -m roboracer_sim.tracks.terrain_edit office_hall 2.5,1.0,0.4 -3,4,0.3
"""

from __future__ import annotations

import argparse
import io
import re
import tomllib
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

import numpy as np

__all__ = ["erase_terrain"]

_STEEP, _UNSCANNED = 2, 4
MAX_CIRCLES = 500


def _grid(document: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """World x (columns) and y (rows) coordinates of every heightfield cell."""

    (x0, x1), (y0, y1) = document["bounds"]["x"], document["bounds"]["y"]
    rows, columns = shape
    return np.linspace(x0, x1, columns), np.linspace(y0, y1, rows)


def _circle_mask(xs: np.ndarray, ys: np.ndarray, circles: np.ndarray) -> np.ndarray:
    xx, yy = np.meshgrid(xs, ys)
    mask = np.zeros(xx.shape, dtype=bool)
    for x, y, radius in circles:
        mask |= (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    return mask


def _ring(mask: np.ndarray, cells: int) -> np.ndarray:
    from scipy import ndimage

    return ndimage.binary_dilation(mask, iterations=max(1, cells)) & ~mask


def _inpaint(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill masked pixels from the surrounding colour (normalized blur)."""

    from scipy import ndimage

    out = image.astype(np.float64).copy()
    known = ~mask
    for sigma in (2.0, 6.0, 18.0, 54.0):
        weight = ndimage.gaussian_filter(known.astype(float), sigma)
        reach = ~known & (weight > 0.05)
        for k in range(out.shape[-1]):
            blurred = ndimage.gaussian_filter(np.where(known, out[..., k], 0.0), sigma)
            out[..., k] = np.where(reach, blurred / np.maximum(weight, 1e-9), out[..., k])
        known |= reach
    return out


def erase_terrain(bundle: str | Path, circles: Sequence[Sequence[float]]) -> int:
    """Flatten ``circles`` (``[x, y, radius]`` in metres) and return cells changed."""

    from PIL import Image
    from scipy import ndimage

    bundle = Path(bundle).expanduser()
    manifest_path = bundle / "manifest.toml"
    text = manifest_path.read_text(encoding="utf-8")
    document = tomllib.loads(text)
    circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3)
    if not 1 <= len(circles) <= MAX_CIRCLES:
        raise ValueError(f"give between 1 and {MAX_CIRCLES} circles")
    radii = circles[:, 2]
    if not np.isfinite(circles).all() or (radii <= 0).any() or (radii > 10).any():
        raise ValueError("circles need finite x, y and a radius between 0 and 10 m")
    assets = document["assets"]

    heights = np.load(bundle / assets["heightfield"]).astype(np.float32)
    # A map with friction zones keeps its labels from before them: erase
    # those, then lay the zones over the result again.
    from .friction_zones import BASE_LABELS, ZONES_FILE

    zoned = (bundle / BASE_LABELS).is_file() and (bundle / ZONES_FILE).is_file()
    labels_path = bundle / (BASE_LABELS if zoned else assets["surface_labels"])
    labels = np.load(labels_path)
    xs, ys = _grid(document, heights.shape)
    cell = float(xs[1] - xs[0])
    mask = _circle_mask(xs, ys, circles)
    if not mask.any():
        return 0

    # Each erased patch takes the floor height and surface found around it;
    # the lower part of the ring is the floor even when a wall is nearby.
    pieces, count = ndimage.label(mask, structure=np.ones((3, 3)))
    for piece in range(1, count + 1):
        inside = pieces == piece
        ring = _ring(inside, int(round(0.3 / cell)))
        around = heights[ring]
        heights[inside] = float(np.percentile(around, 30)) if around.size else 0.0
        floor_labels = labels[ring]
        floor_labels = floor_labels[(floor_labels != _STEEP) & (floor_labels != _UNSCANNED)]
        labels[inside] = np.bincount(floor_labels).argmax() if floor_labels.size else 1
    np.save(bundle / assets["heightfield"], heights)
    np.save(labels_path, labels)

    albedo_path = bundle / assets["albedo"]
    albedo = np.load(albedo_path)
    np.save(albedo_path, _inpaint(albedo, mask).astype(albedo.dtype))
    texture_name = document.get("browser", {}).get("albedo_texture")
    if texture_name:
        texture_path = bundle / texture_name
        with Image.open(texture_path) as opened:
            texture = np.asarray(opened.convert("RGB"), dtype=np.float64)
        # Texture rows run top-down (north first); the grid's run south first.
        tx = np.linspace(xs[0], xs[-1], texture.shape[1])
        ty = np.linspace(ys[-1], ys[0], texture.shape[0])
        patch = _circle_mask(tx, ty, circles)
        repainted = np.clip(_inpaint(texture, patch), 0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(repainted).save(buffer, format="PNG")
        texture_path.write_bytes(buffer.getvalue())

    # Keep the route's heights on the edited ground.
    reference_path = bundle / assets["reference_line"]
    with np.load(reference_path, allow_pickle=False) as archive:
        reference = {key: archive[key] for key in archive.files}
    points = reference["points"]
    column = np.clip(np.rint((points[:, 0] - xs[0]) / cell).astype(int), 0, len(xs) - 1)
    row = np.clip(np.rint((points[:, 1] - ys[0]) / cell).astype(int), 0, len(ys) - 1)
    on_patch = mask[row, column]
    if on_patch.any():
        points = points.copy()
        points[on_patch, 2] = heights[row[on_patch], column[on_patch]]
        reference["points"] = points
        np.savez(reference_path, **reference)

    text = re.sub(
        r"(\[bounds\][^\[]*?z = )\[[^\]]*\]",
        lambda match: f"{match.group(1)}[{float(heights.min())}, {float(heights.max())}]",
        text,
        count=1,
        flags=re.S,
    )
    files = {
        "heightfield": assets["heightfield"],
        "surface_labels": assets["surface_labels"],
        "albedo": assets["albedo"],
        "reference_line": assets["reference_line"],
    }
    if texture_name:
        files["browser.albedo_texture"] = texture_name
    for key, name in files.items():
        digest = sha256((bundle / name).read_bytes()).hexdigest()
        text = re.sub(rf'("{re.escape(key)}" = )"[0-9a-f]+"', rf'\g<1>"{digest}"', text)
    manifest_path.write_text(text, encoding="utf-8")
    if zoned:
        from .friction_zones import apply_friction_zones, load_friction_zones

        apply_friction_zones(bundle, load_friction_zones(bundle))
    return int(mask.sum())


def main(argv: Sequence[str] | None = None) -> None:
    from .loader import user_track_dir

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("map", help="custom map ID (user track folder) or bundle path")
    parser.add_argument("circles", nargs="+", help="x,y,radius in metres, map frame")
    args = parser.parse_args(argv)
    bundle = Path(args.map).expanduser()
    if not (bundle / "manifest.toml").is_file():
        bundle = user_track_dir() / args.map
    circles = [[float(value) for value in item.split(",")] for item in args.circles]
    changed = erase_terrain(bundle, circles)
    print(f"flattened {changed} cells in {bundle}")


if __name__ == "__main__":
    main()
