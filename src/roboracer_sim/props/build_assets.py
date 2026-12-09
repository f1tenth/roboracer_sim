"""Generate the trackside prop meshes (``props/assets/<id>.glb``) from code.

Every prop is a single low-poly mesh with per-vertex colours and flat-shaded
faces, so the viewer draws each one in one call with one shared material.
RoboRacer branding (the single-line wordmark from roboracer.ai, its cyan to
magenta mark) and the timing tower's lettering are real geometry, not
textures. Props are authored in the frame :mod:`.catalog` documents (metres,
z up, origin on the ground).

Run from the repository root (the build-only dependencies are not runtime ones)::

    uv run --with shapely --with mapbox-earcut --with matplotlib --with svgelements \\
        python -m roboracer_sim.props.build_assets

then redraw the editor's thumbnails (``props/assets/<id>.png``)::

    cd src/roboracer_sim/replay/frontend && node scripts/render-prop-thumbnails.mjs
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

from .catalog import (
    GANTRY_HALF_SPAN,
    GANTRY_HEIGHT,
    PROP_TYPES,
    STAIR_WIDTH,
    STEP_RISE,
    STEP_RUN,
    TYRE_INNER,
    TYRE_OUTER,
    TYRE_WIDTH,
)

HERE = Path(__file__).resolve().parent
WORDMARK_SVG = HERE / "brand" / "roboracer_wordmark.svg"

Colour = tuple[int, int, int]
CYAN: Colour = (0, 209, 218)
MAGENTA: Colour = (252, 0, 255)
INK: Colour = (14, 15, 26)
WHITE: Colour = (243, 244, 248)
PURPLE: Colour = (92, 38, 214)
BLACK: Colour = (20, 21, 26)
CONCRETE: Colour = (186, 182, 172)
CONCRETE_DARK: Colour = (120, 117, 110)
STEEL: Colour = (168, 175, 184)
STEEL_DARK: Colour = (88, 94, 104)
ORANGE: Colour = (255, 104, 20)
LED: Colour = (255, 122, 26)
LED_DIM: Colour = (70, 46, 34)
RED_LIGHT: Colour = (255, 38, 38)
GREEN_DIM: Colour = (24, 70, 40)
BARK: Colour = (104, 72, 46)
LEAVES: tuple[Colour, ...] = ((62, 128, 58), (48, 108, 52), (84, 146, 62), (40, 96, 60))
PINE: tuple[Colour, ...] = ((34, 92, 58), (28, 80, 52), (42, 104, 64))

# One part of a prop: unmerged triangle corners (n*3, 3) and their RGB colours.
Part = tuple[np.ndarray, np.ndarray]


# ----------------------------------------------------------------- geometry kit


def _paint(mesh: trimesh.Trimesh, colour: Colour | Callable[[np.ndarray], Colour]) -> Part:
    """Flat faces: every face its own three corners, coloured whole (or by its centre)."""

    corners = mesh.vertices[mesh.faces].reshape(-1, 3)
    if callable(colour):
        colours = np.array([colour(centre) for centre in mesh.triangles_center], dtype=np.uint8)
        colours = np.repeat(colours, 3, axis=0)
    else:
        colours = np.tile(np.array(colour, dtype=np.uint8), (len(corners), 1))
    return corners.astype(np.float64), colours


def _at(mesh: trimesh.Trimesh, x: float = 0, y: float = 0, z: float = 0) -> trimesh.Trimesh:
    mesh.apply_translation((x, y, z))
    return mesh


def block(size: Sequence[float], centre: Sequence[float], colour: Colour) -> Part:
    return _paint(_at(trimesh.creation.box(extents=size), *centre), colour)


def rod(
    start: Sequence[float],
    end: Sequence[float],
    radius: float,
    colour: Colour,
    sections: int = 8,
) -> Part:
    start, end = np.asarray(start, float), np.asarray(end, float)
    mesh = trimesh.creation.cylinder(
        radius=radius, segment=np.stack([start, end]), sections=sections
    )
    return _paint(mesh, colour)


def revolve(
    profile: Sequence[tuple[float, float]],
    colour: Colour | Callable,
    sections: int,
    centre: Sequence[float] = (0, 0, 0),
) -> Part:
    """A solid of revolution about z from an (r, z) profile."""

    mesh = trimesh.creation.revolve(np.asarray(profile, float), sections=sections)
    return _paint(_at(mesh, *centre), colour)


def blob(
    radius: float, centre: Sequence[float], colour: Colour, seed: int, squash: float = 0.85
) -> Part:
    """A lumpy low-poly sphere (tree crowns)."""

    mesh = trimesh.creation.icosphere(subdivisions=1, radius=radius)
    rng = np.random.default_rng(seed)
    mesh.vertices *= rng.uniform(0.86, 1.1, (len(mesh.vertices), 1))
    mesh.vertices[:, 2] *= squash
    return _paint(_at(mesh, *centre), colour)


def extrude(
    shape: Polygon | MultiPolygon,
    depth: float,
    place: Callable[[np.ndarray], np.ndarray],
    colour: Colour,
) -> Part:
    """``shape`` (2-D) extruded ``depth``; ``place`` maps its (a, b, h) vertices to the prop."""

    polygons = list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape]
    meshes = [trimesh.creation.extrude_polygon(polygon, depth) for polygon in polygons]
    mesh = trimesh.util.concatenate(meshes)
    mesh.vertices = place(mesh.vertices)
    return _paint(mesh, colour)


def flat(
    shape: Polygon | MultiPolygon,
    origin: Sequence[float],
    u: Sequence[float],
    v: Sequence[float],
    colour: Colour | Callable[[float, float], Colour],
    bend: Callable[[np.ndarray], np.ndarray] | None = None,
    max_edge: float = 0.0,
) -> Part:
    """A flat 2-D shape laid on the plane ``origin + a u + b v`` (faces toward u x v).

    ``colour`` may depend on the 2-D position (a, b) of each corner, so a
    gradient interpolates smoothly across each face. ``bend`` displaces the
    placed corners (a waving flag); ``max_edge`` subdivides first so they bend.
    """

    polygons = list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape]
    corners2d, colours = [], []
    for polygon in polygons:
        vertices, faces = trimesh.creation.triangulate_polygon(polygon, engine="earcut")
        if max_edge > 0:
            vertices3 = np.column_stack([vertices, np.zeros(len(vertices))])
            vertices3, faces = trimesh.remesh.subdivide_to_size(vertices3, faces, max_edge)
            vertices = vertices3[:, :2]
        triangles = vertices[faces]
        # Counter-clockwise in (a, b), so the face points along u x v.
        d1, d2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        triangles[cross < 0] = triangles[cross < 0][:, ::-1]
        corners2d.append(triangles.reshape(-1, 2))
    points = np.concatenate(corners2d)
    origin, u, v = (np.asarray(value, float) for value in (origin, u, v))
    placed = origin + points[:, :1] * u + points[:, 1:] * v
    if bend is not None:
        placed = bend(placed)
    if callable(colour):
        colours = np.array([colour(a, b) for a, b in points], dtype=np.uint8)
    else:
        colours = np.tile(np.array(colour, dtype=np.uint8), (len(points), 1))
    return placed, colours


def gradient(a0: float, a1: float) -> Callable[[float, float], Colour]:
    """The brand gradient along a: cyan at a0 to magenta at a1."""

    def colour(a: float, b: float) -> Colour:
        t = min(max((a - a0) / max(a1 - a0, 1e-9), 0.0), 1.0)
        return tuple(round(c0 + (c1 - c0) * t) for c0, c1 in zip(CYAN, MAGENTA, strict=True))

    return colour


# ------------------------------------------------------------ logo and lettering


def _rings_to_shape(rings: list[np.ndarray]) -> Polygon | MultiPolygon:
    """Even-odd composition of closed rings (glyph outlines with their holes)."""

    shape: Polygon | MultiPolygon | None = None
    for ring in rings:
        if len(ring) < 3:
            continue
        polygon = Polygon(ring).buffer(0)
        if polygon.is_empty:
            continue
        shape = polygon if shape is None else shape.symmetric_difference(polygon)
    return shape if shape is not None else Polygon()


def wordmark(width: float) -> tuple[Polygon | MultiPolygon, Polygon | MultiPolygon]:
    """The single-line wordmark ``width`` wide, centred: (gradient mark, letters)."""

    import svgelements as se

    svg = se.SVG.parse(str(WORDMARK_SVG))
    mark, letters = [], []
    for element in svg.elements():
        if not isinstance(element, se.Path):
            continue
        rings = []
        for sub in element.as_subpaths():
            points = []
            for segment in se.Path(sub):
                if isinstance(segment, se.Move):
                    continue
                count = 2 if isinstance(segment, se.Line | se.Close) else 7
                for t in np.linspace(0, 1, count, endpoint=False):
                    point = segment.point(t)
                    points.append((point.x, 26.0 - point.y))
            rings.append(np.array(points))
        shape = _rings_to_shape(rings)
        fill = str(element.values.get("fill", ""))
        (mark if "url(" in fill else letters).append(shape)
    scale = width / 151.0
    shapes = []
    for group in (mark, letters):
        shape = unary_union(group)
        shape = affinity.scale(shape, scale, scale, origin=(0, 0))
        shapes.append(affinity.translate(shape, -width / 2, -13.0 * scale))
    return shapes[0], shapes[1]


def text(
    content: str, height: float, mono: bool = False, bold: bool = True, anchor: str = "centre"
) -> Polygon | MultiPolygon:
    """Lettering ``height`` tall (cap height), anchored at its centre or left edge."""

    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    font = FontProperties(
        family="DejaVu Sans Mono" if mono else "DejaVu Sans",
        weight="bold" if bold else "normal",
    )
    path = TextPath((0, 0), content, size=1.0, prop=font)
    shape = _rings_to_shape([np.asarray(ring) for ring in path.to_polygons()])
    scale = height / 0.73  # DejaVu cap height is about 0.73 em
    shape = affinity.scale(shape, scale, scale, origin=(0, 0))
    x0, _, x1, _ = shape.bounds
    shift = -(x0 + x1) / 2 if anchor == "centre" else -x0
    return affinity.translate(shape, shift, 0)


def logo_parts(
    width: float,
    origin: Sequence[float],
    u: Sequence[float],
    v: Sequence[float],
    letters: Colour,
    mark: Colour | None = None,
    bend: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[Part]:
    """The wordmark on a plane: letters in one colour, the mark in the brand gradient."""

    mark_shape, letter_shape = wordmark(width)
    x0, _, x1, _ = mark_shape.bounds
    edge = 0.035 if bend is not None else 0.0
    return [
        flat(letter_shape, origin, u, v, letters, bend, edge),
        flat(
            mark_shape, origin, u, v, mark if mark is not None else gradient(x0, x1), bend, edge
        ),
    ]


# --------------------------------------------------------------------- the props


def concrete_barrier() -> list[Part]:
    length = 0.5
    profile = Polygon(
        [
            (-0.045, 0),
            (0.045, 0),
            (0.045, 0.012),
            (0.021, 0.036),
            (0.015, 0.12),
            (-0.015, 0.12),
            (-0.021, 0.036),
            (-0.045, 0.012),
        ]
    )

    def along_x(vertices: np.ndarray) -> np.ndarray:
        return np.column_stack([vertices[:, 2] - length / 2, vertices[:, 0], vertices[:, 1]])

    parts = [extrude(profile, length, along_x, CONCRETE)]
    for x in (-0.17, 0.17):  # forklift slots
        parts.append(block((0.05, 0.092, 0.008), (x, 0, 0.006), CONCRETE_DARK))
    # Red and white kerb paint along the top.
    for index in range(5):
        colour = (210, 36, 40) if index % 2 == 0 else WHITE
        parts.append(block((0.1, 0.031, 0.006), (-0.2 + 0.1 * index, 0, 0.12), colour))
    return parts


def metal_barrier() -> list[Part]:
    length = 0.6
    parts = []
    for x in (-0.27, -0.09, 0.09, 0.27):
        parts.append(block((0.01, 0.012, 0.11), (x, 0.012, 0.055), STEEL_DARK))
        parts.append(block((0.008, 0.02, 0.008), (x, 0.005, 0.088), STEEL_DARK))  # blockout
    wave = [
        (-0.004, 0.065),
        (-0.012, 0.072),
        (-0.012, 0.08),
        (-0.004, 0.0875),
        (-0.012, 0.095),
        (-0.012, 0.103),
        (-0.004, 0.11),
    ]
    profile = LineString(wave).buffer(0.0012, cap_style=2, join_style=2)

    def along_x(vertices: np.ndarray) -> np.ndarray:
        return np.column_stack([vertices[:, 2] - length / 2, vertices[:, 0], vertices[:, 1]])

    parts.append(extrude(profile, length, along_x, STEEL))
    for side in (-1, 1):  # rounded end terminals
        parts.append(
            block((0.012, 0.018, 0.048), (side * (length / 2 + 0.004), -0.01, 0.0875), STEEL)
        )
    return parts


def cone() -> list[Part]:
    def colour(centre: np.ndarray) -> Colour:
        return WHITE if 0.052 < centre[2] < 0.078 else ORANGE

    profile = [
        (0, 0.006),
        (0.032, 0.006),
        (0.026, 0.035),
        (0.0215, 0.052),
        (0.018, 0.065),
        (0.0145, 0.078),
        (0.007, 0.118),
        (0.0, 0.12),
    ]
    return [
        block((0.08, 0.08, 0.006), (0, 0, 0.003), (40, 40, 44)),
        revolve(profile, colour, 18),
    ]


def tyre_stack(paint: Colour, count: int) -> list[Part]:
    r_out, r_in, w = TYRE_OUTER / 2, TYRE_INNER / 2, TYRE_WIDTH
    shade = tuple(round(c * 0.55) for c in paint)
    profile = [
        (r_in, 0.004),
        (r_in + 0.004, 0.0),
        (r_out - 0.008, 0.0),
        (r_out, 0.008),
        (r_out, w - 0.008),
        (r_out - 0.008, w),
        (r_in + 0.004, w),
        (r_in, w - 0.004),
        (r_in, 0.004),
    ]

    def colour(centre: np.ndarray) -> Colour:
        radius = math.hypot(centre[0], centre[1])
        if radius < r_in + 0.006:
            return (30, 30, 34)  # bare rubber inside
        return (
            shade if radius > r_out - 0.004 and 0.012 < (centre[2] % w) < w - 0.012 else paint
        )

    parts = []
    for index in range(count):
        parts.append(revolve(profile, colour, 22, (0.002 * (index % 2), 0, index * w)))
    return parts


def banner(board: Colour, letters: Colour) -> list[Part]:
    length, height, bottom, tilt = 0.6, 0.11, 0.028, math.radians(10)
    parts = []
    # Panel frame: front faces -y, leaning back (toward +y) by `tilt`.
    up = np.array([0, math.sin(tilt), math.cos(tilt)])
    out = np.array([0, -math.cos(tilt), math.sin(tilt)])
    centre = np.array([0, 0, bottom]) + up * height / 2
    panel = trimesh.creation.box(extents=(length, 0.006, height))
    rotation = trimesh.transformations.rotation_matrix(-tilt, (1, 0, 0))
    panel.apply_transform(rotation)
    panel.apply_translation(centre)
    parts.append(_paint(panel, board))
    for side, sign in ((out * 0.0036, 1), (-out * 0.0036, -1)):
        origin = centre + side + up * 0.008
        u = np.array([sign, 0, 0])
        parts += logo_parts(0.36, origin, u, up, letters)
        # A gradient stripe along the bottom edge.
        stripe = Polygon(
            [(-length / 2, 0), (length / 2, 0), (length / 2, 0.008), (-length / 2, 0.008)]
        )
        parts.append(
            flat(
                stripe,
                centre + side - up * (height / 2),
                u,
                up,
                gradient(-length / 2 * sign, length / 2 * sign),
            )
        )
    for x in (-0.22, 0.22):  # A-frame feet
        parts.append(block((0.012, 0.06, 0.008), (x, 0.012, 0.004), BLACK))
        parts.append(
            rod(
                (x, 0.0, 0.006), (x, 0.014 + up[1] * 0.1, bottom + up[2] * 0.1), 0.004, BLACK, 6
            )
        )
        parts.append(
            rod(
                (x, 0.04, 0.006),
                (x, 0.014 + up[1] * 0.06, bottom + up[2] * 0.06),
                0.003,
                BLACK,
                6,
            )
        )
    return parts


def flag(cloth: Colour, letters: Colour, mark: Colour | None) -> list[Part]:
    pole_height, width, height, top = 1.0, 0.3, 0.19, 0.975
    left = 0.012
    parts = [
        revolve([(0, 0), (0.03, 0), (0.03, 0.006), (0.012, 0.012), (0, 0.012)], STEEL_DARK, 16),
        rod((0, 0, 0.01), (0, 0, pole_height), 0.007, (226, 228, 234), 10),
        _paint(
            _at(
                trimesh.creation.icosphere(subdivisions=1, radius=0.012),
                0,
                0,
                pole_height + 0.008,
            ),
            (226, 228, 234),
        ),
    ]

    def wave(points: np.ndarray, offset: float = 0.0) -> np.ndarray:
        along = (points[:, 0] - left) / width
        points = points.copy()
        points[:, 1] += 0.016 * np.sin(2 * math.pi * along * 1.4 + 0.6) * along + offset
        return points

    sheet = Polygon([(0, 0), (width, 0), (width, height), (0, height)])
    for sign in (-1, 1):  # front (-y) and back (+y) faces, each reading correctly
        side = 0.0007 * sign
        u = np.array([1.0, 0, 0]) if sign < 0 else np.array([-1.0, 0, 0])
        origin = (
            np.array([left, 0, top - height])
            if sign < 0
            else np.array([left + width, 0, top - height])
        )
        parts.append(
            flat(sheet, origin, u, (0, 0, 1), cloth, lambda p, s=side: wave(p, s), 0.03)
        )
        logo_origin = np.array([left + width / 2, 0, top - height / 2])
        parts += logo_parts(
            0.22,
            logo_origin,
            u,
            (0, 0, 1),
            letters,
            mark,
            bend=lambda p, s=side * 2.6: wave(p, s),
        )
    return parts


def timing_tower() -> list[Part]:
    width, depth, z0, z1 = 0.22, 0.06, 0.48, 1.45
    face = -depth / 2 - 0.0008
    parts = [
        block((0.24, 0.26, 0.04), (0, 0, 0.02), (52, 54, 62)),
        block((0.07, 0.07, z0), (0, 0, z0 / 2 + 0.02), BLACK),
        block((width, depth, z1 - z0), (0, 0, (z0 + z1) / 2), (12, 12, 16)),
        block((width + 0.012, depth + 0.012, 0.012), (0, 0, z1 + 0.006), (40, 42, 50)),
    ]
    origin = lambda z: (0, face, z)  # noqa: E731
    u, v = (1, 0, 0), (0, 0, 1)
    parts += logo_parts(0.18, origin(1.395), u, v, WHITE)
    stripe = Polygon([(-width / 2, 0), (width / 2, 0), (width / 2, 0.006), (-width / 2, 0.006)])
    parts.append(flat(stripe, origin(1.36), u, v, gradient(-width / 2, width / 2)))
    parts.append(flat(text("00:24.22", 0.034, mono=True), origin(1.30), u, v, LED))
    parts.append(flat(text("LAP", 0.022), (-0.085, face, 1.245), u, v, WHITE))
    parts.append(flat(text("1", 0.03, mono=True), (0.07, face, 1.24), u, v, LED))
    parts.append(flat(stripe, origin(1.222), u, v, (60, 62, 74)))
    for index in range(10):
        z = 1.17 - index * 0.066
        number = text(str(index + 1), 0.026, mono=True, anchor="left")
        parts.append(
            flat(number, (-0.095, face, z), u, v, WHITE if index == 0 else (120, 124, 140))
        )
        name = "RR01" if index == 0 else "----"
        parts.append(
            flat(
                text(name, 0.026, mono=True, anchor="left"),
                (-0.035, face, z),
                u,
                v,
                LED if index == 0 else LED_DIM,
            )
        )
    # The back carries the brand: a gradient band and the wordmark.
    back = depth / 2 + 0.0008
    band = Polygon([(-width / 2, 0), (width / 2, 0), (width / 2, 0.012), (-width / 2, 0.012)])
    parts.append(flat(band, (0, back, 1.3), (-1, 0, 0), v, gradient(width / 2, -width / 2)))
    parts += logo_parts(0.18, (0, back, 1.36), (-1, 0, 0), v, WHITE)
    return parts


def start_gantry() -> list[Part]:
    span, height = GANTRY_HALF_SPAN, GANTRY_HEIGHT
    parts = []
    for y in (-span, span):
        parts.append(block((0.12, 0.12, 0.01), (0, y, 0.005), STEEL_DARK))
        parts.append(block((0.07, 0.07, height), (0, y, height / 2), (60, 64, 74)))
    # Truss beam: two chords and diagonal webs.
    for z in (height - 0.065, height - 0.005):
        for x in (-0.02, 0.02):
            parts.append(block((0.01, 2 * span + 0.07, 0.01), (x, 0, z), (70, 74, 84)))
    count = 14
    for index in range(count):
        y0 = -span + 2 * span * index / count
        y1 = -span + 2 * span * (index + 1) / count
        z0, z1 = (
            (height - 0.065, height - 0.005)
            if index % 2 == 0
            else (height - 0.005, height - 0.065)
        )
        for x in (-0.02, 0.02):
            parts.append(rod((x, y0, z0), (x, y1, z1), 0.003, (70, 74, 84), 5))
    # Brand panel on the beam, both faces.
    parts.append(block((0.044, 0.62, 0.05), (0, 0, height - 0.035), BLACK))
    for sign in (-1, 1):
        parts += logo_parts(
            0.34, (sign * 0.0225, 0, height - 0.035), (0, sign, 0), (0, 0, 1), WHITE
        )
    # Light box hanging under the beam: five columns of two red and one green.
    box_top, box_bottom = height - 0.075, height - 0.22
    for y in (-0.15, 0.15):
        parts.append(rod((0, y, box_top), (0, y, height - 0.065), 0.004, (70, 74, 84), 6))
    parts.append(
        block((0.05, 0.44, box_top - box_bottom), (0, 0, (box_top + box_bottom) / 2), BLACK)
    )
    for sign in (-1, 1):
        for column in range(5):
            y = -0.16 + 0.08 * column
            for row, colour in enumerate((RED_LIGHT, RED_LIGHT, GREEN_DIM)):
                z = box_top - 0.03 - row * 0.042
                lamp = trimesh.creation.cylinder(radius=0.014, height=0.006, sections=14)
                lamp.apply_transform(
                    trimesh.transformations.rotation_matrix(math.pi / 2, (0, 1, 0))
                )
                parts.append(_paint(_at(lamp, sign * 0.026, y, z), colour))
                parts.append(block((0.012, 0.034, 0.004), (sign * 0.03, y, z + 0.018), BLACK))
    return parts


def stairs(steps: int) -> list[Part]:
    run, rise, width = STEP_RUN, STEP_RISE, STAIR_WIDTH
    start = -steps * run / 2
    parts = []
    for index in range(steps):
        top = (index + 1) * rise
        x = start + (index + 0.5) * run
        parts.append(block((run, width, top), (x, 0, top / 2), CONCRETE))
        parts.append(
            block((0.006, width, 0.004), (x - run / 2 + 0.003, 0, top + 0.002), (232, 196, 40))
        )  # yellow nosing
    for y in (-width / 2 - 0.006, width / 2 + 0.006):
        x0, x1 = start + run * 0.4, start + steps * run - run * 0.4
        z0, z1 = rise, steps * rise
        posts = [(x0, z0), ((x0 + x1) / 2, (z0 + z1) / 2), (x1, z1)]
        for x, z in posts:
            parts.append(rod((x, y, z - rise * 0.6), (x, y, z + 0.09), 0.0035, STEEL, 6))
        parts.append(rod((x0, y, z0 + 0.09), (x1, y, z1 + 0.09), 0.004, STEEL, 6))
        parts.append(rod((x0, y, z0 + 0.045), (x1, y, z1 + 0.045), 0.0028, STEEL, 6))
    return parts


def tree_small() -> list[Part]:
    return [
        revolve([(0, 0), (0.018, 0), (0.012, 0.22), (0, 0.22)], BARK, 7),
        blob(0.13, (0, 0, 0.3), LEAVES[0], 1),
        blob(0.08, (0.07, 0.03, 0.25), LEAVES[2], 2),
        blob(0.07, (-0.05, -0.06, 0.37), LEAVES[1], 3),
    ]


def tree_medium() -> list[Part]:
    parts = [revolve([(0, 0), (0.034, 0), (0.022, 0.2), (0.016, 0.42), (0, 0.42)], BARK, 8)]
    for start, end in (
        ((0, 0, 0.3), (0.12, 0.05, 0.48)),
        ((0, 0, 0.32), (-0.1, -0.08, 0.5)),
        ((0, 0, 0.36), (0.02, -0.12, 0.55)),
    ):
        parts.append(rod(start, end, 0.01, BARK, 6))
    crowns = (
        ((0, 0, 0.62), 0.2),
        ((0.13, 0.06, 0.55), 0.14),
        ((-0.12, -0.07, 0.56), 0.15),
        ((0.03, -0.14, 0.6), 0.13),
        ((-0.02, 0.1, 0.72), 0.14),
    )
    for index, (centre, radius) in enumerate(crowns):
        parts.append(blob(radius, centre, LEAVES[index % len(LEAVES)], 10 + index))
    return parts


def tree_large() -> list[Part]:
    parts = [revolve([(0, 0), (0.04, 0), (0.026, 0.3), (0, 0.3)], BARK, 8)]
    tiers = (
        (0.22, 0.3, 0.42),
        (0.4, 0.25, 0.38),
        (0.6, 0.19, 0.34),
        (0.8, 0.13, 0.32),
        (0.98, 0.08, 0.37),
    )
    rng = np.random.default_rng(7)
    for index, (z, radius, height) in enumerate(tiers):
        profile = [(0, z), (radius, z), (radius * 0.55, z + height * 0.35), (0, z + height)]
        mesh = trimesh.creation.revolve(np.asarray(profile), sections=9)
        mesh.vertices[:, :2] *= rng.uniform(0.9, 1.08, (len(mesh.vertices), 1))
        mesh.apply_transform(trimesh.transformations.rotation_matrix(index * 0.7, (0, 0, 1)))
        parts.append(_paint(mesh, PINE[index % len(PINE)]))
    return parts


BUILDERS: dict[str, Callable[[], list[Part]]] = {
    "barrier_concrete": concrete_barrier,
    "barrier_metal": metal_barrier,
    "cone": cone,
    "tyre_red_1": lambda: tyre_stack((206, 34, 40), 1),
    "tyre_red_2": lambda: tyre_stack((206, 34, 40), 2),
    "tyre_red_3": lambda: tyre_stack((206, 34, 40), 3),
    "tyre_white_1": lambda: tyre_stack((236, 236, 238), 1),
    "tyre_white_2": lambda: tyre_stack((236, 236, 238), 2),
    "tyre_white_3": lambda: tyre_stack((236, 236, 238), 3),
    "banner_black": lambda: banner(BLACK, WHITE),
    "banner_white": lambda: banner(WHITE, INK),
    "flag_purple": lambda: flag(PURPLE, WHITE, WHITE),
    "flag_white": lambda: flag(WHITE, INK, None),
    "timing_tower": timing_tower,
    "start_gantry": start_gantry,
    "stairs_3": lambda: stairs(3),
    "stairs_5": lambda: stairs(5),
    "tree_small": tree_small,
    "tree_medium": tree_medium,
    "tree_large": tree_large,
}


def build(prop_id: str) -> trimesh.Trimesh:
    """One prop as a single flat-shaded, vertex-coloured mesh."""

    parts = BUILDERS[prop_id]()
    corners = np.concatenate([part[0] for part in parts])
    colours = np.concatenate([part[1] for part in parts])
    alpha = np.full((len(colours), 1), 255, dtype=np.uint8)
    faces = np.arange(len(corners)).reshape(-1, 3)
    return trimesh.Trimesh(
        corners, faces, vertex_colors=np.hstack([colours, alpha]), process=False
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ids", nargs="*", help="props to build (default: all)")
    parser.add_argument("--out", type=Path, default=HERE / "assets")
    arguments = parser.parse_args(argv)
    missing = set(PROP_TYPES) - set(BUILDERS)
    if missing:
        raise SystemExit(f"no builder for {sorted(missing)}")
    arguments.out.mkdir(parents=True, exist_ok=True)
    for prop_id in arguments.ids or list(PROP_TYPES):
        mesh = build(prop_id)
        path = arguments.out / f"{prop_id}.glb"
        path.write_bytes(mesh.export(file_type="glb", include_normals=True))
        lo, hi = mesh.bounds
        print(
            f"{prop_id:18s} {len(mesh.faces):6d} triangles "
            f"{path.stat().st_size / 1024:6.1f} KB"
            f"  size {np.round(hi - lo, 3).tolist()}"
        )


if __name__ == "__main__":
    main()
