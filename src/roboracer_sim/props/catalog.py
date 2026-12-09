"""The trackside asset library: what each prop is and the boxes the car collides with.

Every prop is authored in its own frame: metres at scale 1, origin on the ground
at its footprint centre, x forward, y left, z up. Signs (banners, the timing
tower) face -y; barriers and banners run along x; the start gantry spans y so
the track passes through it along x, its lights facing -x.

Sizes suit the 1/10 car (about 0.5 m long, 0.1 m wheels): a tyre barrier is
car-tyre sized, a cone 12 cm tall, a gantry 2 m wide. Each placement may scale
a prop from 0.25x to 4x.

Collision is a handful of boxes per prop (the trunk of a tree, not its crown),
so placed props cost the physics little: static boxes that only the car's
chassis box and wheel capsules are paired with. The meshes the viewer draws are
built by :mod:`roboracer_sim.props.build_assets` into ``props/assets/<id>.glb``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["CATEGORIES", "PROP_TYPES", "PropBox", "PropType", "catalog_json"]


@dataclass(frozen=True, slots=True)
class PropBox:
    """A collision box: centre and half extents (m) in the prop's frame, axis-aligned."""

    centre: tuple[float, float, float]
    half: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class PropType:
    id: str
    name: str
    category: str
    description: str
    boxes: tuple[PropBox, ...]
    # Footprint (x, y) and height at scale 1, for the editor's labels.
    size: tuple[float, float, float]


def _box(cx: float, cy: float, cz: float, hx: float, hy: float, hz: float) -> PropBox:
    return PropBox((cx, cy, cz), (hx, hy, hz))


def _ground(hx: float, hy: float, height: float, cx: float = 0.0, cy: float = 0.0) -> PropBox:
    """A box standing on the ground."""

    return _box(cx, cy, height / 2, hx, hy, height / 2)


CATEGORIES = ("Barriers", "Tyres", "Signs & flags", "Structures", "Nature")

# Dimensions shared with build_assets.py (it imports these).
TYRE_OUTER, TYRE_INNER, TYRE_WIDTH = 0.12, 0.062, 0.05
STEP_RISE, STEP_RUN, STAIR_WIDTH = 0.035, 0.06, 0.36
GANTRY_HALF_SPAN, GANTRY_HEIGHT = 1.05, 0.8


def _tyres(colour: str, count: int) -> PropType:
    word = {1: "Single tyre", 2: "Tyre stack ×2", 3: "Tyre stack ×3"}[count]
    height = count * TYRE_WIDTH
    return PropType(
        f"tyre_{colour}_{count}",
        f"{word} · {colour}",
        "Tyres",
        f"{'A' if count == 1 else str(count)} painted {colour} barrier tyre"
        f"{'' if count == 1 else 's'}, stacked",
        (_ground(TYRE_OUTER / 2, TYRE_OUTER / 2, height),),
        (TYRE_OUTER, TYRE_OUTER, height),
    )


def _stairs(steps: int) -> PropType:
    boxes = tuple(
        _box(
            (index + 0.5) * STEP_RUN - steps * STEP_RUN / 2,
            0.0,
            (index + 1) * STEP_RISE / 2,
            STEP_RUN / 2,
            STAIR_WIDTH / 2,
            (index + 1) * STEP_RISE / 2,
        )
        for index in range(steps)
    )
    return PropType(
        f"stairs_{steps}",
        f"Stairs · {steps} steps",
        "Structures",
        f"Concrete steps ({steps}) with handrails, rising along +x",
        boxes,
        (steps * STEP_RUN, STAIR_WIDTH + 0.02, steps * STEP_RISE + 0.09),
    )


_TYPES: tuple[PropType, ...] = (
    PropType(
        "barrier_concrete",
        "Concrete barrier",
        "Barriers",
        "Jersey-profile concrete barrier block, 0.5 m long",
        (_ground(0.25, 0.045, 0.12),),
        (0.5, 0.09, 0.12),
    ),
    PropType(
        "barrier_metal",
        "Metal guardrail",
        "Barriers",
        "Galvanised W-beam guardrail on posts, 0.6 m long",
        (_ground(0.3, 0.02, 0.11),),
        (0.6, 0.04, 0.11),
    ),
    PropType(
        "cone",
        "Traffic cone",
        "Barriers",
        "Orange cone with a reflective band, 12 cm tall",
        (_ground(0.03, 0.03, 0.12),),
        (0.08, 0.08, 0.12),
    ),
    _tyres("red", 1),
    _tyres("red", 2),
    _tyres("red", 3),
    _tyres("white", 1),
    _tyres("white", 2),
    _tyres("white", 3),
    PropType(
        "banner_black",
        "Banner · black",
        "Signs & flags",
        "Trackside advertising board, RoboRacer on black",
        (_ground(0.3, 0.02, 0.14),),
        (0.6, 0.06, 0.14),
    ),
    PropType(
        "banner_white",
        "Banner · white",
        "Signs & flags",
        "Trackside advertising board, RoboRacer on white",
        (_ground(0.3, 0.02, 0.14),),
        (0.6, 0.06, 0.14),
    ),
    PropType(
        "flag_purple",
        "Flag · purple",
        "Signs & flags",
        "Flagpole with a RoboRacer flag on purple",
        (_ground(0.012, 0.012, 1.0),),
        (0.34, 0.06, 1.0),
    ),
    PropType(
        "flag_white",
        "Flag · white",
        "Signs & flags",
        "Flagpole with a RoboRacer flag on white",
        (_ground(0.012, 0.012, 1.0),),
        (0.34, 0.06, 1.0),
    ),
    PropType(
        "timing_tower",
        "Timing tower",
        "Signs & flags",
        "Lap and position board showing one car's timing (static)",
        (_ground(0.035, 0.035, 0.5), _ground(0.12, 0.13, 0.04)),
        (0.24, 0.26, 1.45),
    ),
    PropType(
        "start_gantry",
        "Start gantry",
        "Structures",
        "Five-light start gantry over the track (static red and green lights)",
        (
            _ground(0.035, 0.035, GANTRY_HEIGHT, cy=GANTRY_HALF_SPAN),
            _ground(0.035, 0.035, GANTRY_HEIGHT, cy=-GANTRY_HALF_SPAN),
        ),
        (0.12, 2 * GANTRY_HALF_SPAN + 0.07, GANTRY_HEIGHT + 0.05),
    ),
    _stairs(3),
    _stairs(5),
    PropType(
        "tree_small",
        "Tree · small",
        "Nature",
        "Round young tree, 0.45 m",
        (_ground(0.02, 0.02, 0.2),),
        (0.3, 0.3, 0.45),
    ),
    PropType(
        "tree_medium",
        "Tree · medium",
        "Nature",
        "Broadleaf tree, 0.85 m",
        (_ground(0.03, 0.03, 0.3),),
        (0.55, 0.55, 0.85),
    ),
    PropType(
        "tree_large",
        "Tree · large",
        "Nature",
        "Tall conifer, 1.35 m",
        (_ground(0.035, 0.035, 0.35),),
        (0.6, 0.6, 1.35),
    ),
)

PROP_TYPES: dict[str, PropType] = {prop.id: prop for prop in _TYPES}


def catalog_json() -> dict[str, Any]:
    """The library for the viewer: categories, then each prop with its mesh file."""

    return {
        "categories": list(CATEGORIES),
        "props": [
            {
                "id": prop.id,
                "name": prop.name,
                "category": prop.category,
                "description": prop.description,
                "size": list(prop.size),
                "mesh": f"{prop.id}.glb",
                "thumbnail": f"{prop.id}.png",
                "boxes": [{"centre": list(b.centre), "half": list(b.half)} for b in prop.boxes],
            }
            for prop in _TYPES
        ],
    }
