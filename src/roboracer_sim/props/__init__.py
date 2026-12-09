"""Trackside props (trees, flags, tyres, barriers, gantry, ...) you can place on any map.

:mod:`.catalog` lists the props and their collision boxes, :mod:`.placements`
saves each map's placements and turns them into physics, and
:mod:`.build_assets` generates the meshes the viewer draws.
"""

from .catalog import CATEGORIES, PROP_TYPES, PropBox, PropType, catalog_json
from .placements import (
    CAR_CLEARANCE,
    MAX_PROPS,
    SCALE_RANGE,
    PropPlacement,
    WorldBox,
    load_placements,
    parse_placements,
    prop_heights,
    props_dir,
    save_placements,
    spawn_conflicts,
    world_boxes,
)

__all__ = [
    "CAR_CLEARANCE",
    "CATEGORIES",
    "MAX_PROPS",
    "PROP_TYPES",
    "SCALE_RANGE",
    "PropBox",
    "PropPlacement",
    "PropType",
    "WorldBox",
    "catalog_json",
    "load_placements",
    "parse_placements",
    "prop_heights",
    "props_dir",
    "save_placements",
    "spawn_conflicts",
    "world_boxes",
]

ASSET_DIR_NAME = "assets"
