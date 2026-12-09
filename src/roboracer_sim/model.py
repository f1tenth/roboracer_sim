"""Reusable RoboRacer vehicle model and scene-construction helpers.

The checked-in MJCF contains only the vehicle.  Tracks inject their assets and
world-body geometry through :func:`build_scene_xml`, so native MuJoCo, MJX, and
Warp all consume the same repaired vehicle definition.
"""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent
ASSET_ROOT = PACKAGE_ROOT / "assets_stl"
VEHICLE_XML_PATH = PACKAGE_ROOT / "models" / "vehicle.xml"


@dataclass(frozen=True, slots=True)
class ModelNames:
    """Stable MJCF names shared by the simulation backends."""

    chassis_body: str = "chassis"
    wheel_bodies: tuple[str, ...] = (
        "wheel_fl",
        "wheel_fr",
        "wheel_bl",
        "wheel_br",
    )
    steering_command_joint: str = "steering_command"
    steering_joints: tuple[str, ...] = (
        "wheel_fl_steering",
        "wheel_fr_steering",
    )
    suspension_joints: tuple[str, ...] = (
        "wheel_fl_suspension",
        "wheel_fr_suspension",
        "wheel_bl_suspension",
        "wheel_br_suspension",
    )
    wheel_joints: tuple[str, ...] = (
        "wheel_fl_throttle",
        "wheel_fr_throttle",
        "wheel_bl_throttle",
        "wheel_br_throttle",
    )
    wheel_collision_geoms: tuple[str, ...] = (
        "wheel_fl_collision",
        "wheel_fr_collision",
        "wheel_bl_collision",
        "wheel_br_collision",
    )
    wheel_visual_geoms: tuple[str, ...] = (
        "wheel_fl_visual",
        "wheel_fr_visual",
        "wheel_bl_visual",
        "wheel_br_visual",
    )
    # The left tyre mesh; every mesh inside a wheel body is sized with the wheel.
    wheel_visual_mesh: str = "detail_wheel_left_tire"
    chassis_collision_geom: str = "chassis_collision"
    terrain_geom: str = "terrain"
    cameras: tuple[str, ...] = ("first_person", "third_person", "terrain_depth", "zed")
    actuators: tuple[str, ...] = (
        "steering_position",
        "target_speed_fl",
        "target_speed_fr",
        "target_speed_bl",
        "target_speed_br",
    )


MODEL_NAMES = ModelNames()


@dataclass(frozen=True, slots=True)
class ModelIds:
    """Integer IDs resolved once after a scene is compiled."""

    chassis_body: int
    wheel_bodies: tuple[int, ...]
    steering_command_joint: int
    steering_joints: tuple[int, ...]
    suspension_joints: tuple[int, ...]
    wheel_joints: tuple[int, ...]
    wheel_collision_geoms: tuple[int, ...]
    chassis_collision_geom: int
    terrain_geom: int
    cameras: tuple[int, ...]
    actuators: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _VehicleModelConfig:
    """Private normalized view of the public ``VehicleConfig``."""

    physics_timestep: float = 0.002
    control_decimation: int = 10
    steering_limit: float = 0.4189
    minimum_target_speed: float = -2.0
    maximum_target_speed: float = 5.0
    wheelbase: float = 0.325
    track_width: float = 0.226
    wheel_radius: float = 0.048
    body_scale: float = 1.0

    @property
    def control_timestep(self) -> float:
        return self.physics_timestep * self.control_decimation


def _coerce_vehicle_config(config: object | None) -> _VehicleModelConfig:
    """Read the model fields from ``config.VehicleConfig`` without importing it."""

    if config is None:
        return _VehicleModelConfig()
    values = {
        field: getattr(config, field, getattr(_VehicleModelConfig(), field))
        for field in _VehicleModelConfig.__dataclass_fields__
    }
    result = _VehicleModelConfig(**values)
    if not math.isfinite(result.physics_timestep) or result.physics_timestep <= 0:
        raise ValueError("physics_timestep must be finite and positive")
    if (
        isinstance(result.control_decimation, bool)
        or not isinstance(result.control_decimation, Integral)
        or result.control_decimation < 1
    ):
        raise ValueError("control_decimation must be a positive integer")
    if not math.isfinite(result.steering_limit) or result.steering_limit <= 0:
        raise ValueError("steering_limit must be finite and positive")
    if not math.isfinite(result.minimum_target_speed) or not math.isfinite(
        result.maximum_target_speed
    ):
        raise ValueError("target speed limits must be finite")
    if result.minimum_target_speed >= result.maximum_target_speed:
        raise ValueError("minimum_target_speed must be below maximum_target_speed")
    dimensions = (result.wheelbase, result.track_width, result.wheel_radius, result.body_scale)
    if any(not math.isfinite(value) or value <= 0 for value in dimensions):
        raise ValueError("vehicle geometry dimensions must be finite and positive")
    return result


def _array_namespace(value: Any) -> Any:
    """Return NumPy or JAX NumPy while keeping action helpers JIT compatible."""

    module = type(value).__module__.split(".", 1)[0]
    if module in {"jax", "jaxlib"} or hasattr(value, "aval"):
        import jax.numpy as jnp

        return jnp
    import numpy as np

    return np


def normalized_action_to_physical(
    action: Any,
    vehicle_config: object | None = None,
) -> Any:
    """Map ``[..., (steering, speed)]`` from ``[-1, 1]`` to SI controls.

    Steering maps symmetrically to radians.  Speed maps affinely to the
    configured target-speed interval in metres per second.  Clipping happens
    before mapping, and the implementation is safe inside ``jax.jit``.
    """

    config = _coerce_vehicle_config(vehicle_config)
    xp = _array_namespace(action)
    values = xp.asarray(action)
    if values.ndim == 0 or values.shape[-1] != 2:
        raise ValueError(f"action must have trailing shape (2,), got {values.shape}")
    values = xp.clip(values, -1.0, 1.0)
    steering = values[..., 0] * config.steering_limit
    speed_span = config.maximum_target_speed - config.minimum_target_speed
    speed = config.minimum_target_speed + 0.5 * (values[..., 1] + 1.0) * speed_span
    return xp.stack((steering, speed), axis=-1)


def clip_physical_action(action: Any, vehicle_config: object | None = None) -> Any:
    """Clip a physical ``(steering radians, target m/s)`` action."""

    config = _coerce_vehicle_config(vehicle_config)
    xp = _array_namespace(action)
    values = xp.asarray(action)
    if values.ndim == 0 or values.shape[-1] != 2:
        raise ValueError(f"action must have trailing shape (2,), got {values.shape}")
    steering = xp.clip(values[..., 0], -config.steering_limit, config.steering_limit)
    speed = xp.clip(
        values[..., 1],
        config.minimum_target_speed,
        config.maximum_target_speed,
    )
    return xp.stack((steering, speed), axis=-1)


def physical_action_to_normalized(
    action: Any,
    vehicle_config: object | None = None,
) -> Any:
    """Inverse of :func:`normalized_action_to_physical`, with safe clipping."""

    config = _coerce_vehicle_config(vehicle_config)
    xp = _array_namespace(action)
    values = clip_physical_action(action, config)
    steering = values[..., 0] / config.steering_limit
    speed_span = config.maximum_target_speed - config.minimum_target_speed
    speed = 2.0 * (values[..., 1] - config.minimum_target_speed) / speed_span - 1.0
    return xp.stack((steering, speed), axis=-1)


def action_to_physical(
    action: Any,
    vehicle_config: object | None = None,
    *,
    normalized: bool = True,
) -> Any:
    """Map a policy action or clip an already-physical action."""

    if normalized:
        return normalized_action_to_physical(action, vehicle_config)
    return clip_physical_action(action, vehicle_config)


def ackermann_steering_angles(
    center_angle: Any,
    *,
    wheelbase: float = 0.325,
    track_width: float = 0.226,
) -> tuple[Any, Any]:
    """Return exact front-left and front-right steering angles.

    Positive steering is a left turn; consequently the left wheel is the inner
    wheel and has the larger angle.  The relationship reverses for right turns.
    """

    if wheelbase <= 0 or track_width <= 0:
        raise ValueError("wheelbase and track_width must be positive")
    xp = _array_namespace(center_angle)
    angle = xp.asarray(center_angle)
    tangent = xp.tan(angle)
    half_track = 0.5 * track_width
    left = xp.arctan2(wheelbase * tangent, wheelbase - half_track * tangent)
    right = xp.arctan2(wheelbase * tangent, wheelbase + half_track * tangent)
    return left, right


def ackermann_polynomial_coefficients(
    *,
    wheelbase: float = 0.325,
    track_width: float = 0.226,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Fourth-order Taylor coefficients accepted by MJCF joint equality."""

    if wheelbase <= 0 or track_width <= 0:
        raise ValueError("wheelbase and track_width must be positive")
    ratio = track_width / (2.0 * wheelbase)
    cubic = ratio * ratio
    quartic = ratio**3 - ratio / 3.0
    left = (0.0, 1.0, ratio, cubic, quartic)
    right = (0.0, 1.0, -ratio, cubic, -quartic)
    return left, right


def _format_numbers(values: Sequence[float]) -> str:
    return " ".join(f"{float(value):.12g}" for value in values)


#: Authored height of the suspension roots above the chassis origin (m): the
#: chassis origin is at axle height.
AUTHORED_SUSPENSION_Z = 0.0
#: Wheel radius the template (and its wheel meshes) is authored for (m).
AUTHORED_WHEEL_RADIUS = 0.048
#: Half the authored tyre width (m): the collision capsule's half-length.
AUTHORED_WHEEL_HALF_WIDTH = 0.0235


def _wheel_mesh_names(root: ET.Element) -> set[str]:
    """Meshes drawn inside the wheel bodies (tyre, rim, hub)."""

    names: set[str] = set()
    for wheel in MODEL_NAMES.wheel_bodies:
        body = root.find(f".//body[@name='{wheel}']")
        if body is None:
            raise RuntimeError(f"vehicle template has no body {wheel!r}")
        names.update(
            str(geom.get("mesh")) for geom in body.iter("geom") if geom.get("type") == "mesh"
        )
    return names


def suspension_mount_height(wheel_radius: float, body_scale: float) -> float:
    """Suspension-root height above the chassis origin.

    Wheels larger or smaller than the (scaled) authored wheel move their
    mounts up or down by the difference, so ride height follows the body.
    """

    return body_scale * AUTHORED_SUSPENSION_Z + (
        wheel_radius - body_scale * AUTHORED_WHEEL_RADIUS
    )


def _scale_vehicle_body(root: ET.Element, scale: float, mesh_names: set[str]) -> None:
    """Scale the authored chassis uniformly: lengths, meshes, and inertias.

    Positions, box sizes, and mesh scales of the chassis subtree are scaled;
    masses are kept, so inertias scale with the square. Wheels, whose radius,
    width, placement, and inertia come from ``VehicleConfig``, are left to
    the code that follows.
    """

    if scale == 1.0:
        return

    def scaled(value: str, factor: float) -> str:
        return _format_numbers(tuple(float(item) * factor for item in value.split()))

    wheel_bodies = {"wheel_fl", "wheel_fr", "wheel_bl", "wheel_br"}
    chassis = root.find(f".//body[@name='{MODEL_NAMES.chassis_body}']")
    if chassis is None:
        raise RuntimeError("vehicle template has no named chassis body")
    chassis_pos = chassis.get("pos")

    def visit(element: ET.Element, in_wheel: bool) -> None:
        in_wheel = in_wheel or (element.tag == "body" and element.get("name") in wheel_bodies)
        if in_wheel and element.tag in ("inertial", "geom"):
            pass  # set from VehicleConfig below
        else:
            if "pos" in element.attrib:
                element.set("pos", scaled(element.get("pos", ""), scale))
            if (
                element.tag == "geom"
                and element.get("type") == "box"
                and "size" in element.attrib
            ):
                element.set("size", scaled(element.get("size", ""), scale))
            if "fromto" in element.attrib:
                element.set("fromto", scaled(element.get("fromto", ""), scale))
            if element.tag == "inertial" and "diaginertia" in element.attrib:
                element.set("diaginertia", scaled(element.get("diaginertia", ""), scale**2))
        for child in element:
            visit(child, in_wheel)

    visit(chassis, False)
    if chassis_pos is not None:
        chassis.set("pos", chassis_pos)  # the spawn pose, not a body dimension
    wheel_meshes = _wheel_mesh_names(root)
    for mesh in root.findall("./asset/mesh"):
        name = mesh.get("name")
        if name not in mesh_names or name in wheel_meshes:
            continue  # track meshes; the wheels are scaled with their radius below
        mesh.set("scale", scaled(mesh.get("scale", "1 1 1"), scale))


def _collision_heightfield_shape(
    track: object,
    minimum_spacing: float,
) -> tuple[int, int]:
    """Choose a bounds-preserving collision grid for a dense TrackSpec.

    MuJoCo exposes a fixed ``mjMAXCONPAIR`` candidate limit for each
    heightfield/geom pair.  A visual field finer than the colliding vehicle
    geoms can exceed that limit without adding useful contact fidelity.  This
    helper caps only the collision grid; the textured visual mesh, task
    sampling, depth rendering, and replay assets retain the authored field.
    """

    if not math.isfinite(minimum_spacing) or minimum_spacing < 0.0:
        raise ValueError(
            "minimum_collision_heightfield_spacing must be finite and non-negative"
        )
    rows, columns = (int(value) for value in track.shape)
    if minimum_spacing == 0.0:
        return rows, columns
    bounds = track.bounds

    def samples(count: int, span: float) -> int:
        intervals = max(1, min(count - 1, int(math.floor(span / minimum_spacing))))
        return intervals + 1

    return (
        samples(rows, float(bounds.y_max) - float(bounds.y_min)),
        samples(columns, float(bounds.x_max) - float(bounds.x_min)),
    )


def _sample_heightfield_grid(
    values: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Sample a grid at exact endpoint-preserving, evenly spaced indices."""

    if values.shape == shape:
        return values
    rows = np.unique(np.rint(np.linspace(0, values.shape[0] - 1, shape[0])).astype(np.int64))
    columns = np.unique(np.rint(np.linspace(0, values.shape[1] - 1, shape[1])).astype(np.int64))
    sampled = values[np.ix_(rows, columns)]
    if sampled.shape != shape:
        raise ValueError(
            "collision heightfield sampling produced an unexpected shape: "
            f"{sampled.shape} != {shape}"
        )
    return sampled


def _fragment_children(fragment: str, expected_container: str) -> list[ET.Element]:
    """Parse either raw children or one explicit asset/worldbody container."""

    if not fragment.strip():
        return []
    wrapped = ET.fromstring(f"<_fragment>{fragment}</_fragment>")
    children = list(wrapped)
    if len(children) == 1 and children[0].tag == expected_container:
        return [copy.deepcopy(child) for child in children[0]]
    if any(child.tag == expected_container for child in children):
        raise ValueError(
            f"{expected_container!r} must be the sole container or its children "
            "must be supplied directly"
        )
    return [copy.deepcopy(child) for child in children]


def _prop_geoms_xml(track: Any) -> str:
    """Static collision boxes for the track's placed props (none without props).

    Each box only pairs with the car's colliders (contype 1, conaffinity 0:
    world geoms never collide with each other or the terrain), so a prop costs
    a few box contacts per car, not a mesh.
    """

    placements = getattr(track, "props", ())
    if not placements:
        return ""
    from .props.placements import world_boxes

    geoms = []
    boxes = world_boxes(placements, np.asarray(track.heightfield_m), track.bounds)
    for index, box in enumerate(boxes):
        quaternion = (math.cos(box.yaw / 2), 0.0, 0.0, math.sin(box.yaw / 2))
        geoms.append(
            f'<geom name="prop_{index}" type="box" size="{_format_numbers(box.half)}" '
            f'pos="{_format_numbers(box.centre)}" quat="{_format_numbers(quaternion)}" '
            'contype="1" conaffinity="0" group="3" friction="0.9 0.005 0.0001" '
            'rgba="0.55 0.57 0.62 1"/>'
        )
    return "".join(geoms)


DEFAULT_TERRAIN_WORLDBODY = """
<geom name="terrain" type="plane" size="50 50 0.1"
      friction="1.2 0.01 0.0001" rgba="0.22 0.28 0.20 1"/>
"""


def build_scene_xml(
    vehicle_config: object | None = None,
    *,
    track: object | None = None,
    terrain_assets_xml: str | None = None,
    terrain_worldbody_xml: str | None = None,
    spawn_position: Sequence[float] | None = None,
    spawn_quaternion_wxyz: Sequence[float] | None = None,
    spawn_yaw: float = 0.0,
    spawn_index: int = 0,
    model_name: str = "roboracer_scene",
    collision_heightfield_shape: tuple[int, int] | None = None,
) -> str:
    """Build a complete MJCF scene around the reusable vehicle definition.

    A duck-typed :class:`~roboracer_sim.tracks.TrackSpec` can be supplied
    directly; its 16-bit heightfield is then referenced as an in-memory asset.
    Otherwise, ``terrain_assets_xml`` accepts asset children (or one ``<asset>``
    wrapper), and ``terrain_worldbody_xml`` accepts world-body children (or one
    ``<worldbody>`` wrapper).  Fragment-based track generators should name their
    contact geom ``terrain`` so :data:`MODEL_NAMES` remains valid across backends.
    """

    config = _coerce_vehicle_config(vehicle_config)
    if not model_name:
        raise ValueError("model_name cannot be empty")
    if spawn_index < 0:
        raise ValueError("spawn_index cannot be negative")

    if track is not None:
        if terrain_assets_xml is not None or terrain_worldbody_xml is not None:
            raise ValueError("track cannot be combined with explicit terrain XML fragments")
        try:
            terrain_assets_xml = track.scene_asset_xml(
                **(
                    {"heightfield_shape": collision_heightfield_shape}
                    if collision_heightfield_shape is not None
                    else {}
                )
            )
            terrain_position = track.mujoco_geom_position
            spawns = track.spawns
            surfaces = track.surfaces
        except AttributeError as exc:
            raise TypeError("track must implement the TrackSpec scene interface") from exc
        if spawn_index >= len(spawns):
            raise IndexError(
                f"spawn_index {spawn_index} is out of range for {len(spawns)} spawns"
            )
        minimum_traction = min(float(surface.traction_scale) for surface in surfaces)
        # MuJoCo mixes same-priority geom friction by component-wise maximum.
        # Keep terrain below every declared surface so accelerated backends can
        # set each wheel collision geom to its sampled traction coefficient.
        terrain_friction = max(1.0e-4, 0.25 * minimum_traction)
        terrain_worldbody_xml = (
            '<geom name="terrain" type="hfield" hfield="track_heightfield" '
            f'pos="{_format_numbers(terrain_position)}" '
            f'friction="{terrain_friction:.12g} 0.001 0.0001" group="3"/>'
        )
        terrain_worldbody_xml += _prop_geoms_xml(track)
        if hasattr(track, "mujoco_visual_obj_bytes"):
            terrain_worldbody_xml += (
                '<geom name="terrain_visual" type="mesh" mesh="track_visual_mesh" '
                f'pos="{_format_numbers(terrain_position)}" '
                'material="track_albedo_material" contype="0" conaffinity="0" '
                'group="2"/>'
            )
        spawn = spawns[spawn_index]
        if spawn_position is None:
            spawn_position = spawn.position
        if spawn_quaternion_wxyz is None and spawn_yaw == 0.0:
            spawn_quaternion_wxyz = spawn.quaternion_wxyz
    else:
        if terrain_assets_xml is None:
            terrain_assets_xml = ""
        if terrain_worldbody_xml is None:
            terrain_worldbody_xml = DEFAULT_TERRAIN_WORLDBODY

    if spawn_position is None:
        spawn_position = (0.0, 0.0, 0.12)
    if len(spawn_position) != 3:
        raise ValueError("spawn_position must contain x, y, and z")
    if spawn_quaternion_wxyz is not None:
        if spawn_yaw != 0.0:
            raise ValueError("spawn_quaternion_wxyz and spawn_yaw are mutually exclusive")
        if len(spawn_quaternion_wxyz) != 4:
            raise ValueError("spawn_quaternion_wxyz must contain w, x, y, and z")
        quaternion = tuple(float(value) for value in spawn_quaternion_wxyz)
        norm = math.sqrt(sum(value * value for value in quaternion))
        if norm <= 1e-12 or not math.isfinite(norm):
            raise ValueError("spawn_quaternion_wxyz must be finite and non-zero")
        quaternion = tuple(value / norm for value in quaternion)
    else:
        half_yaw = 0.5 * float(spawn_yaw)
        quaternion = (math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw))

    template_root = ET.parse(VEHICLE_XML_PATH).getroot()
    root = ET.Element("mujoco", {"model": model_name})
    ET.SubElement(
        root,
        "compiler",
        {
            "angle": "radian",
            "inertiafromgeom": "false",
            "autolimits": "true",
        },
    )
    ET.SubElement(
        root,
        "option",
        {
            "timestep": f"{config.physics_timestep:.12g}",
            "integrator": "implicitfast",
            # Pyramidal contact keeps MJX's constraint-solver JVP finite at
            # inactive contacts.  Elliptic cones differentiate a zero tangent
            # norm inside the Newton solver and contaminate the full step with
            # NaNs even when the vehicle is airborne.
            "cone": "pyramidal",
            "iterations": "20",
            "ls_iterations": "5",
        },
    )
    ET.SubElement(
        root,
        "statistic",
        {"center": "0 0 0.2", "extent": "2", "meansize": "0.1"},
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(
        visual,
        "global",
        {
            "azimuth": "-20",
            "elevation": "-20",
            "ellipsoidinertia": "true",
            "offwidth": "1280",
            "offheight": "720",
        },
    )

    default = template_root.find("default")
    if default is None:
        raise RuntimeError(f"vehicle template has no default section: {VEHICLE_XML_PATH}")
    root.append(copy.deepcopy(default))

    custom = ET.SubElement(root, "custom")
    ET.SubElement(
        custom,
        "numeric",
        {"name": "control_decimation", "data": str(config.control_decimation)},
    )
    ET.SubElement(
        custom,
        "numeric",
        {"name": "control_timestep", "data": f"{config.control_timestep:.12g}"},
    )
    if getattr(track, "props", ()):
        # MJX tests every prop box against every car collider each substep.
        # Its broad phase keeps only the nearest pairs of each kind (by
        # bounding sphere), so many props cost about as much as a few. Eight
        # covers a car touching several props at once; the terrain heightfield
        # is never culled.
        ET.SubElement(custom, "numeric", {"name": "max_geom_pairs", "data": "8"})

    asset = ET.SubElement(root, "asset")
    template_asset = template_root.find("asset")
    if template_asset is None:
        raise RuntimeError(f"vehicle template has no asset section: {VEHICLE_XML_PATH}")
    for child in template_asset:
        asset.append(copy.deepcopy(child))
    for child in _fragment_children(terrain_assets_xml, "asset"):
        asset.append(child)

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"name": "sun", "pos": "0 0 8", "dir": "0 0 -1", "directional": "true"},
    )
    for child in _fragment_children(terrain_worldbody_xml, "worldbody"):
        worldbody.append(child)
    template_worldbody = template_root.find("worldbody")
    if template_worldbody is None:
        raise RuntimeError(f"vehicle template has no worldbody: {VEHICLE_XML_PATH}")
    chassis = template_worldbody.find(f"body[@name='{MODEL_NAMES.chassis_body}']")
    if chassis is None:
        raise RuntimeError("vehicle template has no named chassis body")
    chassis = copy.deepcopy(chassis)
    chassis.set("pos", _format_numbers(spawn_position))
    chassis.set("quat", _format_numbers(quaternion))
    chassis.attrib.pop("euler", None)
    worldbody.append(chassis)

    for tag in ("equality", "tendon", "actuator", "sensor"):
        section = template_root.find(tag)
        if section is None:
            raise RuntimeError(f"vehicle template has no {tag} section")
        root.append(copy.deepcopy(section))

    _scale_vehicle_body(
        root,
        config.body_scale,
        {str(child.get("name")) for child in template_asset if child.tag == "mesh"},
    )

    steering_range = _format_numbers((-config.steering_limit, config.steering_limit))
    command_joint = root.find(f".//joint[@name='{MODEL_NAMES.steering_command_joint}']")
    if command_joint is None:
        raise RuntimeError(
            f"vehicle template has no joint {MODEL_NAMES.steering_command_joint!r}"
        )
    command_joint.set("range", steering_range)

    # Keep the compiled physical geometry consistent with VehicleConfig.  The
    # template is the real car (0.325 m wheelbase, 0.226 m track, 0.048 m
    # wheels), scaled by ``body_scale`` (above); scene generation relocates
    # the suspension roots, and sizes the wheel meshes and collision wheels
    # for other validated values.  The wheel meshes have Y as their axle:
    # radial X/Z follow the radius, the width follows ``body_scale``.
    half_wheelbase = 0.5 * config.wheelbase
    half_track = 0.5 * config.track_width
    suspension_z = suspension_mount_height(config.wheel_radius, config.body_scale)
    suspension_positions = {
        "suspension_fl": (half_wheelbase, half_track, suspension_z),
        "suspension_fr": (half_wheelbase, -half_track, suspension_z),
        "suspension_bl": (-half_wheelbase, half_track, suspension_z),
        "suspension_br": (-half_wheelbase, -half_track, suspension_z),
    }
    for body_name, body_position in suspension_positions.items():
        body = root.find(f".//body[@name='{body_name}']")
        if body is None:
            raise RuntimeError(f"vehicle template has no body {body_name!r}")
        body.set("pos", _format_numbers(body_position))

    radial_scale = config.wheel_radius / AUTHORED_WHEEL_RADIUS
    for mesh_name in sorted(_wheel_mesh_names(root)):
        visual_mesh = root.find(f"./asset/mesh[@name='{mesh_name}']")
        if visual_mesh is None:
            raise RuntimeError(f"vehicle template has no mesh {mesh_name!r}")
        authored_scale = tuple(
            float(value) for value in visual_mesh.get("scale", "1 1 1").split()
        )
        if len(authored_scale) != 3 or not all(map(math.isfinite, authored_scale)):
            raise RuntimeError("wheel visual mesh scale must contain three finite values")
        visual_mesh.set(
            "scale",
            _format_numbers(
                (
                    authored_scale[0] * radial_scale,
                    authored_scale[1] * config.body_scale,
                    authored_scale[2] * radial_scale,
                )
            ),
        )

    inertia_scale = radial_scale**2
    for visual_name, collision_name, wheel_name in zip(
        MODEL_NAMES.wheel_visual_geoms,
        MODEL_NAMES.wheel_collision_geoms,
        ("wheel_fl", "wheel_fr", "wheel_bl", "wheel_br"),
        strict=True,
    ):
        visual_geom = root.find(f".//geom[@name='{visual_name}']")
        collision_geom = root.find(f".//geom[@name='{collision_name}']")
        wheel_body = root.find(f".//body[@name='{wheel_name}']")
        if visual_geom is None or collision_geom is None or wheel_body is None:
            raise RuntimeError(f"vehicle template is missing geometry for {wheel_name!r}")
        if visual_geom.get("type") != "mesh":
            raise RuntimeError(f"wheel visual {visual_name!r} must be a mesh")
        collision_geom.set("size", f"{config.wheel_radius:.12g}")
        half_width = AUTHORED_WHEEL_HALF_WIDTH * config.body_scale
        collision_geom.set("fromto", _format_numbers((0, -half_width, 0, 0, half_width, 0)))
        wheel_inertial = wheel_body.find("inertial")
        if wheel_inertial is None:
            raise RuntimeError(f"wheel body {wheel_name!r} has no explicit inertia")
        base_inertia = tuple(
            float(value) for value in wheel_inertial.get("diaginertia", "").split()
        )
        if len(base_inertia) != 3:
            raise RuntimeError(f"wheel body {wheel_name!r} needs diagonal inertia")
        wheel_inertial.set(
            "diaginertia",
            _format_numbers(tuple(value * inertia_scale for value in base_inertia)),
        )

    # Wheel-hinge rotor inertia, damping, and friction are authored for the
    # template's wheel. Felt at the ground they grow as 1/r^2 (and 1/r), so scale
    # them with the wheel to keep launch and coasting behaviour unchanged.
    wheel_ratio = config.wheel_radius / AUTHORED_WHEEL_RADIUS
    hinge_default = root.find("./default//default[@class='vehicle_wheel_hinge']/joint")
    if hinge_default is None:
        raise RuntimeError("vehicle template has no wheel-hinge joint defaults")
    for joint_name in MODEL_NAMES.wheel_joints:
        joint = root.find(f".//joint[@name='{joint_name}']")
        if joint is None:
            raise RuntimeError(f"vehicle template has no joint {joint_name!r}")
        for attribute, power in (("armature", 2), ("damping", 2), ("frictionloss", 1)):
            value = float(joint.get(attribute, hinge_default.get(attribute, "0")))
            joint.set(attribute, f"{value * wheel_ratio**power:.12g}")

    inner_left, inner_right = ackermann_steering_angles(
        config.steering_limit,
        wheelbase=config.wheelbase,
        track_width=config.track_width,
    )
    inner_limit = 1.02 * max(abs(float(inner_left)), abs(float(inner_right)))
    wheel_steering_range = _format_numbers((-inner_limit, inner_limit))
    for joint_name in MODEL_NAMES.steering_joints:
        joint = root.find(f".//joint[@name='{joint_name}']")
        if joint is None:
            raise RuntimeError(f"vehicle template has no joint {joint_name!r}")
        joint.set("range", wheel_steering_range)

    steering_actuator = root.find(".//actuator/position[@name='steering_position']")
    speed_actuators = [
        root.find(f".//actuator/velocity[@name='{name}']") for name in MODEL_NAMES.actuators[1:]
    ]
    if steering_actuator is None or any(item is None for item in speed_actuators):
        raise RuntimeError("vehicle template is missing its steering or wheel actuators")
    steering_actuator.set("ctrlrange", steering_range)
    speed_range = _format_numbers((config.minimum_target_speed, config.maximum_target_speed))
    for speed_actuator in speed_actuators:
        assert speed_actuator is not None
        speed_actuator.set("ctrlrange", speed_range)
        speed_actuator.set("gear", f"{config.wheel_radius:.12g}")
    left_coefficients, right_coefficients = ackermann_polynomial_coefficients(
        wheelbase=config.wheelbase,
        track_width=config.track_width,
    )
    left_equality = root.find(".//equality/joint[@name='ackermann_left']")
    right_equality = root.find(".//equality/joint[@name='ackermann_right']")
    if left_equality is None or right_equality is None:
        raise RuntimeError("vehicle template is missing Ackermann equality constraints")
    left_equality.set("polycoef", _format_numbers(left_coefficients))
    right_equality.set("polycoef", _format_numbers(right_coefficients))

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", short_empty_elements=True)


def vehicle_asset_bytes() -> dict[str, bytes]:
    """Return mesh assets for ``MjModel.from_xml_string(..., assets=...)``."""

    template_root = ET.parse(VEHICLE_XML_PATH).getroot()
    assets: dict[str, bytes] = {}
    for mesh in template_root.findall("./asset/mesh"):
        filename = mesh.get("file")
        if not filename:
            continue
        path = ASSET_ROOT / filename
        assets[filename] = path.read_bytes()
    return assets


def load_mujoco_model(
    vehicle_config: object | None = None,
    *,
    track: object | None = None,
    terrain_assets_xml: str | None = None,
    terrain_worldbody_xml: str | None = None,
    terrain_asset_bytes: Mapping[str, bytes] | None = None,
    spawn_position: Sequence[float] | None = None,
    spawn_quaternion_wxyz: Sequence[float] | None = None,
    spawn_yaw: float = 0.0,
    spawn_index: int = 0,
    model_name: str = "roboracer_scene",
    minimum_collision_heightfield_spacing: float = 0.0,
) -> Any:
    """Compile and return a native ``mujoco.MjModel`` lazily."""

    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError("MuJoCo is required to compile a RoboRacer scene") from exc

    xml, assets = scene_source(
        vehicle_config,
        track=track,
        terrain_assets_xml=terrain_assets_xml,
        terrain_worldbody_xml=terrain_worldbody_xml,
        terrain_asset_bytes=terrain_asset_bytes,
        spawn_position=spawn_position,
        spawn_quaternion_wxyz=spawn_quaternion_wxyz,
        spawn_yaw=spawn_yaw,
        spawn_index=spawn_index,
        model_name=model_name,
        minimum_collision_heightfield_spacing=minimum_collision_heightfield_spacing,
    )
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    apply_exact_heightfield(model, track)
    return model


def scene_source(
    vehicle_config: object | None = None,
    *,
    track: object | None = None,
    terrain_assets_xml: str | None = None,
    terrain_worldbody_xml: str | None = None,
    terrain_asset_bytes: Mapping[str, bytes] | None = None,
    spawn_position: Sequence[float] | None = None,
    spawn_quaternion_wxyz: Sequence[float] | None = None,
    spawn_yaw: float = 0.0,
    spawn_index: int = 0,
    model_name: str = "roboracer_scene",
    minimum_collision_heightfield_spacing: float = 0.0,
) -> tuple[str, dict[str, bytes]]:
    """The scene MJCF and its asset files, as :func:`load_mujoco_model` compiles them."""

    assets = vehicle_asset_bytes()
    collision_heightfield_shape: tuple[int, int] | None = None
    if track is not None:
        try:
            collision_heightfield_shape = _collision_heightfield_shape(
                track,
                minimum_collision_heightfield_spacing,
            )
            authored_shape = tuple(int(value) for value in track.shape)
            if collision_heightfield_shape == authored_shape:
                assets["track_heightfield.png"] = track.heightfield_png_bytes()
                collision_heightfield_shape = None
            else:
                assets["track_heightfield.png"] = track.heightfield_png_bytes(
                    max_rows=collision_heightfield_shape[0],
                    max_columns=collision_heightfield_shape[1],
                )
            assets["track_albedo.png"] = track.albedo_png_bytes()
            assets["track_visual.obj"] = track.mujoco_visual_obj_bytes()
        except AttributeError as exc:
            raise TypeError("track must implement the TrackSpec scene interface") from exc
    if terrain_asset_bytes:
        overlap = assets.keys() & terrain_asset_bytes.keys()
        if overlap:
            raise ValueError(f"terrain assets collide with vehicle assets: {sorted(overlap)}")
        assets.update(terrain_asset_bytes)
    xml = build_scene_xml(
        vehicle_config,
        track=track,
        terrain_assets_xml=terrain_assets_xml,
        terrain_worldbody_xml=terrain_worldbody_xml,
        spawn_position=spawn_position,
        spawn_quaternion_wxyz=spawn_quaternion_wxyz,
        spawn_yaw=spawn_yaw,
        spawn_index=spawn_index,
        model_name=model_name,
        collision_heightfield_shape=collision_heightfield_shape,
    )
    return xml, assets


def apply_exact_heightfield(model: Any, track: object | None) -> None:
    """Replace the PNG-decoded heightfield samples with the track's exact values."""

    import mujoco

    if track is not None:
        # MuJoCo currently decodes even a 16-bit PNG hfield through an
        # eight-bit internal image path.  Replace those decoded samples with
        # TrackSpec's exact normalized values so physics, road-frame sampling,
        # Warp rendering, and browser assets all originate from one field.
        try:
            normalized, _, _ = track.normalized_heightfield()
        except AttributeError as exc:
            raise TypeError("track must implement the TrackSpec scene interface") from exc
        heightfield_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, "track_heightfield")
        )
        if heightfield_id < 0:
            raise ValueError("compiled track scene is missing 'track_heightfield'")
        row_count = int(model.hfield_nrow[heightfield_id])
        column_count = int(model.hfield_ncol[heightfield_id])
        expected_shape = (row_count, column_count)
        values = np.asarray(normalized, dtype=model.hfield_data.dtype)
        values = _sample_heightfield_grid(values, expected_shape)
        if values.shape != expected_shape:
            raise ValueError(
                "TrackSpec heightfield shape does not match compiled MuJoCo hfield: "
                f"{values.shape} != {expected_shape}"
            )
        start = int(model.hfield_adr[heightfield_id])
        stop = start + row_count * column_count
        model.hfield_data[start:stop] = values.reshape(-1)


def resolve_model_ids(model: Any, names: ModelNames = MODEL_NAMES) -> ModelIds:
    """Resolve all backend-relevant names and fail on an incomplete scene."""

    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError("MuJoCo is required to resolve model names") from exc

    def one(object_type: Any, name: str) -> int:
        identifier = int(mujoco.mj_name2id(model, object_type, name))
        if identifier < 0:
            raise ValueError(f"compiled model is missing {name!r}")
        return identifier

    return ModelIds(
        chassis_body=one(mujoco.mjtObj.mjOBJ_BODY, names.chassis_body),
        wheel_bodies=tuple(one(mujoco.mjtObj.mjOBJ_BODY, name) for name in names.wheel_bodies),
        steering_command_joint=one(
            mujoco.mjtObj.mjOBJ_JOINT,
            names.steering_command_joint,
        ),
        steering_joints=tuple(
            one(mujoco.mjtObj.mjOBJ_JOINT, name) for name in names.steering_joints
        ),
        suspension_joints=tuple(
            one(mujoco.mjtObj.mjOBJ_JOINT, name) for name in names.suspension_joints
        ),
        wheel_joints=tuple(one(mujoco.mjtObj.mjOBJ_JOINT, name) for name in names.wheel_joints),
        wheel_collision_geoms=tuple(
            one(mujoco.mjtObj.mjOBJ_GEOM, name) for name in names.wheel_collision_geoms
        ),
        chassis_collision_geom=one(
            mujoco.mjtObj.mjOBJ_GEOM,
            names.chassis_collision_geom,
        ),
        terrain_geom=one(mujoco.mjtObj.mjOBJ_GEOM, names.terrain_geom),
        cameras=tuple(one(mujoco.mjtObj.mjOBJ_CAMERA, name) for name in names.cameras),
        actuators=tuple(one(mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in names.actuators),
    )


def step_mujoco_control(
    model: Any,
    data: Any,
    physical_action: Any,
    *,
    vehicle_config: object | None = None,
    control_decimation: int | None = None,
) -> None:
    """Apply one physical control and execute the configured physics substeps."""

    config = _coerce_vehicle_config(vehicle_config)
    if control_decimation is None:
        control_decimation = config.control_decimation
    if control_decimation < 1:
        raise ValueError("control_decimation must be at least one")
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError("MuJoCo is required to step a RoboRacer scene") from exc
    controls = clip_physical_action(physical_action, config)
    # The public action remains ``(steering, target speed)``.  Internally the
    # target is broadcast to four wheel actuators so racing environments can
    # independently scale each wheel on split-traction surfaces.
    data.ctrl[0] = controls[0]
    data.ctrl[1:] = controls[1]
    mujoco.mj_step(model, data, nstep=control_decimation)
