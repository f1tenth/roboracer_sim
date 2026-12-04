from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import pytest

from roboracer_sim.config import VehicleConfig
from roboracer_sim.model import (
    MODEL_NAMES,
    ackermann_polynomial_coefficients,
    ackermann_steering_angles,
    action_to_physical,
    build_scene_xml,
    normalized_action_to_physical,
    physical_action_to_normalized,
)


@dataclass(frozen=True)
class CustomVehicleConfig:
    physics_timestep: float = 0.001
    control_decimation: int = 8
    steering_limit: float = 0.42
    minimum_target_speed: float = -1.0
    maximum_target_speed: float = 7.0


def test_normalized_action_mapping_is_batched_clipped_and_invertible() -> None:
    config = CustomVehicleConfig()
    normalized = np.asarray(((-2.0, -2.0), (0.0, 0.0), (2.0, 2.0)))
    physical = normalized_action_to_physical(normalized, config)

    np.testing.assert_allclose(
        physical,
        ((-0.42, -1.0), (0.0, 3.0), (0.42, 7.0)),
    )
    np.testing.assert_allclose(
        physical_action_to_normalized(physical, config),
        ((-1.0, -1.0), (0.0, 0.0), (1.0, 1.0)),
    )
    np.testing.assert_allclose(
        action_to_physical(np.asarray((2.0, 99.0)), config, normalized=False),
        (0.42, 7.0),
    )


def test_action_mapping_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="trailing shape"):
        normalized_action_to_physical(np.zeros(3))


def test_action_mapping_is_jittable_and_vmappable_when_jax_is_available() -> None:
    jax = pytest.importorskip("jax", reason="JAX is not installed")
    jnp = pytest.importorskip("jax.numpy", reason="JAX is not installed")
    config = CustomVehicleConfig()
    actions = jnp.asarray(((-1.0, -1.0), (0.0, 0.0), (1.0, 1.0)))
    mapped = jax.jit(jax.vmap(lambda action: normalized_action_to_physical(action, config)))(
        actions
    )

    np.testing.assert_allclose(
        np.asarray(mapped),
        ((-0.42, -1.0), (0.0, 3.0), (0.42, 7.0)),
    )


def test_exact_ackermann_mapping_uses_the_inner_wheel() -> None:
    left, right = ackermann_steering_angles(0.25)
    assert left > right > 0

    left, right = ackermann_steering_angles(-0.25)
    assert right < left < 0

    left, right = ackermann_steering_angles(0.0)
    assert left == pytest.approx(0.0)
    assert right == pytest.approx(0.0)


def test_ackermann_polynomials_have_mirrored_even_terms() -> None:
    left, right = ackermann_polynomial_coefficients()
    assert left[0] == right[0] == 0.0
    assert left[1] == right[1] == 1.0
    assert left[2] == pytest.approx(-right[2])
    assert left[3] == pytest.approx(right[3])
    assert left[4] == pytest.approx(-right[4])


def test_generated_scene_has_repaired_vehicle_invariants() -> None:
    config = CustomVehicleConfig()
    root = ET.fromstring(build_scene_xml(config))

    compiler = root.find("compiler")
    option = root.find("option")
    assert compiler is not None and compiler.get("angle") == "radian"
    assert compiler.get("inertiafromgeom") == "false"
    assert option is not None and float(option.get("timestep", "nan")) == 0.001

    numerics = {node.get("name"): node.get("data") for node in root.findall("./custom/numeric")}
    assert numerics == {"control_decimation": "8", "control_timestep": "0.008"}

    for body in root.findall(".//body"):
        if body.find("joint") is not None or body.find("freejoint") is not None:
            assert body.find("inertial") is not None, body.get("name")

    visual_default = root.find("./default/default[@class='vehicle_visual']/geom")
    assert visual_default is not None and float(visual_default.get("mass", "nan")) == 0
    collision_default = root.find("./default/default[@class='vehicle_collision']/geom")
    assert collision_default is not None
    assert collision_default.get("contype") == "0"
    assert collision_default.get("conaffinity") == "1"
    for geom in root.findall(".//geom[@class='vehicle_visual'][@type='mesh']"):
        assert geom.get("contype") is None
        assert geom.get("conaffinity") is None

    # Each wheel draws the car's own tyre for its side (with rim and hub).
    for name, side in zip(
        MODEL_NAMES.wheel_visual_geoms, ("left", "right", "left", "right"), strict=True
    ):
        geom = root.find(f".//geom[@name='{name}']")
        assert geom is not None and geom.get("type") == "mesh"
        assert geom.get("mesh") == f"detail_wheel_{side}_tire"
        assert geom.get("size") is None
    # Default car: the wheel meshes (authored in mm for a 0.048 m tyre) are
    # scaled radially to the configured radius and across by the body scale.
    defaults = VehicleConfig()
    radial = defaults.wheel_radius / 0.048
    for mesh_name in (
        "detail_wheel_left_tire",
        "detail_wheel_right_rim",
        "detail_wheelhub_FL_0",
    ):
        wheel_mesh = root.find(f"./asset/mesh[@name='{mesh_name}']")
        assert wheel_mesh is not None and wheel_mesh.get("file") == f"car/{mesh_name}.stl"
        scale = tuple(float(value) for value in wheel_mesh.get("scale", "").split())
        assert scale == pytest.approx(
            (0.001 * radial, 0.001 * defaults.body_scale, 0.001 * radial)
        )
    half_width = 0.0235 * defaults.body_scale
    for name in MODEL_NAMES.wheel_collision_geoms:
        geom = root.find(f".//geom[@name='{name}']")
        assert geom is not None and geom.get("type") == "capsule"
        fromto = tuple(float(value) for value in geom.get("fromto", "").split())
        assert fromto == pytest.approx((0, -half_width, 0, 0, half_width, 0))

    steering = root.find(".//actuator/position[@name='steering_position']")
    assert steering is not None and steering.get("ctrlrange") == "-0.42 0.42"
    for name in MODEL_NAMES.actuators[1:]:
        speed = root.find(f".//actuator/velocity[@name='{name}']")
        assert speed is not None and speed.get("ctrlrange") == "-1 7"

    suspension_classes = {
        root.find(f".//joint[@name='{name}']").get("class")
        for name in MODEL_NAMES.suspension_joints
    }
    suspension_default = root.find("./default/default[@class='vehicle_suspension']/joint")
    assert suspension_classes == {"vehicle_suspension"}
    assert suspension_default is not None
    assert suspension_default.get("range") == "-0.03 0.025"  # the car's own travel


def test_scene_accepts_track_spec_protocol_and_uses_its_spawn() -> None:
    @dataclass(frozen=True)
    class Surface:
        traction_scale: float

    @dataclass(frozen=True)
    class Spawn:
        position: tuple[float, float, float]
        quaternion_wxyz: tuple[float, float, float, float]

    class Track:
        spawns = (Spawn((3.0, 4.0, 1.5), (0.5, 0.5, 0.5, 0.5)),)
        surfaces = (Surface(0.8), Surface(1.4))
        mujoco_geom_position = (1.0, 2.0, -0.25)

        @staticmethod
        def scene_asset_xml() -> str:
            return (
                '<hfield name="track_heightfield" file="track_heightfield.png" '
                'nrow="2" ncol="2" size="5 6 1 0.1"/>'
            )

    root = ET.fromstring(build_scene_xml(track=Track()))
    hfield = root.find("./asset/hfield[@name='track_heightfield']")
    terrain = root.find("./worldbody/geom[@name='terrain']")
    chassis = root.find(".//body[@name='chassis']")
    assert hfield is not None and hfield.get("file") == "track_heightfield.png"
    assert terrain is not None and terrain.get("pos") == "1 2 -0.25"
    assert float(terrain.get("friction", "").split()[0]) == pytest.approx(0.2)
    assert chassis is not None and chassis.get("pos") == "3 4 1.5"
    assert chassis.get("quat") == "0.5 0.5 0.5 0.5"


def test_stable_model_names_are_unique() -> None:
    name_groups = (
        MODEL_NAMES.wheel_bodies,
        MODEL_NAMES.steering_joints,
        MODEL_NAMES.suspension_joints,
        MODEL_NAMES.wheel_joints,
        MODEL_NAMES.wheel_collision_geoms,
        MODEL_NAMES.wheel_visual_geoms,
        MODEL_NAMES.cameras,
        MODEL_NAMES.actuators,
    )
    for names in name_groups:
        assert len(names) == len(set(names))
