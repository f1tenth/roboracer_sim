import { describe, expect, it, vi } from "vitest";
import * as THREE from "three";

import {
  applyVehicleJoints,
  bindVehicleJoints,
  contiguousTrailStart,
  disposeObjectResources,
  prepareSurfaceOverlay,
} from "../src/scene";

describe("ReplayScene lazy trail continuity", () => {
  it("starts after the most recent unloaded gap", () => {
    const loaded = Uint8Array.from([1, 1, 1, 0, 1, 1, 0, 1, 1]);
    expect(contiguousTrailStart(loaded, 8, 0)).toBe(7);
    expect(contiguousTrailStart(loaded, 5, 0)).toBe(4);
    expect(contiguousTrailStart(loaded, 2, 0)).toBe(0);
  });

  it("returns an empty range when the cursor frame is not loaded", () => {
    const loaded = Uint8Array.from([1, 1, 0]);
    expect(contiguousTrailStart(loaded, 2, 0)).toBe(3);
  });
});

describe("ReplayScene resource lifecycle", () => {
  it("disposes loaded geometry, materials, and textures", () => {
    const geometry = new THREE.BoxGeometry();
    const texture = new THREE.Texture();
    const material = new THREE.MeshStandardMaterial({ map: texture });
    const root = new THREE.Group();
    root.add(new THREE.Mesh(geometry, material));
    const geometryDispose = vi.spyOn(geometry, "dispose");
    const materialDispose = vi.spyOn(material, "dispose");
    const textureDispose = vi.spyOn(texture, "dispose");

    disposeObjectResources(root);

    expect(geometryDispose).toHaveBeenCalledOnce();
    expect(materialDispose).toHaveBeenCalledOnce();
    expect(textureDispose).toHaveBeenCalledOnce();
  });
});

describe("ReplayScene surface-label overlay", () => {
  it("renders above terrain as a translucent non-shadowing layer", () => {
    const material = new THREE.MeshStandardMaterial();
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(), material);
    const root = new THREE.Group();
    root.add(mesh);

    prepareSurfaceOverlay(root, false);

    expect(root.visible).toBe(false);
    expect(root.position.y).toBeCloseTo(0.018);
    expect(root.rotation.x).toBeCloseTo(-Math.PI / 2);
    expect(mesh.castShadow).toBe(false);
    expect(mesh.receiveShadow).toBe(false);
    expect(material.transparent).toBe(true);
    expect(material.opacity).toBeCloseTo(0.58);
    expect(material.depthWrite).toBe(false);
    expect(material.polygonOffset).toBe(true);
    expect(material.polygonOffsetFactor).toBe(-1);
  });
});

function articulatedVehicle(): THREE.Group {
  const root = new THREE.Group();
  const joints: Array<[string, "hinge" | "slide", [number, number, number]]> = [
    ["wheel_fl_steering", "hinge", [0, 0, 1]],
    ["wheel_fr_steering", "hinge", [0, 0, 1]],
    ["wheel_fl_suspension", "slide", [0, 0, 1]],
    ["wheel_fr_suspension", "slide", [0, 0, 1]],
    ["wheel_bl_suspension", "slide", [0, 0, 1]],
    ["wheel_br_suspension", "slide", [0, 0, 1]],
    ["wheel_fl_throttle", "hinge", [0, 1, 0]],
    ["wheel_fr_throttle", "hinge", [0, 1, 0]],
    ["wheel_bl_throttle", "hinge", [0, 1, 0]],
    ["wheel_br_throttle", "hinge", [0, 1, 0]],
  ];
  for (const [name, jointType, jointAxis] of joints) {
    const node = new THREE.Group();
    node.name = name;
    node.userData.jointType = jointType;
    node.userData.jointAxis = jointAxis;
    if (jointType === "slide") node.position.set(0.24, 0.22, 0.0488);
    root.add(node);
  }
  return root;
}

describe("ReplayScene MJCF vehicle articulation", () => {
  it("applies steering, suspension, and wheel qpos in stable wheel order", () => {
    const vehicle = articulatedVehicle();
    const bindings = bindVehicleJoints(vehicle);

    applyVehicleJoints(bindings, {
      steering_angles: [0.31, 0.24],
      suspension_displacements: [0.01, -0.02, 0.015, -0.005],
      wheel_angles: [1, 2, 3, 4],
    });

    const expected = new THREE.Quaternion();
    expected.setFromAxisAngle(new THREE.Vector3(0, 0, 1), 0.31);
    expect(vehicle.getObjectByName("wheel_fl_steering")?.quaternion.angleTo(expected))
      .toBeCloseTo(0);
    expected.setFromAxisAngle(new THREE.Vector3(0, 0, 1), 0.24);
    expect(vehicle.getObjectByName("wheel_fr_steering")?.quaternion.angleTo(expected))
      .toBeCloseTo(0);
    expect(vehicle.getObjectByName("wheel_fl_suspension")?.position.z).toBeCloseTo(0.0588);
    expect(vehicle.getObjectByName("wheel_fr_suspension")?.position.z).toBeCloseTo(0.0288);
    expect(vehicle.getObjectByName("wheel_bl_suspension")?.position.z).toBeCloseTo(0.0638);
    expect(vehicle.getObjectByName("wheel_br_suspension")?.position.z).toBeCloseTo(0.0438);
    for (const [name, angle] of [
      ["wheel_fl_throttle", 1],
      ["wheel_fr_throttle", 2],
      ["wheel_bl_throttle", 3],
      ["wheel_br_throttle", 4],
    ] as const) {
      expected.setFromAxisAngle(new THREE.Vector3(0, 1, 0), angle);
      expect(vehicle.getObjectByName(name)?.quaternion.angleTo(expected)).toBeCloseTo(0);
    }
  });

  it("reapplies values from the bind pose and converts Z-up only at the asset root", () => {
    const vehicle = articulatedVehicle();
    vehicle.rotation.x = -Math.PI / 2;
    const bindings = bindVehicleJoints(vehicle);
    applyVehicleJoints(bindings, {
      steering_angles: [0.3, 0.2],
      suspension_displacements: [0.02, 0, 0, 0],
      wheel_angles: [5, 0, 0, 0],
    });
    applyVehicleJoints(bindings, {
      steering_angles: [0.1, 0],
      suspension_displacements: [0.005, 0, 0, 0],
      wheel_angles: [0.25, 0, 0, 0],
    });

    const suspension = vehicle.getObjectByName("wheel_fl_suspension");
    expect(suspension?.position.z).toBeCloseTo(0.0538);
    vehicle.updateMatrixWorld(true);
    const worldAxis = new THREE.Vector3(0, 0, 1).transformDirection(vehicle.matrixWorld);
    expect(worldAxis.x).toBeCloseTo(0);
    expect(worldAxis.y).toBeCloseTo(1);
    expect(worldAxis.z).toBeCloseTo(0);
    const expectedWheel = new THREE.Quaternion().setFromAxisAngle(
      new THREE.Vector3(0, 1, 0),
      0.25,
    );
    expect(vehicle.getObjectByName("wheel_fl_throttle")?.quaternion.angleTo(expectedWheel))
      .toBeCloseTo(0);
  });

  it("rejects a vehicle asset whose MJCF joint metadata is incomplete", () => {
    const vehicle = articulatedVehicle();
    vehicle.remove(vehicle.getObjectByName("wheel_br_throttle") as THREE.Object3D);
    expect(() => bindVehicleJoints(vehicle)).toThrow(/wheel_br_throttle/);

    const wrongType = articulatedVehicle();
    const steering = wrongType.getObjectByName("wheel_fl_steering") as THREE.Object3D;
    steering.userData.jointType = "slide";
    expect(() => bindVehicleJoints(wrongType)).toThrow(/expected hinge/);
  });
});
