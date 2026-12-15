import { describe, expect, it, vi } from "vitest";
import * as THREE from "three";

import {
  applySensorCamera,
  applyVehicleJoints,
  bindVehicleJoints,
  chasePointToLocal,
  chasePointToWorld,
  contiguousTrailStart,
  LiveTrailBuffer,
  disposeObjectResources,
  prepareSurfaceOverlay,
  replayAssetURL,
} from "../src/scene";
import { ReplayAPI } from "../src/api";
import type { RolloutManifest } from "../src/types";

function assetManifest(sha256: string): RolloutManifest {
  return {
    schema_version: 1,
    run_id: "same-live-run",
    status: "complete",
    created_at: "2026-01-01T00:00:00Z",
    track: { id: "rock_garden", version: "1.0.0", hash: "track-hash" },
    timestep: 0.02,
    frame_count: 1,
    chunk_size: 1,
    fields: { position: { dtype: "<f4", shape: [3] } },
    chunks: [
      { index: 0, file: "chunks/frames-000000.npz", start: 0, count: 1, bytes: 1, sha256: "chunk" },
    ],
    assets: [
      { path: "vehicle/vehicle.glb", bytes: 123, sha256, media_type: "model/gltf-binary" },
    ],
    config: {},
    policy: {},
    seed: 0,
  };
}

describe("ReplayScene immutable asset URLs", () => {
  it("changes the vehicle URL when its manifest hash changes under the same run ID", () => {
    const api = new ReplayAPI("/api");
    const before = replayAssetURL(assetManifest("old-vehicle-sha"), api, "vehicle/vehicle.glb");
    const after = replayAssetURL(assetManifest("new-vehicle-sha"), api, "vehicle/vehicle.glb");

    expect(before).toBe(
      "/api/runs/same-live-run/assets/vehicle/vehicle.glb?v=old-vehicle-sha",
    );
    expect(after).toBe(
      "/api/runs/same-live-run/assets/vehicle/vehicle.glb?v=new-vehicle-sha",
    );
    expect(after).not.toBe(before);
  });

  it("uses a stable manifest fallback only when an asset descriptor lacks a hash", () => {
    const manifest = assetManifest("");
    const url = replayAssetURL(manifest, new ReplayAPI("/api"), "vehicle/vehicle.glb");
    expect(url).toBe("/api/runs/same-live-run/assets/vehicle/vehicle.glb?v=1-track-hash");
  });
});

describe("ReplayScene interactive chase rig", () => {
  it("round-trips zoomed and panned camera points through the vehicle frame", () => {
    const vehiclePosition = new THREE.Vector3(4.2, 0.7, -3.1);
    const vehicleQuaternion = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(0.11, 1.02, -0.08),
    );
    const localCamera = new THREE.Vector3(-5.4, 2.3, 1.1);
    const localTarget = new THREE.Vector3(0.8, 0.35, -0.7);

    const worldCamera = chasePointToWorld(
      localCamera,
      vehiclePosition,
      vehicleQuaternion,
    );
    const worldTarget = chasePointToWorld(
      localTarget,
      vehiclePosition,
      vehicleQuaternion,
    );

    expect(chasePointToLocal(
      worldCamera,
      vehiclePosition,
      vehicleQuaternion,
    ).distanceTo(localCamera)).toBeLessThan(1e-12);
    expect(chasePointToLocal(
      worldTarget,
      vehiclePosition,
      vehicleQuaternion,
    ).distanceTo(localTarget)).toBeLessThan(1e-12);
  });

  it("keeps the customized rig relative to a translated and rotated car", () => {
    const localCamera = new THREE.Vector3(-4.7, 1.8, 0.9);
    const firstPosition = new THREE.Vector3(0, 0.2, 0);
    const firstRotation = new THREE.Quaternion();
    const firstWorld = chasePointToWorld(localCamera, firstPosition, firstRotation);

    const nextPosition = new THREE.Vector3(3, 0.5, -2);
    const nextRotation = new THREE.Quaternion().setFromAxisAngle(
      new THREE.Vector3(0, 1, 0),
      Math.PI / 2,
    );
    const nextWorld = chasePointToWorld(localCamera, nextPosition, nextRotation);

    expect(firstWorld.toArray()).toEqual([-4.7, 2, 0.9]);
    expect(chasePointToLocal(
      nextWorld,
      nextPosition,
      nextRotation,
    ).distanceTo(localCamera)).toBeLessThan(1e-12);
    expect(nextWorld.distanceTo(firstWorld)).toBeGreaterThan(1);
  });
});

describe("ReplayScene sensor camera", () => {
  it("uses the recorded chassis-local downward camera transform", () => {
    const frustum = new THREE.Group();
    applySensorCamera(frustum, {
      name: "terrain_depth",
      position: [0.26, 0, 0.36],
      forward: [Math.cos(Math.PI / 180 * 32), 0, -Math.sin(Math.PI / 180 * 32)],
      up: [Math.sin(Math.PI / 180 * 32), 0, Math.cos(Math.PI / 180 * 32)],
      fovy: 60,
      near: 0.1,
      far: 4,
    });

    expect(frustum.position.x).toBeCloseTo(0.26);
    expect(frustum.position.y).toBeCloseTo(0.36);
    expect(frustum.position.z).toBeCloseTo(0);
    const forward = new THREE.Vector3(1, 0, 0).applyQuaternion(frustum.quaternion);
    expect(forward.x).toBeCloseTo(Math.cos(Math.PI / 180 * 32));
    expect(forward.y).toBeCloseTo(-Math.sin(Math.PI / 180 * 32));
    expect(forward.z).toBeCloseTo(0);
  });
});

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

interface NestedArticulatedVehicle {
  readonly root: THREE.Group;
  readonly frontLeftMarker: THREE.Mesh;
}

/** Mirror the MJCF wheel body tree used by the packaged vehicle GLB. */
function nestedArticulatedVehicle(): NestedArticulatedVehicle {
  const root = articulatedVehicle();
  for (const side of ["fl", "fr"] as const) {
    const suspension = root.getObjectByName(`wheel_${side}_suspension`) as THREE.Group;
    const steering = root.getObjectByName(`wheel_${side}_steering`) as THREE.Group;
    const wheel = root.getObjectByName(`wheel_${side}_throttle`) as THREE.Group;
    suspension.add(steering);
    steering.add(wheel);
  }
  for (const side of ["bl", "br"] as const) {
    const suspension = root.getObjectByName(`wheel_${side}_suspension`) as THREE.Group;
    const wheel = root.getObjectByName(`wheel_${side}_throttle`) as THREE.Group;
    suspension.add(wheel);
  }

  // An offset, non-axisymmetric visual makes rotation about the wheel's Y axis
  // observable through both its world position and orientation.
  const frontLeftMarker = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.012, 0.018));
  frontLeftMarker.name = "wheel_fl_rotation_marker";
  frontLeftMarker.position.set(0.09, 0, 0.035);
  const frontLeftWheel = root.getObjectByName("wheel_fl_throttle") as THREE.Group;
  frontLeftWheel.add(frontLeftMarker);
  root.rotation.x = -Math.PI / 2;
  return { root, frontLeftMarker };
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

  it("composes nested front steering and wheel spin and reapplies from bind pose", () => {
    const { root, frontLeftMarker } = nestedArticulatedVehicle();
    const bindings = bindVehicleJoints(root);

    // Exercise a different first frame so the final result also catches
    // accidental transform accumulation between replay frames.
    applyVehicleJoints(bindings, {
      steering_angles: [-0.41, 0.2],
      suspension_displacements: [-0.009, 0, 0, 0],
      wheel_angles: [7.3, 0, 0, 0],
    });

    const steeringAngle = 0.37;
    const suspensionDisplacement = 0.012;
    const wheelAngle = 1.1;
    applyVehicleJoints(bindings, {
      steering_angles: [steeringAngle, 0],
      suspension_displacements: [suspensionDisplacement, 0, 0, 0],
      wheel_angles: [wheelAngle, 0, 0, 0],
    });
    root.updateMatrixWorld(true);

    const expectedPosition = new THREE.Vector3(0.09, 0, 0.035)
      .applyAxisAngle(new THREE.Vector3(0, 1, 0), wheelAngle)
      .applyAxisAngle(new THREE.Vector3(0, 0, 1), steeringAngle)
      .add(new THREE.Vector3(0.24, 0.22, 0.0488 + suspensionDisplacement))
      .applyAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
    const actualPosition = frontLeftMarker.getWorldPosition(new THREE.Vector3());
    expect(actualPosition.distanceTo(expectedPosition)).toBeLessThan(1e-6);

    const expectedOrientation = new THREE.Quaternion()
      .setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2)
      .multiply(new THREE.Quaternion().setFromAxisAngle(
        new THREE.Vector3(0, 0, 1),
        steeringAngle,
      ))
      .multiply(new THREE.Quaternion().setFromAxisAngle(
        new THREE.Vector3(0, 1, 0),
        wheelAngle,
      ));
    const actualOrientation = frontLeftMarker.getWorldQuaternion(new THREE.Quaternion());
    expect(actualOrientation.angleTo(expectedOrientation)).toBeLessThan(1e-6);
  });

  it("moves an off-axis wheel marker when wheel qpos changes", () => {
    const { root, frontLeftMarker } = nestedArticulatedVehicle();
    const bindings = bindVehicleJoints(root);
    const stationaryFrame = {
      steering_angles: [0, 0],
      suspension_displacements: [0, 0, 0, 0],
      wheel_angles: [0, 0, 0, 0],
    };

    applyVehicleJoints(bindings, stationaryFrame);
    root.updateMatrixWorld(true);
    const before = frontLeftMarker.getWorldPosition(new THREE.Vector3());

    applyVehicleJoints(bindings, {
      ...stationaryFrame,
      wheel_angles: [Math.PI / 2, 0, 0, 0],
    });
    root.updateMatrixWorld(true);
    const after = frontLeftMarker.getWorldPosition(new THREE.Vector3());

    expect(after.distanceTo(before)).toBeGreaterThan(0.1);
    expect(before.x).toBeCloseTo(0.33);
    expect(before.y).toBeCloseTo(0.0838);
    expect(after.x).toBeCloseTo(0.275);
    expect(after.y).toBeCloseTo(-0.0412);
  });

  it("keeps the authored wheel faces outward through the browser basis transform", () => {
    const asset = new THREE.Group();
    asset.rotation.x = -Math.PI / 2;

    // MuJoCo canonicalizes the authored STL into this representative right-side
    // mesh mount. The authored outer direction is the vector that this mount
    // maps to vehicle -Y. Left visuals prepend the authored half-turn about Z.
    const rightMount = new THREE.Quaternion(
      -0.04259666585244945,
      -0.04260078736716072,
      0.7058175995644158,
      0.705827325285072,
    ).normalize();
    const sourceOutward = new THREE.Vector3(0, -1, 0)
      .applyQuaternion(rightMount.clone().invert());
    const halfTurnZ = new THREE.Quaternion().setFromAxisAngle(
      new THREE.Vector3(0, 0, 1),
      Math.PI,
    );

    const leftVisual = new THREE.Group();
    leftVisual.quaternion.copy(halfTurnZ).multiply(rightMount);
    const rightVisual = new THREE.Group();
    rightVisual.quaternion.copy(rightMount);
    asset.add(leftVisual, rightVisual);

    const leftVehicleOutward = sourceOutward.clone().applyQuaternion(leftVisual.quaternion);
    const rightVehicleOutward = sourceOutward.clone().applyQuaternion(rightVisual.quaternion);
    expect(leftVehicleOutward.distanceTo(new THREE.Vector3(0, 1, 0))).toBeLessThan(1e-6);
    expect(rightVehicleOutward.distanceTo(new THREE.Vector3(0, -1, 0))).toBeLessThan(1e-6);

    asset.updateMatrixWorld(true);
    const leftBrowserOutward = sourceOutward.clone().transformDirection(leftVisual.matrixWorld);
    const rightBrowserOutward = sourceOutward.clone().transformDirection(rightVisual.matrixWorld);
    expect(leftBrowserOutward.distanceTo(new THREE.Vector3(0, 0, -1))).toBeLessThan(1e-6);
    expect(rightBrowserOutward.distanceTo(new THREE.Vector3(0, 0, 1))).toBeLessThan(1e-6);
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

describe("terrain albedo texture", () => {
  it("maps Z-up track x/y onto pixel centres and replaces vertex colours", async () => {
    const { applyAlbedoTexture } = await import("../src/scene");
    const geometry = new THREE.BufferGeometry();
    // A 2 x 3 m terrain patch in Z-up track coordinates.
    const positions = new Float32Array([-1, 0, 0.2, 1, 0, 0.1, -1, 3, 0.0, 1, 3, 0.4]);
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(12), 3));
    geometry.setIndex([0, 1, 2, 2, 1, 3]);
    const mesh = new THREE.Mesh(
      geometry,
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.7,
        side: THREE.DoubleSide,
        flatShading: true,
      }),
    );
    const root = new THREE.Group();
    root.add(mesh);
    const texture = new THREE.Texture({ width: 5, height: 11 } as unknown as HTMLImageElement);

    expect(applyAlbedoTexture(root, texture, 8)).toBe(true);
    const uv = mesh.geometry.getAttribute("uv");
    expect(uv.getX(0)).toBeCloseTo(0.5 / 5);
    expect(uv.getY(0)).toBeCloseTo(0.5 / 11);
    expect(uv.getX(3)).toBeCloseTo(1 - 0.5 / 5);
    expect(uv.getY(3)).toBeCloseTo(1 - 0.5 / 11);
    const material = mesh.material as THREE.MeshStandardMaterial;
    expect(material.map).toBe(texture);
    expect(material.vertexColors).toBe(false);
    expect(material.roughness).toBeCloseTo(0.7);
    expect(material.side).toBe(THREE.DoubleSide);
    // Normals are generated because track GLBs omit them; unlit-black otherwise.
    const normal = mesh.geometry.getAttribute("normal");
    expect(normal).toBeDefined();
    expect(Math.abs(normal.getZ(0))).toBeGreaterThan(0.9);
    expect(texture.anisotropy).toBe(8);
    expect(texture.colorSpace).toBe(THREE.SRGBColorSpace);
  });

  it("leaves the terrain untouched without a usable image", async () => {
    const { applyAlbedoTexture } = await import("../src/scene");
    const root = new THREE.Group();
    root.add(new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial()));
    expect(applyAlbedoTexture(root, new THREE.Texture())).toBe(false);
  });
});

describe("terrain photo switch and colour decoding", () => {
  it("swaps between photo and per-cell materials", async () => {
    const { applyAlbedoTexture, setTerrainPhoto } = await import("../src/scene");
    const geometry = new THREE.PlaneGeometry(2, 2);
    const cells = new THREE.MeshStandardMaterial({ vertexColors: true });
    const mesh = new THREE.Mesh(geometry, cells);
    const root = new THREE.Group();
    root.add(mesh);
    const texture = new THREE.Texture({ width: 4, height: 4 } as unknown as HTMLImageElement);
    expect(applyAlbedoTexture(root, texture)).toBe(true);
    const photo = mesh.material;
    expect(photo).not.toBe(cells);
    expect(setTerrainPhoto(root, false)).toBe(true);
    expect(mesh.material).toBe(cells);
    setTerrainPhoto(root, true);
    expect(mesh.material).toBe(photo);
    expect(setTerrainPhoto(new THREE.Group(), true)).toBe(false);
  });

  it("decodes sRGB vertex colours to linear once", async () => {
    const { linearizeVertexColors, srgbToLinear } = await import("../src/scene");
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
    geometry.setAttribute(
      "color",
      new THREE.BufferAttribute(new Uint8Array([128, 255, 0]), 3, true),
    );
    const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial());
    linearizeVertexColors(mesh);
    linearizeVertexColors(mesh);
    const color = mesh.geometry.getAttribute("color");
    // 128/255 in sRGB is about 0.216 linear.
    expect(srgbToLinear(128 / 255)).toBeCloseTo(0.2158, 3);
    expect(color.getX(0)).toBeCloseTo(srgbToLinear(128 / 255), 5);
    expect(color.getY(0)).toBeCloseTo(1, 5);
    expect(color.getZ(0)).toBeCloseTo(0, 5);
  });
});

describe("checkpoint gate lines", () => {
  it("lies on the road across the gate width and follows banking", async () => {
    const { gateLineGeometry } = await import("../src/scene");
    // Gate centre 1 m above a road banked 30 degrees about the travel (+x) axis.
    const angle = Math.PI / 6;
    const up = [0, -Math.sin(angle), Math.cos(angle)];
    const lateral = [0, Math.cos(angle), Math.sin(angle)];
    const geometry = gateLineGeometry({
      position: [5, up[1]!, up[2]!],
      normal: [1, 0, 0],
      lateral_axis: lateral,
      up_axis: up,
      half_width: 1.2,
      half_height: 1,
    }, 0.08, 0);
    if (!geometry) throw new Error("no gate line");
    const position = geometry.getAttribute("position");
    // Three.js is Y-up: MuJoCo (x, y, z) -> (x, z, -y).
    const corners = Array.from({ length: 4 }, (_, i) => [
      position.getX(i), -position.getZ(i), position.getY(i),
    ]);
    const xs = corners.map((corner) => corner[0]!);
    expect(Math.max(...xs) - Math.min(...xs)).toBeCloseTo(0.08, 5);
    // Ends sit 1.2 m along the banked lateral axis from the road-level centre.
    const widths = corners.map((corner) => Math.hypot(corner[1]!, corner[2]! - 0));
    for (const width of widths) expect(width).toBeCloseTo(1.2, 5);
    const heights = corners.map((corner) => corner[2]!);
    expect(Math.max(...heights)).toBeCloseTo(1.2 * Math.sin(angle), 5);
    expect(Math.min(...heights)).toBeCloseTo(-1.2 * Math.sin(angle), 5);
  });

  it("falls back for gates without axes and skips bare points", async () => {
    const { gateLineGeometry } = await import("../src/scene");
    const geometry = gateLineGeometry(
      { position: [0, 0, 1.5], normal: [0, 1, 0], half_width: 1, half_height: 1 },
      0.1,
      0,
    );
    const position = geometry?.getAttribute("position");
    // Dropped to road level (z = 0.5); spans x = +/-1 across a +y-facing gate.
    expect(position?.getY(0)).toBeCloseTo(0.5, 5);
    expect(Math.abs(position?.getX(0) ?? 0)).toBeCloseTo(1, 5);
    expect(gateLineGeometry([1, 2, 3])).toBeNull();
  });
});

describe("ReplayScene live trail", () => {
  it("grows with streamed poses and draws the newest share of them", () => {
    const trail = new LiveTrailBuffer(100);
    for (let i = 0; i < 10; i += 1) trail.push(i, 0, 0, 0);
    expect(trail.count).toBe(10);
    expect(trail.range(30)).toEqual({ start: 7, count: 3 });
    expect(trail.range(0)).toEqual({ start: 10, count: 0 });
    expect(trail.range(100)).toEqual({ start: 0, count: 10 });
    expect(Array.from(trail.positions.subarray(27, 30))).toEqual([9, 0, 0]);
  });

  it("starts over when the run jumps to a new segment", () => {
    const trail = new LiveTrailBuffer(100);
    trail.push(1, 0, 0, 0);
    trail.push(2, 0, 0, 0);
    const { replaced } = trail.push(5, 0, 0, 1);
    expect(replaced).toBe(false);
    expect(trail.count).toBe(1);
    expect(trail.positions[0]).toBe(5);
  });

  it("keeps the newer half once full, and reports when to re-upload", () => {
    const trail = new LiveTrailBuffer(4, new Float32Array(12));
    for (let i = 0; i < 4; i += 1) expect(trail.push(i, 0, 0, 0)).toEqual({ replaced: false, shifted: false });
    expect(trail.push(4, 0, 0, 0)).toEqual({ replaced: false, shifted: true });
    expect(trail.count).toBe(3);
    expect([trail.positions[0], trail.positions[3], trail.positions[6]]).toEqual([2, 3, 4]);
  });
});
