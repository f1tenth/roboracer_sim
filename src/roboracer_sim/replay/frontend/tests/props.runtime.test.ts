import * as THREE from "three";
import { describe, expect, it } from "vitest";

import {
  PropLayer,
  type PropLibrary,
  clampScale,
  placementMatrix,
  prepareGeometry,
  wrapAngle,
} from "../src/props";

describe("trackside props", () => {
  it("places a prop at MuJoCo (x, y) on the ground, turned about the vertical", () => {
    const matrix = placementMatrix({ type: "cone", x: 2, y: 3, yaw: Math.PI / 2, scale: 2 }, 0.5);
    const position = new THREE.Vector3();
    const rotation = new THREE.Quaternion();
    const scale = new THREE.Vector3();
    matrix.decompose(position, rotation, scale);
    expect(position.toArray()).toEqual([2, 0.5, -3]); // Three.js y-up, z = -MuJoCo y
    expect(scale.toArray()).toEqual([2, 2, 2]);
    // The prop's forward (MuJoCo +x) turns to MuJoCo +y, which is Three.js -z.
    const forward = new THREE.Vector3(1, 0, 0).applyQuaternion(rotation);
    expect(forward.x).toBeCloseTo(0, 6);
    expect(forward.z).toBeCloseTo(-1, 6);
  });

  it("wraps headings and clamps sizes", () => {
    expect(wrapAngle(3 * Math.PI)).toBeCloseTo(Math.PI, 6);
    expect(wrapAngle(-0.25)).toBeCloseTo(-0.25, 6);
    expect(clampScale(10)).toBe(4);
    expect(clampScale(0.01)).toBe(0.25);
  });

  it("turns authored z-up meshes y-up and their sRGB colours linear", () => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 1, 1, 0, 0, 0, 1, 0], 3));
    geometry.setAttribute(
      "color",
      new THREE.BufferAttribute(new Uint8Array([255, 128, 0, 255, 128, 0, 255, 128, 0]), 3, true),
    );
    prepareGeometry(geometry);
    const position = geometry.getAttribute("position");
    expect([position.getX(0), position.getY(0), position.getZ(0)].map((v) => Math.round(v))).toEqual([0, 1, 0]);
    const colour = geometry.getAttribute("color");
    expect(colour.getX(0)).toBeCloseTo(1, 4);
    expect(colour.getY(0)).toBeCloseTo(0.2158, 3); // sRGB 128 is linear 0.216
    expect(colour.getZ(0)).toBe(0);
  });

  it("draws each prop type as one instanced mesh", async () => {
    const scene = new THREE.Scene();
    const box = new THREE.BoxGeometry(0.1, 0.1, 0.1);
    const library = {
      material: new THREE.MeshStandardMaterial(),
      geometry: async () => box,
      type: () => undefined,
      load: async () => ({ categories: [], props: [], live_apply: false }),
      warm: () => undefined,
    } as unknown as PropLibrary;
    const layer = new PropLayer(
      {
        scene,
        camera: new THREE.PerspectiveCamera(),
        canvas: document.createElement("canvas"),
        renderer: {} as THREE.WebGLRenderer,
        controls: { enabled: true },
        terrain: () => null,
      },
      library,
    );
    await layer.set([
      { type: "cone", x: 0, y: 0, yaw: 0, scale: 1 },
      { type: "cone", x: 1, y: 0, yaw: 0, scale: 1 },
      { type: "tyre_red_3", x: 2, y: 0, yaw: 0, scale: 1 },
    ]);
    const meshes = layer.group.children as THREE.InstancedMesh[];
    expect(meshes.map((mesh) => [mesh.name, mesh.count])).toEqual([
      ["props:cone", 2],
      ["props:tyre_red_3", 1],
    ]);
    // Picking finds the placement under a ray, by its index.
    const raycaster = new THREE.Raycaster(new THREE.Vector3(1, 5, 0), new THREE.Vector3(0, -1, 0));
    expect(layer.pick(raycaster)).toBe(1);
    await layer.set([]);
    expect(layer.group.children).toHaveLength(0);
  });
});
