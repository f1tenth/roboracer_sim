import * as THREE from "three";
import { describe, expect, it } from "vitest";

import { TerrainHeights, terrainHeights, terrainHit } from "../src/ground";
import { clearance, standingHeight } from "../src/props";
import type { PropType } from "../src/types";

/** A bumpy heightfield-like terrain: z-up grid rotated y-up, like the track GLBs. */
function bumpyTerrain(): THREE.Object3D {
  const geometry = new THREE.PlaneGeometry(10, 8, 100, 80);
  const position = geometry.getAttribute("position");
  for (let index = 0; index < position.count; index += 1) {
    const x = position.getX(index);
    const y = position.getY(index);
    position.setZ(index, 0.3 * Math.sin(x) * Math.cos(0.7 * y) + 0.05 * x);
  }
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial());
  const root = new THREE.Group();
  root.rotation.x = -Math.PI / 2; // MuJoCo z-up -> Three.js y-up, as scene.ts does
  root.add(mesh);
  root.updateMatrixWorld(true);
  return root;
}

describe("terrain height grid", () => {
  const terrain = bumpyTerrain();
  const grid = new TerrainHeights(terrain);

  it("matches an exact raycast to within a few millimetres", () => {
    const raycaster = new THREE.Raycaster();
    for (const [x, z] of [[0.3, 0.2], [-3.1, 2.4], [4.2, -3.5], [1.7, 1.1]] as const) {
      raycaster.set(new THREE.Vector3(x, 100, z), new THREE.Vector3(0, -1, 0));
      const exact = raycaster.intersectObject(terrain, true)[0]?.point.y ?? NaN;
      expect(grid.height(x, z)).toBeCloseTo(exact, 2);
    }
    expect(grid.height(50, 0)).toBeNull(); // off the map
  });

  it("finds where a camera ray meets the ground", () => {
    const ray = new THREE.Ray(new THREE.Vector3(-6, 4, 3), new THREE.Vector3(1, -0.6, -0.5).normalize());
    const exact = new THREE.Raycaster(ray.origin, ray.direction).intersectObject(terrain, true)[0]?.point;
    const fast = terrainHit(terrain, ray);
    expect(exact).toBeDefined();
    expect(fast).not.toBeNull();
    expect(fast!.distanceTo(exact!)).toBeLessThan(0.03);
    expect(terrainHit(terrain, new THREE.Ray(new THREE.Vector3(0, 5, 0), new THREE.Vector3(0, 1, 0)))).toBeNull();
    expect(terrainHeights(terrain)).toBe(terrainHeights(terrain)); // built once, then reused
  });

  it("stands a prop on the highest ground under its footprint", () => {
    const barrier = {
      boxes: [{ centre: [0, 0, 0.06], half: [0.25, 0.045, 0.06] }],
    } as unknown as PropType;
    const placement = { type: "barrier_concrete", x: 1.2, y: 0.4, yaw: 0.4, scale: 2 };
    const standing = standingHeight(grid, placement, barrier);
    // Never below the ground at any footprint corner.
    for (const [px, py] of [[-0.25, -0.045], [0.25, -0.045], [-0.25, 0.045], [0.25, 0.045]] as const) {
      const x = 1.2 + 2 * (Math.cos(0.4) * px - Math.sin(0.4) * py);
      const y = 0.4 + 2 * (Math.sin(0.4) * px + Math.cos(0.4) * py);
      expect(standing).toBeGreaterThanOrEqual((grid.height(x, -y) ?? 0) - 1e-6);
    }
  });

  it("measures how far a prop keeps from a car's spot", () => {
    const cone = { boxes: [{ centre: [0, 0, 0.06], half: [0.03, 0.03, 0.06] }] } as unknown as PropType;
    const spot = { x: 1, y: 0, radius: 0.36 };
    expect(clearance({ type: "cone", x: 0, y: 0, yaw: 0, scale: 1 }, cone, spot)).toBeCloseTo(0.97, 6);
    expect(clearance({ type: "cone", x: 0.9, y: 0, yaw: 0, scale: 1 }, cone, spot)).toBeCloseTo(0.07, 6);
  });
});
