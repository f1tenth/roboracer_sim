import * as THREE from "three";
import { describe, expect, it } from "vitest";

import { applyMujocoPose } from "../src/coordinates";
import { dragYaw, mujocoYaw } from "../src/place";

const mujoco = (x: number, y: number, z = 0) => new THREE.Vector3(x, z, -y);

describe("car placement", () => {
  it("reads the car's MuJoCo heading back from its three.js pose", () => {
    const car = new THREE.Object3D();
    for (const yaw of [0, 0.7, -2.1, Math.PI / 2]) {
      applyMujocoPose(car, [1, 2, 0], [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)]);
      expect(mujocoYaw(car)).toBeCloseTo(yaw, 6);
    }
  });

  it("aims along the drag in MuJoCo coordinates and ignores tiny drags", () => {
    expect(dragYaw(mujoco(0, 0), mujoco(1, 0))).toBeCloseTo(0, 6);
    expect(dragYaw(mujoco(0, 0), mujoco(0, 1))).toBeCloseTo(Math.PI / 2, 6);
    expect(dragYaw(mujoco(2, 2), mujoco(1, 1, 0.3))).toBeCloseTo((-3 * Math.PI) / 4, 6);
    expect(dragYaw(mujoco(0, 0), mujoco(0.01, 0.02))).toBeNull();
  });
});
