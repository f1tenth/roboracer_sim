import * as THREE from "three";

// MuJoCo is Z-up and Three.js is Y-up. (x, z, -y) preserves handedness.
const BASIS = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 0, 1, 0,
  0, -1, 0, 0,
  0, 0, 0, 1,
);
const BASIS_INVERSE = BASIS.clone().invert();
const scratchRotation = new THREE.Matrix4();
const scratchConverted = new THREE.Matrix4();
const scratchQuaternion = new THREE.Quaternion();

function finiteComponent(value: number | null | undefined, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

export function mujocoPositionToThree(
  position: ReadonlyArray<number | null> | undefined,
  target = new THREE.Vector3(),
): THREE.Vector3 {
  if (!position || position.length < 3) return target.set(0, 0, 0);
  return target.set(
    finiteComponent(position[0], 0),
    finiteComponent(position[2], 0),
    -finiteComponent(position[1], 0),
  );
}

/** Convert a direction without applying translation. */
export function mujocoDirectionToThree(
  direction: ReadonlyArray<number | null> | undefined,
  target = new THREE.Vector3(),
): THREE.Vector3 {
  return mujocoPositionToThree(direction, target);
}

export function mujocoQuaternionToThree(
  wxyz: ReadonlyArray<number | null> | undefined,
  target = new THREE.Quaternion(),
): THREE.Quaternion {
  if (!wxyz || wxyz.length < 4) return target.identity();
  scratchQuaternion.set(
    finiteComponent(wxyz[1], 0),
    finiteComponent(wxyz[2], 0),
    finiteComponent(wxyz[3], 0),
    finiteComponent(wxyz[0], 1),
  ).normalize();
  scratchRotation.makeRotationFromQuaternion(scratchQuaternion);
  scratchConverted.copy(BASIS).multiply(scratchRotation).multiply(BASIS_INVERSE);
  return target.setFromRotationMatrix(scratchConverted).normalize();
}

export function applyMujocoPose(
  object: THREE.Object3D,
  position: ReadonlyArray<number | null> | undefined,
  orientation: ReadonlyArray<number | null> | undefined,
): void {
  mujocoPositionToThree(position, object.position);
  mujocoQuaternionToThree(orientation, object.quaternion);
}
