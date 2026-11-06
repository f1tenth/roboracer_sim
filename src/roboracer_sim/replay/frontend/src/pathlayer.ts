import * as THREE from "three";

import { mujocoPositionToThree } from "./coordinates";

/** MuJoCo Z-up [x, y, z] from a Three.js Y-up point (inverse of `mujocoPositionToThree`). */
export function threeToMujoco(point: THREE.Vector3): number[] {
  return [point.x, -point.z, point.y];
}

/** Total length of a closed loop of points. */
export function loopLength(points: ReadonlyArray<THREE.Vector3>): number {
  let total = 0;
  points.forEach((point, index) => {
    total += point.distanceTo(points[(index + 1) % points.length] as THREE.Vector3);
  });
  return total;
}

/**
 * `count` points spread evenly along a smooth closed curve through `points`.
 * A centripetal Catmull-Rom curve keeps corners round without overshoot.
 */
export function respaceLoop(points: ReadonlyArray<THREE.Vector3>, count: number): THREE.Vector3[] {
  if (points.length < 3) return points.map((point) => point.clone());
  const curve = new THREE.CatmullRomCurve3(points.map((point) => point.clone()), true, "centripetal");
  const n = Math.max(3, Math.round(count));
  return curve.getSpacedPoints(n).slice(0, n);
}

export interface PathLayerHost {
  scene: THREE.Scene;
  camera: THREE.Camera;
  canvas: HTMLCanvasElement;
  /** Camera controls to pause while a waypoint is dragged. */
  controls: { enabled: boolean };
  /** Terrain to drop dragged waypoints onto, when loaded. */
  terrain: () => THREE.Object3D | null;
}

/**
 * Editable closed waypoint path drawn over the terrain. Drag a waypoint to
 * move it along the ground, double-click a waypoint to delete it, and
 * double-click the path between waypoints to insert one.
 */
export class PathEditLayer {
  private points: THREE.Vector3[];
  private readonly group = new THREE.Group();
  private readonly line: THREE.LineLoop;
  private readonly handles = new THREE.Group();
  private readonly handleGeometry = new THREE.SphereGeometry(1, 16, 12);
  // Not tone-mapped, so the handles stay crisp against photo terrain.
  private readonly handleMaterial = new THREE.MeshBasicMaterial({
    color: "#ffb84a",
    depthTest: false,
    toneMapped: false,
  });
  private readonly activeMaterial = new THREE.MeshBasicMaterial({
    color: "#c6ff3d",
    depthTest: false,
    toneMapped: false,
  });
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private dragging = -1;
  private hovered = -1;
  private controlsWereEnabled = true;
  private radius = 0.12;

  constructor(
    private readonly host: PathLayerHost,
    mujocoPoints: number[][],
    private readonly onChange: (points: number[][]) => void,
  ) {
    this.points = mujocoPoints.map((point) => mujocoPositionToThree(point));
    this.line = new THREE.LineLoop(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({
        color: "#ffb84a",
        depthTest: false,
        transparent: true,
        toneMapped: false,
      }),
    );
    this.line.renderOrder = 10;
    this.handles.renderOrder = 11;
    this.group.add(this.line, this.handles);
    host.scene.add(this.group);
    // Capture phase: grabbing a waypoint must win over the camera controls.
    host.canvas.addEventListener("pointerdown", this.handlePointerDown, { capture: true });
    host.canvas.addEventListener("pointermove", this.handlePointerMove);
    host.canvas.addEventListener("pointerup", this.handlePointerUp);
    host.canvas.addEventListener("dblclick", this.handleDoubleClick, { capture: true });
    this.rebuild();
  }

  get count(): number {
    return this.points.length;
  }

  get length(): number {
    return loopLength(this.points);
  }

  mujocoPoints(): number[][] {
    return this.points.map(threeToMujoco);
  }

  /** Respace the loop to `count` evenly distributed waypoints. */
  setCount(count: number): void {
    this.points = respaceLoop(this.points, count);
    this.rebuild();
  }

  /** Replace the waypoints (MuJoCo coordinates). */
  setPoints(mujocoPoints: number[][]): void {
    this.points = mujocoPoints.map((point) => mujocoPositionToThree(point));
    this.rebuild();
  }

  dispose(): void {
    const { canvas } = this.host;
    canvas.removeEventListener("pointerdown", this.handlePointerDown, { capture: true });
    canvas.removeEventListener("pointermove", this.handlePointerMove);
    canvas.removeEventListener("pointerup", this.handlePointerUp);
    canvas.removeEventListener("dblclick", this.handleDoubleClick, { capture: true });
    canvas.style.cursor = "";
    if (this.dragging >= 0) this.host.controls.enabled = this.controlsWereEnabled;
    this.host.scene.remove(this.group);
    this.line.geometry.dispose();
    (this.line.material as THREE.Material).dispose();
    this.handleGeometry.dispose();
    this.handleMaterial.dispose();
    this.activeMaterial.dispose();
  }

  private rebuild(): void {
    const lift = 0.03;
    const positions = new Float32Array(this.points.length * 3);
    this.points.forEach((point, index) => {
      positions.set([point.x, point.y + lift, point.z], index * 3);
    });
    this.line.geometry.dispose();
    this.line.geometry = new THREE.BufferGeometry();
    this.line.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    // Small handles (5-12 cm, about a quarter of the car's width) that shrink
    // further when waypoints are packed closely.
    const spacing = this.points.length ? this.length / this.points.length : 1;
    this.radius = Math.min(0.12, Math.max(0.05, spacing * 0.1));
    this.handles.clear();
    this.points.forEach((point, index) => {
      const handle = new THREE.Mesh(
        this.handleGeometry,
        index === this.dragging || index === this.hovered ? this.activeMaterial : this.handleMaterial,
      );
      handle.position.set(point.x, point.y + lift, point.z);
      handle.scale.setScalar(this.radius);
      handle.renderOrder = 11;
      handle.userData.index = index;
      this.handles.add(handle);
    });
    // New handles have no world matrices until the next render; a double-click
    // can arrive before then, so compute them now for hit testing.
    this.group.updateMatrixWorld(true);
    this.onChange(this.mujocoPoints());
  }

  private setPointer(event: PointerEvent | MouseEvent): void {
    const rect = this.host.canvas.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.host.camera);
  }

  private handleAt(event: PointerEvent | MouseEvent): number {
    this.setPointer(event);
    this.group.updateMatrixWorld(true);
    const hit = this.raycaster.intersectObjects(this.handles.children, false)[0];
    return hit ? (hit.object.userData.index as number) : -1;
  }

  /** Where the pointer meets the terrain, or the waypoint's height plane. */
  private groundPoint(height: number): THREE.Vector3 | null {
    const terrain = this.host.terrain();
    if (terrain) {
      const hit = this.raycaster.intersectObject(terrain, true)[0];
      if (hit) return hit.point.clone();
    }
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -height);
    return this.raycaster.ray.intersectPlane(plane, new THREE.Vector3());
  }

  private readonly handlePointerDown = (event: PointerEvent): void => {
    if (event.button !== 0) return;
    const index = this.handleAt(event);
    if (index < 0) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    this.dragging = index;
    this.controlsWereEnabled = this.host.controls.enabled;
    this.host.controls.enabled = false;
    this.host.canvas.setPointerCapture?.(event.pointerId);
    this.rebuild();
  };

  private readonly handlePointerMove = (event: PointerEvent): void => {
    if (this.dragging < 0) {
      const index = this.handleAt(event);
      if (index !== this.hovered) {
        this.hovered = index;
        this.host.canvas.style.cursor = index >= 0 ? "grab" : "";
        this.rebuild();
      }
      return;
    }
    this.setPointer(event);
    const current = this.points[this.dragging];
    const target = current ? this.groundPoint(current.y) : null;
    if (target && current) {
      current.copy(target);
      this.host.canvas.style.cursor = "grabbing";
      this.rebuild();
    }
  };

  private readonly handlePointerUp = (event: PointerEvent): void => {
    if (this.dragging < 0) return;
    this.dragging = -1;
    this.host.controls.enabled = this.controlsWereEnabled;
    this.host.canvas.releasePointerCapture?.(event.pointerId);
    this.host.canvas.style.cursor = "";
    this.rebuild();
  };

  private readonly handleDoubleClick = (event: MouseEvent): void => {
    event.stopImmediatePropagation();
    const index = this.handleAt(event);
    if (index >= 0) {
      if (this.points.length > 3) {
        this.points.splice(index, 1);
        this.hovered = -1;
        this.rebuild();
      }
      return;
    }
    // Double-clicking the path between waypoints inserts a new one there.
    this.raycaster.params.Line = { threshold: Math.max(0.1, this.radius) };
    const hit = this.raycaster.intersectObject(this.line, false)[0];
    if (!hit || hit.index === undefined) return;
    const after = hit.index % this.points.length;
    this.points.splice(after + 1, 0, hit.point.clone().setY(hit.point.y - 0.03));
    this.rebuild();
  };
}
