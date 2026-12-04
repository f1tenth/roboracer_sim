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

/**
 * A flat colour drawn over everything. Gaussian splats render in the
 * transparent pass, after opaque meshes, so an opaque handle would be painted
 * over by the splat ground; a transparent material with a high render order
 * is drawn after the splats instead.
 */
export function overlayMaterial(color: string): THREE.MeshBasicMaterial {
  return new THREE.MeshBasicMaterial({
    color,
    depthTest: false,
    depthWrite: false,
    transparent: true,
    toneMapped: false,
  });
}

/**
 * How far above the waypoint's current height the ground under the pointer
 * may be (m). Higher is a wall, post, or tree in the scan: waypoints stay on
 * the ground instead of jumping onto it.
 */
export const MAX_WAYPOINT_STEP = 0.35;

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
  // Not tone-mapped, so the handles stay crisp against photo terrain, and
  // drawn as overlays (see `overlayMaterial`) so splats never cover them.
  private readonly handleMaterial = overlayMaterial("#ffb84a");
  private readonly activeMaterial = overlayMaterial("#c6ff3d");
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private dragging = -1;
  private hovered = -1;
  private controlsWereEnabled = true;
  private radius = 0.12;
  /** When a double-click last deleted or inserted a waypoint (ms). */
  lastDoubleClickChange = -Infinity;
  /** Waypoints before each drag, delete, or insert, for undo. */
  private readonly history: THREE.Vector3[][] = [];
  /** Drawing a new line: each click on the ground adds the next waypoint. */
  private drawingValue = false;
  /** Where a click that may add a waypoint started (client pixels). */
  private pressAt: { x: number; y: number } | null = null;
  /** Ground height to use where the pointer misses the terrain. */
  private readonly baseHeight: number;
  /** Short messages for the user, e.g. why a click added nothing. */
  onNotice: ((text: string) => void) | null = null;

  constructor(
    private readonly host: PathLayerHost,
    mujocoPoints: number[][],
    private readonly onChange: (points: number[][]) => void,
  ) {
    this.points = mujocoPoints.map((point) => mujocoPositionToThree(point));
    this.baseHeight = this.points[0]?.y ?? 0;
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

  get drawing(): boolean {
    return this.drawingValue;
  }

  /**
   * Start a new line from scratch: the waypoints are cleared (Ctrl+Z brings
   * them back) and each click on the ground adds the next one, in driving
   * order. The loop closes from the last waypoint back to the first.
   */
  startDrawing(): void {
    this.remember();
    this.points = [];
    this.dragging = -1;
    this.hovered = -1;
    this.drawingValue = true;
    this.host.canvas.style.cursor = "crosshair";
    this.rebuild();
  }

  finishDrawing(): void {
    this.drawingValue = false;
    this.pressAt = null;
    this.host.canvas.style.cursor = "";
    this.rebuild();
  }

  get canUndo(): boolean {
    return this.history.length > 0;
  }

  /** Undo the last drag, delete, or insert. */
  undo(): boolean {
    const previous = this.history.pop();
    if (!previous) return false;
    this.points = previous;
    this.dragging = -1;
    this.hovered = -1;
    this.rebuild();
    return true;
  }

  private remember(): void {
    this.history.push(this.points.map((point) => point.clone()));
    if (this.history.length > 100) this.history.shift();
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

  /**
   * Where the pointer meets the terrain, or the waypoint's height plane; null
   * over a wall or obstacle (more than `MAX_WAYPOINT_STEP` above `height`).
   */
  private groundPoint(height: number): THREE.Vector3 | null {
    const terrain = this.host.terrain();
    if (terrain) {
      const hit = this.raycaster.intersectObject(terrain, true)[0];
      if (hit) return hit.point.y > height + MAX_WAYPOINT_STEP ? null : hit.point.clone();
    }
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -height);
    return this.raycaster.ray.intersectPlane(plane, new THREE.Vector3());
  }

  private readonly handlePointerDown = (event: PointerEvent): void => {
    if (event.button !== 0) return;
    const index = this.handleAt(event);
    if (index < 0) {
      // Drawing: a click (not a camera drag) adds a waypoint on release.
      if (this.drawingValue) this.pressAt = { x: event.clientX, y: event.clientY };
      return;
    }
    event.preventDefault();
    event.stopImmediatePropagation();
    this.remember();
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
    if (this.dragging < 0) {
      const press = this.pressAt;
      this.pressAt = null;
      if (this.drawingValue && press && Math.hypot(event.clientX - press.x, event.clientY - press.y) < 6) {
        this.addAtPointer(event);
      }
      return;
    }
    this.dragging = -1;
    this.host.controls.enabled = this.controlsWereEnabled;
    this.host.canvas.releasePointerCapture?.(event.pointerId);
    this.host.canvas.style.cursor = "";
    this.rebuild();
  };

  /** Append a waypoint where the pointer meets the ground (drawing). */
  private addAtPointer(event: MouseEvent): void {
    this.setPointer(event);
    const point = this.groundPoint(this.points.at(-1)?.y ?? this.baseHeight);
    if (!point) {
      this.onNotice?.("That is a wall or obstacle: put waypoints on the ground.");
      return;
    }
    const last = this.points.at(-1);
    if (last && last.distanceTo(point) < 0.03) return; // the second click of a double-click
    this.remember();
    this.points.push(point);
    this.rebuild();
  }

  private readonly handleDoubleClick = (event: MouseEvent): void => {
    event.stopImmediatePropagation();
    const index = this.handleAt(event);
    if (index >= 0) {
      // A finished loop keeps at least 3 waypoints; a line being drawn may lose any.
      if (this.points.length > 3 || this.drawingValue) {
        this.remember();
        this.lastDoubleClickChange = performance.now();
        this.points.splice(index, 1);
        this.hovered = -1;
        this.rebuild();
      }
      return;
    }
    // Double-clicking the path between waypoints inserts a new one there
    // (not while drawing: there, clicks add waypoints at the end).
    if (this.drawingValue || this.points.length < 2) return;
    this.raycaster.params.Line = { threshold: Math.max(0.1, this.radius) };
    const hit = this.raycaster.intersectObject(this.line, false)[0];
    if (!hit || hit.index === undefined) return;
    const after = hit.index % this.points.length;
    this.remember();
    this.lastDoubleClickChange = performance.now();
    this.points.splice(after + 1, 0, hit.point.clone().setY(hit.point.y - 0.03));
    this.rebuild();
  };
}


/**
 * Editable lap checkpoints along the track's reference line, drawn as bars
 * across it. Drag a bar to slide it along the line, double-click a bar to
 * delete it, and triple-click the map to add one at the nearest point of the
 * line. Checkpoints are lap fractions in (0, 1); 0 is the start gate.
 */
export class CheckpointEditLayer {
  private fractionsValue: number[];
  private readonly line: THREE.Vector3[];
  private readonly distance: number[];
  private readonly group = new THREE.Group();
  private readonly bar = new THREE.BoxGeometry(1, 0.05, 0.12);
  private readonly material = overlayMaterial("#ffd23d");
  private readonly activeMaterial = overlayMaterial("#c6ff3d");
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private dragging = -1;
  private controlsWereEnabled = true;

  constructor(
    private readonly host: PathLayerHost,
    reference: number[][],
    fractions: number[],
    private readonly onChange: (fractions: number[]) => void,
    private readonly onTripleClick: () => void = () => undefined,
  ) {
    this.line = reference.map((point) => mujocoPositionToThree(point));
    this.distance = [0];
    this.line.forEach((point, index) => {
      const next = this.line[(index + 1) % this.line.length] as THREE.Vector3;
      this.distance.push((this.distance[index] ?? 0) + point.distanceTo(next));
    });
    this.fractionsValue = CheckpointEditLayer.clean(fractions);
    this.group.renderOrder = 11;
    host.scene.add(this.group);
    // Registered before the waypoint layer, so checkpoints win their clicks.
    host.canvas.addEventListener("pointerdown", this.handleDown, { capture: true });
    host.canvas.addEventListener("pointermove", this.handleMove);
    host.canvas.addEventListener("pointerup", this.handleUp);
    host.canvas.addEventListener("dblclick", this.handleDoubleClick, { capture: true });
    host.canvas.addEventListener("click", this.handleClick, { capture: true });
    this.rebuild(false);
  }

  get fractions(): number[] {
    return [...this.fractionsValue];
  }

  setFractions(fractions: number[]): void {
    this.fractionsValue = CheckpointEditLayer.clean(fractions);
    this.rebuild();
  }

  dispose(): void {
    const { canvas } = this.host;
    canvas.removeEventListener("pointerdown", this.handleDown, { capture: true });
    canvas.removeEventListener("pointermove", this.handleMove);
    canvas.removeEventListener("pointerup", this.handleUp);
    canvas.removeEventListener("dblclick", this.handleDoubleClick, { capture: true });
    canvas.removeEventListener("click", this.handleClick, { capture: true });
    if (this.dragging >= 0) this.host.controls.enabled = this.controlsWereEnabled;
    this.host.scene.remove(this.group);
    this.bar.dispose();
    this.material.dispose();
    this.activeMaterial.dispose();
  }

  private static clean(fractions: number[]): number[] {
    const kept = fractions
      .filter((value) => Number.isFinite(value))
      .map((value) => Math.min(0.995, Math.max(0.005, value)));
    return [...new Set(kept.map((value) => Math.round(value * 1e6) / 1e6))].sort((a, b) => a - b);
  }

  private get total(): number {
    return this.distance[this.distance.length - 1] ?? 0;
  }

  /** Position and direction of the line at a lap fraction. */
  private at(fraction: number): { point: THREE.Vector3; tangent: THREE.Vector3 } {
    const target = fraction * this.total;
    let index = 0;
    while (index < this.line.length - 1 && (this.distance[index + 1] ?? 0) < target) index += 1;
    const start = this.line[index] as THREE.Vector3;
    const end = this.line[(index + 1) % this.line.length] as THREE.Vector3;
    const span = Math.max((this.distance[index + 1] ?? 0) - (this.distance[index] ?? 0), 1e-9);
    const t = (target - (this.distance[index] ?? 0)) / span;
    return {
      point: start.clone().lerp(end, t),
      tangent: end.clone().sub(start).normalize(),
    };
  }

  /** Lap fraction of the line point nearest a position (horizontal distance). */
  private fractionNear(position: THREE.Vector3): number {
    let best = Infinity;
    let bestS = 0;
    this.line.forEach((start, index) => {
      const end = this.line[(index + 1) % this.line.length] as THREE.Vector3;
      const dx = end.x - start.x;
      const dz = end.z - start.z;
      const length2 = dx * dx + dz * dz;
      const t = length2 > 0
        ? Math.min(1, Math.max(0, ((position.x - start.x) * dx + (position.z - start.z) * dz) / length2))
        : 0;
      const d = Math.hypot(start.x + t * dx - position.x, start.z + t * dz - position.z);
      if (d < best) {
        best = d;
        bestS = (this.distance[index] ?? 0) + t * Math.sqrt(length2);
      }
    });
    return this.total > 0 ? bestS / this.total : 0;
  }

  private rebuild(notify = true): void {
    this.group.clear();
    this.fractionsValue.forEach((fraction, index) => {
      const { point, tangent } = this.at(fraction);
      const bar = new THREE.Mesh(this.bar, index === this.dragging ? this.activeMaterial : this.material);
      bar.position.set(point.x, point.y + 0.04, point.z);
      // Lie across the line: the bar's long (x) axis is perpendicular to it.
      bar.rotation.y = Math.atan2(tangent.x, tangent.z);
      bar.renderOrder = 11;
      bar.userData.index = index;
      this.group.add(bar);
    });
    this.group.updateMatrixWorld(true);
    if (notify) this.onChange(this.fractions);
  }

  private setPointer(event: MouseEvent): void {
    const rect = this.host.canvas.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.host.camera);
  }

  private barAt(event: MouseEvent): number {
    this.setPointer(event);
    this.group.updateMatrixWorld(true);
    const hit = this.raycaster.intersectObjects(this.group.children, false)[0];
    return hit ? (hit.object.userData.index as number) : -1;
  }

  private ground(event: MouseEvent): THREE.Vector3 | null {
    this.setPointer(event);
    const terrain = this.host.terrain();
    const hit = terrain ? this.raycaster.intersectObject(terrain, true)[0] : undefined;
    if (hit) return hit.point.clone();
    const height = this.line[0]?.y ?? 0;
    return this.raycaster.ray.intersectPlane(
      new THREE.Plane(new THREE.Vector3(0, 1, 0), -height),
      new THREE.Vector3(),
    );
  }

  private readonly handleDown = (event: PointerEvent): void => {
    if (event.button !== 0) return;
    const index = this.barAt(event);
    if (index < 0) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    this.dragging = index;
    this.controlsWereEnabled = this.host.controls.enabled;
    this.host.controls.enabled = false;
    this.host.canvas.setPointerCapture?.(event.pointerId);
    this.rebuild(false);
  };

  private readonly handleMove = (event: PointerEvent): void => {
    if (this.dragging < 0) return;
    const point = this.ground(event);
    if (!point) return;
    const values = this.fractionsValue;
    values[this.dragging] = Math.min(0.995, Math.max(0.005, this.fractionNear(point)));
    this.host.canvas.style.cursor = "grabbing";
    this.rebuild(false);
  };

  private readonly handleUp = (event: PointerEvent): void => {
    if (this.dragging < 0) return;
    this.dragging = -1;
    this.host.controls.enabled = this.controlsWereEnabled;
    this.host.canvas.releasePointerCapture?.(event.pointerId);
    this.host.canvas.style.cursor = "";
    this.fractionsValue = CheckpointEditLayer.clean(this.fractionsValue);
    this.rebuild();
  };

  private readonly handleDoubleClick = (event: MouseEvent): void => {
    const index = this.barAt(event);
    if (index < 0) return;
    event.stopImmediatePropagation();
    if (this.fractionsValue.length > 1) {
      this.fractionsValue.splice(index, 1);
      this.rebuild();
    }
  };

  private readonly handleClick = (event: MouseEvent): void => {
    if (event.detail !== 3) return;
    const point = this.ground(event);
    if (!point) return;
    event.stopImmediatePropagation();
    this.onTripleClick();
    this.setFractions([...this.fractionsValue, this.fractionNear(point)]);
  };
}
