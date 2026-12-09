import * as THREE from "three";

import { terrainHit } from "./ground";
import { applyMujocoPose } from "./coordinates";
import { threeToMujoco, type PathLayerHost } from "./pathlayer";

/** How high the picked-up car floats over the ground while it follows the cursor. */
const HOVER = 0.12;
/** Shortest drag (m) read as a heading rather than a slip of the hand. */
const MIN_DRAG = 0.05;
/** Heading arrow shown while dragging: shortest length (m) and colour. */
const ARROW_LENGTH = 0.6;
const ARROW_COLOR = 0x00d1da;

export interface PlacementHost extends PathLayerHost {
  /** The car model: double-click it to pick it up; it hovers while placing. */
  vehicle: THREE.Object3D;
  /** Races: every car that can be picked up, with its index. */
  cars?: () => Array<{ object: THREE.Object3D; agent: number }>;
}

/** MuJoCo heading (rad, about +Z) of a three.js object's forward (+X) axis. */
export function mujocoYaw(object: THREE.Object3D): number {
  const forward = new THREE.Vector3(1, 0, 0).applyQuaternion(object.quaternion);
  return Math.atan2(-forward.z, forward.x);
}

/** MuJoCo heading (rad) pointing from `from` to `to` (three.js points), or null if too short. */
export function dragYaw(from: THREE.Vector3, to: THREE.Vector3): number | null {
  const [x0 = 0, y0 = 0] = threeToMujoco(from);
  const [x1 = 0, y1 = 0] = threeToMujoco(to);
  if (Math.hypot(x1 - x0, y1 - y0) < MIN_DRAG) return null;
  return Math.atan2(y1 - y0, x1 - x0);
}

/**
 * Pick up and place the live car, like RViz's 2-D pose estimate.
 *
 * Double-click the car: it lifts and follows the cursor over the terrain.
 * Click to drop it there with its current heading, or press, drag toward
 * where it should face (an arrow shows the heading), and release. Esc cancels. The pose goes to `place`
 * as MuJoCo world `x, y` (m) and heading (rad).
 */
export class CarPlacer {
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private active = false;
  private anchor: THREE.Vector3 | null = null;
  private yaw = 0;
  private controlsWereEnabled = true;
  /** The car picked up, and its index in a race. */
  private target: THREE.Object3D;
  private agent = 0;
  /** Live yaw readout beside the cursor while aiming. */
  private readonly label = document.createElement("div");
  /** Points where the car will face while the heading is being dragged. */
  private readonly arrow = new THREE.ArrowHelper(
    new THREE.Vector3(1, 0, 0),
    new THREE.Vector3(),
    ARROW_LENGTH,
    ARROW_COLOR,
    0.22 * ARROW_LENGTH,
    0.14 * ARROW_LENGTH,
  );

  constructor(
    private readonly host: PlacementHost,
    private readonly place: (x: number, y: number, yaw: number, agent: number) => void,
    /** Placing started (true) or ended (false); the caller stops posing the car meanwhile. */
    private readonly onActive: (active: boolean) => void,
    /** Yaw (rad) against the track at a MuJoCo point, for the live readout. */
    private readonly relativeYaw: (x: number, y: number, yaw: number) => number | null = () => null,
  ) {
    this.target = host.vehicle;
    this.label.className = "place-yaw";
    this.label.hidden = true;
    host.canvas.parentElement?.append(this.label);
    const { canvas } = host;
    canvas.addEventListener("dblclick", this.handleDoubleClick, { capture: true });
    canvas.addEventListener("pointerdown", this.handleDown, { capture: true });
    canvas.addEventListener("pointermove", this.handleMove);
    canvas.addEventListener("pointerup", this.handleUp, { capture: true });
    window.addEventListener("keydown", this.handleKey, { capture: true });
    // Drawn over everything, so the car and walls never hide it.
    for (const part of [this.arrow.line, this.arrow.cone]) {
      const material = part.material as THREE.Material;
      material.depthTest = false;
      material.transparent = true;
      part.renderOrder = 20;
    }
    this.arrow.visible = false;
    host.scene.add(this.arrow);
  }

  get placing(): boolean {
    return this.active;
  }

  dispose(): void {
    this.cancel();
    const { canvas } = this.host;
    canvas.removeEventListener("dblclick", this.handleDoubleClick, { capture: true });
    canvas.removeEventListener("pointerdown", this.handleDown, { capture: true });
    canvas.removeEventListener("pointermove", this.handleMove);
    canvas.removeEventListener("pointerup", this.handleUp, { capture: true });
    window.removeEventListener("keydown", this.handleKey, { capture: true });
    this.host.scene.remove(this.arrow);
    this.arrow.dispose();
    this.label.remove();
  }

  cancel(): void {
    if (!this.active) return;
    this.finish();
  }

  private begin(): void {
    this.active = true;
    this.anchor = null;
    this.yaw = mujocoYaw(this.target);
    this.host.canvas.style.cursor = "crosshair";
    this.onActive(true);
  }

  private finish(): void {
    this.active = false;
    if (this.anchor) this.host.controls.enabled = this.controlsWereEnabled;
    this.anchor = null;
    this.arrow.visible = false;
    this.label.hidden = true;
    this.host.canvas.style.cursor = "";
    this.onActive(false);
  }

  private setPointer(event: MouseEvent): void {
    const rect = this.host.canvas.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.host.camera);
  }

  private ground(event: MouseEvent): THREE.Vector3 | null {
    const terrain = this.host.terrain();
    if (!terrain) return null;
    this.setPointer(event);
    return terrainHit(terrain, this.raycaster.ray);
  }

  /** Float the car over `point` (three.js), facing `yaw`. */
  private hover(point: THREE.Vector3, yaw: number): void {
    const [x = 0, y = 0, z = 0] = threeToMujoco(point);
    applyMujocoPose(
      this.target,
      [x, y, z + HOVER],
      [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)],
    );
  }

  /** Show the heading arrow at the anchor, pointing along MuJoCo heading `yaw`. */
  private aim(yaw: number): void {
    if (!this.anchor) return;
    const [x = 0, y = 0, z = 0] = threeToMujoco(this.anchor);
    // MuJoCo (x, y, z) is three.js (x, z, -y); float it just above the car.
    this.arrow.position.set(x, z + 2 * HOVER, -y);
    this.arrow.setDirection(new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw)));
    // A fixed share of the view: readable from the chase camera and from above.
    const length = Math.max(
      ARROW_LENGTH,
      0.07 * this.host.camera.position.distanceTo(this.arrow.position),
    );
    this.arrow.setLength(length, 0.25 * length, 0.16 * length);
    this.arrow.visible = true;
  }

  private readonly handleDoubleClick = (event: MouseEvent): void => {
    if (this.active) return;
    this.setPointer(event);
    const cars = this.host.cars?.() ?? [{ object: this.host.vehicle, agent: 0 }];
    let picked: { object: THREE.Object3D; agent: number } | null = null;
    let nearest = Infinity;
    for (const car of cars) {
      const hit = this.raycaster.intersectObject(car.object, true)[0];
      if (hit && hit.distance < nearest) {
        nearest = hit.distance;
        picked = car;
      }
    }
    if (!picked) return;
    this.target = picked.object;
    this.agent = picked.agent;
    // Picking up the car must not also open the path editor underneath it.
    event.preventDefault();
    event.stopImmediatePropagation();
    this.begin();
    const point = this.ground(event);
    if (point) this.hover(point, this.yaw);
  };

  private readonly handleDown = (event: PointerEvent): void => {
    if (!this.active || event.button !== 0) return;
    const point = this.ground(event);
    event.preventDefault();
    event.stopImmediatePropagation();
    if (!point) return;
    this.anchor = point;
    // Dragging sets the heading; the camera must not orbit meanwhile.
    this.controlsWereEnabled = this.host.controls.enabled;
    this.host.controls.enabled = false;
    this.host.canvas.setPointerCapture?.(event.pointerId);
    this.hover(point, this.yaw);
    this.aim(this.yaw);
    this.showYaw(event);
  };

  /** Show "yaw +30°" (0° = along the track, + = left) next to the cursor. */
  private showYaw(event: PointerEvent): void {
    if (!this.anchor) return;
    const [x = 0, y = 0] = threeToMujoco(this.anchor);
    const relative = this.relativeYaw(x, y, this.yaw);
    if (relative === null) return;
    const degrees = Math.round((relative * 180) / Math.PI);
    const rect = this.host.canvas.getBoundingClientRect();
    const parent = this.host.canvas.parentElement?.getBoundingClientRect() ?? rect;
    this.label.textContent = `yaw ${degrees > 0 ? "+" : ""}${degrees}°`;
    this.label.title = "0° = forward along the track; + = turned left (counter-clockwise)";
    this.label.style.left = `${event.clientX - parent.left + 14}px`;
    this.label.style.top = `${event.clientY - parent.top + 14}px`;
    this.label.hidden = false;
  }

  private readonly handleMove = (event: PointerEvent): void => {
    if (!this.active) return;
    const point = this.ground(event);
    if (!point) return;
    if (this.anchor) {
      // Pressed: the car stays at the anchor and turns toward the cursor.
      const yaw = dragYaw(this.anchor, point);
      if (yaw !== null) this.yaw = yaw;
      this.hover(this.anchor, this.yaw);
      this.aim(this.yaw);
      this.showYaw(event);
    } else {
      this.hover(point, this.yaw);
    }
  };

  private readonly handleUp = (event: PointerEvent): void => {
    if (!this.active || !this.anchor || event.button !== 0) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const point = this.ground(event);
    const yaw = point ? dragYaw(this.anchor, point) : null;
    if (yaw !== null) this.yaw = yaw;
    const [x = 0, y = 0] = threeToMujoco(this.anchor);
    const heading = this.yaw;
    const agent = this.agent;
    this.finish();
    this.place(x, y, heading, agent);
  };

  private readonly handleKey = (event: KeyboardEvent): void => {
    if (!this.active || event.code !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    this.cancel();
  };
}
