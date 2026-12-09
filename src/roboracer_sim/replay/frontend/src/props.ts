import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

import type { ReplayAPI } from "./api";
import { type TerrainHeights, terrainHeights } from "./ground";
import type { PropCatalog, PropPlacement, PropType } from "./types";

/**
 * Trackside props: the library of meshes, the placed props drawn on the map,
 * and the editor (the map editor's Assets tab).
 *
 * Every prop mesh is one vertex-coloured geometry, and every placed prop of a
 * type is one instance of one `InstancedMesh`, all with one shared material:
 * a map full of props costs a draw call per prop type, not per prop.
 */

export { TerrainHeights, terrainHeights } from "./ground";

export const SCALE_RANGE: readonly [number, number] = [0.25, 4];
const GROUND_LIFT = 0.002;
const ROTATE_STEP = Math.PI / 12; // 15°

/** What the props need from the 3-D scene. */
export interface PropHost {
  scene: THREE.Scene;
  camera: THREE.Camera;
  canvas: HTMLCanvasElement;
  renderer: THREE.WebGLRenderer;
  controls: { enabled: boolean };
  /** The ground to stand props on and to aim at, when loaded. */
  terrain: () => THREE.Object3D | null;
  /** Where the (followed) car is now (Three.js), to keep props off it. */
  car?: () => THREE.Vector3 | null;
}

/** A spot props keep clear of (MuJoCo x, y, metres): a spawn pose or the car. */
export interface KeepClear {
  x: number;
  y: number;
  radius: number;
}

/** A placement's world matrix: MuJoCo (x, y) on the ground at `height` (Three.js y). */
export function placementMatrix(
  placement: PropPlacement,
  height: number,
  target = new THREE.Matrix4(),
): THREE.Matrix4 {
  const position = new THREE.Vector3(placement.x, height, -placement.y);
  const rotation = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), placement.yaw);
  const scale = new THREE.Vector3().setScalar(placement.scale);
  return target.compose(position, rotation, scale);
}

/** Wrap an angle to (-π, π]. */
export function wrapAngle(angle: number): number {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}

export function clampScale(scale: number): number {
  return Math.min(SCALE_RANGE[1], Math.max(SCALE_RANGE[0], scale));
}

/** The library: catalog plus one Y-up geometry per prop type, loaded once. */
export class PropLibrary {
  catalog: PropCatalog | null = null;
  readonly material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.78,
    metalness: 0.04,
    side: THREE.DoubleSide,
  });
  /** The cyan footprint ring under the selected prop and the placing preview. */
  readonly ringGeometry = new THREE.RingGeometry(0.9, 1, 48).rotateX(-Math.PI / 2);
  readonly ringMaterial = new THREE.MeshBasicMaterial({
    color: "#00d1da",
    transparent: true,
    opacity: 0.95,
    depthTest: false,
    toneMapped: false,
  });
  private readonly geometries = new Map<string, Promise<THREE.BufferGeometry>>();
  private catalogPromise: Promise<PropCatalog> | null = null;
  private warmed = false;

  constructor(private readonly api: ReplayAPI) {}

  load(): Promise<PropCatalog> {
    this.catalogPromise ??= this.api.propsCatalog().then((catalog) => {
      this.catalog = catalog;
      return catalog;
    });
    return this.catalogPromise;
  }

  /**
   * Compile the props' shaders (instanced, with shadows, and the ring) in the
   * background, before the first prop appears: compiling them on first use
   * froze the view for a moment each time.
   */
  warm(host: PropHost): void {
    if (this.warmed || typeof host.renderer.compileAsync !== "function") return;
    this.warmed = true;
    const group = new THREE.Group();
    const instanced = new THREE.InstancedMesh(new THREE.BoxGeometry(0.01, 0.01, 0.01), this.material, 1);
    instanced.castShadow = true;
    group.add(instanced, new THREE.Mesh(this.ringGeometry, this.ringMaterial));
    host.renderer.compileAsync(group, host.camera, host.scene).catch(() => undefined);
  }

  type(id: string): PropType | undefined {
    return this.catalog?.props.find((prop) => prop.id === id);
  }

  geometry(id: string): Promise<THREE.BufferGeometry> {
    let pending = this.geometries.get(id);
    if (!pending) {
      pending = new GLTFLoader().loadAsync(this.api.propMeshURL(id)).then((gltf) => {
        let found: THREE.BufferGeometry | null = null;
        gltf.scene.traverse((object) => {
          if (!found && object instanceof THREE.Mesh) found = object.geometry as THREE.BufferGeometry;
        });
        if (!found) throw new Error(`prop mesh ${id} has no geometry`);
        return prepareGeometry(found);
      });
      pending.catch(() => this.geometries.delete(id));
      this.geometries.set(id, pending);
    }
    return pending;
  }
}

/**
 * Authored Z-up (MuJoCo) → Three.js Y-up, and the vertex colours (sRGB bytes
 * in the file) converted to linear floats once, as the renderer expects.
 */
export function prepareGeometry(geometry: THREE.BufferGeometry): THREE.BufferGeometry {
  geometry.rotateX(-Math.PI / 2);
  const colour = geometry.getAttribute("color") as THREE.BufferAttribute | undefined;
  if (colour) {
    const linear = new Float32Array(colour.count * 3);
    const scratch = new THREE.Color();
    for (let index = 0; index < colour.count; index += 1) {
      scratch.setRGB(colour.getX(index), colour.getY(index), colour.getZ(index), THREE.SRGBColorSpace);
      linear[index * 3] = scratch.r;
      linear[index * 3 + 1] = scratch.g;
      linear[index * 3 + 2] = scratch.b;
    }
    geometry.setAttribute("color", new THREE.BufferAttribute(linear, 3));
  }
  geometry.computeBoundingSphere();
  geometry.computeBoundingBox();
  return geometry;
}

/** Points (prop frame, scale 1) where a prop meets the ground: its collision boxes' footprints. */
export function footprintPoints(type: PropType | undefined): [number, number][] {
  if (!type?.boxes.length) return [[0, 0]];
  const points: [number, number][] = [];
  for (const { centre, half } of type.boxes) {
    if (centre[2] - half[2] > 0.02) continue; // overhead parts do not stand on the ground
    points.push([centre[0], centre[1]]);
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      points.push([centre[0] + sx * half[0], centre[1] + sy * half[1]]);
    }
  }
  return points.length ? points : [[0, 0]];
}

/**
 * The height to stand a prop at: the highest ground under its footprint, so
 * no part of its base sinks into a slope or bump (it may stand a little proud
 * on the low side instead, as a real one would rest).
 */
export function standingHeight(
  grid: TerrainHeights | null,
  placement: PropPlacement,
  type: PropType | undefined,
): number {
  if (!grid) return 0;
  const cosine = Math.cos(placement.yaw);
  const sine = Math.sin(placement.yaw);
  let best = -Infinity;
  for (const [px, py] of footprintPoints(type)) {
    const x = placement.x + placement.scale * (cosine * px - sine * py);
    const y = placement.y + placement.scale * (sine * px + cosine * py);
    const ground = grid.height(x, -y);
    if (ground !== null && ground > best) best = ground;
  }
  // 2 mm proud of the ground: a base face exactly on the terrain would flicker against it.
  return best > -Infinity ? best + GROUND_LIFT : 0;
}

/**
 * How far (m) the prop's collision boxes stay from a keep-clear spot: below
 * the spot's radius, the prop would sit on a car.
 */
export function clearance(placement: PropPlacement, type: PropType | undefined, spot: KeepClear): number {
  const boxes = type?.boxes.length ? type.boxes : [{ centre: [0, 0, 0], half: [0.05, 0.05, 0.05] }];
  const cosine = Math.cos(placement.yaw);
  const sine = Math.sin(placement.yaw);
  let nearest = Infinity;
  for (const { centre, half } of boxes) {
    const cx = placement.x + placement.scale * (cosine * (centre[0] ?? 0) - sine * (centre[1] ?? 0));
    const cy = placement.y + placement.scale * (sine * (centre[0] ?? 0) + cosine * (centre[1] ?? 0));
    const dx = spot.x - cx;
    const dy = spot.y - cy;
    const along = Math.abs(cosine * dx + sine * dy) - placement.scale * (half[0] ?? 0);
    const across = Math.abs(-sine * dx + cosine * dy) - placement.scale * (half[1] ?? 0);
    nearest = Math.min(nearest, Math.hypot(Math.max(along, 0), Math.max(across, 0)));
  }
  return nearest;
}

/**
 * The placed props of the shown map: one `InstancedMesh` per prop type.
 * `set` replaces them; `ground` restands them when the terrain (re)loads.
 */
export class PropLayer {
  readonly group = new THREE.Group();
  placements: PropPlacement[] = [];
  /** Spawn spots of the shown map (props must keep clear of them). */
  keepClear: KeepClear[] = [];
  private meshes = new Map<string, { mesh: THREE.InstancedMesh; indices: number[] }>();
  private heights: number[] = [];
  private generation = 0;

  constructor(private readonly host: PropHost, readonly library: PropLibrary) {
    this.group.name = "props";
    host.scene.add(this.group);
    library.warm(host);
  }

  /** Show `placements` (MuJoCo coordinates), loading any meshes not yet loaded. */
  async set(placements: PropPlacement[]): Promise<void> {
    this.placements = placements.map((placement) => ({ ...placement }));
    await this.rebuild();
  }

  /** The terrain changed: stand every prop on it again. */
  ground(): void {
    const grid = terrainHeights(this.host.terrain());
    this.heights = this.placements.map((p) => standingHeight(grid, p, this.library.type(p.type)));
    this.writeMatrices();
  }

  /** Why `placement` may not stand where it is (on a start spot or the car), or null. */
  blocked(placement: PropPlacement): string | null {
    const type = this.library.type(placement.type);
    for (const spot of this.keepClear) {
      if (clearance(placement, type, spot) < spot.radius) {
        return "That spot is where a car starts: place it clear of the start grid.";
      }
    }
    const car = this.host.car?.();
    if (car && clearance(placement, type, { x: car.x, y: -car.z, radius: 0.36 }) < 0.36) {
      return "That is on the car: place it beside the car instead.";
    }
    return null;
  }

  /** Move or turn one prop already shown (cheap: only its instance matrix). */
  update(index: number): void {
    const placement = this.placements[index];
    if (!placement) return;
    const grid = terrainHeights(this.host.terrain());
    this.heights[index] = standingHeight(grid, placement, this.library.type(placement.type));
    this.writeMatrices();
  }

  /** Index of the prop under a canvas point, or -1. */
  pick(raycaster: THREE.Raycaster): number {
    const hits = raycaster.intersectObjects([...this.meshes.values()].map((entry) => entry.mesh), false);
    for (const hit of hits) {
      const entry = [...this.meshes.values()].find((value) => value.mesh === hit.object);
      if (entry && hit.instanceId !== undefined) return entry.indices[hit.instanceId] ?? -1;
    }
    return -1;
  }

  heightOf(index: number): number {
    return this.heights[index] ?? 0;
  }

  dispose(): void {
    this.clearMeshes();
    this.host.scene.remove(this.group);
  }

  private clearMeshes(): void {
    for (const { mesh } of this.meshes.values()) {
      this.group.remove(mesh);
      mesh.dispose();
    }
    this.meshes.clear();
  }

  private async rebuild(): Promise<void> {
    const generation = ++this.generation;
    const byType = new Map<string, number[]>();
    this.placements.forEach((placement, index) => {
      const list = byType.get(placement.type) ?? [];
      list.push(index);
      byType.set(placement.type, list);
    });
    try {
      await this.library.load(); // footprints, to stand props on the ground
    } catch {
      // Without the catalog props stand on their origin.
    }
    const loaded = await Promise.all(
      [...byType.keys()].map(async (type) => {
        try {
          return [type, await this.library.geometry(type)] as const;
        } catch {
          return [type, null] as const;
        }
      }),
    );
    if (generation !== this.generation) return; // superseded while loading
    this.clearMeshes();
    for (const [type, geometry] of loaded) {
      const indices = byType.get(type) ?? [];
      if (!geometry || !indices.length) continue;
      const mesh = new THREE.InstancedMesh(geometry, this.library.material, indices.length);
      mesh.name = `props:${type}`;
      // They cast shadows but do not receive them: small, double-sided
      // props in the scene's 80 m shadow map would shadow themselves
      // (acne) and shimmer as the camera moves. The car does the same.
      mesh.castShadow = true;
      mesh.receiveShadow = false;
      this.group.add(mesh);
      this.meshes.set(type, { mesh, indices });
    }
    this.ground();
  }

  private writeMatrices(): void {
    const matrix = new THREE.Matrix4();
    for (const { mesh, indices } of this.meshes.values()) {
      indices.forEach((index, instance) => {
        const placement = this.placements[index];
        if (placement) mesh.setMatrixAt(instance, placementMatrix(placement, this.heights[index] ?? 0, matrix));
      });
      mesh.instanceMatrix.needsUpdate = true;
      mesh.computeBoundingSphere();
      mesh.computeBoundingBox();
    }
  }
}

/** What the editor reports to its panel. */
export interface PropEditEvents {
  /** The placements changed (and should be saved). */
  changed(placements: PropPlacement[]): void;
  /** The selected placed prop (index into placements), or -1. */
  selected(index: number): void;
  /** A placement or move was refused (why). */
  blocked?(message: string): void;
}

/**
 * Editing props on the terrain. With a prop type armed, the pointer shows a
 * ghost of it: click to place, or press and drag to aim it. Otherwise click a
 * placed prop to select it and drag it to move it. Q / E turn the ghost or
 * the selection, Delete removes the selection, Esc disarms or deselects.
 */
export class PropEditLayer {
  private armed: string | null = null;
  private selectedIndex = -1;
  /** The placing preview: drawn like a placed prop (same shader), with its ring. */
  private ghost: THREE.InstancedMesh | null = null;
  private readonly ghostRing: THREE.Mesh;
  private readonly ring: THREE.Mesh;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private yaw = 0;
  private scale = 1;
  private gesture: {
    kind: "place" | "move";
    pointerId: number;
    anchor: THREE.Vector3;
    offset: [number, number];
    /** Where a moved prop started (MuJoCo x, y), to put it back if refused. */
    from: [number, number];
    moved: boolean;
  } | null = null;
  private controlsWereEnabled = true;

  constructor(
    private readonly host: PropHost,
    private readonly layer: PropLayer,
    private readonly events: PropEditEvents,
  ) {
    this.ring = new THREE.Mesh(layer.library.ringGeometry, layer.library.ringMaterial);
    this.ring.renderOrder = 14;
    this.ring.visible = false;
    this.ghostRing = new THREE.Mesh(layer.library.ringGeometry, layer.library.ringMaterial);
    this.ghostRing.renderOrder = 14;
    this.ghostRing.visible = false;
    host.scene.add(this.ghostRing);
    host.scene.add(this.ring);
    const { canvas } = host;
    canvas.addEventListener("pointerdown", this.handleDown, { capture: true });
    canvas.addEventListener("pointermove", this.handleMove);
    canvas.addEventListener("pointerup", this.handleUp);
    canvas.addEventListener("pointercancel", this.handleUp);
    canvas.addEventListener("pointerleave", this.handleLeave);
    canvas.addEventListener("dragover", this.handleDragOver);
    canvas.addEventListener("drop", this.handleDrop);
    window.addEventListener("keydown", this.handleKey, { capture: true });
  }

  get armedType(): string | null {
    return this.armed;
  }

  get selection(): number {
    return this.selectedIndex;
  }

  /** Size for newly placed props. */
  setScale(scale: number): void {
    this.scale = clampScale(scale);
    this.styleGhost();
  }

  /** Arm `type` for placing (null disarms). */
  async arm(type: string | null): Promise<void> {
    this.armed = type;
    this.removeGhost();
    if (type) this.select(-1);
    this.host.canvas.style.cursor = type ? "copy" : "";
    if (!type) return;
    try {
      const geometry = await this.layer.library.geometry(type);
      if (this.armed !== type) return;
      this.ghost = new THREE.InstancedMesh(geometry, this.layer.library.material, 1);
      this.ghost.setMatrixAt(0, new THREE.Matrix4());
      this.ghost.frustumCulled = false;
      this.ghost.visible = false;
      this.host.scene.add(this.ghost);
      this.styleGhost();
    } catch {
      // A missing mesh just shows no ghost; placing still works.
    }
  }

  select(index: number): void {
    this.selectedIndex = index >= 0 && index < this.layer.placements.length ? index : -1;
    this.placeRing();
    this.events.selected(this.selectedIndex);
  }

  /** Change the selected prop (turn, resize) and save. */
  editSelected(change: Partial<Pick<PropPlacement, "yaw" | "scale">>): void {
    const placement = this.layer.placements[this.selectedIndex];
    if (!placement) return;
    const before = { yaw: placement.yaw, scale: placement.scale };
    if (change.yaw !== undefined) placement.yaw = wrapAngle(change.yaw);
    if (change.scale !== undefined) placement.scale = clampScale(change.scale);
    const refusal = this.layer.blocked(placement);
    if (refusal) {
      Object.assign(placement, before); // turning or growing it would reach a car
      this.events.selected(this.selectedIndex);
      this.events.blocked?.(refusal);
      return;
    }
    this.layer.update(this.selectedIndex);
    this.placeRing();
    this.events.selected(this.selectedIndex); // refresh the panel's readouts
    this.commit();
  }

  deleteSelected(): void {
    if (this.selectedIndex < 0) return;
    const placements = this.layer.placements.filter((_, index) => index !== this.selectedIndex);
    this.selectedIndex = -1;
    void this.layer.set(placements).then(() => this.placeRing());
    this.events.selected(-1);
    this.events.changed(placements);
  }

  duplicateSelected(): void {
    const placement = this.layer.placements[this.selectedIndex];
    if (!placement) return;
    const offset = 0.15 * placement.scale + 0.1;
    const copy = {
      ...placement,
      x: placement.x + offset * Math.cos(placement.yaw),
      y: placement.y + offset * Math.sin(placement.yaw),
    };
    const placements = [...this.layer.placements, copy];
    void this.layer.set(placements).then(() => this.select(placements.length - 1));
    this.events.changed(placements);
  }

  clearAll(): void {
    this.selectedIndex = -1;
    void this.layer.set([]).then(() => this.placeRing());
    this.events.selected(-1);
    this.events.changed([]);
  }

  dispose(): void {
    const { canvas } = this.host;
    canvas.removeEventListener("pointerdown", this.handleDown, { capture: true });
    canvas.removeEventListener("pointermove", this.handleMove);
    canvas.removeEventListener("pointerup", this.handleUp);
    canvas.removeEventListener("pointercancel", this.handleUp);
    canvas.removeEventListener("pointerleave", this.handleLeave);
    canvas.removeEventListener("dragover", this.handleDragOver);
    canvas.removeEventListener("drop", this.handleDrop);
    window.removeEventListener("keydown", this.handleKey, { capture: true });
    canvas.style.cursor = "";
    if (this.gesture) this.host.controls.enabled = this.controlsWereEnabled;
    this.removeGhost();
    this.host.scene.remove(this.ring, this.ghostRing); // shared geometry and material stay
  }

  private commit(): void {
    this.events.changed(this.layer.placements.map((placement) => ({ ...placement })));
  }

  private aim(clientX: number, clientY: number): void {
    const rect = this.host.canvas.getBoundingClientRect();
    this.pointer.set(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.host.camera);
  }

  /** The terrain point under a canvas position (Three.js), or null. */
  private ground(clientX: number, clientY: number): THREE.Vector3 | null {
    const grid = terrainHeights(this.host.terrain());
    if (!grid) return null;
    this.aim(clientX, clientY);
    return grid.intersect(this.raycaster.ray);
  }

  private styleGhost(point?: THREE.Vector3): void {
    if (!this.ghost) return;
    if (point) {
      // Stand the preview where it would stand once placed (its footprint's top).
      const type = this.armed ? this.layer.library.type(this.armed) : undefined;
      const preview = { type: this.armed ?? "", x: point.x, y: -point.z, yaw: this.yaw, scale: this.scale };
      const grid = terrainHeights(this.host.terrain());
      this.ghost.position.set(point.x, grid ? standingHeight(grid, preview, type) : point.y, point.z);
      this.ghost.visible = true;
      const radius = type ? 0.5 * Math.hypot(type.size[0], type.size[1]) * this.scale + 0.04 : 0.1;
      this.ghostRing.position.set(point.x, this.ghost.position.y + 0.01, point.z);
      this.ghostRing.scale.setScalar(radius);
      this.ghostRing.visible = true;
    }
    this.ghost.rotation.set(0, this.yaw, 0);
    this.ghost.scale.setScalar(this.scale);
  }

  private hideGhost(): void {
    if (this.ghost) this.ghost.visible = false;
    this.ghostRing.visible = false;
  }

  private removeGhost(): void {
    if (this.ghost) {
      this.host.scene.remove(this.ghost);
      this.ghost.dispose();
    }
    this.ghost = null;
    this.ghostRing.visible = false;
  }

  private placeRing(): void {
    const placement = this.layer.placements[this.selectedIndex];
    const type = placement ? this.layer.library.type(placement.type) : undefined;
    if (!placement || !type) {
      this.ring.visible = false;
      return;
    }
    const radius = 0.5 * Math.hypot(type.size[0], type.size[1]) * placement.scale + 0.04;
    this.ring.position.set(placement.x, this.layer.heightOf(this.selectedIndex) + 0.01, -placement.y);
    this.ring.scale.setScalar(radius);
    this.ring.visible = true;
  }

  private place(point: THREE.Vector3): void {
    if (!this.armed) return;
    const placement: PropPlacement = {
      type: this.armed,
      x: point.x,
      y: -point.z,
      yaw: wrapAngle(this.yaw),
      scale: this.scale,
    };
    const refusal = this.layer.blocked(placement);
    if (refusal) {
      this.events.blocked?.(refusal);
      return;
    }
    const placements = [...this.layer.placements, placement];
    void this.layer.set(placements);
    this.events.changed(placements);
  }

  private grab(event: PointerEvent): void {
    event.preventDefault();
    event.stopImmediatePropagation();
    this.controlsWereEnabled = this.host.controls.enabled;
    this.host.controls.enabled = false;
    this.host.canvas.setPointerCapture?.(event.pointerId);
  }

  private readonly handleDown = (event: PointerEvent): void => {
    if (event.button !== 0) return;
    if (this.armed) {
      const point = this.ground(event.clientX, event.clientY);
      if (!point) return;
      this.grab(event);
      this.gesture = {
        kind: "place", pointerId: event.pointerId, anchor: point, offset: [0, 0], from: [0, 0], moved: false,
      };
      this.styleGhost(point);
      return;
    }
    this.aim(event.clientX, event.clientY);
    const index = this.layer.pick(this.raycaster);
    if (index < 0) {
      if (this.selectedIndex >= 0) this.select(-1);
      return;
    }
    const point = this.ground(event.clientX, event.clientY);
    const placement = this.layer.placements[index];
    if (!point || !placement) return;
    this.grab(event);
    this.select(index);
    this.gesture = {
      kind: "move",
      pointerId: event.pointerId,
      anchor: point,
      offset: [placement.x - point.x, placement.y + point.z],
      from: [placement.x, placement.y],
      moved: false,
    };
  };

  private readonly handleMove = (event: PointerEvent): void => {
    const gesture = this.gesture;
    if (!gesture) {
      if (this.armed) {
        const point = this.ground(event.clientX, event.clientY);
        if (point) this.styleGhost(point);
        else if (this.ghost) this.hideGhost();
      }
      return;
    }
    const point = this.ground(event.clientX, event.clientY);
    if (!point) return;
    if (gesture.kind === "place") {
      const dx = point.x - gesture.anchor.x;
      const dy = -(point.z - gesture.anchor.z);
      if (Math.hypot(dx, dy) > 0.04) {
        gesture.moved = true;
        this.yaw = Math.atan2(dy, dx);
        this.styleGhost();
      }
      return;
    }
    const placement = this.layer.placements[this.selectedIndex];
    if (!placement) return;
    gesture.moved = true;
    placement.x = point.x + gesture.offset[0];
    placement.y = -point.z + gesture.offset[1];
    this.layer.update(this.selectedIndex);
    this.placeRing();
  };

  private readonly handleUp = (event: PointerEvent): void => {
    const gesture = this.gesture;
    if (!gesture || gesture.pointerId !== event.pointerId) return;
    this.gesture = null;
    this.host.controls.enabled = this.controlsWereEnabled;
    this.host.canvas.releasePointerCapture?.(event.pointerId);
    if (gesture.kind === "place") {
      this.place(gesture.anchor);
      return;
    }
    if (!gesture.moved) return;
    const placement = this.layer.placements[this.selectedIndex];
    const refusal = placement ? this.layer.blocked(placement) : null;
    if (placement && refusal) {
      [placement.x, placement.y] = gesture.from;
      this.layer.update(this.selectedIndex);
      this.placeRing();
      this.events.blocked?.(refusal);
      return;
    }
    this.commit();
  };

  private readonly handleLeave = (): void => {
    if (!this.gesture && this.ghost) this.hideGhost();
  };

  private readonly handleDragOver = (event: DragEvent): void => {
    if (!event.dataTransfer?.types.includes("application/x-roboracer-prop")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    const point = this.ground(event.clientX, event.clientY);
    if (point) this.styleGhost(point);
  };

  private readonly handleDrop = (event: DragEvent): void => {
    const type = event.dataTransfer?.getData("application/x-roboracer-prop");
    if (!type) return;
    event.preventDefault();
    const point = this.ground(event.clientX, event.clientY);
    if (!point) return;
    const armed = this.armed;
    this.armed = type;
    this.place(point);
    this.armed = armed;
  };

  private readonly handleKey = (event: KeyboardEvent): void => {
    const active = document.activeElement;
    if (active instanceof HTMLInputElement && active.type !== "range") return;
    if (active instanceof HTMLTextAreaElement || active instanceof HTMLSelectElement) return;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const step = event.shiftKey ? ROTATE_STEP / 3 : ROTATE_STEP;
    if (event.code === "KeyQ" || event.code === "KeyE") {
      const turn = event.code === "KeyQ" ? step : -step;
      if (this.armed) {
        this.yaw = wrapAngle(this.yaw + turn);
        this.styleGhost();
      } else if (this.selectedIndex >= 0) {
        this.editSelected({ yaw: (this.layer.placements[this.selectedIndex]?.yaw ?? 0) + turn });
      } else {
        return;
      }
      event.preventDefault();
    } else if ((event.code === "Delete" || event.code === "Backspace") && this.selectedIndex >= 0) {
      event.preventDefault();
      this.deleteSelected();
    } else if (event.code === "Escape" && (this.armed || this.selectedIndex >= 0)) {
      event.preventDefault();
      event.stopImmediatePropagation();
      if (this.armed) {
        void this.arm(null);
        this.events.selected(-1);
      } else {
        this.select(-1);
      }
    }
  };
}
