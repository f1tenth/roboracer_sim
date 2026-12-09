import * as THREE from "three";

import { terrainHit } from "./ground";
import type { ReplayAPI } from "./api";
import type { FrictionTool } from "./friction";
import type { PropTool } from "./proppanel";
import { threeToMujoco, type PathLayerHost } from "./pathlayer";

/**
 * Brush layer for erasing bumps: click or drag on the terrain to stamp
 * circles, shown as translucent red discs. Circles are `[x, y, radius]` in
 * MuJoCo metres, ready for `POST /api/maps/{track}/erase`.
 */
export class EraseLayer {
  readonly circles: number[][] = [];
  private readonly group = new THREE.Group();
  private readonly disc = new THREE.CircleGeometry(1, 40);
  private readonly material = new THREE.MeshBasicMaterial({
    color: "#ff4d4d",
    transparent: true,
    opacity: 0.45,
    depthTest: false,
    toneMapped: false,
  });
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private painting = false;
  private last: THREE.Vector3 | null = null;
  private controlsWereEnabled = true;

  constructor(
    private readonly host: PathLayerHost,
    private readonly radius: () => number,
    private readonly onChange: (count: number) => void,
  ) {
    this.group.renderOrder = 12;
    host.scene.add(this.group);
    host.canvas.addEventListener("pointerdown", this.handleDown, { capture: true });
    host.canvas.addEventListener("pointermove", this.handleMove);
    host.canvas.addEventListener("pointerup", this.handleUp);
    host.canvas.style.cursor = "crosshair";
  }

  undo(): void {
    if (!this.circles.length) return;
    this.circles.pop();
    this.group.remove(this.group.children[this.group.children.length - 1] as THREE.Object3D);
    this.onChange(this.circles.length);
  }

  clear(): void {
    this.circles.length = 0;
    this.group.clear();
    this.onChange(0);
  }

  dispose(): void {
    const { canvas } = this.host;
    canvas.removeEventListener("pointerdown", this.handleDown, { capture: true });
    canvas.removeEventListener("pointermove", this.handleMove);
    canvas.removeEventListener("pointerup", this.handleUp);
    canvas.style.cursor = "";
    if (this.painting) this.host.controls.enabled = this.controlsWereEnabled;
    this.host.scene.remove(this.group);
    this.disc.dispose();
    this.material.dispose();
  }

  private hit(event: PointerEvent): THREE.Vector3 | null {
    const terrain = this.host.terrain();
    if (!terrain) return null;
    const rect = this.host.canvas.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.host.camera);
    return terrainHit(terrain, this.raycaster.ray);
  }

  private stamp(point: THREE.Vector3): void {
    const radius = this.radius();
    const [x = 0, y = 0] = threeToMujoco(point);
    this.circles.push([x, y, radius]);
    const disc = new THREE.Mesh(this.disc, this.material);
    disc.rotation.x = -Math.PI / 2;
    disc.position.set(point.x, point.y + 0.03, point.z);
    disc.scale.setScalar(radius);
    disc.renderOrder = 12;
    this.group.add(disc);
    this.last = point;
    this.onChange(this.circles.length);
  }

  private readonly handleDown = (event: PointerEvent): void => {
    if (event.button !== 0) return;
    const point = this.hit(event);
    if (!point) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    this.painting = true;
    this.controlsWereEnabled = this.host.controls.enabled;
    this.host.controls.enabled = false;
    this.host.canvas.setPointerCapture?.(event.pointerId);
    this.stamp(point);
  };

  private readonly handleMove = (event: PointerEvent): void => {
    if (!this.painting) return;
    const point = this.hit(event);
    // Drag paints a stroke: a new disc every half radius.
    if (point && (!this.last || point.distanceTo(this.last) >= 0.5 * this.radius())) {
      this.stamp(point);
    }
  };

  private readonly handleUp = (event: PointerEvent): void => {
    if (!this.painting) return;
    this.painting = false;
    this.last = null;
    this.host.controls.enabled = this.controlsWereEnabled;
    this.host.canvas.releasePointerCapture?.(event.pointerId);
  };
}

export interface EraseToolElements {
  open: HTMLButtonElement;
  panel: HTMLElement;
  radius: HTMLInputElement;
  radiusValue: HTMLElement;
  count: HTMLElement;
  undo: HTMLButtonElement;
  clear: HTMLButtonElement;
  apply: HTMLButtonElement;
  close: HTMLButtonElement;
  status: HTMLElement;
}

/** The map editor's other modes: friction zones and props (tabs and their sections). */
export interface MapEditModes {
  title: HTMLElement;
  eraseTab: HTMLButtonElement;
  frictionTab: HTMLButtonElement;
  eraseSection: HTMLElement;
  frictionSection: HTMLElement;
  friction: FrictionTool;
  propsTab?: HTMLButtonElement;
  propsSection?: HTMLElement;
  props?: PropTool;
}

export type MapEditMode = "erase" | "friction" | "props";

const MODE_TITLES: Record<MapEditMode, string> = {
  erase: "Erase bumps",
  friction: "Friction zones",
  props: "Custom assets",
};

/** Scene operations the erase tool needs (implemented by `ReplayScene`). */
export interface EraseScene {
  startErase(radius: () => number, onChange: (count: number) => void): EraseLayer | null;
  stopErase(): void;
}

/**
 * "Erase bumps" panel for custom maps: mark circles, then flatten them on the
 * server, which records a fresh preview of the edited map.
 */
export class EraseTool {
  private layer: EraseLayer | null = null;
  private trackID = "";
  private mode: MapEditMode = "erase";

  constructor(
    private readonly api: ReplayAPI,
    private readonly scene: EraseScene,
    private readonly elements: EraseToolElements,
    private readonly onEdited: (runID: string) => void,
    private readonly onOpen: () => void = () => undefined,
    private readonly modes: MapEditModes | null = null,
  ) {
    modes?.eraseTab.addEventListener("click", () => this.setMode("erase"));
    modes?.frictionTab.addEventListener("click", () => this.setMode("friction"));
    modes?.propsTab?.addEventListener("click", () => this.setMode("props"));
    elements.open.addEventListener("click", () => this.open());
    elements.close.addEventListener("click", () => this.close());
    elements.undo.addEventListener("click", () => this.layer?.undo());
    elements.clear.addEventListener("click", () => this.layer?.clear());
    elements.apply.addEventListener("click", () => void this.apply());
    elements.radius.addEventListener("input", () => this.syncRadius());
    this.syncRadius();
  }

  get active(): boolean {
    return this.layer !== null || this.modes?.friction.active === true
      || this.modes?.props?.active === true;
  }

  /** The Assets tab is open (its keys and clicks belong to the prop editor). */
  get editingProps(): boolean {
    return this.isOpen && this.mode === "props";
  }

  get isOpen(): boolean {
    return !this.elements.panel.hidden;
  }

  /** Remove the last mark or zone (Ctrl+Z). */
  undo(): void {
    if (this.mode === "friction") this.modes?.friction.undo();
    else if (this.mode === "props") this.modes?.props?.undo();
    else this.layer?.undo();
  }

  /** Switch the editor between erasing bumps and friction zones. */
  setMode(mode: MapEditMode): void {
    const modes = this.modes;
    if (!modes) return;
    // Erasing and friction rewrite a custom map's bundle; props go on any map.
    if (!this.custom && mode !== "props" && modes.props) mode = "props";
    this.mode = mode;
    const tabs: [MapEditMode, HTMLButtonElement | undefined, HTMLElement | undefined][] = [
      ["erase", modes.eraseTab, modes.eraseSection],
      ["friction", modes.frictionTab, modes.frictionSection],
      ["props", modes.propsTab, modes.propsSection],
    ];
    for (const [name, tab, section] of tabs) {
      tab?.classList.toggle("active", name === mode);
      tab?.setAttribute("aria-selected", String(name === mode));
      if (section) section.hidden = name !== mode;
    }
    modes.title.textContent = MODE_TITLES[mode];
    if (!this.isOpen) return;
    if (mode !== "erase") {
      this.scene.stopErase();
      this.layer = null;
    }
    if (mode !== "friction") modes.friction.stop();
    if (mode !== "props") modes.props?.stop();
    if (mode === "friction") void modes.friction.start(this.trackID);
    else if (mode === "props") void modes.props?.start(this.trackID);
    else this.startErasing();
  }

  /** The map (re)loaded its ground: bring the open mode's layer back onto it. */
  groundReady(): void {
    if (this.isOpen) this.setMode(this.mode);
  }

  /**
   * Offer the editor on a server that accepts edits: props on any map, and
   * erasing and friction zones on custom maps (`custom`) too.
   */
  setTrack(trackID: string, editable: boolean, custom = editable): void {
    const changed = trackID !== this.trackID;
    this.trackID = trackID;
    this.custom = custom;
    const canEdit = editable && (custom || this.modes?.props !== undefined);
    this.elements.open.hidden = !canEdit;
    const modes = this.modes;
    if (modes) {
      for (const tab of [modes.eraseTab, modes.frictionTab]) {
        tab.disabled = !custom;
        tab.title = custom ? "" : "Only on custom maps (imported with + Add Custom Map)";
      }
    }
    if (!canEdit) this.close();
    else if (changed && this.isOpen) this.setMode(this.mode);
  }

  private custom = true;

  open(): void {
    if (this.modes) {
      this.onOpen();
      this.elements.panel.hidden = false;
      this.elements.status.textContent = "";
      this.setMode(this.mode);
      return;
    }
    if (!this.startErasing()) return;
    this.onOpen();
    this.elements.panel.hidden = false;
    this.elements.status.textContent = "";
  }

  private startErasing(): boolean {
    this.layer = this.scene.startErase(() => this.radiusMetres(), (count) => this.changed(count));
    this.changed(0);
    return this.layer !== null;
  }

  close(): void {
    this.scene.stopErase();
    this.modes?.friction.stop();
    this.modes?.props?.stop();
    this.layer = null;
    this.elements.panel.hidden = true;
  }

  private radiusMetres(): number {
    return Math.max(0.05, Number(this.elements.radius.value) || 0.4);
  }

  private syncRadius(): void {
    this.elements.radiusValue.textContent = `${this.radiusMetres().toFixed(2)} m`;
  }

  private changed(count: number): void {
    this.elements.count.textContent = String(count);
    this.elements.apply.disabled = count === 0;
  }

  async apply(): Promise<string | null> {
    if (!this.layer?.circles.length) return null;
    this.elements.apply.disabled = true;
    this.elements.status.textContent = "Flattening and rebuilding the preview…";
    try {
      const runID = await this.api.eraseMap(this.trackID, this.layer.circles);
      this.elements.status.textContent = "Done. The edited map is loading.";
      this.close();
      this.onEdited(runID);
      return runID;
    } catch (error: unknown) {
      this.elements.status.textContent = error instanceof Error ? error.message : String(error);
      this.elements.apply.disabled = false;
      return null;
    }
  }
}
