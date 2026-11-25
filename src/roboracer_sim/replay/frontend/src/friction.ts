import * as THREE from "three";

import type { ReplayAPI } from "./api";
import { threeToMujoco, type PathLayerHost } from "./pathlayer";
import type { FrictionZone } from "./types";

/** At most this many zones per map (the server's limit too). */
export const MAX_FRICTION_ZONES = 64;
export const MIN_FRICTION = 0.05;
export const MAX_FRICTION = 3.0;

/** Low grip blue, ordinary green, high red: the same ramp the map's surface colours use. */
export function frictionColour(friction: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, (friction - 0.1) / 1.4));
  const stops = [
    [60, 140, 255],
    [70, 220, 200],
    [190, 230, 60],
    [255, 120, 60],
  ];
  const position = t * (stops.length - 1);
  const k = Math.min(Math.floor(position), stops.length - 2);
  const a = stops[k] ?? [0, 0, 0];
  const b = stops[k + 1] ?? a;
  const f = position - k;
  return [0, 1, 2].map((i) => Math.round((a[i] ?? 0) + ((b[i] ?? 0) - (a[i] ?? 0)) * f)) as [
    number,
    number,
    number,
  ];
}

/** A rectangle from two corners (map metres), min/max ordered. */
export function zoneFromCorners(
  a: readonly number[],
  b: readonly number[],
  friction: number,
): FrictionZone {
  const [ax = 0, ay = 0] = a;
  const [bx = 0, by = 0] = b;
  return {
    x0: Math.min(ax, bx),
    y0: Math.min(ay, by),
    x1: Math.max(ax, bx),
    y1: Math.max(ay, by),
    friction,
  };
}

/** The topmost zone (the last drawn) containing map point `(x, y)`, or -1. */
export function zoneAt(zones: readonly FrictionZone[], x: number, y: number): number {
  for (let index = zones.length - 1; index >= 0; index -= 1) {
    const zone = zones[index];
    if (zone && x >= zone.x0 && x <= zone.x1 && y >= zone.y0 && y <= zone.y1) return index;
  }
  return -1;
}

const VERTEX = /* glsl */ `
  varying vec3 vWorld;
  void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    vWorld = world.xyz;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

const FRAGMENT = /* glsl */ `
  #define MAX_ZONES ${MAX_FRICTION_ZONES}
  uniform vec4 uRects[MAX_ZONES];
  uniform float uFriction[MAX_ZONES];
  uniform int uCount;
  uniform int uSelected;
  uniform vec4 uDraft;
  uniform float uDraftFriction;
  uniform sampler2D uMask;
  uniform bool uHasMask;
  uniform vec4 uBounds;
  uniform vec2 uMaskSize;
  varying vec3 vWorld;

  vec3 ramp(float friction) {
    float t = clamp((friction - 0.1) / 1.4, 0.0, 1.0) * 3.0;
    vec3 a = vec3(60.0, 140.0, 255.0) / 255.0;
    vec3 b = vec3(70.0, 220.0, 200.0) / 255.0;
    vec3 c = vec3(190.0, 230.0, 60.0) / 255.0;
    vec3 d = vec3(255.0, 120.0, 60.0) / 255.0;
    if (t < 1.0) return mix(a, b, t);
    if (t < 2.0) return mix(b, c, t - 1.0);
    return mix(c, d, t - 2.0);
  }

  bool inside(vec4 rect, vec2 p) {
    return p.x >= rect.x && p.x <= rect.z && p.y >= rect.y && p.y <= rect.w;
  }

  float edge(vec4 rect, vec2 p) {
    return min(min(p.x - rect.x, rect.z - p.x), min(p.y - rect.y, rect.w - p.y));
  }

  void main() {
    vec2 p = vec2(vWorld.x, -vWorld.z);  // three.js to MuJoCo map metres
    if (uHasMask) {
      // Only the on-track cells take a zone's grip (the server's rule): tint
      // exactly those. Mask texels sit on the grid's cell centres.
      vec2 t = (p - uBounds.xy) / max(uBounds.zw - uBounds.xy, vec2(1e-6));
      vec2 uv = (t * (uMaskSize - 1.0) + 0.5) / uMaskSize;
      if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) discard;
      if (texture2D(uMask, uv).r < 0.5) discard;
    } else {
      // Until the mask loads, leave steep ground (walls) bare at least.
      vec3 normal = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
      if (abs(normal.y) < 0.5) discard;
    }
    int hit = -1;
    for (int i = 0; i < MAX_ZONES; i++) {
      if (i >= uCount) break;
      if (inside(uRects[i], p)) hit = i;
    }
    float friction;
    float border;
    bool selected = false;
    if (uDraftFriction > 0.0 && inside(uDraft, p)) {
      friction = uDraftFriction;
      border = edge(uDraft, p);
    } else if (hit >= 0) {
      friction = uFriction[hit];
      border = edge(uRects[hit], p);
      selected = hit == uSelected;
    } else {
      discard;
    }
    float outline = 1.0 - smoothstep(0.03, 0.09, border);
    float alpha = mix(selected ? 0.62 : 0.46, 0.95, outline);
    vec3 colour = mix(ramp(friction), vec3(1.0), outline * (selected ? 0.85 : 0.35));
    gl_FragColor = vec4(colour, alpha);
  }
`;

/** What the friction layer needs from the scene (implemented by `ReplayScene`). */
export interface FrictionLayerHost extends PathLayerHost {
  /** A mesh draped over the ground, to tint where the zones are. */
  ground: () => THREE.Object3D | null;
}

/**
 * Friction zones drawn over the map: each a translucent tint on the ground,
 * coloured by its friction. Drag on the map to add a rectangle with the
 * current friction; click a zone to select it.
 */
export class FrictionLayer {
  readonly zones: FrictionZone[] = [];
  selected = -1;
  private readonly material: THREE.ShaderMaterial;
  private readonly overlay: THREE.Object3D | null;
  private readonly labels = new THREE.Group();
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private start: number[] | null = null;
  private startPoint: THREE.Vector3 | null = null;
  private dragged = false;
  private controlsWereEnabled = true;
  private mask: THREE.Texture | null = null;

  constructor(
    private readonly host: FrictionLayerHost,
    private readonly friction: () => number,
    private readonly onChange: (zones: readonly FrictionZone[], selected: number) => void,
  ) {
    this.material = new THREE.ShaderMaterial({
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
      uniforms: {
        uRects: { value: Array.from({ length: MAX_FRICTION_ZONES }, () => new THREE.Vector4()) },
        uFriction: { value: new Float32Array(MAX_FRICTION_ZONES) },
        uCount: { value: 0 },
        uSelected: { value: -1 },
        uDraft: { value: new THREE.Vector4() },
        uDraftFriction: { value: 0 },
        uMask: { value: null },
        uHasMask: { value: false },
        uBounds: { value: new THREE.Vector4() },
        uMaskSize: { value: new THREE.Vector2(1, 1) },
      },
    });
    this.overlay = this.buildOverlay();
    this.labels.renderOrder = 14;
    host.scene.add(this.labels);
    host.canvas.addEventListener("pointerdown", this.handleDown, { capture: true });
    host.canvas.addEventListener("pointermove", this.handleMove);
    host.canvas.addEventListener("pointerup", this.handleUp);
    host.canvas.style.cursor = "crosshair";
  }

  /**
   * Tint only where zones take effect: `mask` is white on the map's on-track
   * cells (rows north first) spanning `bounds` (cell centres, map metres).
   */
  setMask(mask: THREE.Texture, bounds: { x: [number, number]; y: [number, number] }): void {
    const uniforms = this.material.uniforms;
    const image = mask.image as { width?: number; height?: number } | undefined;
    mask.magFilter = THREE.NearestFilter;
    mask.minFilter = THREE.NearestFilter;
    mask.generateMipmaps = false;
    mask.needsUpdate = true;
    this.mask?.dispose();
    this.mask = mask;
    if (uniforms.uMask) uniforms.uMask.value = mask;
    (uniforms.uBounds?.value as THREE.Vector4).set(bounds.x[0], bounds.y[0], bounds.x[1], bounds.y[1]);
    (uniforms.uMaskSize?.value as THREE.Vector2).set(image?.width ?? 1, image?.height ?? 1);
    if (uniforms.uHasMask) uniforms.uHasMask.value = true;
  }

  /** Show `zones` (replacing any shown). */
  setZones(zones: readonly FrictionZone[]): void {
    this.zones.splice(0, this.zones.length, ...zones.map((zone) => ({ ...zone })));
    this.selected = Math.min(this.selected, this.zones.length - 1);
    this.changed();
  }

  setFriction(index: number, friction: number): void {
    const zone = this.zones[index];
    if (!zone || !Number.isFinite(friction)) return;
    zone.friction = Math.min(MAX_FRICTION, Math.max(MIN_FRICTION, friction));
    this.changed();
  }

  remove(index: number): void {
    if (index < 0 || index >= this.zones.length) return;
    this.zones.splice(index, 1);
    if (this.selected >= this.zones.length) this.selected = this.zones.length - 1;
    this.changed();
  }

  /** Remove the newest zone (Ctrl+Z). */
  undo(): void {
    this.remove(this.zones.length - 1);
  }

  clear(): void {
    this.zones.length = 0;
    this.selected = -1;
    this.changed();
  }

  select(index: number): void {
    this.selected = index;
    this.changed();
  }

  dispose(): void {
    const { canvas } = this.host;
    canvas.removeEventListener("pointerdown", this.handleDown, { capture: true });
    canvas.removeEventListener("pointermove", this.handleMove);
    canvas.removeEventListener("pointerup", this.handleUp);
    canvas.style.cursor = "";
    if (this.start) this.host.controls.enabled = this.controlsWereEnabled;
    this.overlay?.parent?.remove(this.overlay);
    this.clearLabels();
    this.host.scene.remove(this.labels);
    this.mask?.dispose();
    this.material.dispose();
  }

  /** A copy of the draped ground mesh (geometry shared) wearing the zone shader. */
  private buildOverlay(): THREE.Object3D | null {
    const ground = this.host.ground();
    if (!ground?.parent) return null;
    const overlay = ground.clone(true);
    overlay.name = "friction-zones";
    overlay.visible = true;
    overlay.traverse((object) => {
      object.visible = true;
      object.renderOrder = 13;
      if (object instanceof THREE.Mesh) {
        object.material = this.material;
        object.castShadow = false;
        object.receiveShadow = false;
      }
    });
    ground.parent.add(overlay);
    return overlay;
  }

  private changed(): void {
    const uniforms = this.material.uniforms;
    const rects = uniforms.uRects?.value as THREE.Vector4[];
    const frictions = uniforms.uFriction?.value as Float32Array;
    this.zones.slice(0, MAX_FRICTION_ZONES).forEach((zone, index) => {
      rects[index]?.set(zone.x0, zone.y0, zone.x1, zone.y1);
      frictions[index] = zone.friction;
    });
    if (uniforms.uCount) uniforms.uCount.value = Math.min(this.zones.length, MAX_FRICTION_ZONES);
    if (uniforms.uSelected) uniforms.uSelected.value = this.selected;
    this.refreshLabels();
    this.onChange(this.zones, this.selected);
  }

  private clearLabels(): void {
    for (const child of [...this.labels.children]) {
      const sprite = child as THREE.Sprite;
      sprite.material.map?.dispose();
      sprite.material.dispose();
      this.labels.remove(sprite);
    }
  }

  /** A "μ 0.30" tag over every zone, at the ground under its centre. */
  private refreshLabels(): void {
    this.clearLabels();
    const terrain = this.host.terrain();
    this.zones.forEach((zone, index) => {
      const x = (zone.x0 + zone.x1) / 2;
      const y = (zone.y0 + zone.y1) / 2;
      const height = terrain ? this.groundHeight(terrain, x, y) : 0;
      const sprite = frictionTag(`μ ${zone.friction.toFixed(2)}`, zone.friction, index === this.selected);
      // Readable over a whole map, never wider than the zone itself.
      const width = Math.min(3, Math.max(0.8, 0.4 * Math.min(zone.x1 - zone.x0, zone.y1 - zone.y0)));
      sprite.scale.set(width, width * 0.375, 1);
      sprite.position.set(x, height + 0.3 + 0.4 * width, -y);
      this.labels.add(sprite);
    });
  }

  private groundHeight(terrain: THREE.Object3D, x: number, y: number): number {
    this.raycaster.set(new THREE.Vector3(x, 1000, -y), new THREE.Vector3(0, -1, 0));
    return this.raycaster.intersectObject(terrain, true)[0]?.point.y ?? 0;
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
    return this.raycaster.intersectObject(terrain, true)[0]?.point.clone() ?? null;
  }

  private setDraft(zone: FrictionZone | null): void {
    const uniforms = this.material.uniforms;
    if (zone) (uniforms.uDraft?.value as THREE.Vector4).set(zone.x0, zone.y0, zone.x1, zone.y1);
    if (uniforms.uDraftFriction) uniforms.uDraftFriction.value = zone ? zone.friction : 0;
  }

  private readonly handleDown = (event: PointerEvent): void => {
    if (event.button !== 0) return;
    const point = this.hit(event);
    if (!point) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    this.start = threeToMujoco(point);
    this.startPoint = point;
    this.dragged = false;
    this.controlsWereEnabled = this.host.controls.enabled;
    this.host.controls.enabled = false;
    this.host.canvas.setPointerCapture?.(event.pointerId);
  };

  private readonly handleMove = (event: PointerEvent): void => {
    if (!this.start || !this.startPoint) return;
    const point = this.hit(event);
    if (!point) return;
    if (point.distanceTo(this.startPoint) > 0.1) this.dragged = true;
    if (this.dragged) this.setDraft(zoneFromCorners(this.start, threeToMujoco(point), this.friction()));
  };

  private readonly handleUp = (event: PointerEvent): void => {
    if (!this.start) return;
    const start = this.start;
    this.start = null;
    this.host.controls.enabled = this.controlsWereEnabled;
    this.host.canvas.releasePointerCapture?.(event.pointerId);
    this.setDraft(null);
    const point = this.hit(event);
    if (!this.dragged || !point) {
      // A click selects the zone under it (or none).
      const [x = 0, y = 0] = start;
      this.select(zoneAt(this.zones, x, y));
      return;
    }
    const zone = zoneFromCorners(start, threeToMujoco(point), this.friction());
    if ((zone.x1 - zone.x0) * (zone.y1 - zone.y0) < 0.02) return;
    if (this.zones.length >= MAX_FRICTION_ZONES) return;
    this.zones.push(zone);
    this.selected = this.zones.length - 1;
    this.changed();
  };
}

function frictionTag(text: string, friction: number, selected: boolean): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 96;
  const context = canvas.getContext("2d");
  if (context) {
    const [r, g, b] = frictionColour(friction);
    context.fillStyle = "rgba(10, 14, 11, 0.82)";
    context.beginPath();
    context.roundRect?.(8, 14, 240, 68, 16);
    context.fill();
    context.lineWidth = selected ? 7 : 4;
    context.strokeStyle = `rgb(${r}, ${g}, ${b})`;
    context.stroke();
    context.fillStyle = "#f2f5f0";
    context.font = "700 40px ui-monospace, monospace";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(text, 128, 49);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true, toneMapped: false }),
  );
  sprite.scale.set(0.8, 0.3, 1);
  sprite.renderOrder = 14;
  return sprite;
}

export interface FrictionToolElements {
  section: HTMLElement;
  value: HTMLInputElement;
  list: HTMLElement;
  count: HTMLElement;
  undo: HTMLButtonElement;
  clear: HTMLButtonElement;
  apply: HTMLButtonElement;
  status: HTMLElement;
}

/** Scene operations the friction tool needs (implemented by `ReplayScene`). */
export interface FrictionScene {
  startFriction(
    friction: () => number,
    onChange: (zones: readonly FrictionZone[], selected: number) => void,
  ): FrictionLayer | null;
  stopFriction(): void;
}

/**
 * "Friction zones" mode of the map editor: drag rectangles over the track,
 * give each its friction, then save them to the map, which records a fresh
 * preview of the edited map.
 */
export class FrictionTool {
  private layer: FrictionLayer | null = null;
  private trackID = "";
  private saved = "[]";
  /** Shown once the edited map has reloaded. */
  private notice = "";

  constructor(
    private readonly api: ReplayAPI,
    private readonly scene: FrictionScene,
    private readonly elements: FrictionToolElements,
    private readonly onEdited: (runID: string) => void,
  ) {
    elements.undo.addEventListener("click", () => this.layer?.undo());
    elements.clear.addEventListener("click", () => this.layer?.clear());
    elements.apply.addEventListener("click", () => void this.apply());
    elements.value.addEventListener("change", () => {
      // Editing the friction also re-grips the selected zone.
      const layer = this.layer;
      if (layer && layer.selected >= 0) layer.setFriction(layer.selected, this.friction());
    });
  }

  get active(): boolean {
    return this.layer !== null;
  }

  undo(): void {
    this.layer?.undo();
  }

  async start(trackID: string): Promise<void> {
    this.stop();
    this.trackID = trackID;
    this.layer = this.scene.startFriction(
      () => this.friction(),
      (zones, selected) => this.render(zones, selected),
    );
    this.elements.status.textContent = this.notice;
    this.notice = "";
    if (!this.layer) {
      this.elements.status.textContent = "The map is still loading; try again in a moment.";
      return;
    }
    const layer = this.layer;
    try {
      const { zones, bounds } = await this.api.frictionZones(trackID);
      if (this.layer !== layer) return;
      this.saved = JSON.stringify(zones);
      layer.setZones(zones);
      if (bounds) {
        new THREE.TextureLoader().load(this.api.drivableMaskURL(trackID), (mask) => {
          if (this.layer === layer) layer.setMask(mask, bounds);
          else mask.dispose();
        });
      }
    } catch (error: unknown) {
      this.elements.status.textContent = error instanceof Error ? error.message : String(error);
    }
  }

  stop(): void {
    this.scene.stopFriction();
    this.layer = null;
  }

  private friction(): number {
    const value = Number(this.elements.value.value);
    return Number.isFinite(value) ? Math.min(MAX_FRICTION, Math.max(MIN_FRICTION, value)) : 0.5;
  }

  private render(zones: readonly FrictionZone[], selected: number): void {
    const { list, count, apply } = this.elements;
    count.textContent = String(zones.length);
    apply.disabled = JSON.stringify(zones) === this.saved;
    list.replaceChildren(
      ...zones.map((zone, index) => {
        const row = document.createElement("li");
        row.className = index === selected ? "selected" : "";
        const [r, g, b] = frictionColour(zone.friction);
        const swatch = document.createElement("span");
        swatch.className = "swatch";
        swatch.style.background = `rgb(${r}, ${g}, ${b})`;
        const label = document.createElement("button");
        label.type = "button";
        label.className = "zone-name";
        label.textContent = `Zone ${index + 1} · ${(zone.x1 - zone.x0).toFixed(1)} × ${(zone.y1 - zone.y0).toFixed(1)} m`;
        label.addEventListener("click", () => this.layer?.select(index));
        const input = document.createElement("input");
        input.type = "number";
        input.min = String(MIN_FRICTION);
        input.max = String(MAX_FRICTION);
        input.step = "0.05";
        input.value = zone.friction.toFixed(2);
        input.title = "Tyre friction coefficient μ in this zone";
        input.setAttribute("aria-label", `Friction of zone ${index + 1}`);
        input.addEventListener("change", () => this.layer?.setFriction(index, Number(input.value)));
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "quiet-button small";
        remove.textContent = "✕";
        remove.title = "Remove this zone";
        remove.addEventListener("click", () => this.layer?.remove(index));
        row.append(swatch, label, input, remove);
        return row;
      }),
    );
  }

  async apply(): Promise<string | null> {
    if (!this.layer) return null;
    const zones = this.layer.zones.map((zone) => ({ ...zone }));
    this.elements.apply.disabled = true;
    this.elements.status.textContent = zones.length
      ? "Saving the friction zones and rebuilding the preview…"
      : "Removing every friction zone and rebuilding the preview…";
    try {
      const runID = await this.api.setFrictionZones(this.trackID, zones);
      this.saved = JSON.stringify(zones);
      this.elements.status.textContent = "Saved. The edited map is loading.";
      this.notice = zones.length
        ? `Saved: ${zones.length} zone${zones.length === 1 ? "" : "s"} on the map. Drive it to feel the grip.`
        : "Saved: the map has no friction zones.";
      this.onEdited(runID);
      return runID;
    } catch (error: unknown) {
      this.elements.status.textContent = error instanceof Error ? error.message : String(error);
      this.elements.apply.disabled = false;
      return null;
    }
  }
}
