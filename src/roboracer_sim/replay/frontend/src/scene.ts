import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

import type { PropHost } from "./props";

import { WheelSpinSmoother } from "./interpolate";
import { EraseLayer } from "./erase";
import { FrictionLayer } from "./friction";
import { LidarCloud, lidarLayout } from "./lidar";
import { CarPlacer } from "./place";
import { agentCount, agentFields, focusFrame, type AgentInfo } from "./agents";
import { CheckpointEditLayer, PathEditLayer } from "./pathlayer";
import {
  applyMujocoPose,
  mujocoDirectionToThree,
  mujocoPositionToThree,
} from "./coordinates";
import type {
  CheckpointMarker,
  FrameValue,
  FrictionZone,
  ReplayChunk,
  ReplayFrame,
  RolloutManifest,
  SensorCameraConfig,
  ViewerConfig,
} from "./types";
import type { ReplayAPI } from "./api";

type CameraMode = "chase" | "zed" | "orbit" | "top";
const CAMERA_MODES: CameraMode[] = ["chase", "zed", "orbit", "top"];
/** ZED camera on the car: lens height above the ground and field of view. */
const ZED_HEIGHT = 0.16;
const ZED_FORWARD = 0.2;
const ZED_FOV = 70;
/**
 * Chassis origin above the floor for the default 1/10 car at rest, measured
 * in replays (the mount-height formula plus about 3 mm of suspension sag).
 */
const CAR_ORIGIN_HEIGHT = 0.032;
const DEFAULT_FOV = 52;
type OverlayName = "reference" | "checkpoints" | "surface" | "frustum" | "followed" | "lidar";

const CAR_ACCENT = new THREE.Color("#00d1da");
const OFFROAD_AMBER = new THREE.Color("#ffb84a");
// Live trail capacity in poses (about an hour at 50 poses a second).
const LIVE_TRAIL_MAX_POINTS = 200_000;
const DEFAULT_CHASE_CAMERA_OFFSET = new THREE.Vector3(-2.8, 1.45, 0);
const DEFAULT_CHASE_TARGET_OFFSET = new THREE.Vector3(1.3, 0.12, 0);
const scratch = new THREE.Vector3();
const cameraOffset = new THREE.Vector3();
const scratchJointQuaternion = new THREE.Quaternion();

/** Convert a vehicle-local chase rig point into Three.js world coordinates. */
export function chasePointToWorld(
  localPoint: THREE.Vector3,
  vehiclePosition: THREE.Vector3,
  vehicleQuaternion: THREE.Quaternion,
  result = new THREE.Vector3(),
): THREE.Vector3 {
  return result.copy(localPoint).applyQuaternion(vehicleQuaternion).add(vehiclePosition);
}

/** Convert a Three.js world point back into the vehicle-local chase rig. */
export function chasePointToLocal(
  worldPoint: THREE.Vector3,
  vehiclePosition: THREE.Vector3,
  vehicleQuaternion: THREE.Quaternion,
  result = new THREE.Vector3(),
): THREE.Vector3 {
  return result
    .copy(worldPoint)
    .sub(vehiclePosition)
    .applyQuaternion(vehicleQuaternion.clone().invert());
}

type VehicleJointType = "hinge" | "slide";
type VehicleJointField =
  | "steering_angles"
  | "suspension_displacements"
  | "wheel_angles";

interface VehicleJointSpec {
  field: VehicleJointField;
  names: readonly string[];
  type: VehicleJointType;
}

const VEHICLE_JOINT_SPECS: readonly VehicleJointSpec[] = [
  {
    field: "steering_angles",
    names: ["wheel_fl_steering", "wheel_fr_steering"],
    type: "hinge",
  },
  {
    field: "suspension_displacements",
    names: [
      "wheel_fl_suspension",
      "wheel_fr_suspension",
      "wheel_bl_suspension",
      "wheel_br_suspension",
    ],
    type: "slide",
  },
  {
    field: "wheel_angles",
    names: [
      "wheel_fl_throttle",
      "wheel_fr_throttle",
      "wheel_bl_throttle",
      "wheel_br_throttle",
    ],
    type: "hinge",
  },
];

export interface VehicleJointBinding {
  readonly node: THREE.Object3D;
  readonly type: VehicleJointType;
  readonly axis: THREE.Vector3;
  readonly translationAxis: THREE.Vector3;
  readonly bindPosition: THREE.Vector3;
  readonly bindQuaternion: THREE.Quaternion;
}

export type VehicleJointBindings = Record<VehicleJointField, VehicleJointBinding[]>;

function finiteJointValue(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

function jointAxis(node: THREE.Object3D): THREE.Vector3 {
  const value = node.userData.jointAxis as unknown;
  if (
    !Array.isArray(value)
    || value.length !== 3
    || value.some((component) => typeof component !== "number" || !Number.isFinite(component))
  ) {
    throw new Error(`Vehicle joint ${node.name} has no finite jointAxis[3] metadata`);
  }
  const axis = new THREE.Vector3(value[0], value[1], value[2]);
  if (axis.lengthSq() <= Number.EPSILON) {
    throw new Error(`Vehicle joint ${node.name} has a zero jointAxis`);
  }
  return axis.normalize();
}

/**
 * Capture the MJCF joint nodes' zero-position transforms from a loaded GLB.
 *
 * The asset remains in MuJoCo's native Z-up basis. The caller rotates its root
 * once; joint axes and recorded qpos values therefore retain their MJCF signs.
 */
export function bindVehicleJoints(root: THREE.Object3D): VehicleJointBindings {
  const result = {
    steering_angles: [],
    suspension_displacements: [],
    wheel_angles: [],
  } as VehicleJointBindings;
  for (const spec of VEHICLE_JOINT_SPECS) {
    for (const name of spec.names) {
      const node = root.getObjectByName(name);
      if (!node) throw new Error(`Vehicle asset is missing MJCF joint node ${name}`);
      const metadataType = node.userData.jointType;
      if (metadataType !== spec.type) {
        throw new Error(
          `Vehicle joint ${name} has type ${String(metadataType)}; expected ${spec.type}`,
        );
      }
      const axis = jointAxis(node);
      const bindQuaternion = node.quaternion.clone();
      result[spec.field].push({
        node,
        type: spec.type,
        axis,
        // A slide axis is body-local in MJCF, so express it in the parent frame
        // before adding it to Object3D.position. All current slide bind quats are
        // identity, but retaining this conversion keeps the binding exact.
        translationAxis: axis.clone().applyQuaternion(bindQuaternion),
        bindPosition: node.position.clone(),
        bindQuaternion,
      });
    }
  }
  return result;
}

/** Apply one replay frame to an MJCF-derived vehicle hierarchy without drift. */
export function applyVehicleJoints(
  bindings: VehicleJointBindings,
  frame: ReplayFrame,
): void {
  for (const spec of VEHICLE_JOINT_SPECS) {
    const rawValues = frame[spec.field];
    const values = Array.isArray(rawValues) && !rawValues.some(Array.isArray)
      ? rawValues
      : [];
    bindings[spec.field].forEach((binding, index) => {
      const value = finiteJointValue(values[index]);
      binding.node.position.copy(binding.bindPosition);
      binding.node.quaternion.copy(binding.bindQuaternion);
      if (binding.type === "slide") {
        binding.node.position.addScaledVector(binding.translationAxis, value);
      } else {
        scratchJointQuaternion.setFromAxisAngle(binding.axis, value);
        binding.node.quaternion.multiply(scratchJointQuaternion);
      }
    });
  }
}

function vector(value: FrameValue | undefined): number[] | undefined {
  if (!Array.isArray(value) || value.some(Array.isArray)) return undefined;
  return value.map((item) => typeof item === "number" ? item : 0);
}

function frameBoolean(value: FrameValue | undefined): boolean {
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value !== 0;
  if (Array.isArray(value) && value.length > 0) return frameBoolean(value[0]);
  return false;
}

/** Find the newest contiguous loaded segment ending at the playback cursor. */
/**
 * A live run's trail: poses appended as they stream in (no recorded chunks to
 * load). It starts over when the run jumps (a new `segment`: a restart, a
 * placed car, rebuilt physics), grows by doubling, and past `maxPoints` keeps
 * the newer half.
 */
export class LiveTrailBuffer {
  positions: Float32Array<ArrayBuffer>;
  count = 0;
  private segment = -1;

  constructor(private readonly maxPoints = LIVE_TRAIL_MAX_POINTS, initial: Float32Array<ArrayBuffer> = new Float32Array(0)) {
    this.positions = initial;
  }

  /** Append xyz; reports whether `positions` was replaced or shifted (re-upload it all). */
  push(x: number, y: number, z: number, segment: number): { replaced: boolean; shifted: boolean } {
    if (segment !== this.segment) {
      this.segment = segment;
      this.count = 0;
    }
    let shifted = false;
    if (this.count >= this.maxPoints) {
      const keep = Math.floor(this.maxPoints / 2);
      this.positions.copyWithin(0, (this.count - keep) * 3, this.count * 3);
      this.count = keep;
      shifted = true;
    }
    let replaced = false;
    if ((this.count + 1) * 3 > this.positions.length) {
      const grown = new Float32Array(Math.min(
        this.maxPoints * 3,
        Math.max(4096 * 3, this.positions.length * 2),
      ));
      grown.set(this.positions.subarray(0, this.count * 3));
      this.positions = grown;
      replaced = true;
    }
    const offset = this.count * 3;
    this.positions[offset] = x;
    this.positions[offset + 1] = y;
    this.positions[offset + 2] = z;
    this.count += 1;
    return { replaced, shifted };
  }

  /** The newest `percent` of the points as a draw range. */
  range(percent: number): { start: number; count: number } {
    const span = Math.floor(this.count * Math.max(0, Math.min(100, percent)) / 100);
    return { start: this.count - span, count: span };
  }
}

export function contiguousTrailStart(
  loaded: Uint8Array,
  frameIndex: number,
  requestedStart: number,
): number {
  for (let index = frameIndex; index >= requestedStart; index -= 1) {
    if (!loaded[index]) return index + 1;
  }
  return requestedStart;
}

export function disposeObjectResources(root: THREE.Object3D): void {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  root.traverse((object) => {
    const geometry = (object as THREE.Mesh).geometry;
    if (geometry instanceof THREE.BufferGeometry) geometries.add(geometry);
    const value = (object as THREE.Mesh).material;
    const objectMaterials = Array.isArray(value) ? [...value] : value ? [value] : [];
    // Terrain keeps both looks for the photo toggle; release whichever is hidden.
    for (const key of ["vertexColorMaterial", "photoMaterial"]) {
      const stashed = object.userData[key] as THREE.Material | undefined;
      if (stashed instanceof THREE.Material) objectMaterials.push(stashed);
    }
    for (const material of objectMaterials) {
      materials.add(material);
      for (const property of Object.values(material)) {
        if (property instanceof THREE.Texture) textures.add(property);
      }
    }
    if (object instanceof THREE.SkinnedMesh) object.skeleton.dispose();
  });
  for (const texture of textures) texture.dispose();
  for (const material of materials) material.dispose();
  for (const geometry of geometries) geometry.dispose();
}

/** The `comment roboracer_up <axis>` note in a PLY header, if present. */
export function plyUpAxis(bytes: ArrayBuffer): string | null {
  const head = new TextDecoder("ascii").decode(bytes.slice(0, 4096));
  const end = head.indexOf("end_header");
  const header = end >= 0 ? head.slice(0, end) : "";
  return /^comment roboracer_up (\w+)/m.exec(header)?.[1] ?? null;
}

/** Make a surface-label GLB readable above the base terrain without z-fighting. */
export function prepareSurfaceOverlay(root: THREE.Object3D, visible: boolean): void {
  root.rotation.x = -Math.PI / 2;
  root.position.y = 0.018;
  root.visible = visible;
  root.renderOrder = 2;
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    object.castShadow = false;
    object.receiveShadow = false;
    object.renderOrder = 2;
    const values = Array.isArray(object.material) ? object.material : [object.material];
    for (const material of values) {
      material.transparent = true;
      material.opacity = 0.58;
      material.depthWrite = false;
      material.polygonOffset = true;
      material.polygonOffsetFactor = -1;
      material.polygonOffsetUnits = -1;
      material.needsUpdate = true;
    }
  });
}

/**
 * Drape a top-down albedo image over the terrain mesh instead of its
 * per-vertex colours, so the image can be sharper than the display grid.
 *
 * Terrain GLBs keep Z-up track coordinates, so UVs come straight from each
 * vertex's x/y. The image covers the track bounds with pixel centres on the
 * outermost grid samples (row zero is the north edge, as written by the track
 * PNG helpers), hence the half-pixel inset.
 */
export function applyAlbedoTexture(
  root: THREE.Object3D,
  texture: THREE.Texture,
  maxAnisotropy = 1,
): boolean {
  const meshes: THREE.Mesh[] = [];
  const bounds = new THREE.Box3();
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    const position = object.geometry.getAttribute("position");
    if (!position) return;
    object.geometry.computeBoundingBox();
    if (object.geometry.boundingBox) bounds.union(object.geometry.boundingBox);
    meshes.push(object);
  });
  const image = texture.image as { width?: number; height?: number } | undefined;
  const width = image?.width ?? 0;
  const height = image?.height ?? 0;
  const spanX = bounds.max.x - bounds.min.x;
  const spanY = bounds.max.y - bounds.min.y;
  if (!meshes.length || width < 2 || height < 2 || spanX <= 0 || spanY <= 0) return false;

  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = maxAnisotropy;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.needsUpdate = true;
  const scaleU = (width - 1) / width;
  const scaleV = (height - 1) / height;
  for (const mesh of meshes) {
    const position = mesh.geometry.getAttribute("position");
    const uv = new Float32Array(position.count * 2);
    for (let index = 0; index < position.count; index += 1) {
      uv[index * 2] = ((position.getX(index) - bounds.min.x) / spanX) * scaleU + 0.5 / width;
      uv[index * 2 + 1] = ((position.getY(index) - bounds.min.y) / spanY) * scaleV + 0.5 / height;
    }
    mesh.geometry.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
    // Track GLBs carry no normals (GLTFLoader falls back to flat shading), so
    // a replacement lit material needs them computed or it renders black.
    if (!mesh.geometry.getAttribute("normal")) mesh.geometry.computeVertexNormals();
    const previous = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const roughness = previous instanceof THREE.MeshStandardMaterial ? previous.roughness : 0.9;
    const side = previous?.side ?? THREE.FrontSide;
    const photo = new THREE.MeshStandardMaterial({
      map: texture,
      roughness,
      metalness: 0,
      side,
      vertexColors: false,
    });
    // Keep the per-cell colour material so the viewer can switch back to it.
    const existing = mesh.userData.photoMaterial as THREE.Material | undefined;
    existing?.dispose();
    if (!mesh.userData.vertexColorMaterial && previous) {
      mesh.userData.vertexColorMaterial = previous;
    } else if (previous && previous !== mesh.userData.vertexColorMaterial) {
      previous.dispose();
    }
    mesh.userData.photoMaterial = photo;
    mesh.material = photo;
  }
  return true;
}

/** Show the draped photo texture, or the per-cell vertex colours, on terrain meshes. */
export function setTerrainPhoto(root: THREE.Object3D, enabled: boolean): boolean {
  let available = false;
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    const photo = object.userData.photoMaterial as THREE.Material | undefined;
    const cells = object.userData.vertexColorMaterial as THREE.Material | undefined;
    if (!photo || !cells) return;
    available = true;
    object.material = enabled ? photo : cells;
  });
  return available;
}

/**
 * Convert glTF vertex colours that hold sRGB-encoded bytes to linear values.
 *
 * Track GLBs store display colours as written into images (sRGB), while
 * glTF and three.js treat COLOR_0 as linear, which renders them washed out.
 */
export function srgbToLinear(value: number): number {
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}

export function linearizeVertexColors(root: THREE.Object3D): void {
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh) || object.userData.colorsLinearized) return;
    const color = object.geometry.getAttribute("color");
    if (!color) return;
    const linear = new Float32Array(color.count * color.itemSize);
    for (let index = 0; index < color.count; index += 1) {
      for (let channel = 0; channel < color.itemSize; channel += 1) {
        const value = color.getComponent(index, channel);
        linear[index * color.itemSize + channel] =
          channel < 3 ? srgbToLinear(value) : value;
      }
    }
    object.geometry.setAttribute("color", new THREE.BufferAttribute(linear, color.itemSize));
    object.userData.colorsLinearized = true;
  });
}

function viewerConfig(manifest: RolloutManifest): ViewerConfig {
  const configured = manifest.config.viewer ?? manifest.config.track?.viewer ?? {};
  const assetEnding = (name: string) => manifest.assets.find(
    (asset) => asset.path === name || asset.path.endsWith(`/${name}`),
  )?.path;
  return {
    ...configured,
    track_asset: configured.track_asset ?? assetEnding("terrain.glb"),
    surface_asset: configured.surface_asset ?? assetEnding("surface_labels.glb"),
    vehicle_asset: configured.vehicle_asset ?? assetEnding("vehicle.glb"),
    albedo_asset: configured.albedo_asset ?? assetEnding("albedo.png"),
    splat_asset: configured.splat_asset ?? assetEnding("scene.ply") ?? assetEnding("scene.splat"),
    splat_ceiling_asset: configured.splat_ceiling_asset
      ?? assetEnding("ceiling.ply") ?? assetEnding("ceiling.splat"),
    track_metadata: configured.track_metadata ?? assetEnding("metadata.json"),
  };
}

/** Build an immutable replay-asset URL keyed by the manifest's content hash. */
export function replayAssetURL(
  manifest: RolloutManifest,
  api: Pick<ReplayAPI, "assetURL">,
  path: string,
): string {
  const descriptor = manifest.assets.find((asset) => asset.path === path);
  const version = descriptor?.sha256
    || `${manifest.schema_version}-${manifest.track.hash || manifest.track.version}`;
  return api.assetURL(manifest.run_id, path, version);
}

/** Lap fraction (0-1) of the closed polyline point nearest `position` (x, y). */
export function lapFraction(reference: number[][], position: number[] | undefined): number {
  if (!position || reference.length < 2) return 0;
  const [px = 0, py = 0] = position;
  let travelled = 0;
  let best = Infinity;
  let bestS = 0;
  reference.forEach((start, index) => {
    const end = reference[(index + 1) % reference.length] as number[];
    const [x0 = 0, y0 = 0] = start;
    const [x1 = 0, y1 = 0] = end;
    const dx = x1 - x0;
    const dy = y1 - y0;
    const length2 = dx * dx + dy * dy;
    const t = length2 > 0 ? Math.min(1, Math.max(0, ((px - x0) * dx + (py - y0) * dy) / length2)) : 0;
    const d = Math.hypot(x0 + t * dx - px, y0 + t * dy - py);
    if (d < best) {
      best = d;
      bestS = travelled + t * Math.sqrt(length2);
    }
    travelled += Math.sqrt(length2);
  });
  return travelled > 0 ? bestS / travelled : 0;
}

/**
 * A thin timing line painted across the road where a checkpoint gate stands.
 *
 * Gate metadata gives the gate's centre, which sits `half_height` above the
 * road. The line drops to road level along the gate's up axis and spans
 * `half_width` either side along its lateral axis, so it follows banking.
 * Older metadata without axes falls back to world-up and the horizontal
 * perpendicular of the gate normal.
 */
export function gateLineGeometry(
  checkpoint: CheckpointMarker,
  thickness = 0.08,
  lift = 0.02,
): THREE.BufferGeometry | null {
  if (Array.isArray(checkpoint) || checkpoint.half_width === undefined) return null;
  const vector = (value: number[] | undefined) =>
    value && value.length >= 3 ? new THREE.Vector3(value[0], value[1], value[2]) : null;
  const centre = vector(checkpoint.position);
  if (!centre) return null;
  const up = (vector(checkpoint.up_axis) ?? new THREE.Vector3(0, 0, 1)).normalize();
  let lateral = vector(checkpoint.lateral_axis);
  if (!lateral) {
    const normal = vector(checkpoint.normal);
    if (!normal) return null;
    lateral = new THREE.Vector3().crossVectors(up, normal);
  }
  if (lateral.lengthSq() < 1e-12) return null;
  lateral.normalize();
  const along = new THREE.Vector3().crossVectors(lateral, up).normalize();
  const base = centre.clone().addScaledVector(up, lift - (checkpoint.half_height ?? 0));
  const halfWidth = checkpoint.half_width;
  const corners = [
    [-halfWidth, -thickness / 2],
    [halfWidth, -thickness / 2],
    [halfWidth, thickness / 2],
    [-halfWidth, thickness / 2],
  ].map(([across, ahead]) => {
    const point = base.clone()
      .addScaledVector(lateral as THREE.Vector3, across ?? 0)
      .addScaledVector(along, ahead ?? 0);
    return mujocoPositionToThree([point.x, point.y, point.z]);
  });
  const positions = new Float32Array(corners.flatMap((point) => [point.x, point.y, point.z]));
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  return geometry;
}

function lineFromMujocoPoints(
  points: number[][] | undefined,
  color: THREE.ColorRepresentation,
  opacity = 1,
): THREE.LineLoop | null {
  if (!points || points.length < 2) return null;
  const positions = new Float32Array(points.length * 3);
  points.forEach((point, index) => {
    mujocoPositionToThree(point, scratch);
    positions[index * 3] = scratch.x;
    positions[index * 3 + 1] = scratch.y + 0.025;
    positions[index * 3 + 2] = scratch.z;
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const material = new THREE.LineBasicMaterial({
    color,
    transparent: opacity < 1,
    opacity,
  });
  return new THREE.LineLoop(geometry, material);
}

interface AgentCar {
  group: THREE.Group;
  joints: VehicleJointBindings | null;
  label: THREE.Sprite;
  wheels: WheelSpinSmoother;
}

/** Each car mesh's own materials, before any tint (clones get their own entry). */
const ORIGINAL_MATERIALS = new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>();

/**
 * Recolour a car's body (not its tyres) toward `colour`, or back to its own
 * materials with `null`. The originals are kept, so tints never stack.
 */
const liveryHsl = { h: 0, s: 0, l: 0 };
/** A strongly red material: the car's livery accents. */
function isLivery(colour: THREE.Color): boolean {
  colour.getHSL(liveryHsl);
  return liveryHsl.s > 0.6 && liveryHsl.l > 0.03 && (liveryHsl.h < 0.05 || liveryHsl.h > 0.95);
}

function tint(root: THREE.Object3D, colour: string | null): void {
  const target = colour === null ? null : new THREE.Color(colour);
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    if (/wheel|tire|tyre/i.test(`${object.name} ${object.parent?.name ?? ""}`)) return;
    let original = ORIGINAL_MATERIALS.get(object);
    if (!original) {
      original = object.material as THREE.Material | THREE.Material[];
      ORIGINAL_MATERIALS.set(object, original);
    }
    if (target === null) {
      object.material = original;
      return;
    }
    // Only the car's red livery (wing endplates and trim) takes the race
    // colour; the rest keeps its own materials, so the car still reads as the
    // car instead of a solid colour block.
    const materials = Array.isArray(original) ? original : [original];
    const tinted = materials.map((material) => {
      const base = (material as THREE.MeshStandardMaterial).color;
      if (!base || !isLivery(base)) return material;
      const copy = material.clone() as THREE.MeshStandardMaterial;
      copy.color.copy(target);
      return copy;
    });
    object.material = Array.isArray(original) ? tinted : tinted[0]!;
  });
}

/** A camera-facing name tag in the car's colour. */
function nameTag(text: string, colour: string): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 384;
  canvas.height = 64;
  const context = canvas.getContext("2d");
  if (context) {
    context.fillStyle = "rgba(14, 15, 26, 0.82)";
    context.beginPath();
    context.roundRect(4, 8, 376, 48, 14);
    context.fill();
    context.fillStyle = colour;
    context.beginPath();
    context.arc(32, 32, 10, 0, Math.PI * 2);
    context.fill();
    context.font = "600 26px ui-monospace, monospace";
    context.textBaseline = "middle";
    context.fillStyle = "#f3f4f8";
    context.fillText(text.length > 20 ? `${text.slice(0, 19)}…` : text, 52, 33);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true }),
  );
  sprite.scale.set(1.2, 0.2, 1);
  sprite.renderOrder = 15;
  return sprite;
}

function makeDefaultCar(): THREE.Group {
  const group = new THREE.Group();
  group.name = "vehicle";
  const bodyMaterial = new THREE.MeshStandardMaterial({
    color: CAR_ACCENT,
    roughness: 0.72,
    metalness: 0.06,
  });
  const darkMaterial = new THREE.MeshStandardMaterial({ color: "#14161f", roughness: 0.85 });
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.78, 0.2, 0.38), bodyMaterial);
  body.position.x = 0.03;
  body.castShadow = true;
  group.add(body);
  const nose = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.11, 0.3), bodyMaterial);
  nose.position.set(0.5, -0.03, 0);
  nose.castShadow = true;
  group.add(nose);
  const wheelGeometry = new THREE.CylinderGeometry(0.105, 0.105, 0.075, 16);
  wheelGeometry.rotateX(Math.PI / 2);
  for (const x of [-0.28, 0.32]) {
    for (const z of [-0.25, 0.25]) {
      const wheel = new THREE.Mesh(wheelGeometry, darkMaterial);
      wheel.position.set(x, -0.11, z);
      wheel.castShadow = true;
      group.add(wheel);
    }
  }
  group.userData.bodyMaterial = bodyMaterial;
  return group;
}

function sensorFrustumGeometry(
  aspect = 16 / 9,
  depth = 2.2,
  fovy = 45,
  nearDepth = 0.1,
): THREE.BufferGeometry {
  const near = Number.isFinite(nearDepth) ? Math.max(0.001, nearDepth) : 0.1;
  const far = Number.isFinite(depth) ? Math.max(near + 0.01, depth) : 2.2;
  const verticalFov = Number.isFinite(fovy) ? THREE.MathUtils.clamp(fovy, 1, 179) : 45;
  const halfHeight = far * Math.tan(THREE.MathUtils.degToRad(verticalFov / 2));
  const halfWidth = halfHeight * (Number.isFinite(aspect) && aspect > 0 ? aspect : 16 / 9);
  const vertices: number[] = [];
  const origin = [near, 0, 0];
  const corners = [
    [far, halfHeight, halfWidth],
    [far, halfHeight, -halfWidth],
    [far, -halfHeight, -halfWidth],
    [far, -halfHeight, halfWidth],
  ];
  for (const corner of corners) vertices.push(...origin, ...corner);
  for (let index = 0; index < corners.length; index += 1) {
    const current = corners[index];
    const next = corners[(index + 1) % corners.length];
    if (current && next) vertices.push(...current, ...next);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  return geometry;
}

/** Apply replay camera metadata to the chassis-attached sensor overlay. */
export function applySensorCamera(
  frustum: THREE.Object3D,
  camera: SensorCameraConfig | undefined,
): void {
  frustum.position.set(0, 0, 0);
  frustum.quaternion.identity();
  if (!camera) return;
  mujocoPositionToThree(camera.position, frustum.position);
  const forward = mujocoDirectionToThree(camera.forward, new THREE.Vector3()).normalize();
  const requestedUp = mujocoDirectionToThree(camera.up, new THREE.Vector3()).normalize();
  if (forward.lengthSq() <= Number.EPSILON || requestedUp.lengthSq() <= Number.EPSILON) return;
  const side = forward.clone().cross(requestedUp).normalize();
  if (side.lengthSq() <= Number.EPSILON) return;
  const up = side.clone().cross(forward).normalize();
  const rotation = new THREE.Matrix4().makeBasis(forward, up, side);
  frustum.quaternion.setFromRotationMatrix(rotation).normalize();
}

function makeSensorFrustum(): THREE.LineSegments {
  const frustum = new THREE.LineSegments(
    sensorFrustumGeometry(),
    new THREE.LineBasicMaterial({ color: "#a9b0ff", transparent: true, opacity: 0.48 }),
  );
  frustum.name = "sensor-frustum";
  frustum.visible = false;
  return frustum;
}

export class ReplayScene {
  private readonly scene = new THREE.Scene();
  private readonly renderer: THREE.WebGLRenderer;
  /** The sun, the one shadow-casting light (adaptive quality resizes its map). */
  private readonly sun = new THREE.DirectionalLight("#fff4dd", 2.1);
  /**
   * Adaptive quality, stepped down (never up) when frames keep coming slowly:
   * 0 full; 1 resolution capped at 1.5x; 2 at 1x with plain shadows; 3 no
   * shadows. A weak GPU then keeps the view smooth, and the simulation on the
   * same machine keeps its CPU.
   */
  private quality = 0;
  private pixelCap = 2;
  private lastFrame = 0;
  private slowFor = 0;
  private readonly camera = new THREE.PerspectiveCamera(DEFAULT_FOV, 1, 0.03, 1200);
  private readonly orbit: OrbitControls;
  private readonly chaseCameraOffset = DEFAULT_CHASE_CAMERA_OFFSET.clone();
  private readonly chaseTargetOffset = DEFAULT_CHASE_TARGET_OFFSET.clone();
  private readonly chaseCameraWorld = new THREE.Vector3();
  private readonly chaseTargetWorld = new THREE.Vector3();
  private readonly surfaceGroup = new THREE.Group();
  private readonly fallbackSurface = new THREE.Group();
  private readonly vehicle = makeDefaultCar();
  private readonly sensorFrustum = makeSensorFrustum();
  private readonly checkpointGroup = new THREE.Group();
  // Brand magenta, so it never reads as the cyan followed path; drawn over the
  // terrain so photo or banked surfaces cannot hide it.
  private readonly trailMaterial = new THREE.LineBasicMaterial({
    color: "#fc00ff",
    transparent: true,
    opacity: 0.9,
    depthTest: false,
    toneMapped: false,
  });
  private readonly trail: THREE.Line;
  private readonly resizeObserver: ResizeObserver;
  private cameraMode: CameraMode = "chase";
  private referenceLine: THREE.LineLoop | null = null;
  private trackAsset: THREE.Group | null = null;
  private surfaceOverlay: THREE.Group | null = null;
  private vehicleAsset: THREE.Group | null = null;
  private vehicleJoints: VehicleJointBindings | null = null;
  private trailGeometry = new THREE.BufferGeometry();
  private trailPositions = new Float32Array(0);
  private trailLoaded = new Uint8Array(0);
  // Set while a live run streams its poses into the trail (see LiveTrailBuffer).
  private liveTrail: LiveTrailBuffer | null = null;
  private trailLengthPercent = 35;
  private currentFrameIndex = 0;
  private frameCount = 0;
  private manifest: RolloutManifest | null = null;
  private api: ReplayAPI | null = null;
  private currentFrame: ReplayFrame | null = null;
  /** The last race frame as recorded (every car), for re-focusing. */
  private currentRaw: ReplayFrame | null = null;
  private assetGeneration = 0;
  private chaseInitialized = false;
  private lastChaseUpdate: number | null = null;
  private chaseControlActive = false;
  private photoTerrain = true;
  private readonly wheelSpin = new WheelSpinSmoother();
  /** Races: the cars, by index, and which one the camera follows. */
  private agentInfo: AgentInfo[] | null = null;
  private agentCars: AgentCar[] = [];
  private focusIndex = 0;
  /** Called with the reference line's MuJoCo points whenever guides change. */
  onReferenceLine: ((points: number[][] | null) => void) | null = null;
  /** Called when the reference line is double-clicked (outside edit mode). */
  onReferenceDoubleClick: (() => void) | null = null;
  private referencePoints: number[][] | null = null;
  private pathEdit: PathEditLayer | null = null;
  private eraseLayer: EraseLayer | null = null;
  private frictionLayer: FrictionLayer | null = null;
  /** Called once a run's ground (terrain and its draped surface mesh) has loaded. */
  onGroundReady: (() => void) | null = null;
  private checkpointEdit: CheckpointEditLayer | null = null;
  /** Photorealistic Gaussian-splat view of the map, when the run has one. */
  private splatView: THREE.Object3D | null = null;
  private sparkRenderer: THREE.Object3D | null = null;
  /** Ceiling splats, shown only from the ground-level ZED camera. */
  private splatCeiling: THREE.Object3D | null = null;
  /** The ceiling splats to load when the Driver view is first used. */
  private pendingCeiling: { url: string; asset: string; generation: number } | null = null;
  /** The run's checkpoints as lap fractions along the reference line. */
  private checkpointFractionsValue: number[] = [];
  /** Car position the top-down view last followed; null re-centres it. */
  private topAnchor: THREE.Vector3 | null = null;
  /** Map-preview runs show the map alone: no car, trail, or car-following camera. */
  private previewMode = false;
  private followedPath: THREE.LineLoop | null = null;
  private readonly overlayVisibility: Record<OverlayName, boolean> = {
    reference: true,
    checkpoints: true,
    surface: false,
    frustum: false,
    followed: true,
    lidar: true,
  };
  /** The run's 2-D lidar scan, drawn when it recorded one. */
  private lidarCloud: LidarCloud | null = null;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.scene.background = new THREE.Color("#0a0b14");
    this.scene.fog = new THREE.FogExp2("#0a0b14", 0.012);
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.camera.position.set(-4, 2, 3);
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.enableDamping = false;
    this.orbit.screenSpacePanning = true;
    this.orbit.minDistance = 0.45;
    this.orbit.maxDistance = 30;
    this.orbit.maxPolarAngle = Math.PI * 0.495;
    this.orbit.enabled = true;
    this.orbit.addEventListener("start", this.handleControlStart);
    this.orbit.addEventListener("change", this.handleControlChange);
    this.orbit.addEventListener("end", this.handleControlEnd);
    canvas.addEventListener("dblclick", this.handleReferenceDoubleClick);

    this.scene.add(new THREE.HemisphereLight("#dfe3f5", "#1c1f33", 1.6));
    const sun = this.sun;
    sun.position.set(-20, 35, 18);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -40, right: 40, top: 40, bottom: -40 });
    sun.shadow.camera.updateProjectionMatrix();
    this.scene.add(sun);

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(300, 300),
      new THREE.MeshStandardMaterial({ color: "#161927", roughness: 1 }),
    );
    ground.name = "fallback-ground";
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    this.fallbackSurface.add(ground);
    const grid = new THREE.GridHelper(300, 150, "#2e3352", "#1c1f33");
    grid.name = "fallback-grid";
    const gridMaterial = grid.material as THREE.Material;
    gridMaterial.transparent = true;
    gridMaterial.opacity = 0.34;
    this.fallbackSurface.add(grid);
    this.surfaceGroup.add(this.fallbackSurface);
    this.scene.add(this.surfaceGroup);

    this.vehicle.position.y = 0.2;
    this.vehicle.add(this.sensorFrustum);
    this.scene.add(this.vehicle);
    this.scene.add(this.checkpointGroup);
    this.trail = new THREE.Line(this.trailGeometry, this.trailMaterial);
    this.trail.renderOrder = 5;
    this.scene.add(this.trail);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.resize();
  }

  private resize(): void {
    const width = Math.max(1, this.canvas.clientWidth);
    const height = Math.max(1, this.canvas.clientHeight);
    const pixelRatio = Math.min(window.devicePixelRatio || 1, this.pixelCap);
    if (
      this.canvas.width !== Math.floor(width * pixelRatio)
      || this.canvas.height !== Math.floor(height * pixelRatio)
    ) {
      this.renderer.setPixelRatio(pixelRatio);
      this.renderer.setSize(width, height, false);
      this.camera.aspect = width / height;
      this.camera.updateProjectionMatrix();
    }
  }

  configure(manifest: RolloutManifest, api: ReplayAPI): void {
    this.manifest = manifest;
    this.api = api;
    this.configureFollowedPath(manifest);
    this.previewMode = manifest.policy?.name === "map-preview";
    this.vehicle.visible = !this.previewMode;
    this.trail.visible = !this.previewMode;
    this.currentFrame = null;
    this.chaseCameraOffset.copy(DEFAULT_CHASE_CAMERA_OFFSET);
    this.chaseTargetOffset.copy(DEFAULT_CHASE_TARGET_OFFSET);
    this.chaseInitialized = false;
    this.topAnchor = null;
    // Zone tints share the old ground's meshes: drop them with it.
    this.stopFriction();
    if (this.lidarCloud) {
      this.scene.remove(this.lidarCloud.object);
      this.lidarCloud.dispose();
      this.lidarCloud = null;
    }
    const layout = lidarLayout(manifest.config);
    if (layout) {
      this.lidarCloud = new LidarCloud(layout);
      this.lidarCloud.object.visible = this.overlayVisibility.lidar;
      this.scene.add(this.lidarCloud.object);
    }
    this.assetGeneration += 1;
    this.frameCount = manifest.frame_count;
    this.trailPositions = new Float32Array(this.frameCount * 3);
    this.trailLoaded = new Uint8Array(this.frameCount);
    this.trailGeometry.dispose();
    this.trailGeometry = new THREE.BufferGeometry();
    this.trailGeometry.setAttribute("position", new THREE.BufferAttribute(this.trailPositions, 3));
    this.trail.geometry = this.trailGeometry;
    this.trailGeometry.setDrawRange(0, 0);
    this.liveTrail = null;
    this.currentFrameIndex = 0;

    const viewer = viewerConfig(manifest);
    const observation = manifest.config.observation
      ?? manifest.config.environment?.observation;
    const width = observation?.width;
    const height = observation?.height;
    const aspect = typeof width === "number" && typeof height === "number" && height > 0
      ? width / height
      : 16 / 9;
    const depth = viewer.sensor_camera?.far
      ?? (typeof observation?.depth_max === "number" ? observation.depth_max : 2.2);
    const fovy = viewer.sensor_camera?.fovy ?? 45;
    const near = viewer.sensor_camera?.near ?? 0.1;
    this.sensorFrustum.geometry.dispose();
    this.sensorFrustum.geometry = sensorFrustumGeometry(aspect, depth, fovy, near);
    applySensorCamera(this.sensorFrustum, viewer.sensor_camera);

    this.configureGuides(
      viewer.reference_line ?? manifest.config.reference_line,
      viewer.checkpoints ?? manifest.config.checkpoints,
    );
    void this.loadAssets(viewer).catch((error: unknown) => {
      console.warn("Could not load replay track asset", error);
    });
  }

  private configureGuides(
    reference: number[][] | undefined,
    checkpoints: CheckpointMarker[] = [],
  ): void {
    if (this.referenceLine) {
      this.scene.remove(this.referenceLine);
      this.referenceLine.geometry.dispose();
      (this.referenceLine.material as THREE.Material).dispose();
    }
    this.referenceLine = null;
    disposeObjectResources(this.checkpointGroup);
    this.checkpointGroup.clear();
    this.referenceLine = lineFromMujocoPoints(reference, "#a9b0ff", 0.86);
    if (this.referenceLine) {
      this.referenceLine.visible = this.overlayVisibility.reference;
      this.scene.add(this.referenceLine);
    }
    for (const checkpoint of checkpoints) {
      const line = gateLineGeometry(checkpoint);
      if (line) {
        const material = new THREE.MeshBasicMaterial({
          color: "#ffb84a",
          transparent: true,
          opacity: 0.9,
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: -2,
          polygonOffsetUnits: -2,
        });
        this.checkpointGroup.add(new THREE.Mesh(line, material));
        continue;
      }
      // Bare points (older metadata): a small ring just above the point.
      const point = Array.isArray(checkpoint) ? checkpoint : checkpoint.position;
      const marker = new THREE.Mesh(
        new THREE.TorusGeometry(0.34, 0.025, 8, 28),
        new THREE.MeshBasicMaterial({ color: "#ffb84a", transparent: true, opacity: 0.8 }),
      );
      mujocoPositionToThree(point, marker.position);
      marker.rotation.x = Math.PI / 2;
      marker.position.y += 0.08;
      this.checkpointGroup.add(marker);
    }
    this.checkpointGroup.visible = this.overlayVisibility.checkpoints;
    this.referencePoints = reference && reference.length ? reference : null;
    this.checkpointFractionsValue = this.referencePoints
      ? checkpoints.map((checkpoint) => lapFraction(
        this.referencePoints as number[][],
        Array.isArray(checkpoint) ? checkpoint : checkpoint.position,
      ))
      : [];
    this.onReferenceLine?.(this.referencePoints);
  }

  private async loadAssets(viewer: ViewerConfig): Promise<void> {
    if (!this.manifest || !this.api) return;
    const manifest = this.manifest;
    const api = this.api;
    const generation = this.assetGeneration;
    const loader = new GLTFLoader();
    const assetURL = (path: string) => replayAssetURL(manifest, api, path);
    const load = (path: string) => loader.loadAsync(assetURL(path));
    if (this.trackAsset) {
      this.surfaceGroup.remove(this.trackAsset);
      disposeObjectResources(this.trackAsset);
    }
    if (this.surfaceOverlay) {
      this.surfaceGroup.remove(this.surfaceOverlay);
      disposeObjectResources(this.surfaceOverlay);
    }
    if (this.vehicleAsset) {
      this.vehicle.remove(this.vehicleAsset);
      disposeObjectResources(this.vehicleAsset);
    }
    this.removeSplatView();
    this.trackAsset = null;
    this.surfaceOverlay = null;
    this.vehicleAsset = null;
    this.vehicleJoints = null;
    // The neutral plane is a loading/error fallback only. Leaving it beneath a
    // heightfield causes visible intersections wherever real terrain crosses
    // world Z=0, especially on the repaired legacy scan.
    this.fallbackSurface.visible = true;
    for (const child of this.vehicle.children) child.visible = true;
    this.sensorFrustum.visible = this.overlayVisibility.frustum;

    if (!viewer.reference_line && viewer.track_metadata) {
      const response = await fetch(assetURL(viewer.track_metadata));
      if (!response.ok) throw new Error(`Could not load track metadata (${response.status})`);
      const metadata = await response.json() as {
        reference_line?: number[][];
        checkpoints?: CheckpointMarker[];
      };
      if (generation !== this.assetGeneration) return;
      this.configureGuides(metadata.reference_line, metadata.checkpoints);
    }

    if (viewer.track_asset) {
      const gltf = await load(viewer.track_asset);
      if (generation !== this.assetGeneration) {
        disposeObjectResources(gltf.scene);
        return;
      }
      this.trackAsset = gltf.scene;
      // Track GLBs retain MuJoCo Z-up coordinates; rotate once at this boundary.
      this.trackAsset.rotation.x = -Math.PI / 2;
      this.trackAsset.traverse((object) => {
        if (object instanceof THREE.Mesh) {
          object.receiveShadow = true;
          object.castShadow = true;
        }
      });
      linearizeVertexColors(this.trackAsset);
      this.surfaceGroup.add(this.trackAsset);
      this.fallbackSurface.visible = false;
      if (viewer.albedo_asset) {
        try {
          const texture = await new THREE.TextureLoader().loadAsync(
            assetURL(viewer.albedo_asset),
          );
          if (generation !== this.assetGeneration) {
            texture.dispose();
            return;
          }
          applyAlbedoTexture(
            this.trackAsset,
            texture,
            this.renderer.capabilities.getMaxAnisotropy(),
          );
          setTerrainPhoto(this.trackAsset, this.photoTerrain);
        } catch (error: unknown) {
          // Vertex colours remain a complete fallback.
          console.warn("Could not apply terrain albedo texture", error);
        }
      }
    }
    if (viewer.splat_asset) {
      const splatAsset = viewer.splat_asset;
      const ceilingAsset = viewer.splat_ceiling_asset;
      // The ceiling (often larger than the rest of the capture) shows only
      // from the Driver view: fetch it the first time that view is used.
      this.pendingCeiling = ceilingAsset
        ? { url: assetURL(ceilingAsset), asset: ceilingAsset, generation }
        : null;
      void (async () => {
        await this.loadSplatView(assetURL(splatAsset), splatAsset, generation, false);
        this.loadCeilingIfNeeded();
      })().catch((error: unknown) => {
        console.warn("Could not load the Gaussian-splat view", error);
      });
    }
    if (viewer.surface_asset) {
      const gltf = await load(viewer.surface_asset);
      if (generation !== this.assetGeneration) {
        disposeObjectResources(gltf.scene);
        return;
      }
      this.surfaceOverlay = gltf.scene;
      linearizeVertexColors(this.surfaceOverlay);
      prepareSurfaceOverlay(this.surfaceOverlay, this.overlayVisibility.surface);
      this.surfaceGroup.add(this.surfaceOverlay);
    }
    if (this.trackAsset) this.onGroundReady?.();
    if (viewer.vehicle_asset) {
      const gltf = await load(viewer.vehicle_asset);
      if (generation !== this.assetGeneration) {
        disposeObjectResources(gltf.scene);
        return;
      }
      this.vehicleAsset = gltf.scene;
      // Vehicle GLBs retain MuJoCo's right-handed Z-up local coordinates, just
      // like track GLBs. The parent `vehicle` already carries the converted
      // world pose, so this is the sole local-basis conversion.
      this.vehicleAsset.rotation.x = -Math.PI / 2;
      try {
        this.vehicleJoints = bindVehicleJoints(this.vehicleAsset);
        if (this.currentFrame) applyVehicleJoints(this.vehicleJoints, this.currentFrame);
      } catch (error: unknown) {
        this.vehicleJoints = null;
        console.warn("Could not bind articulated vehicle asset", error);
      }
      for (const child of this.vehicle.children) {
        if (child !== this.sensorFrustum) child.visible = false;
      }
      this.vehicleAsset.traverse((object) => {
        if (object instanceof THREE.Mesh) object.castShadow = true;
      });
      this.vehicle.add(this.vehicleAsset);
    }
    this.rebuildAgentCars();
  }

  // -- races ---------------------------------------------------------------------
  /** The car the camera, telemetry, and placement follow. */
  get focus(): number {
    return this.focusIndex;
  }

  get agents(): AgentInfo[] | null {
    return this.agentInfo;
  }

  /** Describe the race's cars (null: a single-car run). */
  setAgents(info: AgentInfo[] | null): void {
    this.agentInfo = info && info.length > 1 ? info : null;
    this.focusIndex = 0;
    this.rebuildAgentCars();
  }

  /** Follow car `index`; the others are drawn around it. */
  setFocus(index: number): void {
    const count = this.agentInfo?.length ?? 1;
    this.focusIndex = Math.max(0, Math.min(count - 1, Math.trunc(index)));
    this.wheelSpin.reset();
    this.chaseInitialized = false;
    // The recorded trail is car 0's path.
    this.trail.visible = this.focusIndex === 0;
    this.tintFollowed();
    if (this.currentRaw) this.update(this.currentRaw, this.currentFrameIndex, false);
  }

  /** In a race the followed car wears its colour too (alone, its own). */
  private tintFollowed(): void {
    if (!this.vehicleAsset) return;
    const agent = this.agentInfo?.[this.focusIndex];
    tint(this.vehicleAsset, agent ? agent.colour : null);
  }

  private rebuildAgentCars(): void {
    // Copies start from the car's own colours, then each takes its tint.
    if (this.vehicleAsset) tint(this.vehicleAsset, null);
    for (const car of this.agentCars) {
      this.scene.remove(car.group);
      car.label.material.map?.dispose();
      car.label.material.dispose();
    }
    this.agentCars = [];
    if (!this.agentInfo) {
      this.tintFollowed();
      return;
    }
    this.agentCars = this.agentInfo.map((agent, index) => {
      const group = new THREE.Group();
      group.name = `agent-${index}`;
      let joints: VehicleJointBindings | null = null;
      if (this.vehicleAsset) {
        const model = this.vehicleAsset.clone(true);
        tint(model, agent.colour);
        group.add(model);
        try {
          joints = bindVehicleJoints(model);
        } catch {
          joints = null;
        }
      } else {
        const model = makeDefaultCar();
        (model.userData.bodyMaterial as THREE.MeshStandardMaterial).color.set(agent.colour);
        group.add(model);
      }
      const label = nameTag(agent.name, agent.colour);
      label.position.set(0, 0.42, 0);
      group.add(label);
      group.visible = false;
      this.scene.add(group);
      return { group, joints, label, wheels: new WheelSpinSmoother() };
    });
    this.tintFollowed();
  }

  /** Pose every car but the followed one from a race frame. */
  private poseAgents(raw: ReplayFrame, smooth: boolean): void {
    this.currentRaw = raw;
    const count = agentCount(raw);
    this.agentCars.forEach((car, index) => {
      if (index === this.focusIndex || index >= count) {
        car.group.visible = false;
        return;
      }
      const fields = agentFields(raw, index);
      const position = vector(fields.position);
      const orientation = vector(fields.orientation);
      if (!position || !orientation) {
        car.group.visible = false;
        return;
      }
      applyMujocoPose(car.group, position, orientation);
      if (car.joints) {
        const wheels = vector(fields.wheel_angles);
        applyVehicleJoints(
          car.joints,
          wheels ? { ...fields, wheel_angles: car.wheels.next(wheels, smooth) } : fields,
        );
      }
      car.group.visible = true;
    });
  }

  /** Every car the user can pick up: the followed one and the others. */
  private pickableCars(): Array<{ object: THREE.Object3D; agent: number }> {
    const cars = [{ object: this.vehicle as THREE.Object3D, agent: this.focusIndex }];
    this.agentCars.forEach((car, index) => {
      if (index !== this.focusIndex && car.group.visible) cars.push({ object: car.group, agent: index });
    });
    return cars;
  }

  ingestChunk(chunk: ReplayChunk): void {
    const positions = chunk.fields.position;
    if (!positions) return;
    positions.forEach((value, localIndex) => {
      const position = vector(value);
      if (!position) return;
      const frameIndex = chunk.start + localIndex;
      mujocoPositionToThree(position, scratch);
      const offset = frameIndex * 3;
      this.trailPositions[offset] = scratch.x;
      this.trailPositions[offset + 1] = scratch.y + 0.035;
      this.trailPositions[offset + 2] = scratch.z;
      this.trailLoaded[frameIndex] = 1;
    });
    const attribute = this.trailGeometry.getAttribute("position");
    if (attribute) attribute.needsUpdate = true;
    this.updateTrailRange();
  }

  /** Pose the car (and its joints) from a frame; wheel spin can be smoothed. */
  private applyVehiclePose(frame: ReplayFrame, smoothWheels: boolean): void {
    const qpos = vector(frame.qpos);
    const position = vector(frame.position) ?? qpos?.slice(0, 3) ?? [0, 0, 0];
    const orientation = vector(frame.orientation ?? frame.quaternion)
      ?? qpos?.slice(3, 7)
      ?? [1, 0, 0, 0];
    applyMujocoPose(this.vehicle, position, orientation);
    if (!this.vehicleJoints) return;
    const wheels = vector(frame.wheel_angles);
    const posed = wheels
      ? { ...frame, wheel_angles: this.wheelSpin.next(wheels, smoothWheels) }
      : frame;
    applyVehicleJoints(this.vehicleJoints, posed);
  }

  /**
   * Show a pose blended between recorded frames during playback. Telemetry,
   * colour, and the trail still follow whole frames through `update`.
   */
  showInterpolated(frame: ReplayFrame): void {
    this.poseAgents(frame, true);
    const focused = focusFrame(frame, this.focusIndex);
    this.applyVehiclePose(focused, true);
    this.lidarCloud?.update(focused);
    this.updateCamera();
  }

  update(raw: ReplayFrame, frameIndex: number, playing = false): void {
    if (!playing) this.poseAgents(raw, false);
    const frame = focusFrame(raw, this.focusIndex);
    this.currentFrame = frame;
    this.currentFrameIndex = frameIndex;
    // While playing, `showInterpolated` poses the car and camera once per
    // rendered frame. Posing here too would add an extra camera easing step
    // only on ticks that cross a recorded frame, which judders at 1x.
    if (!playing) {
      this.applyVehiclePose(frame, false);
      this.lidarCloud?.update(frame);
    }
    const bodyMaterial = this.vehicle.userData.bodyMaterial as THREE.MeshStandardMaterial;
    bodyMaterial.color.copy(
      frameBoolean(frame.offroad ?? frame.off_track) ? OFFROAD_AMBER : CAR_ACCENT,
    );
    this.updateTrailRange();
    if (!playing) {
      // A paused seek or step draws only one frame, so the chase camera's
      // per-frame easing would leave it most of the way back where it was
      // (often with the car out of view). Snap it to the new pose instead.
      this.chaseInitialized = false;
      if (this.cameraMode === "orbit" && !this.previewMode) {
        // Orbit likewise: carry the camera with the car instead of easing.
        cameraOffset.copy(this.vehicle.position).sub(this.orbit.target);
        this.camera.position.add(cameraOffset);
        this.orbit.target.copy(this.vehicle.position);
      }
      this.updateCamera();
    }
  }

  private updateTrailRange(): void {
    if (this.liveTrail) {
      // The slider is a share of the run so far, newest points last.
      const { start, count } = this.liveTrail.range(this.trailLengthPercent);
      this.trailGeometry.setDrawRange(start, count);
      return;
    }
    const frameIndex = this.currentFrameIndex;
    const span = Math.floor(this.frameCount * this.trailLengthPercent / 100);
    const requestedStart = Math.max(0, frameIndex - span);
    const start = contiguousTrailStart(this.trailLoaded, frameIndex, requestedStart);
    this.trailGeometry.setDrawRange(start, span > 0 ? Math.max(0, frameIndex - start + 1) : 0);
  }

  private updateCamera(): void {
    if (this.previewMode && this.cameraMode === "orbit") {
      // Exploring a map: the camera stays wherever the user takes it.
      this.orbit.update();
      return;
    }
    if (this.cameraMode === "orbit") {
      this.orbit.target.lerp(this.vehicle.position, 0.16);
      this.orbit.update();
      return;
    }
    if (this.cameraMode === "top") {
      // Zoom and pan like the other views (rotation stays locked); the view
      // follows the car by moving camera and target together, so the user's
      // zoom and pan offsets are kept.
      this.orbit.enabled = true;
      this.camera.up.set(0, 0, -1);
      if (!this.topAnchor) {
        this.topAnchor = this.vehicle.position.clone();
        this.orbit.target.copy(this.vehicle.position);
        this.camera.position.copy(this.vehicle.position).add(new THREE.Vector3(0, 30, 0));
      } else {
        cameraOffset.copy(this.vehicle.position).sub(this.topAnchor);
        this.camera.position.add(cameraOffset);
        this.orbit.target.add(cameraOffset);
        this.topAnchor.copy(this.vehicle.position);
      }
      this.camera.lookAt(this.orbit.target);
      return;
    }
    this.camera.up.set(0, 1, 0);
    if (this.cameraMode === "zed") {
      // The recording rig: a ZED camera on the car, its lens ZED_HEIGHT above
      // the ground (the car origin sits CAR_ORIGIN_HEIGHT up), looking level.
      this.orbit.enabled = false;
      const lift = ZED_HEIGHT - CAR_ORIGIN_HEIGHT;
      cameraOffset.set(ZED_FORWARD, lift, 0).applyQuaternion(this.vehicle.quaternion);
      this.camera.position.copy(cameraOffset.add(this.vehicle.position));
      scratch.set(ZED_FORWARD + 4, lift, 0).applyQuaternion(this.vehicle.quaternion)
        .add(this.vehicle.position);
      this.camera.lookAt(scratch);
      return;
    }
    // Chase uses OrbitControls too, but the camera and target offsets are kept
    // in the vehicle's local frame. User orbit/pan/zoom choices therefore keep
    // following both translation and heading instead of being overwritten by
    // the next replay frame.
    this.orbit.enabled = true;
    chasePointToWorld(
      this.chaseCameraOffset,
      this.vehicle.position,
      this.vehicle.quaternion,
      this.chaseCameraWorld,
    );
    chasePointToWorld(
      this.chaseTargetOffset,
      this.vehicle.position,
      this.vehicle.quaternion,
      this.chaseTargetWorld,
    );
    // Ease toward the chase pose by 16% per 1/60 s, whatever the frame rate:
    // a fixed share per drawn frame lags more when frames come slower, so an
    // uneven frame rate would make the car slide back and forth on screen.
    // The frame's own timestamp (the one the car's pose was sampled at), not
    // the moment this code runs, so the car and the camera agree on time.
    const frameTime = document.timeline?.currentTime;
    const now = typeof frameTime === "number" ? frameTime : performance.now();
    const elapsed = this.lastChaseUpdate === null ? 1 / 60 : (now - this.lastChaseUpdate) / 1000;
    this.lastChaseUpdate = now;
    const blend = this.chaseInitialized
      ? 1 - Math.pow(1 - 0.16, Math.min(0.25, Math.max(0, elapsed)) * 60)
      : 1;
    this.camera.position.lerp(this.chaseCameraWorld, blend);
    this.orbit.target.lerp(this.chaseTargetWorld, blend);
    this.camera.lookAt(this.orbit.target);
    this.chaseInitialized = true;
  }

  private readonly rememberChaseRig = (): void => {
    if (this.cameraMode !== "chase") return;
    chasePointToLocal(
      this.camera.position,
      this.vehicle.position,
      this.vehicle.quaternion,
      this.chaseCameraOffset,
    );
    chasePointToLocal(
      this.orbit.target,
      this.vehicle.position,
      this.vehicle.quaternion,
      this.chaseTargetOffset,
    );
  };

  private readonly handleControlStart = (): void => {
    this.chaseControlActive = this.cameraMode === "chase";
  };

  private readonly handleControlChange = (): void => {
    if (this.chaseControlActive) this.rememberChaseRig();
  };

  private readonly handleControlEnd = (): void => {
    if (this.chaseControlActive) this.rememberChaseRig();
    this.chaseControlActive = false;
  };

  setCameraMode(mode: string): void {
    const previousMode = this.cameraMode;
    // "driver" was the old bonnet camera: the ZED view is the driver view now.
    const requested = mode === "driver" ? "zed" : mode;
    this.cameraMode = CAMERA_MODES.includes(requested as CameraMode)
      ? requested as CameraMode
      : "chase";
    this.chaseControlActive = false;
    const onboard = this.cameraMode === "zed";
    this.orbit.enabled = !onboard;
    const fov = this.cameraMode === "zed" ? ZED_FOV : DEFAULT_FOV;
    if (this.camera.fov !== fov) {
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
    }
    // The car would fill the ZED view; the real camera does not see it.
    this.vehicle.visible = this.cameraMode !== "zed";
    this.applySplatVisibility();
    this.loadCeilingIfNeeded();
    this.orbit.enableRotate = this.cameraMode !== "top";
    this.orbit.maxDistance = this.cameraMode === "top" ? 300 : 30;
    this.topAnchor = null;
    // Damping is pleasant for a free orbit, while disabling it in chase makes
    // the stored car-local offsets exactly match the end of each gesture.
    this.orbit.enableDamping = this.cameraMode === "orbit";
    if (this.cameraMode === "orbit") {
      this.camera.up.set(0, 1, 0);
      if (this.previewMode) {
        this.frameOverview();
        return;
      }
      this.camera.position.copy(this.vehicle.position).add(new THREE.Vector3(-4, 3, 4));
      this.orbit.target.copy(this.vehicle.position);
      this.orbit.update();
      return;
    }
    if (this.cameraMode === "chase" && previousMode !== "chase") {
      // Back to chase: start from the standard framing again, not the zoom
      // or angle left over from an earlier chase (say, zoomed far out to
      // place props), which keeps following the car from far away.
      this.chaseCameraOffset.copy(DEFAULT_CHASE_CAMERA_OFFSET);
      this.chaseTargetOffset.copy(DEFAULT_CHASE_TARGET_OFFSET);
      this.chaseInitialized = false;
    }
    // Camera controls must take effect while playback is paused too; frame
    // updates are not guaranteed to arrive after a user changes the mode.
    this.updateCamera();
  }

  /** Live runs: extend the trail with a streamed pose (`segment` changes on every jump). */
  pushLiveTrail(raw: ReplayFrame, segment: number): void {
    const position = vector(focusFrame(raw, this.focusIndex).position);
    if (!position) return;
    this.liveTrail ??= new LiveTrailBuffer();
    mujocoPositionToThree(position, scratch);
    const { replaced, shifted } = this.liveTrail.push(scratch.x, scratch.y + 0.035, scratch.z, segment);
    if (replaced || shifted) {
      // A new attribute uploads whole on its next draw.
      this.trailPositions = this.liveTrail.positions;
      this.trailGeometry.dispose();
      this.trailGeometry = new THREE.BufferGeometry();
      this.trailGeometry.setAttribute("position", new THREE.BufferAttribute(this.trailPositions, 3));
      this.trail.geometry = this.trailGeometry;
    } else {
      // Queue just the new point. Several poses can arrive between draws, so
      // ranges accumulate (three.js clears them once uploaded).
      const attribute = this.trailGeometry.getAttribute("position") as THREE.BufferAttribute;
      attribute.addUpdateRange((this.liveTrail.count - 1) * 3, 3);
      attribute.needsUpdate = true;
    }
    this.updateTrailRange();
  }

  setTrailLength(percent: number): void {
    this.trailLengthPercent = Math.max(0, Math.min(100, percent || 0));
    // Redraw now so the slider also works while paused.
    this.updateTrailRange();
  }

  /**
   * Draw the path the policy actually followed (for example a saved raceline)
   * when the run records one that differs from the track's reference line.
   */
  private configureFollowedPath(manifest: RolloutManifest): void {
    if (this.followedPath) {
      this.scene.remove(this.followedPath);
      this.followedPath.geometry.dispose();
      (this.followedPath.material as THREE.Material).dispose();
      this.followedPath = null;
    }
    const planned = manifest.policy?.planned_path as
      | { formula?: string; points?: number[][] }
      | undefined;
    if (!planned?.points || planned.formula === "track_reference_line") return;
    this.followedPath = lineFromMujocoPoints(planned.points, "#00d1da", 0.95);
    if (!this.followedPath) return;
    (this.followedPath.material as THREE.LineBasicMaterial).toneMapped = false;
    this.followedPath.position.y += 0.02;
    this.followedPath.visible = this.overlayVisibility.followed;
    this.scene.add(this.followedPath);
  }

  /** Whether the loaded run recorded a followed path of its own. */
  get hasFollowedPath(): boolean {
    return this.followedPath !== null;
  }

  /** Reference line points (MuJoCo coordinates) of the loaded run, if any. */
  get reference(): number[][] | null {
    return this.referencePoints;
  }

  get isPreview(): boolean {
    return this.previewMode;
  }

  /** Look at the whole map from above at an angle (the route's extent). */
  frameOverview(): void {
    const points = this.referencePoints;
    if (!points?.length) return;
    const box = new THREE.Box3();
    for (const point of points) box.expandByPoint(mujocoPositionToThree(point));
    const centre = box.getCenter(new THREE.Vector3());
    const size = Math.max(4, box.getSize(new THREE.Vector3()).length());
    this.camera.up.set(0, 1, 0);
    this.orbit.target.copy(centre);
    this.camera.position.copy(centre).add(new THREE.Vector3(0, 0.75 * size, 0.55 * size));
    this.camera.far = Math.max(this.camera.far, 6 * size);
    this.camera.updateProjectionMatrix();
    this.orbit.update();
  }

  /**
   * Yaw (rad) of a MuJoCo heading against the nearest stretch of the
   * reference line: 0 along the direction of travel, positive to the left
   * (counter-clockwise, right-hand rule about up). Null without a line.
   */
  trackRelativeYaw(x: number, y: number, yaw: number): number | null {
    const points = this.referencePoints;
    if (!points || points.length < 3) return null;
    let nearest = 0;
    let best = Infinity;
    points.forEach(([px = 0, py = 0], index) => {
      const distance = (px - x) ** 2 + (py - y) ** 2;
      if (distance < best) {
        best = distance;
        nearest = index;
      }
    });
    const [ax = 0, ay = 0] = points[(nearest - 1 + points.length) % points.length] ?? [];
    const [bx = 0, by = 0] = points[(nearest + 1) % points.length] ?? [];
    const along = Math.atan2(by - ay, bx - ax);
    return Math.atan2(Math.sin(yaw - along), Math.cos(yaw - along));
  }

  /**
   * Let the live car be picked up (double-click it) and placed on the terrain;
   * see {@link CarPlacer}.
   */
  startPlacement(
    place: (x: number, y: number, yaw: number, agent: number) => void,
    onActive: (active: boolean) => void,
  ): CarPlacer {
    return new CarPlacer(
      {
        scene: this.scene,
        camera: this.camera,
        canvas: this.renderer.domElement,
        controls: this.orbit,
        terrain: () => this.trackAsset,
        vehicle: this.vehicle,
        cars: () => this.pickableCars(),
      },
      place,
      onActive,
      (x, y, yaw) => this.trackRelativeYaw(x, y, yaw),
    );
  }

  /** What trackside props need from the scene (see props.ts). */
  propHost(): PropHost {
    return {
      scene: this.scene,
      camera: this.camera,
      canvas: this.renderer.domElement,
      renderer: this.renderer,
      controls: this.orbit,
      terrain: () => this.trackAsset,
      car: () => (this.vehicle.visible ? this.vehicle.getWorldPosition(new THREE.Vector3()) : null),
    };
  }

  /** Start marking circles to erase on the loaded map's terrain. */
  startErase(radius: () => number, onChange: (count: number) => void): EraseLayer | null {
    this.stopErase();
    if (!this.trackAsset) return null;
    this.eraseLayer = new EraseLayer(
      {
        scene: this.scene,
        camera: this.camera,
        canvas: this.renderer.domElement,
        controls: this.orbit,
        terrain: () => this.trackAsset,
      },
      radius,
      onChange,
    );
    return this.eraseLayer;
  }

  stopErase(): void {
    this.eraseLayer?.dispose();
    this.eraseLayer = null;
  }

  /** Show and edit the map's friction zones, tinted over its ground. */
  startFriction(
    friction: () => number,
    onChange: (zones: readonly FrictionZone[], selected: number) => void,
  ): FrictionLayer | null {
    this.stopFriction();
    if (!this.trackAsset) return null;
    this.frictionLayer = new FrictionLayer(
      {
        scene: this.scene,
        camera: this.camera,
        canvas: this.renderer.domElement,
        controls: this.orbit,
        terrain: () => this.trackAsset,
        // The surface overlay is draped just over the ground on every map
        // (under splats too); the terrain mesh stands in when it is missing.
        ground: () => this.surfaceOverlay ?? this.trackAsset,
      },
      friction,
      onChange,
    );
    return this.frictionLayer;
  }

  stopFriction(): void {
    this.frictionLayer?.dispose();
    this.frictionLayer = null;
  }

  get editingPath(): boolean {
    return this.pathEdit !== null;
  }

  /** Start editing a waypoint path, by default the reference line. */
  startPathEdit(
    points: number[][] | null,
    onChange: (points: number[][]) => void,
  ): PathEditLayer | null {
    this.stopPathEdit();
    const source = points ?? this.referencePoints;
    if (!source || source.length < 3) return null;
    if (this.referenceLine) this.referenceLine.visible = false;
    const host = {
      scene: this.scene,
      camera: this.camera,
      canvas: this.renderer.domElement,
      controls: this.orbit,
      terrain: () => this.trackAsset,
    };
    // Created first so its click handlers run before the waypoint layer's.
    if (this.referencePoints && this.referencePoints.length >= 3) {
      this.checkpointGroup.visible = false;
      this.checkpointEdit = new CheckpointEditLayer(
        host,
        this.referencePoints,
        this.checkpointFractionsValue,
        (fractions) => this.onCheckpointsChange?.(fractions),
        () => this.onCheckpointTripleClick?.(),
      );
    }
    this.pathEdit = new PathEditLayer(host, source, onChange);
    return this.pathEdit;
  }

  /** Checkpoint editing alongside the waypoint path, while it is open. */
  get checkpointLayer(): CheckpointEditLayer | null {
    return this.checkpointEdit;
  }

  get checkpointFractions(): number[] {
    return [...this.checkpointFractionsValue];
  }

  onCheckpointsChange: ((fractions: number[]) => void) | null = null;
  onCheckpointTripleClick: (() => void) | null = null;

  stopPathEdit(): void {
    this.checkpointEdit?.dispose();
    this.checkpointEdit = null;
    this.checkpointGroup.visible = this.overlayVisibility.checkpoints;
    this.pathEdit?.dispose();
    this.pathEdit = null;
    if (this.referenceLine) this.referenceLine.visible = this.overlayVisibility.reference;
  }

  private readonly handleReferenceDoubleClick = (event: MouseEvent): void => {
    if (this.pathEdit || !this.referenceLine?.visible || !this.onReferenceDoubleClick) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const pointer = new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(pointer, this.camera);
    // A generous pick radius that grows with distance from the camera.
    const distance = this.camera.position.distanceTo(this.vehicle.position);
    raycaster.params.Line = { threshold: Math.max(0.15, distance * 0.02) };
    if (raycaster.intersectObject(this.referenceLine, false).length) {
      this.onReferenceDoubleClick();
    }
  };

  /** Switch terrain between the photo texture and per-cell colours. */
  setPhotoTerrain(enabled: boolean): void {
    this.photoTerrain = enabled;
    if (this.trackAsset) setTerrainPhoto(this.trackAsset, enabled);
    this.applySplatVisibility();
  }

  get hasSplatView(): boolean {
    return this.splatView !== null;
  }

  /**
   * Load the map's Gaussian splats with Spark (fetched on demand: it is large).
   * The splats are a visual stand-in for the terrain; physics, picking, and
   * editing keep using the heightfield, which stays raycastable while hidden.
   */
  private async loadSplatView(
    url: string,
    name: string,
    generation: number,
    ceiling: boolean,
  ): Promise<void> {
    const spark = await import("@sparkjsdev/spark");
    if (generation !== this.assetGeneration) return;
    if (!this.sparkRenderer) {
      this.sparkRenderer = new spark.SparkRenderer({ renderer: this.renderer });
      this.scene.add(this.sparkRenderer);
    }
    const response = await fetch(url);
    if (!response.ok) throw new Error(`splat view unavailable (${response.status})`);
    const bytes = await response.arrayBuffer();
    if (generation !== this.assetGeneration) return;
    // Full 3DGS .ply files keep view-dependent colour; .splat is the compact form.
    const fileType = name.toLowerCase().endsWith(".ply")
      ? spark.SplatFileType.PLY
      : spark.SplatFileType.SPLAT;
    const mesh = new spark.SplatMesh({ fileBytes: bytes, fileType });
    await mesh.initialized;
    if (generation !== this.assetGeneration) {
      mesh.dispose();
      return;
    }
    // Splats are stored in MuJoCo Z-up coordinates, like the terrain GLB,
    // except PLY captures kept in their own Y-up frame (noted in the header),
    // which already match three.js.
    const holder = new THREE.Group();
    holder.rotation.x = plyUpAxis(bytes) === "y" ? 0 : -Math.PI / 2;
    holder.add(mesh);
    if (ceiling) this.splatCeiling = holder;
    else this.splatView = holder;
    this.scene.add(holder);
    this.applySplatVisibility();
  }

  /** Load the ceiling splats once the Driver view needs them (see configure). */
  private loadCeilingIfNeeded(): void {
    const pending = this.pendingCeiling;
    if (!pending || this.cameraMode !== "zed" || !this.splatView) return;
    if (pending.generation !== this.assetGeneration) return;
    this.pendingCeiling = null;
    const { url, asset, generation } = pending;
    void this.loadSplatView(url, asset, generation, true).catch((error: unknown) => {
      console.warn("Could not load the ceiling splats", error);
    });
  }

  private applySplatVisibility(): void {
    const showSplats = this.splatView !== null && this.photoTerrain;
    if (this.splatView) this.splatView.visible = showSplats;
    // The ceiling would block every overhead view; the ZED camera sees it.
    if (this.splatCeiling) this.splatCeiling.visible = showSplats && this.cameraMode === "zed";
    // Photo mode shows only the splats. The collision terrain (floor and
    // walls) is hidden but stays raycastable for picking and editing.
    if (this.trackAsset) this.trackAsset.visible = !showSplats;
  }

  private removeSplatView(): void {
    if (this.trackAsset) this.trackAsset.visible = true;
    for (const holder of [this.splatView, this.splatCeiling]) {
      if (!holder) continue;
      this.scene.remove(holder);
      holder.traverse((object) => {
        const disposable = object as unknown as { dispose?: () => void };
        if (object !== holder && typeof disposable.dispose === "function") disposable.dispose();
      });
    }
    this.splatView = null;
    this.splatCeiling = null;
  }


  setOverlay(name: OverlayName, visible: boolean): void {
    this.overlayVisibility[name] = visible;
    if (name === "reference" && this.referenceLine) this.referenceLine.visible = visible;
    if (name === "checkpoints") this.checkpointGroup.visible = visible;
    if (name === "surface" && this.surfaceOverlay) this.surfaceOverlay.visible = visible;
    if (name === "frustum") this.sensorFrustum.visible = visible;
    if (name === "followed" && this.followedPath) this.followedPath.visible = visible;
    if (name === "lidar" && this.lidarCloud) this.lidarCloud.object.visible = visible;
  }

  /**
   * Runs just before each render, in the same animation frame: live play
   * poses the car here, so every drawn frame shows the pose sampled for it.
   */
  beforeRender: ((now: number) => void) | null = null;

  render(now = performance.now()): void {
    this.beforeRender?.(now);
    this.adaptQuality();
    this.resize();
    if (this.cameraMode !== "zed") this.orbit.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Steps quality down after two seconds of frames slower than 25 a second. */
  private adaptQuality(): void {
    const now = performance.now();
    const gap = now - this.lastFrame;
    this.lastFrame = now;
    // Only back-to-back frames count: not the first after a pause or a
    // hidden tab, when nothing was being drawn.
    if (gap <= 0 || gap > 250 || this.quality >= 3) return;
    this.slowFor = gap > 40 ? this.slowFor + gap : Math.max(0, this.slowFor - gap);
    if (this.slowFor < 2000) return;
    this.slowFor = 0;
    this.setQuality(this.quality + 1);
  }

  private setQuality(level: number): void {
    this.quality = level;
    this.pixelCap = level >= 2 ? 1 : level === 1 ? 1.5 : 2;
    const shadows = this.renderer.shadowMap;
    if (level >= 2 && shadows.type !== THREE.PCFShadowMap) {
      shadows.type = THREE.PCFShadowMap;
      this.sun.shadow.mapSize.set(1024, 1024);
      this.sun.shadow.map?.dispose();
      this.sun.shadow.map = null;
    }
    if (level >= 3) shadows.enabled = false;
    // Materials compile their shadow code: rebuild them for the new setting.
    this.scene.traverse((object) => {
      const material = (object as THREE.Mesh).material;
      for (const item of Array.isArray(material) ? material : material ? [material] : []) {
        item.needsUpdate = true;
      }
    });
    console.info(`viewer: frames were slow; quality lowered to level ${level} of 3`);
  }

  dispose(): void {
    this.assetGeneration += 1;
    this.resizeObserver.disconnect();
    this.orbit.removeEventListener("start", this.handleControlStart);
    this.orbit.removeEventListener("change", this.handleControlChange);
    this.orbit.removeEventListener("end", this.handleControlEnd);
    this.renderer.domElement.removeEventListener("dblclick", this.handleReferenceDoubleClick);
    this.stopPathEdit();
    this.stopErase();
    this.stopFriction();
    this.orbit.dispose();
    disposeObjectResources(this.scene);
    this.renderer.dispose();
  }
}
