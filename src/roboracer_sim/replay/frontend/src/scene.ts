import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

import { applyMujocoPose, mujocoPositionToThree } from "./coordinates";
import type {
  FrameValue,
  ReplayChunk,
  ReplayFrame,
  RolloutManifest,
  ViewerConfig,
} from "./types";
import type { ReplayAPI } from "./api";

type CameraMode = "chase" | "driver" | "orbit" | "top";
type OverlayName = "reference" | "checkpoints" | "surface" | "frustum";

const CAR_GREEN = new THREE.Color("#c6ff3d");
const OFFROAD_AMBER = new THREE.Color("#ffb84a");
const scratch = new THREE.Vector3();
const cameraOffset = new THREE.Vector3();
const scratchJointQuaternion = new THREE.Quaternion();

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
    const objectMaterials = Array.isArray(value) ? value : value ? [value] : [];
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
    track_metadata: configured.track_metadata ?? assetEnding("metadata.json"),
  };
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

function makeDefaultCar(): THREE.Group {
  const group = new THREE.Group();
  group.name = "vehicle";
  const bodyMaterial = new THREE.MeshStandardMaterial({
    color: CAR_GREEN,
    roughness: 0.72,
    metalness: 0.06,
  });
  const darkMaterial = new THREE.MeshStandardMaterial({ color: "#151a16", roughness: 0.85 });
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

function sensorFrustumGeometry(aspect = 16 / 9, depth = 2.2): THREE.BufferGeometry {
  const near = 0.35;
  const far = Number.isFinite(depth) ? Math.max(near + 0.01, depth) : 2.2;
  const halfHeight = far * Math.tan(THREE.MathUtils.degToRad(45 / 2));
  const halfWidth = halfHeight * (Number.isFinite(aspect) && aspect > 0 ? aspect : 16 / 9);
  const vertices: number[] = [];
  const origin = [near, 0.08, 0];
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

function makeSensorFrustum(): THREE.LineSegments {
  const frustum = new THREE.LineSegments(
    sensorFrustumGeometry(),
    new THREE.LineBasicMaterial({ color: "#49d7c8", transparent: true, opacity: 0.48 }),
  );
  frustum.name = "sensor-frustum";
  frustum.visible = false;
  return frustum;
}

export class ReplayScene {
  private readonly scene = new THREE.Scene();
  private readonly renderer: THREE.WebGLRenderer;
  private readonly camera = new THREE.PerspectiveCamera(52, 1, 0.03, 1200);
  private readonly orbit: OrbitControls;
  private readonly surfaceGroup = new THREE.Group();
  private readonly fallbackSurface = new THREE.Group();
  private readonly vehicle = makeDefaultCar();
  private readonly sensorFrustum = makeSensorFrustum();
  private readonly checkpointGroup = new THREE.Group();
  private readonly trailMaterial = new THREE.LineBasicMaterial({
    color: "#c6ff3d",
    transparent: true,
    opacity: 0.62,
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
  private trailLengthPercent = 35;
  private frameCount = 0;
  private manifest: RolloutManifest | null = null;
  private api: ReplayAPI | null = null;
  private currentFrame: ReplayFrame | null = null;
  private assetGeneration = 0;
  private readonly overlayVisibility: Record<OverlayName, boolean> = {
    reference: true,
    checkpoints: true,
    surface: false,
    frustum: false,
  };

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.scene.background = new THREE.Color("#0b100c");
    this.scene.fog = new THREE.FogExp2("#0b100c", 0.012);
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
    this.orbit.enableDamping = true;
    this.orbit.enabled = false;

    this.scene.add(new THREE.HemisphereLight("#d9ecdf", "#1d281e", 1.6));
    const sun = new THREE.DirectionalLight("#fff4dd", 2.1);
    sun.position.set(-20, 35, 18);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -40, right: 40, top: 40, bottom: -40 });
    sun.shadow.camera.updateProjectionMatrix();
    this.scene.add(sun);

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(300, 300),
      new THREE.MeshStandardMaterial({ color: "#18211a", roughness: 1 }),
    );
    ground.name = "fallback-ground";
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    this.fallbackSurface.add(ground);
    const grid = new THREE.GridHelper(300, 150, "#344137", "#202b23");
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
    this.scene.add(this.trail);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.resize();
  }

  private resize(): void {
    const width = Math.max(1, this.canvas.clientWidth);
    const height = Math.max(1, this.canvas.clientHeight);
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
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
    this.currentFrame = null;
    this.assetGeneration += 1;
    this.frameCount = manifest.frame_count;
    this.trailPositions = new Float32Array(this.frameCount * 3);
    this.trailLoaded = new Uint8Array(this.frameCount);
    this.trailGeometry.dispose();
    this.trailGeometry = new THREE.BufferGeometry();
    this.trailGeometry.setAttribute("position", new THREE.BufferAttribute(this.trailPositions, 3));
    this.trail.geometry = this.trailGeometry;
    this.trailGeometry.setDrawRange(0, 0);

    const observation = manifest.config.observation
      ?? manifest.config.environment?.observation;
    const width = observation?.width;
    const height = observation?.height;
    const aspect = typeof width === "number" && typeof height === "number" && height > 0
      ? width / height
      : 16 / 9;
    const depth = typeof observation?.depth_max === "number" ? observation.depth_max : 2.2;
    this.sensorFrustum.geometry.dispose();
    this.sensorFrustum.geometry = sensorFrustumGeometry(aspect, depth);

    const viewer = viewerConfig(manifest);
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
    checkpoints: Array<number[] | { position: number[] }> = [],
  ): void {
    if (this.referenceLine) {
      this.scene.remove(this.referenceLine);
      this.referenceLine.geometry.dispose();
      (this.referenceLine.material as THREE.Material).dispose();
    }
    this.referenceLine = null;
    disposeObjectResources(this.checkpointGroup);
    this.checkpointGroup.clear();
    this.referenceLine = lineFromMujocoPoints(reference, "#49d7c8", 0.86);
    if (this.referenceLine) {
      this.referenceLine.visible = this.overlayVisibility.reference;
      this.scene.add(this.referenceLine);
    }
    for (const checkpoint of checkpoints) {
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
  }

  private async loadAssets(viewer: ViewerConfig): Promise<void> {
    if (!this.manifest || !this.api) return;
    const manifest = this.manifest;
    const api = this.api;
    const generation = this.assetGeneration;
    const loader = new GLTFLoader();
    const load = (path: string) => loader.loadAsync(api.assetURL(manifest.run_id, path));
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
    this.trackAsset = null;
    this.surfaceOverlay = null;
    this.vehicleAsset = null;
    this.vehicleJoints = null;
    // The neutral plane is a loading/error fallback only. Leaving it beneath a
    // heightfield causes visible intersections wherever real terrain crosses
    // world Z=0, especially on the repaired legacy scan.
    this.fallbackSurface.visible = true;
    for (const child of this.vehicle.children) child.visible = true;
    this.sensorFrustum.visible = false;

    if (!viewer.reference_line && viewer.track_metadata) {
      const response = await fetch(api.assetURL(manifest.run_id, viewer.track_metadata));
      if (!response.ok) throw new Error(`Could not load track metadata (${response.status})`);
      const metadata = await response.json() as {
        reference_line?: number[][];
        checkpoints?: Array<number[] | { position: number[] }>;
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
      this.surfaceGroup.add(this.trackAsset);
      this.fallbackSurface.visible = false;
    }
    if (viewer.surface_asset) {
      const gltf = await load(viewer.surface_asset);
      if (generation !== this.assetGeneration) {
        disposeObjectResources(gltf.scene);
        return;
      }
      this.surfaceOverlay = gltf.scene;
      prepareSurfaceOverlay(this.surfaceOverlay, this.overlayVisibility.surface);
      this.surfaceGroup.add(this.surfaceOverlay);
    }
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
  }

  update(frame: ReplayFrame, frameIndex: number): void {
    this.currentFrame = frame;
    const qpos = vector(frame.qpos);
    const position = vector(frame.position) ?? qpos?.slice(0, 3) ?? [0, 0, 0];
    const orientation = vector(frame.orientation ?? frame.quaternion)
      ?? qpos?.slice(3, 7)
      ?? [1, 0, 0, 0];
    applyMujocoPose(this.vehicle, position, orientation);
    if (this.vehicleJoints) applyVehicleJoints(this.vehicleJoints, frame);
    const bodyMaterial = this.vehicle.userData.bodyMaterial as THREE.MeshStandardMaterial;
    bodyMaterial.color.copy(
      frameBoolean(frame.offroad ?? frame.off_track) ? OFFROAD_AMBER : CAR_GREEN,
    );
    const span = Math.floor(this.frameCount * this.trailLengthPercent / 100);
    const requestedStart = Math.max(0, frameIndex - span);
    const start = contiguousTrailStart(this.trailLoaded, frameIndex, requestedStart);
    this.trailGeometry.setDrawRange(start, Math.max(0, frameIndex - start + 1));
    this.updateCamera();
  }

  private updateCamera(): void {
    if (this.cameraMode === "orbit") {
      this.orbit.target.lerp(this.vehicle.position, 0.16);
      this.orbit.update();
      return;
    }
    this.orbit.enabled = false;
    if (this.cameraMode === "top") {
      cameraOffset.copy(this.vehicle.position).add(new THREE.Vector3(0, 30, 0));
      this.camera.position.copy(cameraOffset);
      this.camera.up.set(0, 0, -1);
      this.camera.lookAt(this.vehicle.position);
      return;
    }
    this.camera.up.set(0, 1, 0);
    if (this.cameraMode === "driver") {
      cameraOffset.set(0.38, 0.18, 0).applyQuaternion(this.vehicle.quaternion);
      this.camera.position.copy(cameraOffset.add(this.vehicle.position));
      scratch.set(4, 0.08, 0).applyQuaternion(this.vehicle.quaternion).add(this.vehicle.position);
      this.camera.lookAt(scratch);
      return;
    }
    cameraOffset.set(-2.8, 1.45, 0).applyQuaternion(this.vehicle.quaternion);
    this.camera.position.lerp(cameraOffset.add(this.vehicle.position), 0.16);
    scratch.set(1.3, 0.12, 0).applyQuaternion(this.vehicle.quaternion).add(this.vehicle.position);
    this.camera.lookAt(scratch);
  }

  setCameraMode(mode: string): void {
    this.cameraMode = ["chase", "driver", "orbit", "top"].includes(mode)
      ? mode as CameraMode
      : "chase";
    this.orbit.enabled = this.cameraMode === "orbit";
    if (this.orbit.enabled) {
      this.camera.up.set(0, 1, 0);
      this.camera.position.copy(this.vehicle.position).add(new THREE.Vector3(-4, 3, 4));
      this.orbit.target.copy(this.vehicle.position);
      this.orbit.update();
      return;
    }
    // Camera controls must take effect while playback is paused too; frame
    // updates are not guaranteed to arrive after a user changes the mode.
    this.updateCamera();
  }

  setTrailLength(percent: number): void {
    this.trailLengthPercent = Math.max(0, Math.min(100, percent || 0));
  }

  setOverlay(name: OverlayName, visible: boolean): void {
    this.overlayVisibility[name] = visible;
    if (name === "reference" && this.referenceLine) this.referenceLine.visible = visible;
    if (name === "checkpoints") this.checkpointGroup.visible = visible;
    if (name === "surface" && this.surfaceOverlay) this.surfaceOverlay.visible = visible;
    if (name === "frustum") this.sensorFrustum.visible = visible;
  }

  render(): void {
    this.resize();
    if (this.cameraMode === "orbit") this.orbit.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.assetGeneration += 1;
    this.resizeObserver.disconnect();
    this.orbit.dispose();
    disposeObjectResources(this.scene);
    this.renderer.dispose();
  }
}
