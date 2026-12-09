export type ScalarValue = number | boolean | null;
export type FrameValue =
  | ScalarValue
  | ScalarValue[]
  | ScalarValue[][]
  | ScalarValue[][][];
export type FrameFields = Record<string, FrameValue[]>;

/** Fixed articulation fields emitted by RoboRacer's MJCF replay recorder. */
export interface VehicleArticulationFields {
  /** Front-left, front-right steering hinge positions in radians. */
  steering_angles?: FrameValue;
  /** Front-left, front-right, back-left, back-right slide positions in metres. */
  suspension_displacements?: FrameValue;
  /** Front-left, front-right, back-left, back-right wheel hinge positions in radians. */
  wheel_angles?: FrameValue;
}

export type ReplayFrame = Record<string, FrameValue> & VehicleArticulationFields;

export interface TrackIdentity {
  id: string;
  version: string;
  hash: string;
}

export interface ChunkDescriptor {
  index: number;
  file: string;
  start: number;
  count: number;
  bytes: number;
  sha256: string;
}

export interface AssetDescriptor {
  path: string;
  bytes: number;
  sha256: string;
  media_type: string | null;
}

/** A checkpoint as a bare point (legacy) or a directed gate from track metadata. */
export type CheckpointMarker = number[] | {
  position: number[];
  normal?: number[];
  lateral_axis?: number[];
  up_axis?: number[];
  half_width?: number;
  half_height?: number;
};

export interface ViewerConfig {
  reference_line?: number[][];
  checkpoints?: CheckpointMarker[];
  track_asset?: string;
  surface_asset?: string;
  vehicle_asset?: string;
  albedo_asset?: string;
  /** Optional photorealistic Gaussian-splat view (visual only). */
  splat_asset?: string;
  /** Splats above the ceiling cut: shown only for ground-level cameras. */
  splat_ceiling_asset?: string;
  track_metadata?: string;
  sensor_camera?: SensorCameraConfig;
}

export interface SensorCameraConfig {
  name?: string;
  /** Chassis-local MuJoCo Z-up coordinates. */
  position: number[];
  /** Chassis-local optical direction in MuJoCo Z-up coordinates. */
  forward: number[];
  /** Chassis-local image-up direction in MuJoCo Z-up coordinates. */
  up: number[];
  fovy: number;
  near: number;
  far: number;
}

export interface ManifestConfig {
  viewer?: ViewerConfig;
  track?: { viewer?: ViewerConfig };
  reference_line?: number[][];
  checkpoints?: CheckpointMarker[];
  surface_names?: string[] | Record<string, string>;
  reward_component_names?: string[];
  sensor_observation?: {
    field?: string;
    policy_frame_stack?: number;
    stored_representation?: string;
    source_depth_min?: number;
    source_depth_max?: number;
    /** A camera recorded alongside a state policy (pure pursuit, teleop). */
    camera?: string;
    width?: number;
    height?: number;
  };
  observation?: {
    camera?: string;
    mode?: string;
    width?: number;
    height?: number;
    depth_min?: number;
    depth_max?: number;
  };
  environment?: {
    observation?: {
      camera?: string;
      mode?: string;
      width?: number;
      height?: number;
      depth_min?: number;
      depth_max?: number;
    };
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface RolloutManifest {
  schema_version: number;
  run_id: string;
  status: "complete";
  created_at: string;
  track: TrackIdentity;
  timestep: number;
  frame_count: number;
  chunk_size: number;
  fields: Record<string, { dtype: string; shape: number[] }>;
  chunks: ChunkDescriptor[];
  assets: AssetDescriptor[];
  config: ManifestConfig;
  policy: Record<string, unknown>;
  seed: number;
}

export interface RolloutSummary {
  run_id: string;
  return: number;
  distance: number;
  completed_laps: number;
  duration_seconds: number;
  termination_reason: string;
  current_lap_time: number | null;
  last_lap_time: number | null;
  best_lap_time: number | null;
  collisions: number;
  offroad_frames: number;
  rollovers: number;
}

export interface RunDiscovery {
  run_id: string;
  created_at: string;
  track: string;
  track_version: string;
  /** Track content hash; rebuilt tracks keep their ID/version but change this. */
  track_hash?: string;
  policy?: string;
  frame_count: number;
  duration_seconds: number;
  return: number;
  completed_laps: number;
  best_lap_time: number | null;
  termination_reason: string;
}

export interface ReplayChunk {
  run_id: string;
  index: number;
  start: number;
  count: number;
  fields: FrameFields;
}

/** Exact normalized policy-depth frames returned by the binary replay endpoint. */
export interface ReplayDepthChunk {
  run_id: string;
  index: number;
  count: number | null;
  width: number | null;
  height: number | null;
  depth_min: number | null;
  depth_max: number | null;
  /** Exact policy-normalized depth, decoded from little-endian float32. */
  values: Float32Array;
}

export interface PlayerFrameDetail {
  frame: ReplayFrame;
  frameIndex: number;
  time: number;
}

export interface PlayerStateDetail {
  playing: boolean;
  speed: number;
  loop: boolean;
}

export interface ServerHealth {
  status: string;
  read_only: boolean;
  imports?: boolean;
}

export interface ImportJob {
  job_id: string;
  name: string;
  state: "queued" | "running" | "done" | "failed";
  stage: string;
  progress: number;
  message: string;
  track_id: string | null;
  run_id: string | null;
  lap_length_m: number | null;
  route: string | null;
}

export interface ImportOptions {
  name: string;
  up: "auto" | "y" | "z";
  units: "m" | "cm" | "mm";
  route: "auto" | "path-colour" | "drivable" | "corridor";
  overwrite?: boolean;
  /** Add a numeric suffix instead of failing when the name is taken. */
  unique?: boolean;
}

export interface CustomMap {
  track_id: string;
  display_name: string;
  description: string;
  lap_length_m: number;
  created: number;
  latest_run_id: string | null;
}

export interface SavedPath {
  name: string;
  kind: string;
  track_id: string;
  waypoints: number;
  length_m: number;
  saved: number;
  file: string;
  /** Checkpoint lap fractions saved with the path, if edited. */
  checkpoints?: number[];
}

/** Part of a custom map with its own tyre friction: a rectangle in map metres. */
export interface FrictionZone {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  friction: number;
}

/** One prop in the trackside library (see roboracer_sim.props.catalog). */
export interface PropType {
  id: string;
  name: string;
  category: string;
  description: string;
  /** Footprint x, y and height (m) at scale 1. */
  size: [number, number, number];
  mesh: string;
  /** Library picture (pre-rendered by scripts/render-prop-thumbnails.mjs). */
  thumbnail?: string;
  boxes: { centre: [number, number, number]; half: [number, number, number] }[];
}

export interface PropCatalog {
  categories: string[];
  props: PropType[];
  /** The server is a live sim that can rebuild its physics with new props. */
  live_apply: boolean;
}

/** A prop placed on a map: MuJoCo x, y (m), heading about z (rad), and scale. */
export interface PropPlacement {
  type: string;
  x: number;
  y: number;
  yaw: number;
  scale: number;
}
