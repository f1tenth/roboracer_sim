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

export interface ViewerConfig {
  reference_line?: number[][];
  checkpoints?: Array<number[] | { position: number[] }>;
  track_asset?: string;
  surface_asset?: string;
  vehicle_asset?: string;
  albedo_asset?: string;
  track_metadata?: string;
}

export interface ManifestConfig {
  viewer?: ViewerConfig;
  track?: { viewer?: ViewerConfig };
  reference_line?: number[][];
  checkpoints?: Array<number[] | { position: number[] }>;
  surface_names?: string[] | Record<string, string>;
  reward_component_names?: string[];
  observation?: {
    width?: number;
    height?: number;
    depth_max?: number;
  };
  environment?: {
    observation?: {
      width?: number;
      height?: number;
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
