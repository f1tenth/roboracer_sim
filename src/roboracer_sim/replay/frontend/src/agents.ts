import type { FrameValue, ReplayFrame } from "./types";

/**
 * Races: every frame is car 0's frame plus `agents_<field>` arrays holding
 * each car's value (cars first). These helpers read one car out of a frame.
 */

/** One car of a race, as the run's config lists it. */
export interface AgentInfo {
  name: string;
  kind: string;
  colour: string;
  keyboard?: boolean;
}

/** Per-car fields a race frame carries as `agents_<name>`. */
export const AGENT_FIELDS = [
  "position",
  "orientation",
  "steering_angles",
  "suspension_displacements",
  "wheel_angles",
  "action",
  "reward",
  "speed",
  "target_speed",
  "track_speed",
  "slip",
  "progress",
  "lap_count",
  "current_lap_time",
  "last_lap_time",
  "best_lap_time",
  "lateral_error",
  "heading_error",
  "collision",
  "offroad",
  "offroad_fraction",
  "lidar_scan",
  "lidar_pose",
] as const;

/** Fields that move a car on screen (blended between frames for smooth motion). */
export const AGENT_POSE_FIELDS = [
  "position",
  "orientation",
  "steering_angles",
  "suspension_displacements",
  "wheel_angles",
] as const;

/** How many cars a frame holds (1 for an ordinary single-car frame). */
export function agentCount(frame: ReplayFrame | null | undefined): number {
  const positions = frame?.agents_position;
  return Array.isArray(positions) && positions.every(Array.isArray) ? positions.length : 1;
}

function row(value: FrameValue | undefined, index: number): FrameValue | undefined {
  return Array.isArray(value) ? (value[index] as FrameValue | undefined) : undefined;
}

/** Car `index`'s own values from a race frame (pose, joints, telemetry). */
export function agentFields(frame: ReplayFrame, index: number): ReplayFrame {
  const result: ReplayFrame = {};
  for (const name of AGENT_FIELDS) {
    const value = row(frame[`agents_${name}`], index);
    if (value !== undefined) result[name] = value;
  }
  return result;
}

/**
 * The frame as seen following car `index`: its pose and race telemetry in
 * the main fields, so the camera, telemetry panel, and engineer follow it.
 * Car 0 and single-car frames come back unchanged.
 */
export function focusFrame(frame: ReplayFrame, index: number): ReplayFrame {
  if (index <= 0 || index >= agentCount(frame)) return frame;
  return { ...frame, ...agentFields(frame, index) };
}

/** Agent descriptions from a run's config, or null for a single car. */
export function agentsFromConfig(config: unknown): AgentInfo[] | null {
  const agents = (config as { agents?: unknown } | null)?.agents;
  if (!Array.isArray(agents) || agents.length < 2) return null;
  return agents.map((agent, index) => {
    const item = (agent ?? {}) as Partial<AgentInfo>;
    return {
      name: typeof item.name === "string" ? item.name : `car ${index + 1}`,
      kind: typeof item.kind === "string" ? item.kind : "",
      colour: typeof item.colour === "string" ? item.colour : "#00d1da",
      keyboard: item.keyboard === true,
    };
  });
}
