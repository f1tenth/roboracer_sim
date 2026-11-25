import * as THREE from "three";

import type { FrameValue, ReplayFrame } from "./types";

/** The scanner's beam layout, from the run manifest's `config.lidar`. */
export interface LidarLayout {
  numBeams: number;
  angleMin: number;
  angleIncrement: number;
  maxRange: number;
  preset: string;
}

/** The run's lidar layout, or null when it recorded no lidar. */
export function lidarLayout(config: unknown): LidarLayout | null {
  const lidar = (config as { lidar?: Record<string, unknown> } | null)?.lidar;
  if (!lidar) return null;
  const numBeams = Number(lidar.num_beams);
  const angleMin = Number(lidar.angle_min);
  const angleIncrement = Number(lidar.angle_increment);
  const maxRange = Number(lidar.max_range);
  if (![numBeams, angleMin, angleIncrement, maxRange].every(Number.isFinite) || numBeams < 2) {
    return null;
  }
  return {
    numBeams,
    angleMin,
    angleIncrement,
    maxRange,
    preset: typeof lidar.preset === "string" ? lidar.preset : "f1tenth",
  };
}

function numbers(value: FrameValue | undefined): number[] | null {
  if (!Array.isArray(value) || value.some((item) => typeof item !== "number" && item !== null)) {
    return null;
  }
  return (value as Array<number | null>).map((item) => (item === null ? Number.NaN : item));
}

/** A frame's scan: ranges (m) and the world pose `[x, y, heading, z]` it was taken from. */
export function frameScan(frame: ReplayFrame): { ranges: number[]; pose: number[] } | null {
  const ranges = numbers(frame.lidar_scan);
  const pose = numbers(frame.lidar_pose);
  if (!ranges?.length || !pose || pose.length < 4) return null;
  return { ranges, pose };
}

/** Beam `i`'s angle relative to the heading. */
export function beamAngle(layout: LidarLayout, index: number): number {
  return layout.angleMin + index * layout.angleIncrement;
}

/**
 * The scan's returns as MuJoCo world points `[x, y, z]` (beams that reached
 * `maxRange` hit nothing and are left out), at the scanner's height.
 */
export function scanPoints(frame: ReplayFrame, layout: LidarLayout): number[][] {
  const scan = frameScan(frame);
  if (!scan) return [];
  const [x = 0, y = 0, heading = 0, z = 0] = scan.pose;
  const points: number[][] = [];
  scan.ranges.forEach((range, index) => {
    if (!Number.isFinite(range) || range >= layout.maxRange - 1e-3 || range <= 0) return;
    const angle = heading + beamAngle(layout, index);
    points.push([x + range * Math.cos(angle), y + range * Math.sin(angle), z]);
  });
  return points;
}

/** The scan drawn in the 3-D view: one point per return, coloured by range. */
export class LidarCloud {
  readonly object: THREE.Points;
  private readonly positions: Float32Array;
  private readonly colours: Float32Array;
  private readonly colour = new THREE.Color();
  /** The scan last drawn (its array), to skip unchanged frames. */
  private shown: unknown = undefined;

  constructor(private readonly layout: LidarLayout) {
    this.positions = new Float32Array(layout.numBeams * 3);
    this.colours = new Float32Array(layout.numBeams * 3);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(this.colours, 3));
    geometry.setDrawRange(0, 0);
    const material = new THREE.PointsMaterial({
      size: 4,
      sizeAttenuation: false,
      vertexColors: true,
      depthTest: false,
      transparent: true,
      opacity: 0.95,
      toneMapped: false,
    });
    this.object = new THREE.Points(geometry, material);
    this.object.name = "lidar-scan";
    this.object.frustumCulled = false;
    this.object.renderOrder = 15;
  }

  update(frame: ReplayFrame): void {
    // Blended poses between two sim frames share the earlier frame's scan:
    // redraw only when the scan itself changes (about 50 times a second,
    // not on every rendered frame).
    const source = frame.lidar_scan;
    if (source === this.shown) return;
    this.shown = source;
    const scan = frameScan(frame);
    if (!scan) {
      this.clear();
      return;
    }
    const [x = 0, y = 0, heading = 0, z = 0] = scan.pose;
    const { angleMin, angleIncrement, maxRange } = this.layout;
    const span = Math.min(10, maxRange);
    let count = 0;
    for (let index = 0; index < scan.ranges.length && index < this.layout.numBeams; index += 1) {
      const range = scan.ranges[index] ?? Number.NaN;
      if (!Number.isFinite(range) || range <= 0 || range >= maxRange - 1e-3) continue;
      const angle = heading + angleMin + index * angleIncrement;
      const offset = count * 3;
      // MuJoCo (x, y, z) to three.js (x, z, -y).
      this.positions[offset] = x + range * Math.cos(angle);
      this.positions[offset + 1] = z;
      this.positions[offset + 2] = -(y + range * Math.sin(angle));
      this.colour.setHSL(0.02 + 0.5 * Math.min(1, range / span), 1, 0.55);
      this.colours[offset] = this.colour.r;
      this.colours[offset + 1] = this.colour.g;
      this.colours[offset + 2] = this.colour.b;
      count += 1;
    }
    const geometry = this.object.geometry;
    geometry.setDrawRange(0, count);
    (geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
    (geometry.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;
  }

  clear(): void {
    this.shown = undefined;
    this.object.geometry.setDrawRange(0, 0);
  }

  dispose(): void {
    this.object.geometry.dispose();
    (this.object.material as THREE.Material).dispose();
  }
}

/**
 * The sidebar's scan plot: the car at the centre, facing up, each return a
 * dot, with range rings; beams with no return are drawn faintly to the edge.
 */
export function drawScan(
  canvas: HTMLCanvasElement,
  frame: ReplayFrame | null,
  layout: LidarLayout,
  viewRange: number,
): { hits: number; nearest: number } {
  const none = { hits: 0, nearest: Number.NaN };
  const context = canvas.getContext("2d");
  if (!context) return none;
  const { width, height } = canvas;
  context.fillStyle = "#0b0f0c";
  context.fillRect(0, 0, width, height);
  const cx = width / 2;
  const cy = height * 0.62;
  const scale = (Math.min(width, height) * 0.58) / viewRange;
  context.strokeStyle = "rgba(160, 175, 165, 0.22)";
  context.fillStyle = "rgba(160, 175, 165, 0.6)";
  context.font = "10px ui-monospace, monospace";
  context.lineWidth = 1;
  const ring = viewRange <= 4 ? 1 : viewRange <= 12 ? 2 : 5;
  for (let r = ring; r <= viewRange; r += ring) {
    context.beginPath();
    context.arc(cx, cy, r * scale, 0, 2 * Math.PI);
    context.stroke();
    context.fillText(`${r} m`, cx + 3, cy - r * scale - 2);
  }
  // The field of view's edges.
  context.strokeStyle = "rgba(198, 255, 61, 0.25)";
  for (const angle of [layout.angleMin, layout.angleMin + (layout.numBeams - 1) * layout.angleIncrement]) {
    context.beginPath();
    context.moveTo(cx, cy);
    context.lineTo(cx - Math.sin(angle) * viewRange * scale, cy - Math.cos(angle) * viewRange * scale);
    context.stroke();
  }
  // The car.
  context.fillStyle = "#c6ff3d";
  context.beginPath();
  context.moveTo(cx, cy - 7);
  context.lineTo(cx - 5, cy + 6);
  context.lineTo(cx + 5, cy + 6);
  context.closePath();
  context.fill();
  const scan = frame ? frameScan(frame) : null;
  if (!scan) return none;
  let hits = 0;
  let nearest = Number.POSITIVE_INFINITY;
  scan.ranges.forEach((range, index) => {
    if (!Number.isFinite(range) || range <= 0) return;
    nearest = Math.min(nearest, range);
    const angle = beamAngle(layout, index);
    const hit = range < layout.maxRange - 1e-3;
    const shown = Math.min(range, viewRange);
    // Car frame: forward is up, left is left (counter-clockwise angles).
    const px = cx - Math.sin(angle) * shown * scale;
    const py = cy - Math.cos(angle) * shown * scale;
    if (hit && range <= viewRange) {
      hits += 1;
      const near = Math.min(1, range / Math.min(10, layout.maxRange));
      context.fillStyle = `hsl(${Math.round(7 + 180 * near)}, 100%, 58%)`;
      context.fillRect(px - 1.2, py - 1.2, 2.4, 2.4);
    } else if (index % 6 === 0) {
      context.fillStyle = "rgba(160, 175, 165, 0.12)";
      context.fillRect(px - 0.6, py - 0.6, 1.2, 1.2);
    }
  });
  return { hits, nearest: Number.isFinite(nearest) ? nearest : Number.NaN };
}
