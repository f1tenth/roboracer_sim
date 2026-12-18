import { AGENT_POSE_FIELDS } from "./agents";
import type { FrameValue, ReplayFrame } from "./types";

/** Fields blended between recorded frames for smooth playback. */
const LERP_FIELDS = ["position", "steering_angles", "suspension_displacements", "wheel_angles"];
const QUATERNION_FIELDS = ["orientation", "quaternion"];

function numbers(value: FrameValue | undefined): number[] | null {
  if (!Array.isArray(value) || value.some((item) => typeof item !== "number")) return null;
  return value as number[];
}

/** Shortest-path spherical interpolation between two wxyz quaternions. */
export function slerpWxyz(a: number[], b: number[], alpha: number): number[] {
  let dot = a.reduce((sum, value, index) => sum + value * (b[index] ?? 0), 0);
  const target = dot < 0 ? b.map((value) => -value) : b;
  dot = Math.abs(dot);
  if (dot > 0.9995) {
    const mixed = a.map((value, index) => value + ((target[index] ?? 0) - value) * alpha);
    const norm = Math.hypot(...mixed) || 1;
    return mixed.map((value) => value / norm);
  }
  const theta = Math.acos(Math.min(1, dot));
  const sinTheta = Math.sin(theta);
  const wa = Math.sin((1 - alpha) * theta) / sinTheta;
  const wb = Math.sin(alpha * theta) / sinTheta;
  return a.map((value, index) => wa * value + wb * (target[index] ?? 0));
}

/** A frame between `a` and `b` at `alpha` in [0, 1]; other fields come from `a`. */
export function interpolateFrame(a: ReplayFrame, b: ReplayFrame, alpha: number): ReplayFrame {
  const t = Math.max(0, Math.min(1, alpha));
  const result: ReplayFrame = { ...a };
  for (const name of LERP_FIELDS) {
    const from = numbers(a[name]);
    const to = numbers(b[name]);
    if (from && to && from.length === to.length) {
      result[name] = from.map((value, index) => value + ((to[index] ?? value) - value) * t);
    }
  }
  for (const name of QUATERNION_FIELDS) {
    const from = numbers(a[name]);
    const to = numbers(b[name]);
    if (from && to && from.length === 4 && to.length === 4) result[name] = slerpWxyz(from, to, t);
  }
  // Races: every car's pose, one row per car.
  for (const name of AGENT_POSE_FIELDS) {
    const key = `agents_${name}`;
    const from = a[key];
    const to = b[key];
    if (!Array.isArray(from) || !Array.isArray(to) || from.length !== to.length) continue;
    result[key] = from.map((rowA, index) => {
      const x = numbers(rowA as FrameValue);
      const y = numbers(to[index] as FrameValue);
      if (!x || !y || x.length !== y.length) return rowA;
      if (name === "orientation" && x.length === 4) return slerpWxyz(x, y, t);
      return x.map((value, k) => value + ((y[k] ?? value) - value) * t);
    }) as FrameValue;
  }
  return result;
}

/**
 * Wheel spin as shown on screen. Fast playback advances wheels by large angles
 * per rendered frame, which strobes (the wagon-wheel effect). The displayed
 * angle follows the recorded one but moves at most `maxStep` radians per
 * rendered frame, so the direction of spin always reads clearly.
 *
 * The step must stay under half the tyre's tread repeat: the 18 lugs repeat
 * every 2π/18 ≈ 0.35 rad, so a 0.35 rad step lands each lug where the last
 * one was and the tyre looks frozen at any real speed.
 */
export const TREAD_REPEAT_RAD = (2 * Math.PI) / 18;
export const MAX_WHEEL_STEP = 0.16;

export class WheelSpinSmoother {
  private shown: number[] | null = null;
  private last: number[] | null = null;

  constructor(private readonly maxStep = MAX_WHEEL_STEP) {}

  reset(): void {
    this.shown = null;
    this.last = null;
  }

  next(target: number[], smooth: boolean): number[] {
    if (!smooth || !this.shown || !this.last || this.last.length !== target.length) {
      this.shown = [...target];
      this.last = [...target];
      return [...target];
    }
    const shown = this.shown;
    const last = this.last;
    this.shown = target.map((value, index) => {
      const delta = value - (last[index] ?? value);
      const step = Math.max(-this.maxStep, Math.min(this.maxStep, delta));
      return (shown[index] ?? value) + step;
    });
    this.last = [...target];
    return [...this.shown];
  }
}
