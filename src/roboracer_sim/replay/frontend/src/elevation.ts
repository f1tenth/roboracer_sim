/**
 * Lap elevation profile: reference-line height against distance along the lap,
 * with the car's position and the climb or drop in the stretch ahead, plus the
 * height the car actually drove. On a banked oval the reference (centre) line
 * stays level while a car running high or low on the banking climbs and drops.
 */

export interface Profile {
  /** Cumulative distance at each reference point, starting at zero (m). */
  s: number[];
  /** Reference-line height at each point (m, MuJoCo Z-up). */
  z: number[];
  /** Planar x/y of each point, used when a frame has no progress value. */
  xy: Array<[number, number]>;
  /** Closed-loop length, including the segment back to the start (m). */
  length: number;
}

export interface Lookahead {
  distance: number;
  climb: number;
  drop: number;
  maxGrade: number;
}

const COLORS = {
  acid: "#c6ff3d",
  cyan: "#49d7c8",
  ink: "#edf2eb",
  muted: "#6f7c73",
  grid: "rgba(106, 121, 110, 0.18)",
};

/** Build a closed-loop profile from MuJoCo `[x, y, z]` reference points. */
export function buildProfile(points: number[][] | undefined | null): Profile | null {
  if (!points || points.length < 3) return null;
  const s = [0];
  const z: number[] = [];
  const xy: Array<[number, number]> = [];
  for (let index = 0; index < points.length; index += 1) {
    const [x = 0, y = 0, height = 0] = points[index] ?? [];
    z.push(height);
    xy.push([x, y]);
    if (index > 0) {
      const [px = 0, py = 0, pz = 0] = points[index - 1] ?? [];
      s.push((s[index - 1] ?? 0) + Math.hypot(x - px, y - py, height - pz));
    }
  }
  const [fx = 0, fy = 0, fz = 0] = points[0] ?? [];
  const [lx = 0, ly = 0, lz = 0] = points[points.length - 1] ?? [];
  const length = (s[s.length - 1] ?? 0) + Math.hypot(fx - lx, fy - ly, fz - lz);
  return length > 0 ? { s, z, xy, length } : null;
}

function wrap(profile: Profile, distance: number): number {
  return ((distance % profile.length) + profile.length) % profile.length;
}

/** Linearly interpolated height at a lap distance (wraps around the loop). */
export function heightAt(profile: Profile, distance: number): number {
  const d = wrap(profile, distance);
  let lo = 0;
  let hi = profile.s.length - 1;
  if (d >= (profile.s[hi] ?? 0)) {
    const start = profile.s[hi] ?? 0;
    const t = (d - start) / Math.max(profile.length - start, 1e-9);
    return (profile.z[hi] ?? 0) * (1 - t) + (profile.z[0] ?? 0) * t;
  }
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if ((profile.s[mid] ?? 0) <= d) lo = mid;
    else hi = mid;
  }
  const s0 = profile.s[lo] ?? 0;
  const s1 = profile.s[hi] ?? s0;
  const t = (d - s0) / Math.max(s1 - s0, 1e-9);
  return (profile.z[lo] ?? 0) * (1 - t) + (profile.z[hi] ?? 0) * t;
}

/** Lap distance of the reference point nearest a planar position. */
export function nearestDistance(profile: Profile, x: number, y: number): number {
  let best = 0;
  let bestDistance = Infinity;
  profile.xy.forEach(([px, py], index) => {
    const distance = (px - x) ** 2 + (py - y) ** 2;
    if (distance < bestDistance) {
      bestDistance = distance;
      best = index;
    }
  });
  return profile.s[best] ?? 0;
}

/** Look-ahead window shown on the plot: 12 % of the lap, between 5 and 40 m. */
export function lookaheadDistance(profile: Profile): number {
  return Math.min(40, Math.max(5, 0.12 * profile.length), profile.length);
}

/** Total climb, total drop, and steepest grade over the next `distance` metres. */
export function lookahead(profile: Profile, from: number, distance: number): Lookahead {
  const steps = Math.max(8, Math.ceil(distance / 0.25));
  const step = distance / steps;
  let climb = 0;
  let drop = 0;
  let maxGrade = 0;
  let previous = heightAt(profile, from);
  for (let index = 1; index <= steps; index += 1) {
    const current = heightAt(profile, from + index * step);
    const delta = current - previous;
    if (delta > 0) climb += delta;
    else drop -= delta;
    if (Math.abs(delta / step) > Math.abs(maxGrade)) maxGrade = delta / step;
    previous = current;
  }
  return { distance, climb, drop, maxGrade };
}

/** Chassis origin above the ground at rest (m), as in the 3-D scene. */
const RIDE_HEIGHT = 0.032;
/** Driven-height samples per lap metre. */
const DRIVEN_PER_METRE = 4;

export class ElevationProfile {
  private profile: Profile | null = null;
  private position: number | null = null;
  /** Ground height under the car, binned by lap distance (NaN: not driven). */
  private driven = new Float64Array(0);
  private carHeight: number | null = null;
  private readonly resizeObserver: ResizeObserver;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly readout: HTMLElement,
    private readonly empty: HTMLElement,
  ) {
    this.resizeObserver = new ResizeObserver(() => this.draw());
    this.resizeObserver.observe(canvas);
  }

  configure(points: number[][] | undefined | null): void {
    this.profile = buildProfile(points);
    this.position = null;
    this.carHeight = null;
    this.driven = new Float64Array(
      this.profile ? Math.max(2, Math.ceil(this.profile.length * DRIVEN_PER_METRE)) : 0,
    ).fill(Number.NaN);
    this.canvas.hidden = this.profile === null;
    this.empty.hidden = this.profile !== null;
    this.readout.textContent = this.profile ? `${this.profile.length.toFixed(0)} m lap` : "—";
    this.draw();
  }

  /**
   * Move the marker using recorded progress, or the nearest point to `xy`, and
   * record the car's own height (`carZ`, chassis origin) at that distance.
   */
  update(progress: number | null, xy: [number, number] | null, carZ: number | null = null): void {
    const profile = this.profile;
    if (!profile) return;
    if (progress !== null && Number.isFinite(progress)) this.position = wrap(profile, progress);
    else if (xy) this.position = nearestDistance(profile, xy[0], xy[1]);
    else return;
    const here = heightAt(profile, this.position);
    const grade = (heightAt(profile, this.position + 0.5) - heightAt(profile, this.position - 0.5)) * 100;
    let text = `line ${here.toFixed(2)} m · ${grade >= 0 ? "+" : ""}${grade.toFixed(0)}%`;
    this.carHeight = null;
    if (carZ !== null && Number.isFinite(carZ)) {
      const ground = carZ - RIDE_HEIGHT;
      this.carHeight = ground;
      const bin = Math.min(
        this.driven.length - 1,
        Math.floor((this.position / profile.length) * this.driven.length),
      );
      this.driven[bin] = ground;
      text = `car ${ground.toFixed(2)} m · ${text}`;
    }
    this.readout.textContent = text;
    this.draw();
  }

  /** Driven heights as runs of consecutive bins, for drawing. */
  private drivenRuns(): Array<Array<[number, number]>> {
    const profile = this.profile;
    if (!profile) return [];
    const runs: Array<Array<[number, number]>> = [];
    let run: Array<[number, number]> = [];
    for (let bin = 0; bin < this.driven.length; bin += 1) {
      const value = this.driven[bin] ?? Number.NaN;
      if (Number.isFinite(value)) {
        run.push([((bin + 0.5) / this.driven.length) * profile.length, value]);
      } else if (run.length) {
        runs.push(run);
        run = [];
      }
    }
    if (run.length) runs.push(run);
    return runs;
  }

  draw(): void {
    const profile = this.profile;
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.floor(this.canvas.clientWidth));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight));
    if (this.canvas.width !== width * ratio || this.canvas.height !== height * ratio) {
      this.canvas.width = width * ratio;
      this.canvas.height = height * ratio;
    }
    const context = this.canvas.getContext("2d");
    if (!context) return;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    if (!profile) return;

    const left = 34;
    const right = 8;
    const top = 8;
    const bottom = 18;
    const plotWidth = Math.max(1, width - left - right);
    const plotHeight = Math.max(1, height - top - bottom);
    const runs = this.drivenRuns();
    let lowest = Math.min(...profile.z);
    let highest = Math.max(...profile.z);
    for (const run of runs) {
      for (const [, value] of run) {
        lowest = Math.min(lowest, value);
        highest = Math.max(highest, value);
      }
    }
    const pad = Math.max(0.05, 0.12 * (highest - lowest));
    const zMin = lowest - pad;
    const zMax = highest + pad;
    const toX = (distance: number) => left + (distance / profile.length) * plotWidth;
    const toY = (value: number) => top + (1 - (value - zMin) / (zMax - zMin)) * plotHeight;

    context.font = "8px ui-monospace, monospace";
    context.lineWidth = 1;
    for (let k = 0; k <= 2; k += 1) {
      const value = zMin + ((zMax - zMin) * k) / 2;
      const y = toY(value);
      context.strokeStyle = COLORS.grid;
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(left + plotWidth, y);
      context.stroke();
      context.fillStyle = COLORS.muted;
      context.textAlign = "right";
      context.textBaseline = "middle";
      context.fillText(`${value.toFixed(highest - lowest < 2 ? 2 : 1)}`, left - 5, y);
    }
    context.textAlign = "left";
    context.textBaseline = "alphabetic";
    context.fillText("0 m", left, height - 5);
    context.textAlign = "right";
    context.fillText(`${profile.length.toFixed(0)} m`, left + plotWidth, height - 5);

    // One sample per horizontal pixel keeps long laps smooth and cheap.
    const samples = Math.max(2, Math.round(plotWidth));
    const trace = (from: number, to: number) => {
      context.beginPath();
      for (let k = 0; k <= samples; k += 1) {
        const distance = from + ((to - from) * k) / samples;
        const x = toX(distance);
        const y = toY(heightAt(profile, distance));
        if (k === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      }
    };
    const fillDown = (from: number, to: number, fill: string | CanvasGradient) => {
      trace(from, to);
      context.lineTo(toX(to), top + plotHeight);
      context.lineTo(toX(from), top + plotHeight);
      context.closePath();
      context.fillStyle = fill;
      context.fill();
    };

    const gradient = context.createLinearGradient(0, top, 0, top + plotHeight);
    gradient.addColorStop(0, "rgba(198, 255, 61, 0.22)");
    gradient.addColorStop(1, "rgba(198, 255, 61, 0.02)");
    fillDown(0, profile.length, gradient);

    if (this.position !== null) {
      const ahead = lookaheadDistance(profile);
      const end = this.position + ahead;
      const paint = (from: number, to: number) => {
        fillDown(from, to, "rgba(73, 215, 200, 0.28)");
        trace(from, to);
        context.strokeStyle = COLORS.cyan;
        context.lineWidth = 2;
        context.stroke();
      };
      if (end <= profile.length) paint(this.position, end);
      else {
        paint(this.position, profile.length);
        paint(0, end - profile.length);
      }
    }

    trace(0, profile.length);
    context.strokeStyle = COLORS.acid;
    context.lineWidth = 1.4;
    context.stroke();

    // Where the car actually drove: high or low on banking, over bumps.
    context.strokeStyle = COLORS.ink;
    context.lineWidth = 1.2;
    for (const run of runs) {
      context.beginPath();
      run.forEach(([distance, value], index) => {
        if (index === 0) context.moveTo(toX(distance), toY(value));
        else context.lineTo(toX(distance), toY(value));
      });
      context.stroke();
    }

    if (this.position !== null) {
      const x = toX(this.position);
      const y = toY(this.carHeight ?? heightAt(profile, this.position));
      context.strokeStyle = "rgba(237, 242, 235, 0.55)";
      context.lineWidth = 1;
      context.setLineDash([2, 3]);
      context.beginPath();
      context.moveTo(x, top);
      context.lineTo(x, top + plotHeight);
      context.stroke();
      context.setLineDash([]);
      context.fillStyle = COLORS.ink;
      context.strokeStyle = "#0c100d";
      context.lineWidth = 2;
      context.beginPath();
      context.arc(x, y, 4, 0, Math.PI * 2);
      context.fill();
      context.stroke();
    }
  }

  destroy(): void {
    this.resizeObserver.disconnect();
  }
}
