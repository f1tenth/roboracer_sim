import { interpolateFrame } from "./interpolate";
import type { ReplayScene } from "./scene";
import type { ReplayFrame } from "./types";

/** Keyboard codes for each teleop control (several keys may share one). */
export const LIVE_KEYS: Record<string, string> = {
  KeyW: "forward",
  ArrowUp: "forward",
  KeyS: "reverse",
  ArrowDown: "reverse",
  KeyA: "left",
  ArrowLeft: "left",
  KeyD: "right",
  ArrowRight: "right",
  Space: "brake",
};
const CONTROLS = ["forward", "reverse", "left", "right", "brake"] as const;

/** Teleop limits the driver can tune live (from the sim; speeds in m/s). */
export interface LiveLimits {
  speed_limit: number;
  speed_ceiling: number;
  /** Multiplier on how fast a held steering key turns the wheels. */
  sensitivity: number;
}
export type TuneKind = "speed" | "sensitivity";
export const SPEED_STEP = 0.5;
export const MINIMUM_SPEED_LIMIT = 0.5;
export const SENSITIVITY_STEP = 0.25;
export const SENSITIVITY_RANGE: readonly [number, number] = [0.25, 2];

/** Keys that tune the limits: −/+ top speed, [/] steering sensitivity. */
export const TUNE_KEYS: Record<string, [TuneKind, 1 | -1]> = {
  Minus: ["speed", -1],
  NumpadSubtract: ["speed", -1],
  Equal: ["speed", 1],
  NumpadAdd: ["speed", 1],
  BracketLeft: ["sensitivity", -1],
  BracketRight: ["sensitivity", 1],
};

const clamp = (value: number, low: number, high: number): number =>
  Math.min(high, Math.max(low, value));

/** `limits` after one −/+ step of `kind`, snapped to the step and clamped as the sim does. */
export function steppedLimits(limits: LiveLimits, kind: TuneKind, direction: 1 | -1): LiveLimits {
  if (kind === "speed") {
    const floor = Math.min(MINIMUM_SPEED_LIMIT, limits.speed_ceiling);
    const raw = Math.round((limits.speed_limit + direction * SPEED_STEP) / SPEED_STEP) * SPEED_STEP;
    return { ...limits, speed_limit: clamp(raw, floor, limits.speed_ceiling) };
  }
  const raw = Math.round((limits.sensitivity + direction * SENSITIVITY_STEP) / SENSITIVITY_STEP)
    * SENSITIVITY_STEP;
  return { ...limits, sensitivity: clamp(raw, SENSITIVITY_RANGE[0], SENSITIVITY_RANGE[1]) };
}

export type LiveCommand = "record_start" | "record_stop" | "waypoints_start" | "waypoints_stop";

/** Live play speed: simulated seconds per real second, or "max" (no limit). */
export type LiveRate = number | "max";

interface FrameMessage {
  /** The frame; its `depth`, when present, is base64 8-bit levels. */
  frame: ReplayFrame & { depth?: unknown };
  index: number;
  segment: number;
  recording: boolean;
  waypoints: boolean;
  rate?: LiveRate;
  paused?: boolean;
  /** Real-time factor the sim actually achieved over the last second. */
  achieved?: number;
  /** The live run these frames belong to (it changes when the sim restarts). */
  session?: string;
  /** Teleop top speed and steering sensitivity (absent when no one drives). */
  limits?: LiveLimits;
  /** The newest limits change from this tab that the sim had seen. */
  tune_ack?: number;
}

/** One-off notices from the sim: recording saved, drive ended, ... */
export interface LiveEvent {
  event: string;
  [detail: string]: unknown;
}

export interface LiveCallbacks {
  /** A new simulated frame (for telemetry). */
  frame(frame: ReplayFrame, index: number): void;
  /** A notice from the sim (drive ended, recording saved, ...). */
  event(event: LiveEvent): void;
  /** The ZED camera's depth for the newest frame (0 near … 1 far). */
  depth?(values: Float32Array): void;
  /** Whether drive and waypoint recording are running. */
  recording(drive: boolean, waypoints: boolean): void;
  /** Live play state: requested speed, pause, and achieved real-time factor. */
  playback?(rate: LiveRate, paused: boolean, achieved: number): void;
  /** Connection state for the status pill. */
  status(text: string, state: "ready" | "error" | ""): void;
  /** Teleop top speed and steering sensitivity, from the sim or a local step. */
  limits?(limits: LiveLimits): void;
}

/** Base64 8-bit depth levels to normalised depth (0 near … 1 far). */
export function decodeDepth(encoded: string): Float32Array {
  const bytes = atob(encoded);
  const values = new Float32Array(bytes.length);
  for (let index = 0; index < bytes.length; index += 1) {
    values[index] = bytes.charCodeAt(index) / 255;
  }
  return values;
}

interface Buffered {
  time: number;
  frame: ReplayFrame;
}

/**
 * Plays streamed frames back on the simulation clock, a fixed delay behind the
 * newest one, blending between the two frames around the playback time. The
 * delay absorbs uneven network and render timing, so motion stays smooth.
 */
export class FramePlayout {
  private frames: Buffered[] = [];
  private clock: number | null = null;
  private lastNow: number | null = null;
  private segment = -1;
  /** The playback delay's error from its target, averaged (sim seconds). */
  private error = 0;
  /** Simulated seconds played per real second (Infinity: show the newest frame). */
  private rate = 1;

  constructor(
    private readonly timestep: number,
    // 80 ms (four 50 Hz frames): enough slack that a late message does not
    // run the car into the newest frame and hold it still.
    private readonly delay = Math.max(3 * timestep, 0.08),
  ) {}

  /** Follow the sim at `rate`× real time; `Infinity` shows each newest frame. */
  setRate(rate: number): void {
    this.rate = rate > 0 ? rate : 1;
  }

  push(frame: ReplayFrame, index: number, segment: number): void {
    if (segment !== this.segment) {
      // The car jumped back to the start: never blend across the jump.
      this.segment = segment;
      this.frames = [];
      this.clock = null;
    }
    const time = index * this.timestep;
    const last = this.frames[this.frames.length - 1];
    if (last && time <= last.time) return;
    this.frames.push({ time, frame });
    if (this.frames.length > 400) this.frames.splice(0, this.frames.length - 400);
  }

  /** The pose to draw at wall-clock `now` (milliseconds), or null before any frame. */
  sample(now: number): ReplayFrame | null {
    const newest = this.frames[this.frames.length - 1];
    if (!newest) return null;
    const elapsed = this.lastNow === null ? 0 : Math.min(0.1, (now - this.lastNow) / 1000);
    this.lastNow = now;
    if (!Number.isFinite(this.rate)) {
      // As fast as it goes: no pacing to follow, so show the newest pose.
      this.clock = newest.time;
      this.frames.splice(0, this.frames.length - 1);
      return newest.frame;
    }
    // The same buffer in real time, whatever the speed. Above 1x the sim
    // sends about 30 poses a second, so keep at least three of those.
    const scale = Math.max(1, this.rate);
    const buffer = this.rate > 1 ? Math.max(this.delay, 0.1) : this.delay;
    const target = newest.time - buffer * scale;
    if (this.clock === null || target - this.clock > 0.25 * scale) {
      // First frame, or far behind after a long stall: jump forward.
      this.clock = target;
      this.error = 0;
    } else {
      // Drift gently back onto the target delay. The newest frame's time
      // advances in whole-frame steps as frames arrive, so the raw error
      // ripples by a frame or more every frame; correcting that directly
      // modulates the playback speed frame to frame (micro-judder, worse when
      // frames arrive unevenly). So the error is averaged over half a second,
      // ripple within a frame and a half of the target is ignored, and the
      // correction is at most ±25%. The clock only ever moves forward, and
      // never past the newest frame: if the sim hiccups, the car holds still
      // and then carries on (no backward jerk).
      const raw = target - this.clock;
      this.error += (raw - this.error) * Math.min(1, elapsed / 0.5);
      const band = 1.5 * this.timestep * scale;
      const excess = Math.sign(this.error) * Math.max(0, Math.abs(this.error) - band);
      const drift = 1 + Math.max(-0.25, Math.min(0.25, excess / scale));
      this.clock += elapsed * this.rate * drift;
    }
    this.clock = Math.min(this.clock, newest.time);
    const clock = this.clock;
    while (this.frames.length > 2 && (this.frames[1]?.time ?? Infinity) <= clock) {
      this.frames.shift();
    }
    const before = this.frames[0];
    const after = this.frames[1];
    if (!before) return null;
    if (!after || clock <= before.time) return before.frame;
    return interpolateFrame(
      before.frame,
      after.frame,
      (clock - before.time) / Math.max(1e-6, after.time - before.time),
    );
  }
}

/**
 * Live keyboard teleop: sends held keys to `roboracer-teleop` over a
 * WebSocket and poses the car from the frames it streams back.
 */
export class LiveDrive {
  private socket: WebSocket | null = null;
  private held = new Set<string>();
  private readonly playout: FramePlayout;
  private heartbeat = 0;
  private closed = false;
  /** While the car is picked up for placing, streamed poses do not move it. */
  private placing = false;

  private paused = false;
  private rate: LiveRate = 1;
  private limits: LiveLimits | null = null;
  /**
   * Numbers this tab's limits changes. Frames already in flight carry the old
   * limits, and on a busy page they can arrive seconds later; showing them
   * would flick the value back, so frames echoing an older change are ignored.
   */
  private tuneSeq = 0;

  constructor(
    private readonly scene: ReplayScene,
    private readonly hud: HTMLElement,
    timestep: number,
    private readonly callbacks: LiveCallbacks,
    /** "policy": a controller drives (live play); keys only pause and restart. */
    private readonly mode: "teleop" | "policy" = "teleop",
  ) {
    this.playout = new FramePlayout(timestep);
  }

  /** Run the sim at `rate`× real time, or "max" for as fast as it goes. */
  setRate(rate: LiveRate): void {
    this.rate = rate;
    this.playout.setRate(rate === "max" ? Infinity : rate);
    this.sendControl({ rate });
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
    this.sendControl({ pause: paused });
  }

  /** Seed the limits (from /api/live) before the first frame arrives. */
  setLimits(limits: LiveLimits): void {
    this.limits = limits;
    this.callbacks.limits?.(limits);
  }

  private receiveLimits(limits: LiveLimits, ack?: number): void {
    if (ack !== undefined && ack < this.tuneSeq) return; // from before our newest change
    const known = this.limits;
    if (known && known.speed_limit === limits.speed_limit
      && known.sensitivity === limits.sensitivity
      && known.speed_ceiling === limits.speed_ceiling) return;
    this.limits = limits;
    this.callbacks.limits?.(limits);
  }

  /** One −/+ step of the top speed or the steering sensitivity. */
  adjust(kind: TuneKind, direction: 1 | -1): void {
    if (!this.limits || this.mode !== "teleop") return;
    const next = steppedLimits(this.limits, kind, direction);
    this.limits = next;
    this.tuneSeq += 1;
    this.sendControl({
      tune: { speed_limit: next.speed_limit, sensitivity: next.sensitivity, seq: this.tuneSeq },
    });
    this.callbacks.limits?.(next);
  }

  get isPaused(): boolean {
    return this.paused;
  }

  private sendControl(message: Record<string, unknown>): void {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(message));
  }

  start(): void {
    this.hud.hidden = false;
    window.addEventListener("keydown", this.onKeyDown, { capture: true });
    window.addEventListener("keyup", this.onKeyUp, { capture: true });
    window.addEventListener("blur", this.releaseAll);
    document.addEventListener("visibilitychange", this.releaseAll);
    this.connect();
    this.heartbeat = window.setInterval(() => this.send(), 100);
    // Posed in the render loop itself (not a second animation loop, which
    // ran after the render: each drawn frame showed the previous pose, and
    // the order could flip, so motion stuttered).
    this.scene.beforeRender = this.pose;
  }

  stop(): void {
    this.closed = true;
    window.removeEventListener("keydown", this.onKeyDown, { capture: true });
    window.removeEventListener("keyup", this.onKeyUp, { capture: true });
    window.removeEventListener("blur", this.releaseAll);
    document.removeEventListener("visibilitychange", this.releaseAll);
    window.clearInterval(this.heartbeat);
    if (this.scene.beforeRender === this.pose) this.scene.beforeRender = null;
    this.socket?.close();
  }

  /** Put the car at MuJoCo world `x, y` (m) facing `yaw` (rad); the sim resets it there. */
  place(x: number, y: number, yaw: number, agent?: number): void {
    if (this.socket?.readyState === WebSocket.OPEN) {
      const place = agent === undefined ? { x, y, yaw } : { x, y, yaw, agent };
      this.socket.send(JSON.stringify({ place }));
    }
  }

  /** Races: follow car `index` (its depth image comes from the sim). */
  follow(index: number): void {
    this.sendControl({ focus: index });
  }

  /** Hold the car still for placing (true), or let streamed poses move it again. */
  setPlacing(placing: boolean): void {
    this.placing = placing;
    if (placing) this.releaseAll();
  }

  command(command: LiveCommand): void {
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ command }));
    }
  }

  private connect(): void {
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${protocol}//${location.host}/api/live/drive`);
    this.socket = socket;
    this.callbacks.status("Connecting to live sim", "");
    socket.addEventListener("open", () => {
      this.tuneSeq = 0; // a new connection: the sim's echo starts over
      this.callbacks.status("Live · keyboard teleop", "ready");
      this.send();
    });
    let lastRecording: string | null = null;
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(String(event.data)) as FrameMessage | LiveEvent;
      if ("event" in message) {
        this.callbacks.event(message);
        return;
      }
      if (this.staleRun(message.session)) return;
      const { depth, ...frame } = message.frame;
      message.frame = frame;
      if (typeof depth === "string") this.callbacks.depth?.(decodeDepth(depth));
      this.playout.push(message.frame, message.index, message.segment);
      this.scene.pushLiveTrail(message.frame, message.segment);
      this.scene.update(message.frame, 0, true);
      this.callbacks.frame(message.frame, message.index);
      if (message.rate !== undefined) {
        // The sim's own state wins (another tab, or the command line).
        this.rate = message.rate;
        // Play at the pace the sim actually achieves, not the one asked for:
        // asked 8x but managing 3x, playing at 8x would keep running into the
        // newest frame, stopping, and lurching on (a to-and-fro judder).
        const achieved = message.achieved ?? 0;
        const requested = message.rate === "max" ? Infinity : message.rate;
        // Within 8% of the asked-for speed, play at exactly that speed: the
        // measured rate wobbles a little from second to second, and following
        // it would wobble the car's motion too.
        const steady = Number.isFinite(requested) && Math.abs(achieved / requested - 1) < 0.08;
        this.playout.setRate(steady ? requested : achieved > 0.05 ? achieved : requested);
        this.paused = message.paused === true;
        this.callbacks.playback?.(message.rate, this.paused, message.achieved ?? 0);
      }
      if (message.limits) this.receiveLimits(message.limits, message.tune_ack);
      const recording = `${message.recording}/${message.waypoints}`;
      if (recording !== lastRecording) {
        lastRecording = recording;
        this.callbacks.recording(message.recording, message.waypoints);
      }
    });
    socket.addEventListener("close", () => {
      if (this.closed) return;
      this.callbacks.status("Live sim disconnected · retrying", "error");
      window.setTimeout(() => this.connect(), 1000);
    });
  }

  /**
   * True (and reloading onto the new run) when the frames come from a
   * different run than the page shows: the sim was restarted while this tab
   * stayed open. Its map, car, and frame numbering all start over, so the
   * page must load the new run rather than wait for the old frame count.
   */
  private staleRun(session: string | undefined): boolean {
    const shown = new URLSearchParams(location.search).get("run");
    if (!session || !shown || session === shown) return false;
    if (!this.closed) {
      this.stop();
      const url = new URL(location.href);
      url.searchParams.set("run", session);
      location.replace(url.toString());
    }
    return true;
  }

  private readonly pose = (now: number): void => {
    const frame = this.playout.sample(now);
    if (frame && !this.placing) this.scene.showInterpolated(frame);
  };

  private send(restart = false): void {
    if (this.socket?.readyState !== WebSocket.OPEN) return;
    const keys: Record<string, boolean> = {};
    for (const control of CONTROLS) keys[control] = false;
    for (const code of this.held) {
      const control = LIVE_KEYS[code];
      if (control) keys[control] = true;
    }
    this.socket.send(JSON.stringify({ keys, restart }));
    this.hud.querySelectorAll<HTMLElement>("[data-control]").forEach((element) => {
      element.classList.toggle("active", keys[element.dataset.control ?? ""] === true);
    });
  }

  private typing(): boolean {
    const active = document.activeElement;
    return (active instanceof HTMLInputElement && active.type !== "range"
      && active.type !== "checkbox")
      || active instanceof HTMLTextAreaElement;
  }

  private readonly onKeyDown = (event: KeyboardEvent): void => {
    if (this.typing() || event.ctrlKey || event.metaKey || event.altKey || this.placing) return;
    if (this.mode === "policy") {
      // The policy drives: Space pauses or resumes, R restarts.
      if (event.code === "Space" && !event.repeat) {
        event.preventDefault();
        event.stopPropagation();
        this.setPaused(!this.paused);
        this.callbacks.playback?.(this.rate, this.paused, 0);
        return;
      }
      if (event.code === "KeyR" && !event.repeat) {
        event.preventDefault();
        event.stopPropagation();
        this.send(true);
      }
      return;
    }
    if (event.code === "KeyR" && !event.repeat) {
      event.preventDefault();
      event.stopPropagation();
      this.send(true);
      return;
    }
    const tune = TUNE_KEYS[event.code];
    if (tune) {
      // Held, it keeps stepping (key repeat), like holding a button.
      event.preventDefault();
      event.stopPropagation();
      this.adjust(tune[0], tune[1]);
      return;
    }
    if (!(event.code in LIVE_KEYS)) return;
    // Keep driving keys away from replay shortcuts, focused buttons and dropdowns.
    event.preventDefault();
    event.stopPropagation();
    if (!this.held.has(event.code)) {
      this.held.add(event.code);
      this.send();
    }
  };

  private readonly onKeyUp = (event: KeyboardEvent): void => {
    if (!(event.code in LIVE_KEYS)) return;
    event.preventDefault();
    event.stopPropagation();
    if (this.held.delete(event.code)) this.send();
  };

  /** Losing focus would miss key releases; let go of everything instead. */
  private readonly releaseAll = (): void => {
    if (this.held.size === 0) return;
    this.held.clear();
    this.send();
  };
}
