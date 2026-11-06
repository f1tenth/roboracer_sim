import type { FrameValue, ReplayFrame } from "./types";

export const WELCOME =
  "I am your RoboRacer Race Engineer! I will help you identify your race checkpoints during your run.";

/** Longest a single message stays on screen. */
const SHOW_MS = 5000;

function scalar(value: FrameValue | undefined): number | null {
  const first = Array.isArray(value) ? value[0] : value;
  if (typeof first === "boolean") return first ? 1 : 0;
  return typeof first === "number" && Number.isFinite(first) ? first : null;
}

function flag(value: FrameValue | undefined): boolean {
  return (scalar(value) ?? 0) > 0;
}

function seconds(value: number): string {
  return `${value.toFixed(2)} s`;
}

/**
 * Race-engineer bubble: short, animated messages on race events only (lap
 * completed, best lap, collision, rollover, off-road), each shown for at most
 * five seconds, one after another. Scrubbing or seeking stays silent.
 */
export class RaceEngineer {
  private readonly queue: string[] = [];
  private timer: number | null = null;
  private previous: ReplayFrame | null = null;
  private previousIndex = -1;
  private welcomed = false;
  /** When each flag message last played, so flickering flags do not spam. */
  private readonly lastFlag = new Map<string, number>();

  constructor(
    private readonly bubble: HTMLElement,
    private readonly showMs = SHOW_MS,
  ) {}

  /** Forget the previous frame (a new run was loaded). */
  reset(): void {
    this.previous = null;
    this.previousIndex = -1;
  }

  welcome(): void {
    if (this.welcomed) return;
    this.welcomed = true;
    this.say(WELCOME);
  }

  say(text: string): void {
    if (this.queue[this.queue.length - 1] === text) return;
    this.queue.push(text);
    if (this.timer === null) this.next();
  }

  /** Compare with the previous frame; speak only on events during playback. */
  observe(frame: ReplayFrame, frameIndex: number, playing: boolean): void {
    const before = this.previous;
    const advancing = playing && frameIndex > this.previousIndex
      && frameIndex - this.previousIndex <= 25;
    this.previous = frame;
    this.previousIndex = frameIndex;
    if (!before || !advancing) return;

    const lap = scalar(frame.lap_count) ?? 0;
    if (lap > (scalar(before.lap_count) ?? 0)) {
      const last = scalar(frame.last_lap_time);
      this.say(`Lap ${lap} completed successfully${last === null ? "" : ` · ${seconds(last)}`}.`);
      const best = scalar(frame.best_lap_time);
      const previousBest = scalar(before.best_lap_time);
      if (best !== null && (previousBest === null || best < previousBest - 1e-6) && lap > 1) {
        this.say(`New best lap: ${seconds(best)}!`);
      }
    }
    if (flag(frame.collision) && !flag(before.collision)) this.sayFlag("Seems like you collided.");
    if (flag(frame.rollover) && !flag(before.rollover)) this.sayFlag("Rollover! The car is on its side.");
    const offroad = flag(frame.offroad ?? frame.off_track);
    if (offroad && !flag(before.offroad ?? before.off_track)) this.sayFlag("Seems like you went off road.");
  }

  private sayFlag(text: string): void {
    const now = performance.now();
    if (now - (this.lastFlag.get(text) ?? -Infinity) < 10_000) return;
    this.lastFlag.set(text, now);
    this.say(text);
  }

  private next(): void {
    const text = this.queue.shift();
    if (text === undefined) {
      this.timer = null;
      this.bubble.classList.remove("visible");
      return;
    }
    this.bubble.textContent = text;
    this.bubble.hidden = false;
    // Restart the entrance animation for every message.
    this.bubble.classList.remove("visible");
    void this.bubble.offsetWidth;
    this.bubble.classList.add("visible");
    this.timer = window.setTimeout(() => this.next(), this.showMs);
  }
}
