import { ChunkCache, ReplayAPI } from "./api";
import { TelemetryCharts } from "./charts";
import { interpolateFrame } from "./interpolate";
import type { ReplayScene } from "./scene";
import type {
  PlayerFrameDetail,
  PlayerStateDetail,
  ReplayFrame,
  RolloutManifest,
  RolloutSummary,
} from "./types";

interface SeekOptions {
  setClock?: boolean;
}

export class ReplayPlayer extends EventTarget {
  manifest: RolloutManifest | null = null;
  summary: RolloutSummary | null = null;
  currentFrame = 0;
  playbackTime = 0;
  speed = 1;
  playing = false;
  loop = false;

  private cache: ChunkCache | null = null;
  private charts: TelemetryCharts | null = null;
  private lastTick = performance.now();
  private seekGeneration = 0;
  private loadGeneration = 0;
  private resumeGeneration = 0;
  private resumeAtStartPending = false;
  private animation: number;

  constructor(
    private readonly api: ReplayAPI,
    private readonly scene: ReplayScene,
  ) {
    super();
    this.animation = requestAnimationFrame((time) => this.tick(time));
  }

  get duration(): number {
    return this.manifest
      ? Math.max(0, this.manifest.frame_count - 1) * this.manifest.timestep
      : 0;
  }

  async load(runID: string): Promise<void> {
    const generation = ++this.loadGeneration;
    this.resumeGeneration += 1;
    this.resumeAtStartPending = false;
    this.seekGeneration += 1;
    this.cache?.dispose();
    this.charts?.destroy();
    this.cache = null;
    this.manifest = null;
    this.playing = false;
    const [manifest, summary] = await Promise.all([
      this.api.manifest(runID),
      this.api.summary(runID),
    ]);
    if (generation !== this.loadGeneration) return;
    this.manifest = manifest;
    this.summary = summary;
    this.scene.configure(manifest, this.api);
    this.charts = new TelemetryCharts(manifest);
    this.cache = new ChunkCache(this.api, runID, manifest, (chunk) => {
      this.scene.ingestChunk(chunk);
      this.charts?.ingest(chunk);
    });
    this.currentFrame = 0;
    this.playbackTime = 0;
    this.speed = 1;
    this.loop = false;
    this.dispatchEvent(new CustomEvent("loaded", { detail: { manifest, summary } }));
    const initialSeekGeneration = this.seekGeneration + 1;
    await this.seek(0, { setClock: true });
    if (
      generation !== this.loadGeneration
      || initialSeekGeneration !== this.seekGeneration
    ) return;
    this.playing = manifest.frame_count > 1;
    this.lastTick = performance.now();
    this.dispatchState();
  }

  private tick(now: number): void {
    const deltaSeconds = Math.min(0.25, Math.max(0, (now - this.lastTick) / 1000));
    this.lastTick = now;
    if (this.manifest && this.playing && this.duration > 0) {
      this.playbackTime += deltaSeconds * this.speed;
      if (this.playbackTime >= this.duration) {
        if (this.loop) {
          this.playbackTime %= this.duration;
        } else {
          this.playbackTime = this.duration;
          this.playing = false;
          this.dispatchState();
        }
      }
      const exact = this.playbackTime / this.manifest.timestep;
      const desired = Math.min(this.manifest.frame_count - 1, Math.floor(exact + 1e-8));
      if (desired !== this.currentFrame) {
        void this.seek(desired, { setClock: false }).catch((error: unknown) => this.fail(error));
      }
      // Blend between the recorded frames around the clock, so motion stays
      // smooth at any playback speed instead of snapping frame to frame.
      const before = this.cache?.peek(desired);
      const after = this.cache?.peek(Math.min(this.manifest.frame_count - 1, desired + 1));
      if (this.playing && before) {
        this.scene.showInterpolated(
          after ? interpolateFrame(before, after, exact - desired) : before,
        );
      }
    }
    this.scene.render(now);
    this.animation = requestAnimationFrame((time) => this.tick(time));
  }

  /** Live play: add a streamed frame to the side-panel charts. */
  chartLive(time: number, frame: ReplayFrame, key?: unknown): void {
    this.charts?.pushLive(time, frame, key);
  }

  async seek(frameIndex: number, { setClock = true }: SeekOptions = {}): Promise<void> {
    if (!this.manifest || !this.cache) return;
    const bounded = Math.max(
      0,
      Math.min(this.manifest.frame_count - 1, Math.round(frameIndex)),
    );
    const generation = ++this.seekGeneration;
    const frame = await this.cache.frame(bounded);
    if (generation !== this.seekGeneration) return;
    this.currentFrame = bounded;
    if (setClock) this.playbackTime = bounded * this.manifest.timestep;
    this.scene.update(frame, bounded, this.playing);
    const time = bounded * this.manifest.timestep;
    this.charts?.setPlayhead(time);
    const detail: PlayerFrameDetail = { frame, frameIndex: bounded, time };
    this.dispatchEvent(new CustomEvent("frame", { detail }));
  }

  playPause(): void {
    if (!this.manifest) return;
    if (this.resumeAtStartPending) {
      this.resumeAtStartPending = false;
      this.resumeGeneration += 1;
      this.dispatchState();
      return;
    }
    if (this.playing) {
      this.playing = false;
      this.resumeGeneration += 1;
      this.dispatchState();
      return;
    }
    if (this.currentFrame >= this.manifest.frame_count - 1) {
      const loadGeneration = this.loadGeneration;
      const resumeGeneration = ++this.resumeGeneration;
      const restartSeekGeneration = this.seekGeneration + 1;
      this.resumeAtStartPending = true;
      void this.seek(0, { setClock: true })
        .then(() => {
          if (
            this.resumeAtStartPending
            && loadGeneration === this.loadGeneration
            && resumeGeneration === this.resumeGeneration
            && restartSeekGeneration === this.seekGeneration
            && this.currentFrame === 0
          ) {
            this.resumeAtStartPending = false;
            this.playing = true;
            this.lastTick = performance.now();
            this.dispatchState();
          }
        })
        .catch((error: unknown) => {
          this.resumeAtStartPending = false;
          this.fail(error);
        });
      this.dispatchState();
      return;
    }
    this.playing = true;
    this.lastTick = performance.now();
    this.dispatchState();
  }

  pause(): void {
    if (!this.playing && !this.resumeAtStartPending) return;
    this.resumeAtStartPending = false;
    this.resumeGeneration += 1;
    this.playing = false;
    this.dispatchState();
  }

  restart(): void {
    this.resumeAtStartPending = false;
    this.resumeGeneration += 1;
    this.playing = false;
    void this.seek(0, { setClock: true }).catch((error: unknown) => this.fail(error));
    this.dispatchState();
  }

  step(delta: number): void {
    this.pause();
    void this.seek(this.currentFrame + delta, { setClock: true })
      .catch((error: unknown) => this.fail(error));
  }

  setSpeed(speed: number): void {
    if (![0.25, 0.5, 1, 2, 4].includes(speed)) return;
    this.speed = speed;
    this.dispatchState();
  }

  setLoop(enabled: boolean): void {
    this.loop = enabled;
    this.dispatchState();
  }

  private dispatchState(): void {
    const detail: PlayerStateDetail = {
      playing: this.playing,
      speed: this.speed,
      loop: this.loop,
    };
    this.dispatchEvent(new CustomEvent("state", { detail }));
  }

  fail(error: unknown): void {
    if (error instanceof DOMException && error.name === "AbortError") return;
    this.dispatchEvent(new CustomEvent("error", { detail: error }));
  }

  dispose(): void {
    cancelAnimationFrame(this.animation);
    this.cache?.dispose();
    this.charts?.destroy();
  }
}
