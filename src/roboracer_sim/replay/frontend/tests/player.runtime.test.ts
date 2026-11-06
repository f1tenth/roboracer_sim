import { beforeEach, describe, expect, it, vi } from "vitest";

import type { ReplayAPI } from "../src/api";
import { ReplayPlayer } from "../src/player";
import type { ReplayScene } from "../src/scene";
import type { ReplayChunk, RolloutManifest, RolloutSummary } from "../src/types";

vi.mock("../src/charts", () => ({
  TelemetryCharts: class {
    ingest(): void {}
    setPlayhead(): void {}
    destroy(): void {}
  },
}));

const manifest: RolloutManifest = {
  schema_version: 1,
  run_id: "runtime-run",
  status: "complete",
  created_at: "2026-01-01T00:00:00Z",
  track: { id: "flat_debug", version: "1", hash: "hash" },
  timestep: 0.1,
  frame_count: 3,
  chunk_size: 3,
  fields: { position: { dtype: "<f4", shape: [3] } },
  chunks: [
    { index: 0, file: "chunks/frames-000000.npz", start: 0, count: 3, bytes: 1, sha256: "x" },
  ],
  assets: [],
  config: {},
  policy: {},
  seed: 0,
};

const summary: RolloutSummary = {
  run_id: "runtime-run",
  return: 3,
  distance: 2,
  completed_laps: 0,
  duration_seconds: 0.2,
  termination_reason: "time_limit",
  current_lap_time: 0.2,
  last_lap_time: null,
  best_lap_time: null,
  collisions: 0,
  offroad_frames: 0,
  rollovers: 0,
};

const chunk: ReplayChunk = {
  run_id: "runtime-run",
  index: 0,
  start: 0,
  count: 3,
  fields: {
    position: [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
  },
};

function createPlayer(chunkResponse: Promise<ReplayChunk> = Promise.resolve(chunk)) {
  let animationCallback: FrameRequestCallback | undefined;
  vi.stubGlobal("requestAnimationFrame", vi.fn((callback: FrameRequestCallback) => {
    animationCallback = callback;
    return 1;
  }));
  vi.stubGlobal("cancelAnimationFrame", vi.fn());
  const api = {
    manifest: vi.fn().mockResolvedValue(manifest),
    summary: vi.fn().mockResolvedValue(summary),
    chunk: vi.fn().mockReturnValue(chunkResponse),
  } as unknown as ReplayAPI;
  const scene = {
    configure: vi.fn(),
    ingestChunk: vi.fn(),
    update: vi.fn(),
    showInterpolated: vi.fn(),
    render: vi.fn(),
  } as unknown as ReplayScene;
  const player = new ReplayPlayer(api, scene);
  return {
    player,
    scene,
    runAnimation(timestamp: number) {
      if (!animationCallback) throw new Error("animation callback was not scheduled");
      animationCallback(timestamp);
    },
  };
}

describe("ReplayPlayer browser runtime", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("autoplays at 1x and stops on the terminal frame", async () => {
    const { player, scene, runAnimation } = createPlayer();
    await player.load("runtime-run");
    expect(player.playing).toBe(true);
    expect(player.speed).toBe(1);
    expect(player.loop).toBe(false);
    expect(scene.update).toHaveBeenCalledWith(
      expect.objectContaining({ position: [0, 0, 0] }),
      0,
      expect.any(Boolean),
    );

    runAnimation(performance.now() + 1_000);
    await vi.waitFor(() => expect(player.currentFrame).toBe(2));
    expect(player.playing).toBe(false);
    player.dispose();
  });

  it("poses the car once per rendered frame, blended between recorded frames", async () => {
    const { player, scene, runAnimation } = createPlayer();
    await player.load("runtime-run");
    const start = performance.now() + 10;
    runAnimation(start);
    vi.mocked(scene.showInterpolated).mockClear();
    runAnimation(start + 50);
    expect(scene.showInterpolated).toHaveBeenCalledTimes(1);
    const shown = vi.mocked(scene.showInterpolated).mock.calls[0]?.[0];
    // Between frames 0 (x=0) and 1 (x=1): blended, not snapped to either.
    const x = (shown?.position as number[])[0] ?? 0;
    expect(x).toBeGreaterThan(0.4);
    expect(x).toBeLessThan(1);
    player.dispose();
  });

  it("waits for frame zero before initial autoplay begins", async () => {
    let resolveChunk: (value: ReplayChunk) => void = () => undefined;
    const pendingChunk = new Promise<ReplayChunk>((resolve) => {
      resolveChunk = resolve;
    });
    const { player, scene } = createPlayer(pendingChunk);
    const loading = player.load("runtime-run");
    await vi.waitFor(() => expect(scene.configure).toHaveBeenCalledOnce());
    expect(player.playing).toBe(false);
    expect(scene.update).not.toHaveBeenCalled();

    resolveChunk(chunk);
    await loading;
    expect(scene.update).toHaveBeenCalledWith(
      expect.objectContaining({ position: [0, 0, 0] }),
      0,
      expect.any(Boolean),
    );
    expect(player.playing).toBe(true);
    player.dispose();
  });

  it("seeks to frame zero before resuming from the end", async () => {
    const { player } = createPlayer();
    await player.load("runtime-run");
    await player.seek(2);
    player.pause();

    player.playPause();
    expect(player.playing).toBe(false);
    await vi.waitFor(() => expect(player.currentFrame).toBe(0));
    await vi.waitFor(() => expect(player.playing).toBe(true));
    player.dispose();
  });

  it("supports seek, step, speed changes, restart, and looping", async () => {
    const { player, runAnimation } = createPlayer();
    await player.load("runtime-run");
    await player.seek(1);
    expect(player.currentFrame).toBe(1);
    player.step(1);
    await vi.waitFor(() => expect(player.currentFrame).toBe(2));
    expect(player.playing).toBe(false);
    player.setSpeed(4);
    expect(player.speed).toBe(4);
    player.restart();
    await vi.waitFor(() => expect(player.currentFrame).toBe(0));
    player.setLoop(true);
    player.playPause();
    runAnimation(performance.now() + 1_000);
    await Promise.resolve();
    expect(player.loop).toBe(true);
    expect(player.playing).toBe(true);
    player.dispose();
  });
});
