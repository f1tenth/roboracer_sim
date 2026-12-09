import { readFile } from "node:fs/promises";
import { resolve } from "node:path";

import { beforeEach, describe, expect, it, vi } from "vitest";

import type {
  PlayerFrameDetail,
  PlayerStateDetail,
  RolloutManifest,
  RolloutSummary,
} from "../src/types";
import { browserSafeLocale } from "../src/locale";

const mocks = vi.hoisted(() => ({
  load: vi.fn(),
  playPause: vi.fn(),
  restart: vi.fn(),
  step: vi.fn(),
  seek: vi.fn(),
  pause: vi.fn(),
  setSpeed: vi.fn(),
  setLoop: vi.fn(),
  setCameraMode: vi.fn(),
  setTrailLength: vi.fn(),
  setOverlay: vi.fn(),
  setPhotoTerrain: vi.fn(),
  player: undefined as EventTarget | undefined,
}));

describe("browser locale compatibility", () => {
  it("normalizes glibc-only locale suffixes before uPlot loads", () => {
    expect(browserSafeLocale("en-US@posix")).toBe("en-US");
    expect(browserSafeLocale("de-DE")).toBe("de-DE");
  });
});

const runManifest = (runID: string): RolloutManifest => ({
  schema_version: 1,
  run_id: runID,
  status: "complete",
  created_at: "2026-01-02T00:00:00Z",
  track: { id: runID === "newest" ? "flat_debug" : "offroad_3d", version: "1", hash: "hash" },
  timestep: 0.02,
  frame_count: 4,
  chunk_size: 4,
  fields: {},
  chunks: [],
  assets: [],
  config: { surface_names: ["asphalt", "dirt"] },
  policy: {},
  seed: 0,
});

const runSummary = (runID: string): RolloutSummary => ({
  run_id: runID,
  return: 1,
  distance: 2,
  completed_laps: 1,
  duration_seconds: 0.06,
  termination_reason: "time_limit",
  current_lap_time: 0.06,
  last_lap_time: null,
  best_lap_time: null,
  collisions: 0,
  offroad_frames: 1,
  rollovers: 0,
});

vi.mock("../src/api", () => ({
  ReplayAPI: class {
    listRuns = vi.fn().mockResolvedValue({
      runs: [
        {
          run_id: "newest", created_at: "2026-01-02T00:00:00Z", track: "flat_debug",
          track_version: "1", frame_count: 4, duration_seconds: 0.06, return: 1,
          completed_laps: 1, best_lap_time: null, termination_reason: "time_limit",
        },
        {
          run_id: "historic", created_at: "2026-01-01T00:00:00Z", track: "offroad_3d",
          track_version: "1", frame_count: 4, duration_seconds: 0.06, return: 0,
          completed_laps: 0, best_lap_time: null, termination_reason: "collision",
        },
      ],
      total: 2,
      offset: 0,
      limit: 1000,
    });
    downloadURL = (runID: string) => `/api/runs/${runID}/download`;
  },
}));

vi.mock("../src/scene", () => ({
  ReplayScene: class {
    setCameraMode = mocks.setCameraMode;
    setTrailLength = mocks.setTrailLength;
    setOverlay = mocks.setOverlay;
    setPhotoTerrain = mocks.setPhotoTerrain;
    startPathEdit = vi.fn().mockReturnValue(null);
    stopPathEdit = vi.fn();
    startErase = vi.fn().mockReturnValue(null);
    stopErase = vi.fn();
    startFriction = vi.fn().mockReturnValue(null);
    stopFriction = vi.fn();
    propHost = vi.fn(() => ({
      scene: { add: vi.fn(), remove: vi.fn() },
      camera: {},
      canvas: document.createElement("canvas"),
      renderer: {},
      controls: { enabled: true },
      terrain: () => null,
    }));
    onGroundReady: (() => void) | null = null;
    isPreview = false;
    agents: unknown[] | null = null;
    focus = 0;
    setAgents = vi.fn((agents: unknown[] | null) => {
      this.agents = agents;
    });
    setFocus = vi.fn();
    reference: number[][] | null = null;
    onReferenceDoubleClick: (() => void) | null = null;
    onReferenceLine: ((points: number[][] | null) => void) | null = null;
    dispose = vi.fn();
  },
}));

vi.mock("../src/player", () => ({
  ReplayPlayer: class extends EventTarget {
    manifest: RolloutManifest | null = null;
    playing = true;
    speed = 1;
    loop = false;
    constructor() {
      super();
      mocks.player = this;
    }
    async load(runID: string): Promise<void> {
      mocks.load(runID);
      this.manifest = runManifest(runID);
      const summary = runSummary(runID);
      this.dispatchEvent(new CustomEvent("loaded", { detail: { manifest: this.manifest, summary } }));
      const detail: PlayerFrameDetail = {
        frame: {
          linear_velocity: [2, 0, 0], action: [0.1, 0.8], reward: 1.25,
          progress: 0.5, lap_count: 1, current_lap_time: 0.04,
          last_lap_time: 10, best_lap_time: 9.5, lateral_error: 0.1,
          heading_error: 0.02, slip: 0.03, surface_id: 1,
          collision: true, offroad: true,
        },
        frameIndex: 2,
        time: 0.04,
      };
      this.dispatchEvent(new CustomEvent("frame", { detail }));
      this.dispatchEvent(new CustomEvent("state", {
        detail: { playing: true, speed: 1, loop: false } satisfies PlayerStateDetail,
      }));
    }
    playPause = mocks.playPause;
    restart = mocks.restart;
    step = mocks.step;
    seek = mocks.seek.mockResolvedValue(undefined);
    pause = mocks.pause;
    setSpeed = mocks.setSpeed;
    setLoop = mocks.setLoop;
    fail = vi.fn();
    dispose = vi.fn();
  },
}));

async function loadApplication(): Promise<void> {
  const html = await readFile(resolve(process.cwd(), "index.html"), "utf8");
  const body = html.match(/<body>([\s\S]*)<\/body>/)?.[1] ?? "";
  document.body.innerHTML = body.replace(/<script[\s\S]*?<\/script>/g, "");
  history.replaceState(null, "", "/");
  await import("../src/app");
  await vi.waitFor(() => expect(mocks.load).toHaveBeenCalledWith("newest"));
}

describe("replay application DOM runtime", () => {
  beforeEach(() => {
    vi.resetModules();
    vi.clearAllMocks();
    mocks.player = undefined;
  });

  it("selects newest and historical runs and synchronizes telemetry", async () => {
    await loadApplication();
    expect(document.querySelector("#playback-state")?.textContent).toContain("PLAYING · 1×");
    expect(document.querySelector("#metric-speed")?.textContent).toBe("2.00");
    expect(document.querySelector("#metric-last-lap")?.textContent).toBe("00:10.00");
    expect(document.querySelector("#surface-badge")?.textContent).toBe("DIRT");
    expect(document.querySelector("#event-collision")?.classList.contains("active")).toBe(true);
    expect(document.querySelector("#event-offroad")?.classList.contains("active")).toBe(true);
    expect(document.querySelectorAll(".chart")).toHaveLength(3);

    // The list opens on the newest run's map rather than every map's history.
    const filter = document.querySelector<HTMLSelectElement>("#track-filter");
    const select = document.querySelector<HTMLSelectElement>("#rollout-select");
    if (!filter || !select) throw new Error("missing run picker");
    expect(filter.value).toBe("flat_debug");
    expect([...filter.options].map((item) => item.textContent)).toEqual([
      "All maps (2)",
      "flat_debug (1)",
      "offroad_3d (1)",
    ]);
    expect([...select.options].map((item) => item.value)).toEqual(["newest"]);
    expect(select.querySelector("optgroup")?.label).toMatch(/^Current build/);

    filter.value = "offroad_3d";
    filter.dispatchEvent(new Event("change"));
    await vi.waitFor(() => expect(mocks.load).toHaveBeenLastCalledWith("historic"));
    filter.value = "";
    filter.dispatchEvent(new Event("change"));
    expect([...select.querySelectorAll("optgroup")].map((group) => group.label)).toEqual([
      "flat_debug · 1 run",
      "offroad_3d · 1 run",
    ]);
    select.value = "historic";
    select.dispatchEvent(new Event("change"));
    await vi.waitFor(() => expect(mocks.load).toHaveBeenLastCalledWith("historic"));
  });

  it("wires transport, camera, trail, and overlay controls", async () => {
    await loadApplication();
    document.querySelector<HTMLButtonElement>("#play-toggle")?.click();
    document.querySelector<HTMLButtonElement>("#restart")?.click();
    document.querySelector<HTMLButtonElement>("#step-forward")?.click();
    expect(mocks.playPause).toHaveBeenCalledOnce();
    expect(mocks.restart).toHaveBeenCalledOnce();
    expect(mocks.step).toHaveBeenCalledWith(1);

    const timeline = document.querySelector<HTMLInputElement>("#timeline");
    if (!timeline) throw new Error("missing timeline");
    timeline.value = "2";
    timeline.dispatchEvent(new Event("input"));
    expect(mocks.pause).toHaveBeenCalled();
    expect(mocks.seek).toHaveBeenCalledWith(2, { setClock: true });

    const speed = document.querySelector<HTMLSelectElement>("#playback-speed");
    if (!speed) throw new Error("missing speed control");
    speed.value = "4";
    speed.dispatchEvent(new Event("change"));
    expect(mocks.setSpeed).toHaveBeenCalledWith(4);

    const loop = document.querySelector<HTMLInputElement>("#loop-toggle");
    if (!loop) throw new Error("missing loop control");
    loop.checked = true;
    loop.dispatchEvent(new Event("change"));
    expect(mocks.setLoop).toHaveBeenCalledWith(true);

    const camera = document.querySelector<HTMLSelectElement>("#camera-mode");
    if (!camera) throw new Error("missing camera control");
    camera.value = "top";
    camera.dispatchEvent(new Event("change"));
    expect(mocks.setCameraMode).toHaveBeenCalledWith("top");

    const trail = document.querySelector<HTMLInputElement>("#trail-length");
    if (!trail) throw new Error("missing trail control");
    trail.value = "80";
    trail.dispatchEvent(new Event("input"));
    expect(mocks.setTrailLength).toHaveBeenCalledWith(80);

    const reference = document.querySelector<HTMLInputElement>("#toggle-reference");
    if (!reference) throw new Error("missing overlay control");
    reference.checked = false;
    reference.dispatchEvent(new Event("change"));
    expect(mocks.setOverlay).toHaveBeenCalledWith("reference", false);

    // Photo terrain is on by default and its choice is remembered.
    const photo = document.querySelector<HTMLInputElement>("#toggle-photo");
    if (!photo) throw new Error("missing photo terrain switch");
    expect(photo.checked).toBe(true);
    expect(mocks.setPhotoTerrain).toHaveBeenCalledWith(true);
    photo.checked = false;
    photo.dispatchEvent(new Event("change"));
    expect(mocks.setPhotoTerrain).toHaveBeenLastCalledWith(false);
    expect(localStorage.getItem("roboracer.photoTerrain")).toBe("off");
    localStorage.removeItem("roboracer.photoTerrain");
  });
});
