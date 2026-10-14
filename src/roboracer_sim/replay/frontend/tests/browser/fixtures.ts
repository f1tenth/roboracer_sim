import { expect, type Page, type Route } from "@playwright/test";
import { Buffer } from "node:buffer";

const FRAME_COUNT = 6;
const TIMESTEP = 0.1;

interface FixtureRun {
  runID: string;
  track: string;
  createdAt: string;
  terminationReason: string;
  speedOffset: number;
  rewardOffset: number;
  completedLaps: number;
}

const runs: FixtureRun[] = [
  {
    runID: "newest-run",
    track: "flat_debug",
    createdAt: "2026-08-24T12:00:00Z",
    terminationReason: "time_limit",
    speedOffset: 10,
    rewardOffset: 0.25,
    completedLaps: 1,
  },
  {
    runID: "historic-run",
    track: "offroad_3d",
    createdAt: "2026-08-23T12:00:00Z",
    terminationReason: "collision",
    speedOffset: 20,
    rewardOffset: -1.5,
    completedLaps: 0,
  },
];

function discovery(run: FixtureRun) {
  return {
    run_id: run.runID,
    created_at: run.createdAt,
    track: run.track,
    track_version: "1",
    frame_count: FRAME_COUNT,
    duration_seconds: (FRAME_COUNT - 1) * TIMESTEP,
    return: run.rewardOffset * FRAME_COUNT + 15,
    completed_laps: run.completedLaps,
    best_lap_time: run.completedLaps ? 4.75 : null,
    termination_reason: run.terminationReason,
  };
}

function manifest(run: FixtureRun) {
  const hasDepth = run.runID === "newest-run";
  return {
    schema_version: 1,
    run_id: run.runID,
    status: "complete",
    created_at: run.createdAt,
    track: { id: run.track, version: "1", hash: `${run.track}-fixture-hash` },
    timestep: TIMESTEP,
    frame_count: FRAME_COUNT,
    chunk_size: FRAME_COUNT,
    fields: hasDepth ? { depth: { dtype: "<f2", shape: [4, 6] } } : {},
    chunks: [
      {
        index: 0,
        file: "chunks/frames-000000.npz",
        start: 0,
        count: FRAME_COUNT,
        bytes: 100,
        sha256: "fixture",
      },
    ],
    assets: [],
    config: {
      surface_names: ["asphalt", "dirt"],
      reward_component_names: ["progress", "tracking", "safety"],
      ...(hasDepth ? {
        sensor_observation: {
          field: "depth", stored_representation: "policy_normalized_linear",
          policy_frame_stack: 2,
          source_depth_min: 0.1, source_depth_max: 4,
        },
      } : {}),
      environment: {
        observation: {
          camera: "terrain_depth", mode: "depth", width: 6, height: 4,
          depth_min: 0.1, depth_max: 4,
        },
      },
      viewer: {
        reference_line: [
          [0, 0, 0], [4, 0, 0], [4, 4, 0.2], [0, 4, 0.1],
        ],
        checkpoints: [[2, 0, 0], [4, 2, 0.1], [2, 4, 0.2]],
      },
    },
    policy: { name: "browser-fixture" },
    seed: 7,
  };
}

function summary(run: FixtureRun) {
  return {
    run_id: run.runID,
    return: run.rewardOffset * FRAME_COUNT + 15,
    distance: 25,
    completed_laps: run.completedLaps,
    duration_seconds: (FRAME_COUNT - 1) * TIMESTEP,
    termination_reason: run.terminationReason,
    current_lap_time: run.completedLaps ? 0.25 : 5,
    last_lap_time: run.completedLaps ? 5 : null,
    best_lap_time: run.completedLaps ? 4.75 : null,
    collisions: run.terminationReason === "collision" ? 1 : 0,
    offroad_frames: run.runID === "historic-run" ? 2 : 1,
    rollovers: 0,
  };
}

function frameValues(run: FixtureRun) {
  const indexes = Array.from({ length: FRAME_COUNT }, (_, index) => index);
  return {
    position: indexes.map((index) => [index, index * 0.2, 0.1 + index * 0.02]),
    orientation: indexes.map(() => [1, 0, 0, 0]),
    linear_velocity: indexes.map((index) => [run.speedOffset + index, 0, 0]),
    action: indexes.map((index) => [index / 10, 0.5 + index / 20]),
    reward: indexes.map((index) => run.rewardOffset + index),
    reward_components: indexes.map((index) => [index, -0.1 * index, index === 5 ? -2 : 0]),
    progress: indexes.map((index) => index / (FRAME_COUNT - 1)),
    lap_count: indexes.map((index) => run.completedLaps && index === 5 ? 1 : 0),
    current_lap_time: indexes.map((index) => index),
    last_lap_time: indexes.map((index) => index === 5 && run.completedLaps ? 5 : null),
    best_lap_time: indexes.map((index) => index === 5 && run.completedLaps ? 4.75 : null),
    lateral_error: indexes.map((index) => index * 0.1),
    heading_error: indexes.map((index) => index * 0.01),
    slip: indexes.map((index) => index * 0.02),
    surface_id: indexes.map((index) => index >= 4 ? 1 : 0),
    collision: indexes.map((index) => run.terminationReason === "collision" && index === 5 ? 1 : 0),
    rollover: indexes.map(() => 0),
    offroad: indexes.map((index) => index === 4 ? 1 : 0),
  };
}

function chunk(run: FixtureRun) {
  return {
    run_id: run.runID,
    index: 0,
    start: 0,
    count: FRAME_COUNT,
    fields: frameValues(run),
  };
}

function depthChunk(): Buffer {
  const frameSize = 6 * 4;
  const values = Float32Array.from(Array.from(
    { length: FRAME_COUNT * frameSize },
    (_, index) => Math.min(1, Math.floor(index / frameSize) * 0.12 + index % frameSize / frameSize),
  ));
  return Buffer.from(values.buffer);
}

function findRun(runID: string): FixtureRun | undefined {
  return runs.find((run) => run.runID === runID);
}

async function fulfillAPI(route: Route): Promise<void> {
  const url = new URL(route.request().url());
  const segments = url.pathname.split("/").filter(Boolean);
  if (segments[0] !== "api" || segments[1] !== "runs") {
    await route.fallback();
    return;
  }
  if (segments.length === 2) {
    await route.fulfill({
      json: { runs: runs.map(discovery), total: runs.length, offset: 0, limit: 1000 },
    });
    return;
  }
  const run = findRun(decodeURIComponent(segments[2] ?? ""));
  if (!run) {
    await route.fulfill({ status: 404, json: { detail: "unknown fixture run" } });
    return;
  }
  if (segments[3] === "manifest") {
    await route.fulfill({ json: manifest(run) });
    return;
  }
  if (segments[3] === "summary") {
    await route.fulfill({ json: summary(run) });
    return;
  }
  if (segments[3] === "chunks" && segments[4] === "0") {
    if (segments[5] === "depth" && run.runID === "newest-run") {
      await route.fulfill({
        body: depthChunk(),
        contentType: "application/octet-stream",
        headers: {
          "X-Depth-Count": String(FRAME_COUNT),
          "X-Depth-Dtype": "float32",
          "X-Depth-Width": "6",
          "X-Depth-Height": "4",
          "X-Depth-Representation": "policy-normalized-linear",
          "X-Depth-Normalization": "linear-0-1-near-to-far",
          "X-Depth-Min": "0.1",
          "X-Depth-Max": "4",
        },
      });
      return;
    }
    await route.fulfill({ json: chunk(run) });
    return;
  }
  await route.fulfill({ status: 404, json: { detail: "unknown fixture endpoint" } });
}

export async function openFixtureViewer(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  const initialTime = new Date("2026-08-24T13:00:00Z");
  await page.clock.install({ time: initialTime });
  await page.clock.pauseAt(new Date(initialTime.valueOf() + 1_000));
  await page.route("**/api/**", fulfillAPI);
  await page.goto("./");
  await expect(page.locator("#status-text")).toHaveText("Local replay");
  return errors;
}

export const fixture = {
  frameCount: FRAME_COUNT,
  timestep: TIMESTEP,
  duration: (FRAME_COUNT - 1) * TIMESTEP,
};
