import { describe, expect, it } from "vitest";

import { latestPerTrack } from "../src/runs";
import type { RunDiscovery } from "../src/types";

function run(id: string, track: string): RunDiscovery {
  return {
    run_id: id, created_at: "2026-01-01T00:00:00Z", track, track_version: "1",
    frame_count: 1, duration_seconds: 0, return: 0, completed_laps: 0,
    best_lap_time: null, termination_reason: "time_limit",
  };
}

describe("rollout list", () => {
  it("keeps the newest runs of each map", () => {
    const runs = [
      run("a1", "a"), run("b1", "b"), run("a2", "a"), run("a3", "a"), run("b2", "b"),
    ];
    expect(latestPerTrack(runs, 2).map((item) => item.run_id)).toEqual(["a1", "b1", "a2", "b2"]);
    expect(latestPerTrack(runs).length).toBe(5);
  });
});
