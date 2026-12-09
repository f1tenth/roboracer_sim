import { describe, expect, it } from "vitest";

import { agentCount, agentFields, agentsFromConfig, focusFrame } from "../src/agents";
import { interpolateFrame } from "../src/interpolate";
import type { ReplayFrame } from "../src/types";

const race = (shift: number): ReplayFrame => ({
  position: [0 + shift, 0, 0],
  orientation: [1, 0, 0, 0],
  speed: 1,
  lap_count: 0,
  agents_position: [[0 + shift, 0, 0], [5 + shift, 1, 0], [9 + shift, 2, 0]],
  agents_orientation: [[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]],
  agents_speed: [1, 2, 3],
  agents_lap_count: [0, 1, 2],
});

describe("race frames", () => {
  it("count cars and read one car's fields", () => {
    const frame = race(0);
    expect(agentCount(frame)).toBe(3);
    expect(agentCount({ position: [0, 0, 0] })).toBe(1);
    expect(agentFields(frame, 2)).toMatchObject({ position: [9, 2, 0], speed: 3, lap_count: 2 });
  });

  it("follow a car by putting its pose and telemetry in the main fields", () => {
    const frame = race(0);
    expect(focusFrame(frame, 0)).toBe(frame);
    const second = focusFrame(frame, 1);
    expect(second.position).toEqual([5, 1, 0]);
    expect(second.speed).toBe(2);
    expect(second.lap_count).toBe(1);
    expect(second.agents_position).toEqual(frame.agents_position);
    expect(focusFrame(frame, 7)).toBe(frame); // no such car
  });

  it("blend every car's pose between frames", () => {
    const mid = interpolateFrame(race(0), race(1), 0.5);
    expect(mid.agents_position).toEqual([[0.5, 0, 0], [5.5, 1, 0], [9.5, 2, 0]]);
    expect(mid.agents_orientation).toEqual(race(0).agents_orientation);
  });

  it("read the cars from a run's config", () => {
    expect(agentsFromConfig({})).toBeNull();
    const agents = agentsFromConfig({
      agents: [{ name: "a", kind: "pure_pursuit", colour: "#fff" }, { name: "b" }],
    });
    expect(agents?.map((agent) => agent.name)).toEqual(["a", "b"]);
    expect(agents?.[1]?.colour).toBe("#00d1da");
  });
});
