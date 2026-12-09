import { describe, expect, it } from "vitest";

import { TUNE_KEYS, steppedLimits, type LiveLimits } from "../src/live";

const start: LiveLimits = { speed_limit: 5, speed_ceiling: 10, sensitivity: 1 };

describe("live teleop tuning", () => {
  it("steps the top speed by 0.5 m/s between 0.5 m/s and the car's ceiling", () => {
    expect(steppedLimits(start, "speed", 1).speed_limit).toBe(5.5);
    expect(steppedLimits(start, "speed", -1).speed_limit).toBe(4.5);
    expect(steppedLimits({ ...start, speed_limit: 10 }, "speed", 1).speed_limit).toBe(10);
    expect(steppedLimits({ ...start, speed_limit: 0.5 }, "speed", -1).speed_limit).toBe(0.5);
    // An off-step value (e.g. --max-speed 4.2) snaps onto the 0.5 m/s grid.
    expect(steppedLimits({ ...start, speed_limit: 4.2 }, "speed", 1).speed_limit).toBe(4.5);
  });

  it("steps steering sensitivity by 0.25× between 0.25× and 2×", () => {
    expect(steppedLimits(start, "sensitivity", 1).sensitivity).toBe(1.25);
    expect(steppedLimits({ ...start, sensitivity: 2 }, "sensitivity", 1).sensitivity).toBe(2);
    expect(steppedLimits({ ...start, sensitivity: 0.25 }, "sensitivity", -1).sensitivity).toBe(0.25);
    // Each step changes only its own limit.
    expect(steppedLimits(start, "sensitivity", 1).speed_limit).toBe(5);
  });

  it("maps − / + to top speed and [ / ] to steering sensitivity", () => {
    expect(TUNE_KEYS.Minus).toEqual(["speed", -1]);
    expect(TUNE_KEYS.Equal).toEqual(["speed", 1]);
    expect(TUNE_KEYS.NumpadAdd).toEqual(["speed", 1]);
    expect(TUNE_KEYS.BracketLeft).toEqual(["sensitivity", -1]);
    expect(TUNE_KEYS.BracketRight).toEqual(["sensitivity", 1]);
  });
});
