import { describe, expect, it } from "vitest";

import {
  buildProfile,
  heightAt,
  lookahead,
  lookaheadDistance,
  nearestDistance,
} from "../src/elevation";

// A 40 m square loop: flat, a 10 m climb of 2 m, flat, a 10 m drop of 2 m.
const square = [
  [0, 0, 0], [10, 0, 0], [10, 10, 2], [0, 10, 2],
];

describe("elevation profile", () => {
  it("measures the closed loop and interpolates heights with wrap-around", () => {
    const profile = buildProfile(square);
    if (!profile) throw new Error("profile missing");
    expect(profile.s[0]).toBe(0);
    expect(profile.length).toBeCloseTo(10 + Math.hypot(10, 2) * 2 + 10, 5);
    expect(heightAt(profile, 5)).toBeCloseTo(0);
    expect(heightAt(profile, 10 + Math.hypot(10, 2) / 2)).toBeCloseTo(1);
    // Wraps: one lap further gives the same height.
    expect(heightAt(profile, 5 + profile.length)).toBeCloseTo(0);
    expect(buildProfile([[0, 0, 0]])).toBeNull();
  });

  it("summarises the climb and drop ahead", () => {
    const profile = buildProfile(square);
    if (!profile) throw new Error("profile missing");
    const ahead = lookahead(profile, 0, profile.length);
    expect(ahead.climb).toBeCloseTo(2, 3);
    expect(ahead.drop).toBeCloseTo(2, 3);
    expect(Math.abs(ahead.maxGrade)).toBeCloseTo(2 / Math.hypot(10, 2), 2);
    expect(lookaheadDistance(profile)).toBeGreaterThanOrEqual(5);
    expect(nearestDistance(profile, 9.5, 9.0)).toBeCloseTo(10 + Math.hypot(10, 2));
  });
});
