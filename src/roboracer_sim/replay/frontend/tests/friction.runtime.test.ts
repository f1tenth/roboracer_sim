import { describe, expect, it } from "vitest";

import { frictionColour, zoneAt, zoneFromCorners } from "../src/friction";

describe("friction zones", () => {
  it("orders a dragged rectangle's corners, whichever way it was dragged", () => {
    expect(zoneFromCorners([4, -1], [1, 2], 0.3)).toEqual({ x0: 1, y0: -1, x1: 4, y1: 2, friction: 0.3 });
  });

  it("finds the topmost zone under a point", () => {
    const zones = [
      { x0: 0, y0: 0, x1: 4, y1: 4, friction: 0.3 },
      { x0: 1, y0: 1, x1: 2, y1: 2, friction: 1.4 },
    ];
    expect(zoneAt(zones, 1.5, 1.5)).toBe(1); // drawn last, so on top (as the server paints)
    expect(zoneAt(zones, 3, 3)).toBe(0);
    expect(zoneAt(zones, 5, 5)).toBe(-1);
  });

  it("colours grip like the map's surface palette: low blue, high red", () => {
    // The server's friction_colour gives the same values (tracks/friction_zones.py).
    expect(frictionColour(0.1)).toEqual([60, 140, 255]);
    expect(frictionColour(1.5)).toEqual([255, 120, 60]);
    expect(frictionColour(0.3)).toEqual([64, 174, 231]);
    const [lowRed, , lowBlue] = frictionColour(0.2);
    const [highRed, , highBlue] = frictionColour(1.3);
    expect(lowBlue).toBeGreaterThan(lowRed);
    expect(highRed).toBeGreaterThan(highBlue);
  });
});
