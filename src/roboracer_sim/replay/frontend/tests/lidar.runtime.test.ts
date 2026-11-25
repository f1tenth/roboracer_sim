import { describe, expect, it } from "vitest";

import { beamAngle, lidarLayout, scanPoints } from "../src/lidar";

const config = {
  lidar: { num_beams: 5, angle_min: -Math.PI / 2, angle_increment: Math.PI / 4, max_range: 30, preset: "f1tenth" },
};

describe("lidar view", () => {
  it("reads the beam layout from the run manifest, or none", () => {
    const layout = lidarLayout(config);
    expect(layout).toEqual({ numBeams: 5, angleMin: -Math.PI / 2, angleIncrement: Math.PI / 4, maxRange: 30, preset: "f1tenth" });
    expect(lidarLayout({})).toBeNull();
    expect(lidarLayout({ lidar: { num_beams: "x" } })).toBeNull();
    expect(beamAngle(layout!, 2)).toBeCloseTo(0); // the middle beam looks straight ahead
  });

  it("places returns around the scanner's pose and drops beams that hit nothing", () => {
    const layout = lidarLayout(config)!;
    // Scanner at (1, 2), height 0.15, facing +y: beam 2 looks along +y.
    const frame = { lidar_scan: [1, 2, 3, 30, 0.5], lidar_pose: [1, 2, Math.PI / 2, 0.15] };
    const points = scanPoints(frame, layout);
    expect(points).toHaveLength(4); // the 30 m beam (max range) is no return
    const [right, , ahead] = points;
    expect(right?.[0]).toBeCloseTo(2); // beam 0 is -90 degrees: to the scanner's right, +x
    expect(right?.[1]).toBeCloseTo(2);
    expect(ahead?.[0]).toBeCloseTo(1);
    expect(ahead?.[1]).toBeCloseTo(5); // 3 m straight ahead
    expect(ahead?.[2]).toBeCloseTo(0.15);
    expect(scanPoints({}, layout)).toEqual([]);
  });
});
