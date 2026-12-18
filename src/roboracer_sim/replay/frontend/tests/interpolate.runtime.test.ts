import { describe, expect, it } from "vitest";

import {
  MAX_WHEEL_STEP,
  TREAD_REPEAT_RAD,
  WheelSpinSmoother,
  interpolateFrame,
  slerpWxyz,
} from "../src/interpolate";

describe("smooth playback", () => {
  it("blends positions, joints, and orientation between frames", () => {
    const yaw = (angle: number) => [Math.cos(angle / 2), 0, 0, Math.sin(angle / 2)];
    const frame = interpolateFrame(
      { position: [0, 0, 0], orientation: yaw(0), steering_angles: [0, 0], lap_count: 1 },
      { position: [2, 4, 0], orientation: yaw(Math.PI / 2), steering_angles: [0.2, 0.4], lap_count: 2 },
      0.25,
    );
    expect(frame.position).toEqual([0.5, 1, 0]);
    expect(frame.steering_angles).toEqual([0.05, 0.1]);
    const q = frame.orientation as number[];
    expect(2 * Math.atan2(q[3]!, q[0]!)).toBeCloseTo(Math.PI / 8, 6);
    expect(frame.lap_count).toBe(1); // non-continuous fields come from the earlier frame
  });

  it("takes the short way round for quaternions", () => {
    const q = slerpWxyz([1, 0, 0, 0], [-1, 0, 0, 0], 0.5);
    expect(Math.abs(q[0]!)).toBeCloseTo(1, 6);
  });

  it("caps visible wheel spin per rendered frame without reversing", () => {
    const smoother = new WheelSpinSmoother(0.35);
    expect(smoother.next([0], true)).toEqual([0]);
    // A 2.4 rad jump (4x playback) shows as a steady 0.35 rad forward step.
    expect(smoother.next([2.4], true)[0]).toBeCloseTo(0.35);
    expect(smoother.next([4.8], true)[0]).toBeCloseTo(0.7);
    // Small motions pass through unchanged; exact poses when not smoothing.
    expect(smoother.next([4.9], true)[0]).toBeCloseTo(0.8);
    expect(smoother.next([5.5], false)).toEqual([5.5]);
  });

  it("defaults to a spin step that cannot freeze the tread", () => {
    // At or near one tread repeat per frame the lugs line up and the tyre looks still.
    expect(MAX_WHEEL_STEP).toBeLessThan(TREAD_REPEAT_RAD / 2);
    const smoother = new WheelSpinSmoother();
    smoother.next([0], true);
    expect(smoother.next([3], true)[0]).toBeCloseTo(MAX_WHEEL_STEP);
  });
});
