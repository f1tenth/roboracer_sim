import { describe, expect, it } from "vitest";

import { FramePlayout, decodeDepth } from "../src/live";

const frame = (x: number) => ({ position: [x, 0, 0], orientation: [1, 0, 0, 0] });
const x = (sampled: ReturnType<FramePlayout["sample"]>): number =>
  (sampled?.position as number[] | undefined)?.[0] ?? Number.NaN;

describe("live frame playout", () => {
  it("moves steadily on the simulation clock despite bursty arrival", () => {
    const playout = new FramePlayout(0.02);
    // Frames 0..9 arrive in two bursts; the car moves 1 cm per 20 ms step.
    for (let index = 0; index < 5; index += 1) playout.push(frame(0.01 * index), index, 0);
    expect(x(playout.sample(0))).toBeCloseTo(0.0, 6); // 80 ms (4 frames) behind the newest
    for (let index = 5; index < 10; index += 1) playout.push(frame(0.01 * index), index, 0);
    // 16 ms later the clock eases toward the new target rather than jumping to it.
    const next = x(playout.sample(16));
    expect(next).toBeGreaterThan(0.0);
    expect(next).toBeLessThan(0.02);
    // Positions keep rising smoothly frame to frame without a jump.
    let previous = next;
    for (let now = 32; now <= 160; now += 16) {
      const value = x(playout.sample(now));
      expect(value).toBeGreaterThanOrEqual(previous);
      expect(value - previous).toBeLessThan(0.02);
      previous = value;
    }
    expect(previous).toBeLessThanOrEqual(0.09 + 1e-9);
  });

  it("blends between the two frames around the clock", () => {
    const playout = new FramePlayout(0.02, 0);
    playout.push(frame(0), 0, 0);
    playout.push(frame(1), 1, 0);
    expect(x(playout.sample(0))).toBeCloseTo(1, 6);
    playout.push(frame(2), 2, 0);
    // 10 ms after the last sample: halfway from frame 1 to frame 2 at most.
    const value = x(playout.sample(10));
    expect(value).toBeGreaterThan(1);
    expect(value).toBeLessThanOrEqual(2);
  });

  it("never blends across a restart", () => {
    const playout = new FramePlayout(0.02);
    for (let index = 0; index < 6; index += 1) playout.push(frame(5 + index), index, 0);
    playout.sample(0);
    playout.push(frame(0), 7, 1);
    expect(x(playout.sample(16))).toBe(0);
  });

  it("snaps forward after a long stall instead of replaying old frames", () => {
    const playout = new FramePlayout(0.02);
    playout.push(frame(0), 0, 0);
    playout.sample(0);
    for (let index = 1; index <= 50; index += 1) playout.push(frame(index), index, 0);
    expect(x(playout.sample(16))).toBeCloseTo(46, 6);
  });
});

describe("live depth", () => {
  it("decodes 8-bit levels to normalised depth", () => {
    const encoded = btoa(String.fromCharCode(0, 51, 255));
    const values = decodeDepth(encoded);
    expect(values.length).toBe(3);
    expect(values[0]).toBe(0);
    expect(values[1]).toBeCloseTo(0.2, 6);
    expect(values[2]).toBe(1);
  });
});

describe("live playout never jerks backward", () => {
  it("holds still through a sim stall, then carries on forward", () => {
    const playout = new FramePlayout(0.02);
    let index = 0;
    let now = 0;
    const positions: number[] = [];
    const tick = (frames: number) => {
      for (let k = 0; k < frames; k += 1) {
        playout.push(frame(0.02 * index), index, 0);
        index += 1;
      }
      now += 16;
      positions.push(x(playout.sample(now)));
    };
    for (let k = 0; k < 40; k += 1) tick(k % 5 === 4 ? 0 : 1); // steady-ish arrival
    for (let k = 0; k < 12; k += 1) tick(0); // 190 ms stall: nothing arrives
    tick(10); // the backlog lands at once
    for (let k = 0; k < 40; k += 1) tick(1);
    for (let k = 1; k < positions.length; k += 1) {
      expect(positions[k]!).toBeGreaterThanOrEqual(positions[k - 1]! - 1e-9);
    }
  });
});

describe("live play speed", () => {
  it("plays at the chosen real-time factor", () => {
    const playout = new FramePlayout(0.02);
    playout.setRate(4);
    let index = 0;
    // 4x: four 20 ms frames arrive per 20 ms of wall time.
    for (let now = 0; now <= 2000; now += 20) {
      for (let k = 0; k < 4; k += 1) {
        playout.push(frame(0.02 * index), index, 0);
        index += 1;
      }
      playout.sample(now);
    }
    const before = x(playout.sample(2000));
    for (let k = 0; k < 4; k += 1) {
      playout.push(frame(0.02 * index), index, 0);
      index += 1;
    }
    // 20 ms of wall time later the car has moved ~4 frames (80 ms of sim time).
    const after = x(playout.sample(2020));
    expect(after - before).toBeGreaterThan(0.02 * 3);
    expect(after - before).toBeLessThan(0.02 * 5.5);
  });

  it("shows the newest frame at max speed", () => {
    const playout = new FramePlayout(0.02);
    playout.setRate(Infinity);
    for (let index = 0; index < 30; index += 1) playout.push(frame(index), index, 0);
    expect(x(playout.sample(0))).toBe(29);
  });
});

describe("live play above real time", () => {
  it("moves steadily when the sim manages less than the requested speed", () => {
    // Asked for 8x; the sim achieves 3x and sends a pose every ~33 ms of
    // wall time (5 steps of 20 ms simulated = 0.1 s).
    const playout = new FramePlayout(0.02);
    playout.setRate(3);
    let index = 0;
    const steps: number[] = [];
    let previous = Number.NaN;
    for (let now = 0; now <= 6000; now += 16) {
      if (now % 33 < 16) {
        index += 5;
        playout.push(frame(0.02 * index), index, 0);
      }
      const value = x(playout.sample(now));
      if (now > 1500 && Number.isFinite(previous)) steps.push(value - previous);
      previous = value;
    }
    // Every rendered frame moves forward by about 3x16 ms of sim time.
    for (const step of steps) {
      expect(step).toBeGreaterThan(0);
      expect(step).toBeLessThan(0.02 * 4.5);
    }
    const mean = steps.reduce((a, b) => a + b, 0) / steps.length;
    expect(mean).toBeCloseTo(0.048, 2);
  });
});

describe("live tab left open across a sim restart", () => {
  it("reloads onto the new run instead of waiting on the old frame count", async () => {
    const { vi } = await import("vitest");
    const { LiveDrive } = await import("../src/live");
    const sockets: FakeSocket[] = [];
    class FakeSocket {
      static OPEN = 1;
      readyState = 1;
      listeners: Record<string, ((event: { data?: string }) => void)[]> = {};
      constructor() {
        sockets.push(this);
      }
      addEventListener(type: string, listener: (event: { data?: string }) => void): void {
        (this.listeners[type] ??= []).push(listener);
      }
      send(): void {}
      close(): void {}
      emit(data: unknown): void {
        for (const listener of this.listeners.message ?? []) listener({ data: JSON.stringify(data) });
      }
    }
    vi.stubGlobal("WebSocket", FakeSocket);
    vi.stubGlobal("requestAnimationFrame", () => 0);
    history.replaceState(null, "", "/?run=run-old&live=1");
    const replace = vi.fn();
    const realLocation = window.location;
    Object.defineProperty(window, "location", {
      configurable: true,
      value: { ...realLocation, href: realLocation.href, search: realLocation.search, host: "x", protocol: "http:", replace },
    });
    const update = vi.fn();
    const shown = vi.fn();
    const pushLiveTrail = vi.fn();
    const scene = { update, showInterpolated: vi.fn(), pushLiveTrail } as never;
    const drive = new LiveDrive(scene, document.createElement("div"), 0.02, {
      frame: shown,
      event: () => {},
      recording: () => {},
      status: () => {},
    }, "policy");
    drive.start();
    const message = (session: string) => ({
      frame: { position: [1, 0, 0] }, index: 1, segment: 0, recording: false, waypoints: false, session,
    });
    sockets[0]?.emit(message("run-old"));
    expect(shown).toHaveBeenCalledTimes(1);
    // Every streamed pose extends the live trail, tagged with its run segment.
    expect(pushLiveTrail).toHaveBeenCalledWith({ position: [1, 0, 0] }, 0);
    expect(replace).not.toHaveBeenCalled();
    sockets[0]?.emit(message("run-new"));
    expect(shown).toHaveBeenCalledTimes(1);
    expect(replace).toHaveBeenCalledTimes(1);
    expect(String(replace.mock.calls[0]?.[0])).toContain("run=run-new");
    Object.defineProperty(window, "location", { configurable: true, value: realLocation });
    vi.unstubAllGlobals();
  });
});

describe("live playout under uneven arrival", () => {
  it("keeps the car's speed even frame to frame when messages arrive unevenly", () => {
    const playout = new FramePlayout(0.02);
    // 50 Hz frames (1 cm per frame: 0.5 m/s) arriving 20 ms apart ± 15 ms,
    // drawn at 60 fps, as a busy real browser receives them.
    let seed = 7;
    const random = (): number => {
      seed = (seed * 16807) % 2147483647;
      return seed / 2147483647;
    };
    const arrivals: Array<[number, number]> = [];
    for (let index = 0; index < 400; index += 1) {
      arrivals.push([index * 20 + 40 + (random() - 0.5) * 30, index]);
    }
    arrivals.sort((a, b) => a[0] - b[0]);
    const steps: number[] = [];
    let next = 0;
    let previous: number | null = null;
    for (let now = 0; now < 7600; now += 1000 / 60) {
      while (next < arrivals.length && (arrivals[next]?.[0] ?? Infinity) <= now) {
        const index = arrivals[next]?.[1] ?? 0;
        playout.push(frame(0.01 * index), index, 0);
        next += 1;
      }
      const value = x(playout.sample(now));
      if (Number.isFinite(value) && previous !== null && now > 2000) steps.push(value - previous);
      if (Number.isFinite(value)) previous = value;
    }
    const expected = 0.5 / 60; // metres per drawn frame
    const worst = Math.max(...steps.map((step) => Math.abs(step / expected - 1)));
    expect(steps.length).toBeGreaterThan(300);
    expect(worst).toBeLessThan(0.03); // no stalls, no surges: even motion
  });
});
