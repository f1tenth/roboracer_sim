import { beforeEach, describe, expect, it, vi } from "vitest";

const plots: Array<{ data: unknown[][] }> = [];

vi.mock("uplot", () => ({
  default: class {
    data: unknown[][];
    constructor(_options: unknown, data: unknown[][]) {
      this.data = data;
      plots.push(this);
    }
    setData(data: unknown[][]): void {
      this.data = data;
    }
    setCursor(): void {}
    valToPos(value: number): number {
      return value;
    }
    setSize(): void {}
    destroy(): void {}
  },
}));

import { LIVE_WINDOW_SECONDS, TelemetryCharts } from "../src/charts";
import type { RolloutManifest } from "../src/types";

class NoResize {
  observe(): void {}
  disconnect(): void {}
}

describe("live telemetry charts", () => {
  beforeEach(() => {
    plots.length = 0;
    vi.stubGlobal("ResizeObserver", NoResize);
    document.body.innerHTML = '<div id="speed-chart"></div><div id="error-chart"></div><div id="reward-chart"></div>';
  });

  it("plots streamed frames in a scrolling window and restarts for another car", () => {
    // A live run's manifest has a single frame: before the fix the charts only
    // ever showed that one empty frame.
    const charts = new TelemetryCharts({ frame_count: 1, timestep: 0.02 } as RolloutManifest);
    const speed = plots[0]!;
    let now = 0;
    vi.spyOn(performance, "now").mockImplementation(() => (now += 200));
    for (let index = 0; index <= 2000; index += 1) {
      charts.pushLive(index * 0.02, { speed: 3 + index * 0.001, reward: 0.1 }, 0);
    }
    const [times, values] = speed.data as [number[], Array<number | null>];
    expect(times.at(-1)).toBeCloseTo(40);
    expect(times[0]).toBeGreaterThanOrEqual(40 - LIVE_WINDOW_SECONDS - 1e-9);
    expect(values.at(-1)).toBeCloseTo(5);
    expect(values.every((value) => value !== null)).toBe(true);

    charts.pushLive(40.02, { speed: 1 }, 1); // the page now follows car 2
    expect((speed.data[0] as number[]).length).toBe(1);
    charts.pushLive(0.02, { speed: 2 }, 1); // a restart: time runs backwards
    expect(speed.data[1]).toEqual([2]);
  });
});
