import uPlot from "uplot";

import type { FrameValue, ReplayChunk, ReplayFrame, RolloutManifest } from "./types";

type SeriesData = Array<number | null>;

const COLORS = {
  cyan: "#00d1da",
  magenta: "#fc00ff",
  amber: "#ffb84a",
  grid: "rgba(110, 116, 160, 0.18)",
  axis: "#6f7491",
};

function scalar(value: FrameValue | undefined): number | null {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (Array.isArray(value) && value.length === 1) return scalar(value[0] as FrameValue);
  return null;
}

function vector(value: FrameValue | undefined): Array<number | null> | null {
  if (!Array.isArray(value) || value.some(Array.isArray)) return null;
  return value as Array<number | null>;
}

function speedAt(chunk: ReplayChunk, index: number): number | null {
  const direct = scalar(chunk.fields.speed?.[index]);
  if (direct !== null) return direct;
  const velocity = vector(
    chunk.fields.linear_velocity?.[index] ?? chunk.fields.velocity?.[index],
  );
  if (!velocity) return null;
  return Math.hypot(...velocity.slice(0, 3).map((value) => value ?? 0));
}

function speedOf(frame: ReplayFrame): number | null {
  const direct = scalar(frame.speed);
  if (direct !== null) return direct;
  const velocity = vector(frame.linear_velocity ?? frame.velocity);
  return velocity ? Math.hypot(...velocity.slice(0, 3).map((value) => value ?? 0)) : null;
}

class ReplayChart {
  private readonly plot: uPlot;
  private readonly resizeObserver: ResizeObserver;

  constructor(
    element: HTMLElement,
    series: uPlot.Series[],
    private readonly duration: number,
  ) {
    const options: uPlot.Options = {
      width: Math.max(260, element.clientWidth),
      height: Math.max(82, element.clientHeight),
      cursor: { show: true, drag: { x: false, y: false } },
      legend: { show: false },
      scales: { x: { time: false } },
      axes: [
        {
          stroke: COLORS.axis,
          grid: { stroke: COLORS.grid, width: 1 },
          ticks: { show: false },
          size: 20,
          values: (_plot, ticks) => ticks.map((value) => `${value.toFixed(0)}s`),
          font: "8px ui-monospace, monospace",
        },
        {
          stroke: COLORS.axis,
          grid: { stroke: COLORS.grid, width: 1 },
          ticks: { show: false },
          size: 34,
          values: (_plot, ticks) => ticks.map((value) => value.toFixed(1)),
          font: "8px ui-monospace, monospace",
        },
      ],
      series: [{}, ...series],
    };
    const initial = [
      [0, duration],
      ...series.map(() => [null, null]),
    ] as uPlot.AlignedData;
    this.plot = new uPlot(options, initial, element);
    this.resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const width = Math.floor(entry.contentRect.width);
      const height = Math.floor(entry.contentRect.height);
      if (width > 0 && height > 0) this.plot.setSize({ width, height });
    });
    this.resizeObserver.observe(element);
  }

  setData(data: uPlot.AlignedData): void {
    // The plots are constructed before any replay chunk is available, so the
    // initial y-series contain only nulls. Let uPlot recompute its scales and
    // commit a redraw whenever a chunk fills those arrays; passing `false`
    // here leaves the null-only scale active and produces blank charts.
    this.plot.setData(data, true);
  }

  setPlayhead(time: number, unbounded = false): void {
    const value = unbounded ? time : Math.min(this.duration, Math.max(0, time));
    this.plot.setCursor({ left: this.plot.valToPos(value, "x"), top: -10 }, false);
  }

  destroy(): void {
    this.resizeObserver.disconnect();
    this.plot.destroy();
  }
}

function requiredElement(selector: string): HTMLElement {
  const element = document.querySelector<HTMLElement>(selector);
  if (!element) throw new Error(`Missing chart element ${selector}`);
  return element;
}

/** Seconds of history the live charts keep. */
export const LIVE_WINDOW_SECONDS = 30;

type SeriesName = "speed" | "lateral" | "heading" | "reward";

export class TelemetryCharts {
  private times: number[];
  private values: Record<SeriesName, SeriesData>;
  /** Live play: frames arrive one by one and the charts scroll. */
  private live = false;
  private liveKey: unknown = undefined;
  private lastLiveRefresh = 0;
  private readonly charts: ReplayChart[];

  constructor(private readonly manifest: RolloutManifest) {
    this.times = Array.from(
      { length: manifest.frame_count },
      (_, index) => index * manifest.timestep,
    );
    this.values = {
      speed: Array<number | null>(manifest.frame_count).fill(null),
      lateral: Array<number | null>(manifest.frame_count).fill(null),
      heading: Array<number | null>(manifest.frame_count).fill(null),
      reward: Array<number | null>(manifest.frame_count).fill(null),
    };
    const duration = Math.max(0, manifest.frame_count - 1) * manifest.timestep;
    this.charts = [
      new ReplayChart(requiredElement("#speed-chart"), [
        { label: "Speed", stroke: COLORS.cyan, width: 1.5, points: { show: false } },
      ], duration),
      new ReplayChart(requiredElement("#error-chart"), [
        { label: "Lateral", stroke: COLORS.magenta, width: 1.3, points: { show: false } },
        { label: "Heading", stroke: COLORS.amber, width: 1.3, points: { show: false } },
      ], duration),
      new ReplayChart(requiredElement("#reward-chart"), [
        {
          label: "Reward",
          stroke: COLORS.cyan,
          width: 1.3,
          points: { show: false },
          fill: "rgba(0, 209, 218, 0.07)",
        },
      ], duration),
    ];
    this.refresh();
  }

  ingest(chunk: ReplayChunk): void {
    for (let local = 0; local < chunk.count; local += 1) {
      const index = chunk.start + local;
      this.values.speed[index] = speedAt(chunk, local);
      this.values.lateral[index] = scalar(chunk.fields.lateral_error?.[local]);
      this.values.heading[index] = scalar(chunk.fields.heading_error?.[local]);
      this.values.reward[index] = scalar(chunk.fields.reward?.[local]);
    }
    this.refresh();
  }

  /**
   * Live play: chart `frame` at sim `time`, keeping the last
   * LIVE_WINDOW_SECONDS. A restart (time running backwards) or a new `key`
   * (another car followed) starts the history afresh.
   */
  pushLive(time: number, frame: ReplayFrame, key: unknown = undefined): void {
    const last = this.times[this.times.length - 1];
    if (!this.live || key !== this.liveKey || (last !== undefined && time < last)) {
      this.live = true;
      this.liveKey = key;
      this.times = [];
      this.values = { speed: [], lateral: [], heading: [], reward: [] };
    }
    if (last !== undefined && time === last) return;
    this.times.push(time);
    this.values.speed.push(speedOf(frame));
    this.values.lateral.push(scalar(frame.lateral_error));
    this.values.heading.push(scalar(frame.heading_error));
    this.values.reward.push(scalar(frame.reward));
    let drop = 0;
    while (drop < this.times.length && this.times[drop]! < time - LIVE_WINDOW_SECONDS) drop += 1;
    if (drop > 0) {
      this.times.splice(0, drop);
      for (const series of Object.values(this.values)) series.splice(0, drop);
    }
    // Redraw about 10 times a second, not on every 50 Hz frame.
    const now = performance.now();
    if (now - this.lastLiveRefresh < 100 && this.times.length > 1) return;
    this.lastLiveRefresh = now;
    this.refresh();
    this.setPlayhead(time);
  }

  private refresh(): void {
    this.charts[0]?.setData([this.times, this.values.speed] as uPlot.AlignedData);
    this.charts[1]?.setData(
      [this.times, this.values.lateral, this.values.heading] as uPlot.AlignedData,
    );
    this.charts[2]?.setData([this.times, this.values.reward] as uPlot.AlignedData);
  }

  setPlayhead(time: number): void {
    for (const chart of this.charts) chart.setPlayhead(time, this.live);
  }

  destroy(): void {
    for (const chart of this.charts) chart.destroy();
  }
}
