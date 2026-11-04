import type { RunDiscovery } from "./types";

/** How many of each map's newest runs the rollout list shows. */
export const RUNS_PER_MAP = 5;

/** Keep the newest `limit` runs of every map; input is ordered newest first. */
export function latestPerTrack(runs: RunDiscovery[], limit = RUNS_PER_MAP): RunDiscovery[] {
  const seen = new Map<string, number>();
  return runs.filter((run) => {
    const count = (seen.get(run.track) ?? 0) + 1;
    seen.set(run.track, count);
    return count <= limit;
  });
}
