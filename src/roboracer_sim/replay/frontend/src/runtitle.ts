/** Readable run headings from the run ID, start time, and ending. */

const RUN_KINDS: Record<string, string> = {
  teleop: "Teleop",
  live: "Live play",
  drive: "Saved drive",
  race: "Race",
  eval: "Evaluation",
  preview: "Map preview",
};

const ENDINGS: Record<string, string> = {
  time_limit: "time limit",
  evaluation_limit: "evaluation done",
  collision: "crashed",
  rollover: "rolled over",
  offroad: "off track",
  unrecoverable: "stuck",
  completed: "finished",
  live: "live",
  map_preview: "",
};

/**
 * The run heading: what made it, when, and how it ended, e.g.
 * "Teleop · Dec 8, 2026, 8:31:41 PM — time limit". The run ID stays as a tooltip.
 */
export function runTitle(runID: string, createdAt: string, ending: string): string {
  const kind = RUN_KINDS[runID.split("-", 1)[0] ?? ""] ?? "Run";
  const created = new Date(createdAt);
  const when = Number.isNaN(created.valueOf())
    ? createdAt
    : created.toLocaleString("en-US", {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
      second: "2-digit",
    });
  const how = ending in ENDINGS ? ENDINGS[ending] : ending.replaceAll("_", " ");
  return `${kind} · ${when}${how ? ` — ${how}` : ""}`;
}
