import { describe, expect, it } from "vitest";

import { runTitle } from "../src/runtitle";

describe("run titles", () => {
  it("says what made the run, when, and how it ended", () => {
    const title = runTitle("teleop-pumptrack_3_groundnew-20261208-203141", "2026-12-08T20:31:41.629517Z", "time_limit");
    expect(title.startsWith("Teleop · ")).toBe(true);
    expect(title).toContain("2026");
    expect(title.endsWith(" — time limit")).toBe(true);
    expect(runTitle("live-oval-20261208-101500", "2026-12-08T10:15:00Z", "live")).toMatch(/^Live play · .* — live$/);
    expect(runTitle("race-oval-20261208-101500", "2026-12-08T10:15:00Z", "collision")).toMatch(/^Race · .* — crashed$/);
    expect(runTitle("preview-oval-20261208-101500", "2026-12-08T10:15:00Z", "map_preview")).toMatch(/^Map preview · [^—]+$/);
  });

  it("keeps older random IDs readable", () => {
    expect(runTitle("run-20261208T203141629517-9b414c63", "not a date", "some_new_reason")).toBe(
      "Run · not a date — some new reason",
    );
  });
});
