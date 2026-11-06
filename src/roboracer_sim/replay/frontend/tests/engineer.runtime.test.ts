import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { RaceEngineer, WELCOME } from "../src/engineer";

describe("race engineer", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("welcomes once and hides each message after five seconds", () => {
    const bubble = document.createElement("p");
    const engineer = new RaceEngineer(bubble);
    engineer.welcome();
    engineer.welcome();
    expect(bubble.textContent).toBe(WELCOME);
    expect(bubble.classList.contains("visible")).toBe(true);
    vi.advanceTimersByTime(5000);
    expect(bubble.classList.contains("visible")).toBe(false);
  });

  it("speaks on laps, best laps, and flags only while playing forward", () => {
    const bubble = document.createElement("p");
    const engineer = new RaceEngineer(bubble);
    const spoken: string[] = [];
    const say = engineer.say.bind(engineer);
    engineer.say = (text: string) => { spoken.push(text); say(text); };

    engineer.observe({ lap_count: 0 }, 0, true);
    engineer.observe({ lap_count: 1, last_lap_time: 34.72, best_lap_time: 34.72 }, 1, true);
    engineer.observe({ lap_count: 2, last_lap_time: 33.1, best_lap_time: 33.1 }, 2, true);
    engineer.observe({ lap_count: 2, collision: true }, 3, true);
    engineer.observe({ lap_count: 2, offroad: true }, 4, true);
    // Seeking or paused stepping never speaks.
    engineer.observe({ lap_count: 3 }, 400, true);
    engineer.observe({ lap_count: 4 }, 401, false);

    expect(spoken).toEqual([
      "Lap 1 completed successfully · 34.72 s.",
      "Lap 2 completed successfully · 33.10 s.",
      "New best lap: 33.10 s!",
      "Seems like you collided.",
      "Seems like you went off road.",
    ]);
  });
});
