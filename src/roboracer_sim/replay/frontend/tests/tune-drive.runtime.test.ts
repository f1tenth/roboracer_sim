// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";

import { LiveDrive, type LiveLimits } from "../src/live";

describe("live teleop tuning keys", () => {
  it("steps limits from keys and keeps them over stale frames", () => {
    const sent: unknown[] = [];
    const shown: LiveLimits[] = [];
    const hud = document.createElement("div");
    const scene = { update() {}, showInterpolated() {} } as never;
    const drive = new LiveDrive(scene, hud, 0.02, {
      frame() {}, event() {}, recording() {}, status() {},
      limits(limits) { shown.push(limits); },
    });
    (drive as unknown as { socket: unknown }).socket = {
      readyState: 1, send: (text: string) => sent.push(JSON.parse(text)),
    };
    (globalThis as { WebSocket?: unknown }).WebSocket ??= { OPEN: 1 };
    drive.setLimits({ speed_limit: 8, speed_ceiling: 10, sensitivity: 1.5 });
    const press = (code: string) => (drive as unknown as { onKeyDown(e: unknown): void })
      .onKeyDown({ code, repeat: false, ctrlKey: false, metaKey: false, altKey: false,
        preventDefault() {}, stopPropagation() {} });
    press("Equal");
    press("BracketRight");
    expect(shown.at(-1)).toEqual({ speed_limit: 8.5, speed_ceiling: 10, sensitivity: 1.75 });
    expect(sent.at(-1)).toEqual({ tune: { speed_limit: 8.5, sensitivity: 1.75, seq: 2 } });
    const receive = (limits: LiveLimits, ack: number) =>
      (drive as unknown as { receiveLimits(l: LiveLimits, a: number): void }).receiveLimits(limits, ack);
    // Frames sent before the sim saw the newest step, however late: ignored.
    receive({ speed_limit: 8, speed_ceiling: 10, sensitivity: 1.5 }, 0);
    receive({ speed_limit: 8.5, speed_ceiling: 10, sensitivity: 1.5 }, 1);
    expect(shown.at(-1)).toEqual({ speed_limit: 8.5, speed_ceiling: 10, sensitivity: 1.75 });
    drive.adjust("speed", -1);
    expect(sent.at(-1)).toEqual({ tune: { speed_limit: 8, sensitivity: 1.75, seq: 3 } });
    // Once the sim has seen it, its values win again (e.g. another tab changed them).
    receive({ speed_limit: 6, speed_ceiling: 10, sensitivity: 1 }, 3);
    expect(shown.at(-1)).toEqual({ speed_limit: 6, speed_ceiling: 10, sensitivity: 1 });
  });
});
