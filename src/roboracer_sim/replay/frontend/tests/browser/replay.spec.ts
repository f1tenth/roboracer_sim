import { expect, test, type Page } from "@playwright/test";

import { fixture, openFixtureViewer } from "./fixtures";

async function seek(page: Page, frame: number): Promise<void> {
  await page.locator("#timeline").evaluate((element, value) => {
    const input = element as HTMLInputElement;
    input.value = String(value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, frame);
  await expect(page.locator("#timeline")).toHaveValue(String(frame));
}

async function hasTelemetryTrace(page: Page, selector: string): Promise<boolean> {
  return page.locator(`${selector} canvas`).evaluateAll((canvases) =>
    canvases.some((element) => {
      const canvas = element as HTMLCanvasElement;
      const context = canvas.getContext("2d");
      if (!context || canvas.width === 0 || canvas.height === 0) return false;
      const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let chromaticPixels = 0;
      for (let index = 0; index < pixels.length; index += 4) {
        const red = pixels[index] ?? 0;
        const green = pixels[index + 1] ?? 0;
        const blue = pixels[index + 2] ?? 0;
        const alpha = pixels[index + 3] ?? 0;
        if (alpha > 0 && Math.max(red, green, blue) - Math.min(red, green, blue) > 60) {
          chromaticPixels += 1;
          if (chromaticPixels > 10) return true;
        }
      }
      return false;
    }),
  );
}

test.describe("packaged replay viewer", () => {
  test("starts the newest completed rollout at frame zero and autoplays at 1x", async ({ page }) => {
    const errors = await openFixtureViewer(page);

    await expect(page.locator("#rollout-select")).toHaveValue("newest-run");
    await expect(page.locator("#timeline")).toHaveValue("0");
    await expect(page.locator("#playback-speed")).toHaveValue("1");
    await expect(page.locator("#loop-toggle")).not.toBeChecked();
    await expect(page.locator("#playback-state")).toContainText("PLAYING · 1×");
    await expect(page.locator("#frame-counter")).toHaveText("FRAME 00001 / 00006");
    await expect(page.locator("#time-current")).toHaveText("00:00.00");
    await expect(page.locator("#metric-speed")).toHaveText("10.00");

    await expect(page.locator(".chart .uplot")).toHaveCount(3);
    for (const chart of await page.locator(".chart .uplot").all()) {
      await expect(chart).toBeVisible();
      expect((await chart.boundingBox())?.width).toBeGreaterThan(200);
    }
    await expect.poll(() => hasTelemetryTrace(page, "#speed-chart")).toBe(true);
    await expect.poll(() => hasTelemetryTrace(page, "#error-chart")).toBe(true);
    await expect.poll(() => hasTelemetryTrace(page, "#reward-chart")).toBe(true);

    // One initial requestAnimationFrame is used to establish the player's clock.
    await page.clock.runFor(150);
    await expect(page.locator("#timeline")).toHaveValue("1");
    await expect(page.locator("#metric-speed")).toHaveText("11.00");
    expect(errors).toEqual([]);
  });

  test("stops on the terminal frame and only wraps when loop is enabled", async ({ page }) => {
    const errors = await openFixtureViewer(page);

    await page.clock.runFor((fixture.duration + 0.5) * 1_000);
    await expect(page.locator("#timeline")).toHaveValue(String(fixture.frameCount - 1));
    await expect(page.locator("#playback-state")).toContainText("PAUSED · 1×");
    await expect(page.locator("#time-current")).toHaveText("00:00.50");
    await page.clock.runFor(100);
    await expect(page.locator("#timeline")).toHaveValue(String(fixture.frameCount - 1));

    await page.getByRole("button", { name: "Restart" }).click();
    await expect(page.locator("#timeline")).toHaveValue("0");
    await page.locator("#loop-toggle").check();
    await page.getByRole("button", { name: "Play" }).click();
    await page.clock.runFor((fixture.duration + 0.5) * 1_000);
    await expect(page.locator("#loop-toggle")).toBeChecked();
    await expect(page.locator("#playback-state")).toContainText("PLAYING · 1× · LOOP");
    expect(Number(await page.locator("#timeline").inputValue())).toBeLessThan(
      fixture.frameCount - 1,
    );
    expect(errors).toEqual([]);
  });

  test("keeps seek, step, speed, telemetry, and chart playheads synchronized", async ({ page }) => {
    const errors = await openFixtureViewer(page);
    await page.getByRole("button", { name: "Pause" }).click();

    const cursor = page.locator(".chart .u-cursor-x").first();
    const initialCursor = await cursor.getAttribute("style");
    await seek(page, 3);
    await expect(page.locator("#time-current")).toHaveText("00:00.30");
    await expect(page.locator("#metric-speed")).toHaveText("13.00");
    await expect(page.locator("#metric-progress")).toHaveText("0.600");
    await expect(page.locator("#metric-lateral")).toHaveText("0.300");
    await expect(page.locator("#metric-heading")).toHaveText("0.030");
    await expect(page.locator("#metric-reward")).toHaveText("3.2500");
    await expect(page.locator("#reward-components dd")).toHaveText([
      "3.0000", "-0.3000", "0.0000",
    ]);
    expect(await cursor.getAttribute("style")).not.toBe(initialCursor);

    await page.getByRole("button", { name: "Step forward" }).click();
    await expect(page.locator("#timeline")).toHaveValue("4");
    await expect(page.locator("#event-offroad")).toHaveClass(/active/);
    await expect(page.locator("#surface-badge")).toHaveText("DIRT");
    await page.getByRole("button", { name: "Step backward" }).click();
    await expect(page.locator("#timeline")).toHaveValue("3");

    await page.locator("#playback-speed").selectOption("4");
    await expect(page.locator("#playback-state")).toContainText("PAUSED · 4×");
    await page.getByRole("button", { name: "Play" }).click();
    // 45 ms crosses one 100 ms fixture frame at 4× while staying below the
    // second frame even with the browser's 60 Hz requestAnimationFrame clock.
    await page.clock.runFor(45);
    await expect(page.locator("#timeline")).toHaveValue("4");
    await expect(page.locator("#playback-state")).toContainText("PLAYING · 4×");
    expect(errors).toEqual([]);
  });

  test("shows the recorded policy depth at the playhead and handles legacy runs", async ({ page }) => {
    const errors = await openFixtureViewer(page);
    await page.getByRole("button", { name: "Pause" }).click();

    const depth = page.locator("#depth-viewport");
    await expect(depth).toBeVisible();
    await expect(depth).toHaveAttribute("width", "6");
    await expect(depth).toHaveAttribute("height", "4");
    expect(await depth.evaluate((canvas) => getComputedStyle(canvas).imageRendering)).toBe("pixelated");
    await expect(page.locator("#depth-meta")).toHaveText(
      "TERRAIN_DEPTH · 6×4 · CURRENT CHANNEL · ACTOR STACK: 2 FRAMES",
    );
    await expect(page.locator("#depth-range")).toHaveText("OPTICAL-AXIS DEPTH (m)");
    await expect(page.locator("#depth-colorbar")).toBeVisible();
    await expect(page.locator(".depth-scale-ticks output")).toHaveText([
      "0.1", "1.1", "2.0", "3.0", "4.0",
    ]);
    await expect(page.locator(".depth-scale-direction > strong")).toHaveText("NEAR → FAR");
    const colors = await page.locator("#depth-colorbar-canvas").evaluate((canvas) => {
      const element = canvas as HTMLCanvasElement;
      const context = element.getContext("2d");
      if (!context) return [];
      const left = [...context.getImageData(0, 0, 1, 1).data.slice(0, 3)];
      const middle = [...context.getImageData(128, 0, 1, 1).data.slice(0, 3)];
      const right = [...context.getImageData(255, 0, 1, 1).data.slice(0, 3)];
      return [left, middle, right];
    });
    expect(colors).toEqual([[144, 13, 0], [149, 251, 81], [35, 23, 27]]);
    const initial = await depth.screenshot();
    await seek(page, 3);
    await expect.poll(async () => (await depth.screenshot()).equals(initial)).toBe(false);

    await page.locator("#rollout-select").selectOption("historic-run");
    await expect(depth).toBeHidden();
    await expect(page.locator("#depth-colorbar")).toBeHidden();
    await expect(page.locator("#depth-empty")).toBeVisible();
    await expect(page.locator("#depth-empty")).toHaveText(
      "Depth input was not recorded for this rollout.",
    );
    expect(errors).toEqual([]);
  });

  test("supports orbit, zoom, and pan while the chase camera keeps following", async ({ page }) => {
    const errors = await openFixtureViewer(page);
    await page.getByRole("button", { name: "Pause" }).click();
    await expect(page.locator("#camera-mode")).toHaveValue("chase");

    const canvas = page.locator("#viewport");
    const bounds = await canvas.boundingBox();
    expect(bounds).not.toBeNull();
    if (!bounds) return;
    const centerX = bounds.x + bounds.width / 2;
    const centerY = bounds.y + bounds.height / 2;

    const initial = await canvas.screenshot();
    await page.mouse.move(centerX, centerY);
    await page.mouse.wheel(0, -700);
    await page.clock.runFor(50);
    const zoomed = await canvas.screenshot();
    expect(zoomed.equals(initial)).toBe(false);

    await page.mouse.move(centerX, centerY);
    await page.mouse.down({ button: "right" });
    await page.mouse.move(centerX + 70, centerY + 35, { steps: 5 });
    await page.mouse.up({ button: "right" });
    await page.clock.runFor(50);
    const panned = await canvas.screenshot();
    expect(panned.equals(zoomed)).toBe(false);

    await page.mouse.move(centerX, centerY);
    await page.mouse.down({ button: "left" });
    await page.mouse.move(centerX - 80, centerY + 20, { steps: 5 });
    await page.mouse.up({ button: "left" });
    await page.clock.runFor(50);
    const orbited = await canvas.screenshot();
    expect(orbited.equals(panned)).toBe(false);

    // A new frame moves the car, and the customized chase rig remains active.
    await seek(page, 1);
    await page.clock.runFor(50);
    expect((await canvas.screenshot()).equals(orbited)).toBe(false);
    expect(errors).toEqual([]);
  });

  test("switches historical runs and applies camera and overlay controls", async ({ page }) => {
    const errors = await openFixtureViewer(page);
    await page.locator("#rollout-select").selectOption("historic-run");
    await expect(page.locator("#rollout-select")).toHaveValue("historic-run");
    await expect(page.locator("#run-title")).toContainText("historic-run — collision");
    await expect(page.locator("#track-kicker")).toHaveText("offroad_3d · 1");
    await expect(page.locator("#timeline")).toHaveValue("0");
    await expect(page.locator("#metric-speed")).toHaveText("20.00");
    await expect(page.locator("#playback-state")).toContainText("PLAYING · 1×");
    await expect(page).toHaveURL(/\?run=historic-run$/);

    const canvas = page.locator("#viewport");
    const chase = await canvas.screenshot();
    await page.locator("#camera-mode").selectOption("top");
    await page.clock.runFor(100);
    expect((await canvas.screenshot()).equals(chase)).toBe(false);
    await page.locator("#camera-mode").selectOption("orbit");
    await expect(page.locator("#camera-mode")).toHaveValue("orbit");

    await page.locator("details.overlay-menu").evaluate((element) => {
      (element as HTMLDetailsElement).open = true;
    });
    await expect(page.locator("#toggle-surface")).not.toBeChecked();
    const withoutSurface = await canvas.screenshot();
    await page.locator("#toggle-surface").check();
    await page.clock.runFor(100);
    await expect(page.locator("#toggle-surface")).toBeChecked();
    expect((await canvas.screenshot()).equals(withoutSurface)).toBe(false);
    await page.locator("#toggle-reference").uncheck();
    await page.locator("#toggle-checkpoints").uncheck();
    await page.locator("#toggle-frustum").check();
    await expect(page.locator("#toggle-frustum")).toBeChecked();

    await page.locator("#trail-length").fill("80");
    await expect(page.locator("#trail-length")).toHaveValue("80");
    expect(errors).toEqual([]);
  });
});
