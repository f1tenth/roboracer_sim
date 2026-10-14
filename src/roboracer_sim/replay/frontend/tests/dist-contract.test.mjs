import assert from "node:assert/strict";
import { readFile, stat } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const output = resolve(here, "../../static");

test("built replay viewer is self-contained and exposes playback controls", async () => {
  const html = await readFile(resolve(output, "index.html"), "utf8");
  for (const id of [
    "viewport",
    "track-filter",
    "rollout-select",
    "play-toggle",
    "restart",
    "step-back",
    "step-forward",
    "timeline",
    "playback-speed",
    "loop-toggle",
    "camera-mode",
    "trail-length",
    "toggle-reference",
    "toggle-checkpoints",
    "toggle-surface",
    "toggle-frustum",
    "depth-viewport",
    "depth-empty",
    "depth-colorbar-canvas",
    "depth-near",
    "depth-quarter",
    "depth-middle",
    "depth-three-quarter",
    "depth-far",
    "depth-error",
    "speed-chart",
    "error-chart",
    "reward-chart",
  ]) {
    assert.match(html, new RegExp(`id=["']${id}["']`));
  }
  assert.doesNotMatch(html, /https?:\/\//);
  assert.doesNotMatch(html, /type=["']importmap["']/);

  const manifest = JSON.parse(
    await readFile(resolve(output, "vite-manifest.json"), "utf8"),
  );
  assert.equal(manifest["index.html"].isEntry, true);
  const files = new Set();
  for (const entry of Object.values(manifest)) {
    files.add(entry.file);
    for (const css of entry.css ?? []) files.add(css);
  }
  assert.ok(files.size >= 2);
  for (const relative of files) {
    const details = await stat(resolve(output, relative));
    assert.ok(details.isFile());
  }
});
