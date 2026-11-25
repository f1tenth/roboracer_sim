import { describe, expect, it, vi } from "vitest";

import { ReplayAPI } from "../src/api";
import {
  DepthChunkCache,
  DepthViewport,
  depthLayout,
  depthPixels,
  turboDepthColor,
} from "../src/depth";
import type { ReplayDepthChunk, RolloutManifest } from "../src/types";

function manifest(runID = "depth-run", includeDepth = true): RolloutManifest {
  return {
    schema_version: 1,
    run_id: runID,
    status: "complete",
    created_at: "2026-01-01T00:00:00Z",
    track: { id: "rock_garden", version: "1.0.0", hash: "hash" },
    timestep: 0.02,
    frame_count: 4,
    chunk_size: 2,
    fields: includeDepth ? { depth: { dtype: "<f2", shape: [2, 3] } } : {},
    chunks: [
      { index: 0, file: "chunks/frames-000000.npz", start: 0, count: 2, bytes: 1, sha256: "a" },
      { index: 1, file: "chunks/frames-000001.npz", start: 2, count: 2, bytes: 1, sha256: "b" },
    ],
    assets: [],
    config: {
      sensor_observation: {
        field: "depth",
        policy_frame_stack: 2,
        stored_representation: "policy_normalized_linear",
        source_depth_min: 0.1,
        source_depth_max: 4,
      },
      environment: {
        observation: {
          camera: "terrain_depth",
          mode: "depth",
          width: 3,
          height: 2,
          depth_min: 0.1,
          depth_max: 4,
        },
      },
    },
    policy: {},
    seed: 0,
  };
}

function depthChunk(runID: string, index: number, values: number[]): ReplayDepthChunk {
  return {
    run_id: runID,
    index,
    count: 2,
    width: 3,
    height: 2,
    depth_min: 0.1,
    depth_max: 4,
    values: Float32Array.from(values),
  };
}

describe("depth replay rendering", () => {
  it("detects only recorded depth and retains the policy camera scale", () => {
    expect(depthLayout(manifest())).toEqual({
      width: 3,
      height: 2,
      depthMin: 0.1,
      depthMax: 4,
      camera: "terrain_depth",
      policyFrameStack: 2,
    });
    expect(depthLayout(manifest("legacy", false))).toBeNull();
  });

  it("uses a depth camera recorded beside a state policy", () => {
    const recorded = manifest("zed-run");
    recorded.fields = { depth: { dtype: "<f2", shape: [72, 128] } };
    recorded.config.sensor_observation = {
      camera: "zed",
      width: 128,
      height: 72,
      stored_representation: "policy_normalized_linear",
      source_depth_min: 0.1,
      source_depth_max: 10,
    };
    // The environment itself observes state with a different default camera.
    recorded.config.environment = {
      observation: { camera: "first_person", mode: "state", width: 128, height: 128 },
    };
    expect(depthLayout(recorded)).toEqual({
      width: 128,
      height: 72,
      depthMin: 0.1,
      depthMax: 10,
      camera: "zed",
      policyFrameStack: null,
    });
  });

  it("maps exact normalized depth through a fixed near-warm, far-cool Turbo scale", () => {
    expect(turboDepthColor(0)).toEqual([144, 13, 0]);
    expect(turboDepthColor(0.5)).toEqual([150, 250, 80]);
    expect(turboDepthColor(1)).toEqual([35, 23, 27]);
    expect(turboDepthColor(Number.NaN)).toEqual(turboDepthColor(1));

    // Policy normalization divides metric depth by depth_max.  A 0.1 m near
    // plane is therefore 0.025 in the stored frame, not normalized zero.
    const pixels = depthPixels(Float32Array.from([0.025, 2.05 / 4, 1]), 0.1, 4);
    expect([...pixels]).toEqual([
      144, 13, 0, 255,
      150, 250, 80, 255,
      35, 23, 27, 255,
    ]);
    expect(pixels[1]).not.toBe(pixels[2]);
  });

  it("caches binary chunks while seeking and selects the synchronized frame slice", async () => {
    const value = depthChunk("depth-run", 0, [
      0, 0.1, 0.2, 0.3, 0.4, 0.5,
      0.5, 0.6, 0.7, 0.8, 0.9, 1,
    ]);
    const api = {
      depthChunk: vi.fn().mockResolvedValue(value),
    } as unknown as ReplayAPI;
    const layout = depthLayout(manifest());
    if (!layout) throw new Error("missing test depth layout");
    const cache = new DepthChunkCache(api, manifest(), layout);

    await expect(cache.frame(1)).resolves.toEqual(Float32Array.from([0.5, 0.6, 0.7, 0.8, 0.9, 1]));
    await expect(cache.frame(0)).resolves.toEqual(Float32Array.from([0, 0.1, 0.2, 0.3, 0.4, 0.5]));
    expect(api.depthChunk).toHaveBeenCalledTimes(2); // Current chunk plus adjacent prefetch.
    expect(
      vi.mocked(api.depthChunk).mock.calls.filter((call) => call[1] === 0),
    ).toHaveLength(1);
    expect(api.depthChunk).toHaveBeenCalledWith(
      "depth-run", 0, expect.any(AbortSignal), "a-f32-policy-v1",
    );
  });

  it("prefetches a production-sized next chunk 64 frames before a 50 Hz boundary", async () => {
    const base = manifest();
    const production: RolloutManifest = {
      ...base,
      frame_count: 512,
      chunk_size: 256,
      chunks: [
        { ...base.chunks[0]!, count: 256 },
        { ...base.chunks[1]!, start: 256, count: 256 },
      ],
    };
    const api = {
      depthChunk: vi.fn((runID: string, index: number) => Promise.resolve({
        ...depthChunk(runID, index, []),
        count: 256,
        values: new Float32Array(256 * 2 * 3),
      })),
    } as unknown as ReplayAPI;
    const layout = depthLayout(production);
    if (!layout) throw new Error("missing production depth layout");
    const cache = new DepthChunkCache(api, production, layout);

    await cache.frame(191);
    expect(api.depthChunk).toHaveBeenCalledTimes(1);
    await cache.frame(192);
    await vi.waitFor(() => expect(api.depthChunk).toHaveBeenCalledTimes(2));
    expect(api.depthChunk).toHaveBeenLastCalledWith(
      "depth-run", 1, expect.any(AbortSignal), "b-f32-policy-v1",
    );
  });

  it("aborts an in-flight chunk when a rollout is replaced", () => {
    let requestSignal: AbortSignal | undefined;
    const api = {
      depthChunk: vi.fn((_: string, __: number, signal?: AbortSignal) => {
        requestSignal = signal;
        return new Promise<ReplayDepthChunk>(() => undefined);
      }),
    } as unknown as ReplayAPI;
    const layout = depthLayout(manifest());
    if (!layout) throw new Error("missing test depth layout");
    const cache = new DepthChunkCache(api, manifest(), layout);

    void cache.frame(0);
    expect(requestSignal?.aborted).toBe(false);
    cache.dispose();
    expect(requestSignal?.aborted).toBe(true);
  });

  it("cache-versions immutable float32 requests by format and chunk content", async () => {
    const source = Float32Array.from([0.025, 0.5, 1]);
    const fetchMock = vi.fn().mockResolvedValue(new Response(source.buffer, {
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Depth-Dtype": "float32",
        "X-Depth-Normalization": "linear-0-1-near-to-far",
        "X-Depth-Count": "1",
        "X-Depth-Width": "3",
        "X-Depth-Height": "1",
        "X-Depth-Min": "0.1",
        "X-Depth-Max": "4",
      },
    }));
    vi.stubGlobal("fetch", fetchMock);

    const chunk = await new ReplayAPI("/api").depthChunk(
      "depth-run", 7, undefined, "content-sha-f32-policy-v1",
    );
    const requestURL = String(fetchMock.mock.calls[0]?.[0]);
    expect(requestURL).toContain("/chunks/7/depth?");
    expect(requestURL).toContain("format=f32-policy-v1");
    expect(requestURL).toContain("v=content-sha-f32-policy-v1");
    expect(chunk.values).toEqual(source);
  });

  it("keeps the last good image while loading and reports only a real current failure", async () => {
    let rejectSecond: (error: Error) => void = () => undefined;
    const second = new Promise<ReplayDepthChunk>((_, reject) => { rejectSecond = reject; });
    const api = {
      depthChunk: vi.fn((_: string, index: number) => index === 0
        ? Promise.resolve(depthChunk("depth-run", 0, [
          0.025, 0.2, 0.4, 0.6, 0.8, 1,
          0.1, 0.3, 0.5, 0.7, 0.9, 1,
        ]))
        : second),
    } as unknown as ReplayAPI;
    const makeContext = () => ({
      imageSmoothingEnabled: true,
      createImageData: (width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4), width, height,
      }),
      putImageData: vi.fn(),
    }) as unknown as CanvasRenderingContext2D;
    const canvas = document.createElement("canvas");
    const colorbarCanvas = document.createElement("canvas");
    colorbarCanvas.width = 16;
    colorbarCanvas.height = 2;
    Object.defineProperty(canvas, "getContext", { value: vi.fn(() => makeContext()) });
    Object.defineProperty(colorbarCanvas, "getContext", { value: vi.fn(() => makeContext()) });
    const empty = document.createElement("div");
    const meta = document.createElement("span");
    const range = document.createElement("span");
    const colorbar = document.createElement("div");
    const ticks = Array.from({ length: 5 }, () => document.createElement("output"));
    const error = document.createElement("p");
    const viewport = new DepthViewport(
      canvas, empty, meta, range, colorbar, colorbarCanvas, ticks, error,
    );

    viewport.configure(manifest(), api);
    await viewport.update(0);
    expect({ canvasHidden: canvas.hidden, error: error.textContent }).toEqual({
      canvasHidden: false,
      error: "",
    });
    expect(error.hidden).toBe(true);

    const loading = viewport.update(2);
    await Promise.resolve();
    expect(canvas.hidden).toBe(false);
    expect(error.hidden).toBe(true);
    rejectSecond(new Error("depth chunk network failure"));
    await loading;
    expect(canvas.hidden).toBe(false);
    expect(empty.hidden).toBe(true);
    expect(error.hidden).toBe(false);
    expect(error.textContent).toBe("Frame 2: depth chunk network failure");
  });
});
