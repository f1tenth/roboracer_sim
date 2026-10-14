import type {
  ReplayChunk,
  ReplayDepthChunk,
  ReplayFrame,
  RolloutManifest,
  RolloutSummary,
  RunDiscovery,
} from "./types";

interface RunListResponse {
  runs: RunDiscovery[];
  total: number;
  offset: number;
  limit: number;
}

export class ReplayAPI {
  readonly baseURL: string;

  constructor(baseURL = "/api") {
    this.baseURL = baseURL.replace(/\/$/, "");
  }

  private async request<T>(path: string, signal?: AbortSignal): Promise<T> {
    const response = await fetch(`${this.baseURL}${path}`, {
      headers: { Accept: "application/json" },
      signal,
    });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const body = (await response.json()) as { detail?: string };
        detail = body.detail ?? detail;
      } catch {
        // Retain the status text for a non-JSON error response.
      }
      throw new Error(detail);
    }
    return response.json() as Promise<T>;
  }

  listRuns(trackID = ""): Promise<RunListResponse> {
    const query = new URLSearchParams({ limit: "1000" });
    if (trackID) query.set("track_id", trackID);
    return this.request(`/runs?${query.toString()}`);
  }

  manifest(runID: string): Promise<RolloutManifest> {
    return this.request(`/runs/${encodeURIComponent(runID)}/manifest`);
  }

  summary(runID: string): Promise<RolloutSummary> {
    return this.request(`/runs/${encodeURIComponent(runID)}/summary`);
  }

  chunk(runID: string, index: number, signal?: AbortSignal): Promise<ReplayChunk> {
    return this.request(
      `/runs/${encodeURIComponent(runID)}/chunks/${index}?encoding=json`,
      signal,
    );
  }

  async depthChunk(
    runID: string,
    index: number,
    signal?: AbortSignal,
    cacheVersion = "",
  ): Promise<ReplayDepthChunk> {
    const query = new URLSearchParams({ format: "f32-policy-v1" });
    if (cacheVersion) query.set("v", cacheVersion);
    const response = await fetch(
      `${this.baseURL}/runs/${encodeURIComponent(runID)}/chunks/${index}/depth?${query}`,
      { headers: { Accept: "application/octet-stream" }, signal },
    );
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const body = (await response.json()) as { detail?: string };
        detail = body.detail ?? detail;
      } catch {
        // Retain the status text for a non-JSON error response.
      }
      throw new Error(detail);
    }
    const dtype = response.headers.get("X-Depth-Dtype");
    const normalization = response.headers.get("X-Depth-Normalization");
    if (dtype !== "float32") {
      throw new Error(`Unsupported depth dtype ${dtype ?? "unknown"}`);
    }
    if (normalization !== "linear-0-1-near-to-far") {
      throw new Error(`Unsupported depth normalization ${normalization ?? "unknown"}`);
    }
    const optionalNumber = (...names: string[]): number | null => {
      for (const name of names) {
        const raw = response.headers.get(name);
        if (raw === null) continue;
        const value = Number(raw);
        if (Number.isFinite(value)) return value;
      }
      return null;
    };
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength % Float32Array.BYTES_PER_ELEMENT !== 0) {
      throw new Error("Depth response byte length is not aligned to float32");
    }
    // The endpoint explicitly emits little-endian values.  All supported browser
    // targets are little-endian; retain a portable fallback for unusual hosts.
    const endianProbe = new Uint8Array(new Uint32Array([0x01020304]).buffer);
    let values: Float32Array;
    if (endianProbe[0] === 0x04) {
      values = new Float32Array(buffer);
    } else {
      const view = new DataView(buffer);
      values = new Float32Array(buffer.byteLength / Float32Array.BYTES_PER_ELEMENT);
      for (let index = 0; index < values.length; index += 1) {
        values[index] = view.getFloat32(index * Float32Array.BYTES_PER_ELEMENT, true);
      }
    }
    return {
      run_id: runID,
      index,
      count: optionalNumber("X-Depth-Count"),
      width: optionalNumber("X-Depth-Width"),
      height: optionalNumber("X-Depth-Height"),
      depth_min: optionalNumber(
        "X-Depth-Min", "X-Depth-Min-Meters", "X-Depth-Min-Metres",
      ),
      depth_max: optionalNumber(
        "X-Depth-Max", "X-Depth-Max-Meters", "X-Depth-Max-Metres",
      ),
      values,
    };
  }

  downloadURL(runID: string): string {
    return `${this.baseURL}/runs/${encodeURIComponent(runID)}/download`;
  }

  assetURL(runID: string, path: string, cacheVersion = ""): string {
    const encodedPath = path.split("/").map(encodeURIComponent).join("/");
    const query = cacheVersion
      ? `?v=${encodeURIComponent(cacheVersion)}`
      : "";
    return `${this.baseURL}/runs/${encodeURIComponent(runID)}/assets/${encodedPath}${query}`;
  }
}

interface InflightChunk {
  controller: AbortController;
  promise: Promise<ReplayChunk>;
}

export class ChunkCache {
  private readonly cache = new Map<number, ReplayChunk>();
  private readonly inflight = new Map<number, InflightChunk>();
  private generation = 0;

  constructor(
    private readonly api: ReplayAPI,
    private readonly runID: string,
    private readonly manifest: RolloutManifest,
    private readonly onChunk: (chunk: ReplayChunk) => void = () => undefined,
  ) {}

  dispose(): void {
    this.generation += 1;
    for (const entry of this.inflight.values()) entry.controller.abort();
    this.cache.clear();
    this.inflight.clear();
  }

  private descriptorForFrame(frameIndex: number) {
    const probable = Math.floor(frameIndex / this.manifest.chunk_size);
    const candidate = this.manifest.chunks[probable];
    if (
      candidate
      && frameIndex >= candidate.start
      && frameIndex < candidate.start + candidate.count
    ) {
      return candidate;
    }
    return this.manifest.chunks.find(
      (chunk) => frameIndex >= chunk.start && frameIndex < chunk.start + chunk.count,
    );
  }

  load(index: number): Promise<ReplayChunk> {
    const cached = this.cache.get(index);
    if (cached) return Promise.resolve(cached);
    const pending = this.inflight.get(index);
    if (pending) return pending.promise;

    const controller = new AbortController();
    const generation = this.generation;
    const promise = this.api.chunk(this.runID, index, controller.signal)
      .then((chunk) => {
        if (generation !== this.generation) throw new DOMException("Stale run", "AbortError");
        this.cache.set(index, chunk);
        this.inflight.delete(index);
        this.onChunk(chunk);
        return chunk;
      })
      .catch((error: unknown) => {
        this.inflight.delete(index);
        throw error;
      });
    this.inflight.set(index, { controller, promise });
    return promise;
  }

  async frame(frameIndex: number): Promise<ReplayFrame> {
    const descriptor = this.descriptorForFrame(frameIndex);
    if (!descriptor) throw new Error(`No chunk contains frame ${frameIndex}`);
    const chunk = await this.load(descriptor.index);
    const localIndex = frameIndex - chunk.start;
    const result: ReplayFrame = {};
    for (const [name, values] of Object.entries(chunk.fields)) {
      const value = values[localIndex];
      if (value !== undefined) result[name] = value;
    }
    if (localIndex >= chunk.count - 4 && descriptor.index + 1 < this.manifest.chunks.length) {
      void this.load(descriptor.index + 1).catch(() => undefined);
    }
    return result;
  }
}
