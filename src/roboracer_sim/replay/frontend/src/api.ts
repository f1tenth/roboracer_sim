import type {
  ImportJob,
  ImportOptions,
  CustomMap,
  FrictionZone,
  PropCatalog,
  PropPlacement,
  ReplayChunk,
  SavedPath,
  ReplayDepthChunk,
  ReplayFrame,
  RolloutManifest,
  RolloutSummary,
  RunDiscovery,
  ServerHealth,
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

  health(): Promise<ServerHealth> {
    return this.request("/health");
  }

  /** Upload one OBJ mesh as a raw body; resolves with the queued import job. */
  /**
   * Upload one mesh, or several in one coordinate frame. Several files travel
   * as one body, each preceded by a `# roboracer-part <name>` OBJ comment line
   * that the server splits on; Blob concatenation avoids copying the files.
   */
  importMap(
    files: File | File[],
    options: ImportOptions,
    onUpload?: (fraction: number) => void,
  ): Promise<ImportJob> {
    const query = new URLSearchParams({
      name: options.name,
      up: options.up,
      units: options.units,
      route: options.route,
      overwrite: String(Boolean(options.overwrite)),
      unique: String(Boolean(options.unique)),
    });
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open("POST", `${this.baseURL}/maps/import?${query.toString()}`);
      request.setRequestHeader("Content-Type", "application/octet-stream");
      request.upload.onprogress = (event) => {
        if (event.lengthComputable) onUpload?.(event.loaded / event.total);
      };
      request.onload = () => {
        let body: unknown = null;
        try {
          body = JSON.parse(request.responseText);
        } catch {
          // Fall through to the status-based error below.
        }
        if (request.status >= 200 && request.status < 300) resolve(body as ImportJob);
        else {
          const detail = (body as { detail?: unknown } | null)?.detail;
          reject(new Error(typeof detail === "string" ? detail : `Upload failed (${request.status})`));
        }
      };
      request.onerror = () => reject(new Error("Upload failed: the server is unreachable"));
      const list = Array.isArray(files) ? files : [files];
      const body = list.length === 1
        ? list[0] as File
        : new Blob(list.flatMap((file) => [`# roboracer-part ${file.name.replace(/[\r\n]/g, " ")}\n`, file, "\n"]));
      request.send(body);
    });
  }

  async listPaths(trackID: string): Promise<SavedPath[]> {
    return (await this.request<{ paths: SavedPath[] }>(
      `/tracks/${encodeURIComponent(trackID)}/paths`,
    )).paths;
  }

  /** A saved path's waypoints and any checkpoints saved with it. */
  async loadSavedPath(
    trackID: string,
    name: string,
  ): Promise<{ points: number[][]; checkpoints: number[] | null }> {
    const result = await this.request<{ points: number[][]; checkpoints?: number[] | null }>(
      `/tracks/${encodeURIComponent(trackID)}/paths/${encodeURIComponent(name)}`,
    );
    return { points: result.points, checkpoints: result.checkpoints ?? null };
  }

  async loadPath(trackID: string, name: string): Promise<number[][]> {
    return (await this.request<{ points: number[][] }>(
      `/tracks/${encodeURIComponent(trackID)}/paths/${encodeURIComponent(name)}`,
    )).points;
  }

  async savePath(
    trackID: string,
    body: {
      name: string;
      kind: string;
      points: number[][];
      overwrite: boolean;
      /** Lap fractions of edited checkpoints, saved with the path. */
      checkpoints?: number[];
    },
  ): Promise<SavedPath> {
    const response = await fetch(`${this.baseURL}/tracks/${encodeURIComponent(trackID)}/paths`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
    });
    const result = (await response.json().catch(() => ({}))) as SavedPath & { detail?: string };
    if (!response.ok) throw new Error(result.detail ?? `Save failed (${response.status})`);
    return result;
  }

  /** The trackside prop library (names, sizes, collision boxes, mesh files). */
  propsCatalog(): Promise<PropCatalog> {
    return this.request("/props/catalog");
  }

  propMeshURL(propID: string): string {
    return `${this.baseURL}/props/assets/${encodeURIComponent(propID)}.glb`;
  }

  propThumbnailURL(propID: string): string {
    return `${this.baseURL}/props/assets/${encodeURIComponent(propID)}.png`;
  }

  /** The props placed on a map, and whether this server lets the page edit them. */
  trackProps(trackID: string): Promise<{
    props: PropPlacement[];
    editable: boolean;
    /** Spawn spots props keep clear of (MuJoCo x, y, radius in metres). */
    keep_clear?: { x: number; y: number; radius: number }[];
  }> {
    return this.request(`/tracks/${encodeURIComponent(trackID)}/props`);
  }

  async saveTrackProps(trackID: string, props: PropPlacement[]): Promise<PropPlacement[]> {
    const response = await fetch(`${this.baseURL}/tracks/${encodeURIComponent(trackID)}/props`, {
      method: "PUT",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ props }),
    });
    const result = (await response.json().catch(() => ({}))) as {
      props?: PropPlacement[];
      detail?: string;
    };
    if (!response.ok) throw new Error(result.detail ?? `Saving props failed (${response.status})`);
    return result.props ?? [];
  }

  /** Ask the live sim to rebuild its physics with the saved props. */
  async applyTrackProps(trackID: string): Promise<{ status: string; detail: string }> {
    const response = await fetch(
      `${this.baseURL}/tracks/${encodeURIComponent(trackID)}/props/apply`,
      { method: "POST", headers: { Accept: "application/json" } },
    );
    const result = (await response.json().catch(() => ({}))) as {
      status?: string;
      detail?: string;
    };
    if (!response.ok) throw new Error(result.detail ?? `Applying props failed (${response.status})`);
    return { status: result.status ?? "", detail: result.detail ?? "" };
  }

  async listMaps(): Promise<CustomMap[]> {
    return (await this.request<{ maps: CustomMap[] }>("/maps")).maps;
  }

  /** Record a map-preview run for a custom map and return its run ID. */
  async previewMap(trackID: string): Promise<string> {
    const response = await fetch(
      `${this.baseURL}/maps/${encodeURIComponent(trackID)}/preview`,
      { method: "POST", headers: { Accept: "application/json" } },
    );
    if (!response.ok) throw new Error(`Could not load ${trackID} (${response.status})`);
    return ((await response.json()) as { run_id: string }).run_id;
  }

  /** Download URL of a custom map as a reloadable .zip. */
  exportMapURL(trackID: string): string {
    return `${this.baseURL}/maps/${encodeURIComponent(trackID)}/export`;
  }

  /** Load an exported map .zip; returns the map ID and its preview run. */
  async restoreMap(file: Blob, name: string): Promise<{ track_id: string; run_id: string }> {
    const query = new URLSearchParams({ unique: "true" });
    if (name) query.set("name", name);
    const response = await fetch(`${this.baseURL}/maps/restore?${query.toString()}`, {
      method: "POST",
      headers: { "Content-Type": "application/zip", Accept: "application/json" },
      body: file,
    });
    const result = (await response.json().catch(() => ({}))) as {
      track_id?: string;
      run_id?: string;
      detail?: string;
    };
    if (!response.ok || !result.track_id || !result.run_id) {
      throw new Error(result.detail ?? `Could not load the map (${response.status})`);
    }
    return { track_id: result.track_id, run_id: result.run_id };
  }

  /** Flatten `[x, y, radius]` circles on a custom map; returns its new preview run. */
  async eraseMap(trackID: string, circles: number[][]): Promise<string> {
    const response = await fetch(`${this.baseURL}/maps/${encodeURIComponent(trackID)}/erase`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ circles }),
    });
    const result = (await response.json().catch(() => ({}))) as { run_id?: string; detail?: string };
    if (!response.ok || !result.run_id) {
      throw new Error(result.detail ?? `Erase failed (${response.status})`);
    }
    return result.run_id;
  }

  /** A custom map's friction zones (map-metre rectangles with tyre friction) and its bounds. */
  frictionZones(trackID: string): Promise<{
    zones: FrictionZone[];
    bounds?: { x: [number, number]; y: [number, number] };
  }> {
    return this.request(`/maps/${encodeURIComponent(trackID)}/friction`);
  }

  /** Where zones take effect on a custom map: white for on-track cells, north up. */
  drivableMaskURL(trackID: string): string {
    return `${this.baseURL}/maps/${encodeURIComponent(trackID)}/drivable.png?t=${Date.now()}`;
  }

  /** Replace a custom map's friction zones; returns the edited map's new preview run. */
  async setFrictionZones(trackID: string, zones: FrictionZone[]): Promise<string> {
    const response = await fetch(`${this.baseURL}/maps/${encodeURIComponent(trackID)}/friction`, {
      method: "PUT",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ zones }),
    });
    const result = (await response.json().catch(() => ({}))) as { run_id?: string; detail?: unknown };
    if (!response.ok || !result.run_id) {
      const detail = typeof result.detail === "string" ? result.detail : undefined;
      throw new Error(detail ?? `Saving friction zones failed (${response.status})`);
    }
    return result.run_id;
  }

  importStatus(jobID: string): Promise<ImportJob> {
    return this.request(`/maps/import/${encodeURIComponent(jobID)}`);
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

  /** The frame if its chunk is already loaded, without fetching. */
  peek(frameIndex: number): ReplayFrame | null {
    const descriptor = this.descriptorForFrame(frameIndex);
    const chunk = descriptor ? this.cache.get(descriptor.index) : undefined;
    if (!chunk) return null;
    const localIndex = frameIndex - chunk.start;
    const result: ReplayFrame = {};
    for (const [name, values] of Object.entries(chunk.fields)) {
      const value = values[localIndex];
      if (value !== undefined) result[name] = value;
    }
    return result;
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
