import type { ReplayAPI } from "./api";
import type {
  ChunkDescriptor,
  ReplayDepthChunk,
  RolloutManifest,
} from "./types";

interface DepthLayout {
  width: number;
  height: number;
  depthMin: number;
  depthMax: number;
  camera: string;
  policyFrameStack: number | null;
}

interface CachedDepthChunk {
  descriptor: ChunkDescriptor;
  values: Float32Array;
}

interface InflightDepthChunk {
  controller: AbortController;
  promise: Promise<CachedDepthChunk>;
}

function positiveInteger(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value > 0
    ? value
    : null;
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** Resolve the fixed policy-camera layout from an optional replay depth field. */
export function depthLayout(manifest: RolloutManifest): DepthLayout | null {
  const field = manifest.fields.depth;
  if (!field) return null;
  const shape = field.shape;
  const sensor = manifest.config.sensor_observation;
  // A depth camera recorded beside a state policy describes itself; vision
  // policies' depth is their observation.
  const observation = sensor?.camera !== undefined
    ? { ...sensor, depth_min: sensor.source_depth_min, depth_max: sensor.source_depth_max }
    : manifest.config.environment?.observation ?? manifest.config.observation;
  const shapeHeight = positiveInteger(shape[0]);
  const shapeWidth = positiveInteger(shape[1]);
  const height = positiveInteger(observation?.height) ?? shapeHeight;
  const width = positiveInteger(observation?.width) ?? shapeWidth;
  if (height === null || width === null) return null;
  if (shapeHeight !== null && shapeHeight !== height) return null;
  if (shapeWidth !== null && shapeWidth !== width) return null;
  if (shape.length > 2 && shape[2] !== 1) return null;
  const configuredMin = finiteNumber(observation?.depth_min);
  const configuredMax = finiteNumber(observation?.depth_max);
  const recordedMin = finiteNumber(manifest.config.sensor_observation?.source_depth_min);
  const recordedMax = finiteNumber(manifest.config.sensor_observation?.source_depth_max);
  const camera = observation?.camera
    ?? manifest.config.viewer?.sensor_camera?.name
    ?? manifest.config.track?.viewer?.sensor_camera?.name
    ?? "depth camera";
  return {
    width,
    height,
    depthMin: recordedMin !== null && recordedMin >= 0
      ? recordedMin
      : (configuredMin !== null && configuredMin >= 0 ? configuredMin : 0),
    depthMax: recordedMax !== null && recordedMax > 0
      ? recordedMax
      : (configuredMax !== null && configuredMax > 0 ? configuredMax : 1),
    camera,
    policyFrameStack: positiveInteger(
      manifest.config.sensor_observation?.policy_frame_stack,
    ),
  };
}

const TURBO_RED = [
  0.13572138, 4.61539260, -42.66032258,
  132.13108234, -152.94239396, 59.28637943,
] as const;
const TURBO_GREEN = [
  0.09140261, 2.19418839, 4.84296658,
  -14.18503333, 4.27729857, 2.82956604,
] as const;
const TURBO_BLUE = [
  0.10667330, 12.64194608, -60.58204836,
  110.36276771, -89.90310912, 27.34824973,
] as const;

function turboChannel(value: number, coefficients: readonly number[]): number {
  let power = 1;
  let result = 0;
  for (const coefficient of coefficients) {
    result += coefficient * power;
    power *= value;
  }
  return Math.round(Math.max(0, Math.min(1, result)) * 255);
}

/** Map normalized depth to Turbo, using warm colors nearby and cool colors far away. */
export function turboDepthColor(normalizedDepth: number): readonly [number, number, number] {
  const distance = Number.isFinite(normalizedDepth)
    ? Math.max(0, Math.min(1, normalizedDepth))
    : 1;
  const turboValue = 1 - distance;
  return [
    turboChannel(turboValue, TURBO_RED),
    turboChannel(turboValue, TURBO_GREEN),
    turboChannel(turboValue, TURBO_BLUE),
  ];
}

// Turbo colours by colour position, packed 0xRRGGBB: depth images repeat a
// few hundred quantised values over thousands of pixels, so each colour is
// worked out once (exactly as turboDepthColor would) instead of per pixel.
const turboCache = new Map<number, number>();

function turboPacked(position: number): number {
  let packed = turboCache.get(position);
  if (packed === undefined) {
    const [red, green, blue] = turboDepthColor(position);
    packed = (red << 16) | (green << 8) | blue;
    if (turboCache.size > 65536) turboCache.clear();
    turboCache.set(position, packed);
  }
  return packed;
}

/** Expand exact normalized actor depth into Turbo-colored RGBA pixels. */
export function depthPixels(
  values: Float32Array,
  depthMin = 0,
  depthMax = 1,
): Uint8ClampedArray {
  const pixels = new Uint8ClampedArray(values.length * 4);
  const validRange = Number.isFinite(depthMin)
    && Number.isFinite(depthMax)
    && depthMin >= 0
    && depthMax > depthMin;
  const minimum = validRange ? depthMin : 0;
  const maximum = validRange ? depthMax : 1;
  const span = maximum - minimum;
  for (let source = 0, target = 0; source < values.length; source += 1, target += 4) {
    const policyDepth = values[source] ?? 1;
    const metricDepth = Number.isFinite(policyDepth) ? policyDepth * maximum : maximum;
    const colorPosition = (metricDepth - minimum) / span;
    const packed = turboPacked(colorPosition);
    pixels[target] = packed >> 16;
    pixels[target + 1] = (packed >> 8) & 255;
    pixels[target + 2] = packed & 255;
    pixels[target + 3] = 255;
  }
  return pixels;
}

/** Draw the exact near-to-far LUT used by the depth viewport. */
export function drawDepthColorbar(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  depthMin = 0,
  depthMax = 1,
): void {
  const image = context.createImageData(width, height);
  const values = new Float32Array(width);
  const denominator = Math.max(1, width - 1);
  for (let index = 0; index < width; index += 1) {
    const colorPosition = index / denominator;
    const metricDepth = depthMin + colorPosition * (depthMax - depthMin);
    values[index] = metricDepth / depthMax;
  }
  const row = depthPixels(values, depthMin, depthMax);
  for (let y = 0; y < height; y += 1) image.data.set(row, y * row.length);
  context.putImageData(image, 0, 0);
}

export class DepthChunkCache {
  private readonly cache = new Map<number, CachedDepthChunk>();
  private readonly inflight = new Map<number, InflightDepthChunk>();
  private generation = 0;

  constructor(
    private readonly api: ReplayAPI,
    private readonly manifest: RolloutManifest,
    readonly layout: DepthLayout,
  ) {}

  dispose(): void {
    this.generation += 1;
    for (const entry of this.inflight.values()) entry.controller.abort();
    this.cache.clear();
    this.inflight.clear();
  }

  private descriptorForFrame(frameIndex: number): ChunkDescriptor | undefined {
    const probable = Math.floor(frameIndex / this.manifest.chunk_size);
    const candidate = this.manifest.chunks[probable];
    if (
      candidate
      && frameIndex >= candidate.start
      && frameIndex < candidate.start + candidate.count
    ) return candidate;
    return this.manifest.chunks.find(
      (chunk) => frameIndex >= chunk.start && frameIndex < chunk.start + chunk.count,
    );
  }

  private load(descriptor: ChunkDescriptor): Promise<CachedDepthChunk> {
    const cached = this.cache.get(descriptor.index);
    if (cached) return Promise.resolve(cached);
    const pending = this.inflight.get(descriptor.index);
    if (pending) return pending.promise;

    const controller = new AbortController();
    const generation = this.generation;
    const promise = this.api.depthChunk(
      this.manifest.run_id,
      descriptor.index,
      controller.signal,
      `${descriptor.sha256}-f32-policy-v1`,
    ).then((chunk: ReplayDepthChunk) => {
      if (generation !== this.generation) throw new DOMException("Stale run", "AbortError");
      const count = chunk.count ?? descriptor.count;
      const width = chunk.width ?? this.layout.width;
      const height = chunk.height ?? this.layout.height;
      if (
        count !== descriptor.count
        || width !== this.layout.width
        || height !== this.layout.height
        || chunk.values.length !== descriptor.count * this.layout.width * this.layout.height
      ) {
        throw new Error(`Invalid depth chunk ${descriptor.index} shape`);
      }
      const result = { descriptor, values: chunk.values };
      this.cache.set(descriptor.index, result);
      this.inflight.delete(descriptor.index);
      return result;
    }).catch((error: unknown) => {
      this.inflight.delete(descriptor.index);
      throw error;
    });
    this.inflight.set(descriptor.index, { controller, promise });
    return promise;
  }

  async frame(frameIndex: number): Promise<Float32Array> {
    const descriptor = this.descriptorForFrame(frameIndex);
    if (!descriptor) throw new Error(`No depth chunk contains frame ${frameIndex}`);
    const chunk = await this.load(descriptor);
    const frameSize = this.layout.width * this.layout.height;
    const localIndex = frameIndex - descriptor.start;
    const start = localIndex * frameSize;
    // A production depth chunk is about 6 MiB (256×64×96 float32).  Start the
    // next immutable fetch roughly 1.28 simulated seconds early at 50 Hz so a
    // normal network round trip cannot leave playback waiting at the boundary.
    const prefetchLead = Math.min(64, Math.max(4, Math.ceil(descriptor.count / 4)));
    if (localIndex >= descriptor.count - prefetchLead) {
      const next = this.manifest.chunks[descriptor.index + 1];
      if (next) void this.load(next).catch(() => undefined);
    }
    return chunk.values.subarray(start, start + frameSize);
  }
}

export class DepthViewport {
  private cache: DepthChunkCache | null = null;
  private layout: DepthLayout | null = null;
  private generation = 0;
  private hasRenderedFrame = false;
  private readonly context: CanvasRenderingContext2D | null;
  private readonly colorbarContext: CanvasRenderingContext2D | null;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly empty: HTMLElement,
    private readonly meta: HTMLElement,
    private readonly range: HTMLElement,
    private readonly colorbar: HTMLElement,
    private readonly colorbarCanvas: HTMLCanvasElement,
    private readonly tickLabels: readonly HTMLElement[],
    private readonly error: HTMLElement,
  ) {
    this.context = canvas.getContext("2d");
    this.colorbarContext = colorbarCanvas.getContext("2d");
    if (this.context) this.context.imageSmoothingEnabled = false;
  }

  configure(manifest: RolloutManifest, api: ReplayAPI): void {
    this.generation += 1;
    this.cache?.dispose();
    this.layout = depthLayout(manifest);
    this.cache = this.layout ? new DepthChunkCache(api, manifest, this.layout) : null;
    this.canvas.hidden = true;
    this.empty.hidden = false;
    this.colorbar.hidden = this.layout === null;
    this.hasRenderedFrame = false;
    this.error.hidden = true;
    this.error.textContent = "";
    if (!this.layout) {
      this.empty.textContent = "Depth input was not recorded for this rollout.";
      this.meta.textContent = "NOT RECORDED";
      this.range.textContent = "—";
      for (const label of this.tickLabels) label.textContent = "—";
      this.canvas.parentElement?.style.removeProperty("--depth-aspect");
      return;
    }
    this.canvas.width = this.layout.width;
    this.canvas.height = this.layout.height;
    this.canvas.parentElement?.style.setProperty(
      "--depth-aspect", `${this.layout.width} / ${this.layout.height}`,
    );
    const meta = [
      this.layout.camera.toUpperCase(),
      `${this.layout.width}×${this.layout.height}`,
      "CURRENT CHANNEL",
    ];
    if (this.layout.policyFrameStack !== null) {
      meta.push(`ACTOR STACK: ${this.layout.policyFrameStack} FRAMES`);
    }
    this.meta.textContent = meta.join(" · ");
    this.range.textContent = "OPTICAL-AXIS DEPTH (m)";
    for (let index = 0; index < this.tickLabels.length; index += 1) {
      const fraction = index / Math.max(1, this.tickLabels.length - 1);
      const value = this.layout.depthMin
        + fraction * (this.layout.depthMax - this.layout.depthMin);
      this.tickLabels[index]!.textContent = value.toFixed(1);
    }
    if (this.colorbarContext) {
      drawDepthColorbar(
        this.colorbarContext,
        this.colorbarCanvas.width,
        this.colorbarCanvas.height,
        this.layout.depthMin,
        this.layout.depthMax,
      );
    }
    this.empty.textContent = "Loading depth input…";
  }

  /** Draw a depth image that arrived live (normalised 0 near … 1 at depthMax). */
  showValues(values: Float32Array): void {
    const layout = this.layout;
    if (!layout || !this.context) return;
    if (values.length !== layout.width * layout.height) return;
    this.generation += 1; // a pending recorded frame must not overwrite it
    const image = this.context.createImageData(layout.width, layout.height);
    image.data.set(depthPixels(values, layout.depthMin, layout.depthMax));
    this.context.putImageData(image, 0, 0);
    this.hasRenderedFrame = true;
    this.canvas.hidden = false;
    this.empty.hidden = true;
    this.error.hidden = true;
  }

  async update(frameIndex: number): Promise<void> {
    if (!this.cache || !this.layout) return;
    const generation = ++this.generation;
    try {
      const values = await this.cache.frame(frameIndex);
      if (generation !== this.generation || !this.layout) return;
      if (!this.context) throw new Error("Canvas 2D rendering is unavailable");
      const image = this.context.createImageData(this.layout.width, this.layout.height);
      image.data.set(depthPixels(values, this.layout.depthMin, this.layout.depthMax));
      this.context.putImageData(image, 0, 0);
      this.hasRenderedFrame = true;
      this.canvas.hidden = false;
      this.empty.hidden = true;
      this.error.hidden = true;
      this.error.textContent = "";
    } catch (error: unknown) {
      if (error instanceof DOMException && error.name === "AbortError") return;
      if (generation !== this.generation) return;
      const detail = error instanceof Error ? error.message : String(error);
      this.error.textContent = `Frame ${frameIndex}: ${detail}`;
      this.error.hidden = false;
      if (!this.hasRenderedFrame) {
        this.canvas.hidden = true;
        this.empty.hidden = false;
        this.empty.textContent = "Depth input could not be loaded.";
      }
    }
  }

  dispose(): void {
    this.generation += 1;
    this.cache?.dispose();
    this.cache = null;
    this.layout = null;
  }
}
