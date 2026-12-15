import "./styles.css";

import { agentFields, agentsFromConfig, focusFrame, type AgentInfo } from "./agents";
import { ReplayAPI } from "./api";
import { DepthViewport } from "./depth";
import { ElevationProfile } from "./elevation";
import { RaceEngineer } from "./engineer";
import { EraseTool } from "./erase";
import { FrictionTool } from "./friction";
import { drawScan, lidarLayout, type LidarLayout } from "./lidar";
import {
  LiveDrive,
  type LiveEvent,
  type LiveLimits,
  type LiveRate,
  SENSITIVITY_RANGE,
  type TuneKind,
} from "./live";
import { MapImportDialog } from "./mapimport";
import { PathEditor } from "./patheditor";
import { PropTool } from "./proppanel";
import { PropLayer, PropLibrary } from "./props";
import { latestPerTrack } from "./runs";
import { ReplayPlayer } from "./player";
import { ReplayScene } from "./scene";
import type {
  FrameValue,
  PlayerFrameDetail,
  PlayerStateDetail,
  PropPlacement,
  ReplayFrame,
  RolloutManifest,
  RolloutSummary,
  RunDiscovery,
} from "./types";
import { runTitle } from "./runtitle";

function required<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Replay frontend is missing #${id}`);
  return element as T;
}

const elements = {
  trackFilter: required<HTMLSelectElement>("track-filter"),
  rolloutSelect: required<HTMLSelectElement>("rollout-select"),
  downloadRun: required<HTMLButtonElement>("download-run"),
  statusLight: required<HTMLSpanElement>("status-light"),
  statusText: required<HTMLSpanElement>("status-text"),
  trackKicker: required<HTMLParagraphElement>("track-kicker"),
  runTitle: required<HTMLHeadingElement>("run-title"),
  cameraMode: required<HTMLSelectElement>("camera-mode"),
  trailLength: required<HTMLInputElement>("trail-length"),
  toggleReference: required<HTMLInputElement>("toggle-reference"),
  toggleCheckpoints: required<HTMLInputElement>("toggle-checkpoints"),
  toggleSurface: required<HTMLInputElement>("toggle-surface"),
  toggleFrustum: required<HTMLInputElement>("toggle-frustum"),
  toggleLidar: required<HTMLInputElement>("toggle-lidar"),
  toggleFollowed: required<HTMLInputElement>("toggle-followed"),
  togglePhoto: required<HTMLInputElement>("toggle-photo"),
  elevationChart: required<HTMLCanvasElement>("elevation-chart"),
  elevationReadout: required<HTMLElement>("elevation-readout"),
  elevationEmpty: required<HTMLDivElement>("elevation-empty"),
  eventBanner: required<HTMLDivElement>("event-banner"),
  restart: required<HTMLButtonElement>("restart"),
  stepBack: required<HTMLButtonElement>("step-back"),
  playToggle: required<HTMLButtonElement>("play-toggle"),
  stepForward: required<HTMLButtonElement>("step-forward"),
  timeCurrent: required<HTMLOutputElement>("time-current"),
  timeline: required<HTMLInputElement>("timeline"),
  timeTotal: required<HTMLOutputElement>("time-total"),
  playbackSpeed: required<HTMLSelectElement>("playback-speed"),
  loopToggle: required<HTMLInputElement>("loop-toggle"),
  playbackState: required<HTMLSpanElement>("playback-state"),
  frameCounter: required<HTMLSpanElement>("frame-counter"),
  surfaceBadge: required<HTMLSpanElement>("surface-badge"),
  metricSpeed: required<HTMLElement>("metric-speed"),
  metricProgress: required<HTMLElement>("metric-progress"),
  metricLap: required<HTMLElement>("metric-lap"),
  metricCurrentLap: required<HTMLElement>("metric-current-lap"),
  metricLastLap: required<HTMLElement>("metric-last-lap"),
  metricBestLap: required<HTMLElement>("metric-best-lap"),
  metricLateral: required<HTMLElement>("metric-lateral"),
  metricHeading: required<HTMLElement>("metric-heading"),
  metricSteer: required<HTMLElement>("metric-steer"),
  metricDrive: required<HTMLElement>("metric-drive"),
  metricSlip: required<HTMLElement>("metric-slip"),
  metricReward: required<HTMLElement>("metric-reward"),
  eventCollision: required<HTMLSpanElement>("event-collision"),
  eventRollover: required<HTMLSpanElement>("event-rollover"),
  eventOffroad: required<HTMLSpanElement>("event-offroad"),
  depthViewport: required<HTMLCanvasElement>("depth-viewport"),
  depthEmpty: required<HTMLDivElement>("depth-empty"),
  depthMeta: required<HTMLSpanElement>("depth-meta"),
  depthRange: required<HTMLElement>("depth-range"),
  depthColorbar: required<HTMLDivElement>("depth-colorbar"),
  depthColorbarCanvas: required<HTMLCanvasElement>("depth-colorbar-canvas"),
  depthNear: required<HTMLOutputElement>("depth-near"),
  depthQuarter: required<HTMLOutputElement>("depth-quarter"),
  depthMiddle: required<HTMLOutputElement>("depth-middle"),
  depthThreeQuarter: required<HTMLOutputElement>("depth-three-quarter"),
  depthFar: required<HTMLOutputElement>("depth-far"),
  depthError: required<HTMLParagraphElement>("depth-error"),
  rewardComponents: required<HTMLDListElement>("reward-components"),
  emptyState: required<HTMLDivElement>("empty-state"),
  addMap: required<HTMLButtonElement>("add-map"),
  refreshRuns: required<HTMLButtonElement>("refresh-runs"),
};

const api = new ReplayAPI();
const scene = new ReplayScene(required<HTMLCanvasElement>("viewport"));
// `?debug=1` exposes the scene for measuring motion in automated checks.
if (new URLSearchParams(location.search).get("debug") === "1") {
  (window as unknown as { __roboracer?: unknown }).__roboracer = { scene };
}
const player = new ReplayPlayer(api, scene);
const depthViewport = new DepthViewport(
  elements.depthViewport,
  elements.depthEmpty,
  elements.depthMeta,
  elements.depthRange,
  elements.depthColorbar,
  elements.depthColorbarCanvas,
  [
    elements.depthNear,
    elements.depthQuarter,
    elements.depthMiddle,
    elements.depthThreeQuarter,
    elements.depthFar,
  ],
  elements.depthError,
);
const elevation = new ElevationProfile(
  elements.elevationChart,
  elements.elevationReadout,
  elements.elevationEmpty,
);
scene.onReferenceLine = (points) => elevation.configure(points);
let runs: RunDiscovery[] = [];

const PHOTO_KEY = "roboracer.photoTerrain";
function storedPhotoPreference(): boolean {
  try {
    return localStorage.getItem(PHOTO_KEY) !== "off";
  } catch {
    return true;
  }
}
elements.togglePhoto.checked = storedPhotoPreference();
scene.setPhotoTerrain(elements.togglePhoto.checked);

const liveMode = new URLSearchParams(location.search).get("live") === "1";

function setStatus(text: string, state: "ready" | "error" | "" = "ready"): void {
  elements.statusText.textContent = text;
  elements.statusLight.className = `status-light ${state}`;
}

function option(label: string, value: string): HTMLOptionElement {
  const element = document.createElement("option");
  element.textContent = label;
  element.value = value;
  return element;
}

function scalar(value: FrameValue | undefined): number | null {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (Array.isArray(value) && value.length === 1) return scalar(value[0] as FrameValue);
  return null;
}

function vector(value: FrameValue | undefined): Array<number | null> | null {
  if (!Array.isArray(value) || value.some(Array.isArray)) return null;
  return value as Array<number | null>;
}

function formatClock(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "—";
  const safe = Math.max(0, seconds);
  const minutes = Math.floor(safe / 60);
  const remainder = safe - minutes * 60;
  return `${String(minutes).padStart(2, "0")}:${remainder.toFixed(2).padStart(5, "0")}`;
}

function fixed(value: FrameValue | undefined, digits = 2): string {
  const number = scalar(value);
  return number === null ? "—" : number.toFixed(digits);
}

function bool(value: FrameValue | undefined): boolean {
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return Boolean(value);
  if (Array.isArray(value)) return bool(value[0] as FrameValue | undefined);
  return false;
}

function speed(frame: ReplayFrame): number | null {
  const direct = scalar(frame.speed);
  if (direct !== null) return direct;
  const velocity = vector(frame.linear_velocity ?? frame.velocity);
  return velocity ? Math.hypot(...velocity.slice(0, 3).map((item) => item ?? 0)) : null;
}

function surfaceName(value: FrameValue | undefined): string {
  const raw = scalar(value);
  const configured = player.manifest?.config.surface_names;
  if (raw !== null && configured) {
    const name = Array.isArray(configured) ? configured[raw] : configured[String(raw)];
    return String(name ?? `SURFACE ${raw}`).toUpperCase();
  }
  return raw === null ? "UNKNOWN" : `SURFACE ${raw}`;
}

function updateRewardComponents(frame: ReplayFrame): void {
  const values = vector(frame.reward_components);
  const names = player.manifest?.config.reward_component_names ?? [];
  const entries: Array<[string, FrameValue | undefined]> = values
    ? values.map((value, index) => [names[index] ?? `Component ${index + 1}`, value])
    : [["Total", frame.reward]];
  const rows = entries.map(([name, value]) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = name;
    description.textContent = fixed(value, 4);
    row.append(term, description);
    return row;
  });
  elements.rewardComponents.replaceChildren(...rows);
}

/** The sidebar's lidar plot, for runs that recorded a 2-D lidar. */
const lidarPanel = (() => {
  const panel = required<HTMLElement>("lidar-panel");
  const canvas = required<HTMLCanvasElement>("lidar-canvas");
  const range = required<HTMLSelectElement>("lidar-range");
  const meta = required<HTMLElement>("lidar-meta");
  const hits = required<HTMLElement>("lidar-hits");
  const nearest = required<HTMLElement>("lidar-nearest");
  let layout: LidarLayout | null = null;
  let last: ReplayFrame | null = null;
  let pending = 0;
  const draw = (): void => {
    pending = 0;
    if (!layout) return;
    const result = drawScan(canvas, last, layout, Number(range.value) || 6);
    const any = Number.isFinite(result.nearest);
    hits.textContent = any ? `${result.hits} returns in view` : "no scan in this frame";
    nearest.textContent = any ? `nearest ${result.nearest.toFixed(2)} m` : "—";
  };
  // Frames arrive up to 50 a second in live play: draw once per screen frame.
  const schedule = (): void => {
    if (!pending) pending = requestAnimationFrame(draw);
  };
  range.addEventListener("change", () => {
    range.blur();
    draw();
  });
  return {
    configure(config: unknown): void {
      layout = lidarLayout(config);
      panel.hidden = !layout;
      last = null;
      if (layout) {
        const degrees = Math.round(((layout.numBeams - 1) * layout.angleIncrement * 180) / Math.PI);
        meta.textContent = `${layout.preset === "sick_tim5xx" ? "SICK TIM5XX VIEW" : "F1TENTH SCAN MODEL"} · ${layout.numBeams} BEAMS · ${degrees}° · ${layout.maxRange} M`;
        draw();
      }
    },
    update(frame: ReplayFrame): void {
      if (!layout || frame.lidar_scan === last?.lidar_scan) return;
      last = frame;
      schedule();
    },
  };
})();

function updateTelemetry({ frame, frameIndex, time }: PlayerFrameDetail): void {
  lidarPanel.update(frame);
  const lap = scalar(frame.lap_count);
  elements.metricSpeed.textContent = speed(frame)?.toFixed(2) ?? "—";
  elements.metricProgress.textContent = fixed(frame.progress, 3);
  const position = vector(frame.position);
  elevation.update(
    scalar(frame.progress),
    position && position[0] !== null && position[1] !== null
      ? [position[0] ?? 0, position[1] ?? 0]
      : null,
    position?.[2] ?? null,
  );
  elements.metricLap.textContent = lap === null ? "—" : String(Math.trunc(lap));
  elements.metricCurrentLap.textContent = formatClock(scalar(frame.current_lap_time));
  elements.metricLastLap.textContent = formatClock(scalar(frame.last_lap_time));
  elements.metricBestLap.textContent = formatClock(scalar(frame.best_lap_time));
  elements.metricLateral.textContent = fixed(frame.lateral_error, 3);
  elements.metricHeading.textContent = fixed(frame.heading_error, 3);
  const action = vector(frame.action) ?? [];
  elements.metricSteer.textContent = fixed(action[0], 3);
  elements.metricDrive.textContent = fixed(action[1], 3);
  elements.metricSlip.textContent = fixed(frame.slip, 3);
  elements.metricReward.textContent = fixed(frame.reward, 4);
  elements.surfaceBadge.textContent = surfaceName(
    frame.surface ?? frame.surface_state ?? frame.surface_id,
  );
  elements.timeline.value = String(frameIndex);
  elements.timeCurrent.textContent = formatClock(time);
  const frameCount = player.manifest?.frame_count ?? 0;
  elements.frameCounter.textContent = `FRAME ${String(frameIndex + 1).padStart(5, "0")} / ${String(frameCount).padStart(5, "0")}`;

  const eventBindings = [
    ["collision", elements.eventCollision],
    ["rollover", elements.eventRollover],
    ["offroad", elements.eventOffroad],
  ] as const;
  const activeEvents: string[] = [];
  for (const [name, element] of eventBindings) {
    const value = name === "offroad" ? (frame.offroad ?? frame.off_track) : frame[name];
    const active = bool(value);
    element.classList.toggle("active", active);
    if (active) activeEvents.push(name.toUpperCase());
  }
  elements.eventBanner.hidden = activeEvents.length === 0;
  elements.eventBanner.textContent = activeEvents.join(" · ");
  updateRewardComponents(frame);
}

function updatePlayerState({ playing, speed: playbackSpeed, loop }: PlayerStateDetail): void {
  const icon = document.createElement("span");
  icon.className = playing ? "pause-icon" : "play-icon";
  icon.setAttribute("aria-hidden", "true");
  elements.playToggle.replaceChildren(icon);
  elements.playToggle.setAttribute("aria-label", playing ? "Pause" : "Play");
  elements.playbackSpeed.value = String(playbackSpeed);
  elements.loopToggle.checked = loop;
  elements.playbackState.textContent = `${playing ? "PLAYING" : "PAUSED"} · ${playbackSpeed}×${loop ? " · LOOP" : ""}`;
}

function populateTracks(preferredTrack = ""): void {
  const selected = elements.trackFilter.value || preferredTrack;
  const counts = new Map<string, number>();
  for (const run of runs) counts.set(run.track, (counts.get(run.track) ?? 0) + 1);
  const tracks = [...counts.keys()].sort();
  elements.trackFilter.replaceChildren(
    option(`All maps (${runs.length})`, ""),
    ...tracks.map((track) => option(`${track} (${counts.get(track)})`, track)),
  );
  elements.trackFilter.value = tracks.includes(selected) ? selected : "";
}

function runLabel(run: RunDiscovery, showTrack: boolean): string {
  const created = new Date(run.created_at);
  const timestamp = Number.isNaN(created.valueOf())
    ? run.created_at
    // Chromium can inherit glibc locale tags such as `en-US@posix`, which
    // ECMA-402 rejects. Use an explicit browser-safe locale for discovery.
    : created.toLocaleString("en-US", {
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    });
  const plural = run.completed_laps === 1 ? "" : "s";
  const best = run.best_lap_time !== null && Number.isFinite(run.best_lap_time)
    ? ` · best ${run.best_lap_time.toFixed(1)} s`
    : "";
  const policy = run.policy ? ` · ${run.policy.replace(`-${run.track}`, "")}` : "";
  return `${timestamp}${showTrack ? ` · ${run.track}` : ""}${policy} · ${run.completed_laps} lap${plural}${best}`;
}

/**
 * Group the rollout list: by map when showing all maps, otherwise by track
 * build, since a rebuilt track keeps its ID but changes content (hash).
 */
function runGroups(visible: RunDiscovery[], track: string): HTMLOptGroupElement[] {
  const groups = new Map<string, RunDiscovery[]>();
  const keyOf = (run: RunDiscovery) => (track ? run.track_hash ?? run.track_version : run.track);
  for (const run of visible) {
    const key = keyOf(run);
    groups.set(key, [...(groups.get(key) ?? []), run]);
  }
  return [...groups.entries()].map(([key, members], index) => {
    const group = document.createElement("optgroup");
    if (track) {
      const short = key.slice(0, 7);
      group.label = index === 0 ? `Current build · ${short}` : `Earlier build · ${short}`;
    } else {
      group.label = `${key} · ${members.length} run${members.length === 1 ? "" : "s"}`;
    }
    group.append(...members.map((run) => option(runLabel(run, !track), run.run_id)));
    return group;
  });
}

function populateRuns(preferredRun = ""): string | undefined {
  const track = elements.trackFilter.value;
  // Older runs stay on disk (see `roboracer-viewer prune`) but are not listed.
  const visible = latestPerTrack(runs).filter((run) => !track || run.track === track);
  elements.rolloutSelect.replaceChildren(...runGroups(visible, track));
  const wanted = visible.some((run) => run.run_id === preferredRun)
    ? preferredRun
    : visible[0]?.run_id;
  if (wanted) elements.rolloutSelect.value = wanted;
  elements.emptyState.hidden = visible.length > 0;
  return wanted;
}

async function selectRun(runID: string): Promise<void> {
  if (!runID) return;
  setStatus("Loading replay", "");
  elements.rolloutSelect.disabled = true;
  try {
    await player.load(runID);
    history.replaceState(
      null,
      "",
      `?run=${encodeURIComponent(runID)}${liveMode ? "&live=1" : ""}`,
    );
    elements.downloadRun.disabled = false;
    setStatus(liveMode ? "Live · keyboard teleop" : "Local replay", "ready");
  } catch (error: unknown) {
    console.error(error);
    setStatus("Replay unavailable", "error");
  } finally {
    elements.rolloutSelect.disabled = false;
  }
}

const mapImport = new MapImportDialog(
  api,
  {
    openButton: elements.addMap,
    dialog: required<HTMLDialogElement>("map-import"),
    form: required<HTMLFormElement>("map-import-form"),
    file: required<HTMLInputElement>("map-import-file"),
    splat: required<HTMLInputElement>("map-import-splat"),
    name: required<HTMLInputElement>("map-import-name"),
    up: required<HTMLSelectElement>("map-import-up"),
    units: required<HTMLSelectElement>("map-import-units"),
    route: required<HTMLSelectElement>("map-import-route"),
    submit: required<HTMLButtonElement>("map-import-submit"),
    cancel: required<HTMLButtonElement>("map-import-cancel"),
    status: required<HTMLElement>("map-import-status"),
    bar: required<HTMLProgressElement>("map-import-bar"),
    result: required<HTMLElement>("map-import-result"),
  },
  (job) => {
    // Open the new map's preview run in the replay list.
    if (job.run_id) history.replaceState(null, "", `?run=${encodeURIComponent(job.run_id)}`);
    elements.trackFilter.value = job.track_id ?? "";
    void detectImports();
    void refreshRuns();
  },
);

const pathEditor = new PathEditor(
  api,
  scene,
  {
    panel: required<HTMLElement>("path-panel"),
    close: required<HTMLButtonElement>("path-close"),
    count: required<HTMLElement>("path-count"),
    length: required<HTMLElement>("path-length"),
    checkpoints: required<HTMLElement>("path-checkpoints"),
    countRange: required<HTMLInputElement>("path-count-range"),
    countInput: required<HTMLInputElement>("path-count-input"),
    name: required<HTMLInputElement>("path-name"),
    kind: required<HTMLSelectElement>("path-kind"),
    overwrite: required<HTMLInputElement>("path-overwrite"),
    save: required<HTMLButtonElement>("path-save"),
    status: required<HTMLElement>("path-status"),
    savedCount: required<HTMLElement>("path-saved-count"),
    savedList: required<HTMLUListElement>("path-saved-list"),
    reset: required<HTMLButtonElement>("path-reset"),
    done: required<HTMLButtonElement>("path-done"),
    draw: required<HTMLButtonElement>("path-draw"),
  },
  // Editing pauses playback so the car stays put.
  () => player.pause(),
);
// Double-click the centre line to edit it.
scene.onReferenceDoubleClick = () => {
  if (eraseTool.editingProps) return; // double-clicks there place props
  if (player.manifest) pathEditor.open(player.manifest.track.id);
};
player.addEventListener("loaded", () => pathEditor.close());

// Custom maps (editable on a local server) by track ID.
let customMapIDs = new Set<string>();
// The server accepts edits (map imports, custom map edits, props).
let editsAllowed = false;
// Trackside props: shown on every map, placed in the map editor's Assets tab.
const propLibrary = new PropLibrary(api);
const propLayer = new PropLayer(scene.propHost(), propLibrary);
const propTool = new PropTool(api, () => scene.propHost(), propLayer, {
  grid: required<HTMLElement>("props-grid"),
  size: required<HTMLInputElement>("props-size"),
  sizeValue: required<HTMLElement>("props-size-value"),
  selected: required<HTMLElement>("props-selected"),
  selectedName: required<HTMLElement>("props-selected-name"),
  yaw: required<HTMLInputElement>("props-yaw"),
  yawValue: required<HTMLElement>("props-yaw-value"),
  scale: required<HTMLInputElement>("props-scale"),
  scaleValue: required<HTMLElement>("props-scale-value"),
  duplicate: required<HTMLButtonElement>("props-duplicate"),
  remove: required<HTMLButtonElement>("props-delete"),
  count: required<HTMLElement>("props-count"),
  status: required<HTMLElement>("props-status"),
  clear: required<HTMLButtonElement>("props-clear"),
  apply: required<HTMLButtonElement>("props-apply"),
});
let propsTrack = "";
async function showProps(trackID: string): Promise<void> {
  propsTrack = trackID;
  let placements: PropPlacement[] = [];
  let keepClear: { x: number; y: number; radius: number }[] = [];
  try {
    const shown = trackID ? await api.trackProps(trackID) : null;
    placements = shown?.props ?? [];
    keepClear = shown?.keep_clear ?? [];
  } catch {
    placements = [];
  }
  if (propsTrack !== trackID) return;
  propLayer.keepClear = keepClear;
  await propLayer.set(placements);
  propTool.loaded(placements);
}
const showEditedMap = (runID: string): void => {
  history.replaceState(null, "", `?run=${encodeURIComponent(runID)}`);
  void refreshRuns();
};
const frictionTool = new FrictionTool(
  api,
  scene,
  {
    section: required<HTMLElement>("friction-section"),
    value: required<HTMLInputElement>("friction-value"),
    list: required<HTMLElement>("friction-list"),
    count: required<HTMLElement>("friction-count"),
    undo: required<HTMLButtonElement>("friction-undo"),
    clear: required<HTMLButtonElement>("friction-clear"),
    apply: required<HTMLButtonElement>("friction-apply"),
    status: required<HTMLElement>("friction-status"),
  },
  showEditedMap,
);
const eraseTool = new EraseTool(
  api,
  scene,
  {
    open: required<HTMLButtonElement>("erase-open"),
    panel: required<HTMLElement>("erase-panel"),
    radius: required<HTMLInputElement>("erase-radius"),
    radiusValue: required<HTMLElement>("erase-radius-value"),
    count: required<HTMLElement>("erase-count"),
    undo: required<HTMLButtonElement>("erase-undo"),
    clear: required<HTMLButtonElement>("erase-clear"),
    apply: required<HTMLButtonElement>("erase-apply"),
    close: required<HTMLButtonElement>("erase-close"),
    status: required<HTMLElement>("erase-status"),
  },
  showEditedMap,
  () => {
    player.pause();
    pathEditor.close();
  },
  {
    title: required<HTMLElement>("map-edit-title"),
    eraseTab: required<HTMLButtonElement>("map-edit-tab-erase"),
    frictionTab: required<HTMLButtonElement>("map-edit-tab-friction"),
    eraseSection: required<HTMLElement>("erase-section"),
    frictionSection: required<HTMLElement>("friction-section"),
    friction: frictionTool,
    propsTab: required<HTMLButtonElement>("map-edit-tab-props"),
    propsSection: required<HTMLElement>("props-section"),
    props: propTool,
  },
);
// A reloaded map (after saving an edit, say) brings the open editor back onto it.
scene.onGroundReady = () => {
  propLayer.ground();
  eraseTool.groundReady();
};
const exportMap = required<HTMLButtonElement>("export-map");
exportMap.addEventListener("click", () => {
  const trackID = player.manifest?.track.id;
  if (!trackID) return;
  const link = document.createElement("a");
  link.href = api.exportMapURL(trackID);
  link.download = `${trackID}.zip`;
  link.click();
});
function offerMapTools(trackID: string): void {
  const custom = customMapIDs.has(trackID);
  eraseTool.setTrack(trackID, editsAllowed && trackID !== "", custom);
  exportMap.hidden = !custom;
}
player.addEventListener("loaded", () => {
  const trackID = player.manifest?.track.id ?? "";
  offerMapTools(trackID);
  if (trackID !== propsTrack) void showProps(trackID);
  // A map preview is for exploring: free orbit over the whole map, no car.
  if (scene.isPreview) {
    elements.cameraMode.value = "orbit";
    scene.setCameraMode("orbit");
  }
});

async function detectImports(): Promise<void> {
  try {
    const imports = Boolean((await api.health()).imports);
    editsAllowed = imports;
    mapImport.setAvailable(imports);
    customMapIDs = new Set(imports ? (await api.listMaps()).map((map) => map.track_id) : []);
  } catch {
    editsAllowed = false;
    mapImport.setAvailable(false);
    customMapIDs = new Set();
  }
  offerMapTools(player.manifest?.track.id ?? "");
}

async function refreshRuns(): Promise<void> {
  setStatus("Discovering runs", "");
  try {
    const response = await api.listRuns();
    runs = response.runs;
    const queryRun = new URLSearchParams(location.search).get("run") ?? "";
    // Open on the map of the requested run, or else of the newest run,
    // instead of mixing every map's history into one list.
    populateTracks(runs.find((run) => run.run_id === queryRun)?.track ?? runs[0]?.track ?? "");
    const selected = populateRuns(queryRun);
    if (!selected) {
      setStatus("No completed runs", "error");
      return;
    }
    await selectRun(selected);
  } catch (error: unknown) {
    console.error(error);
    elements.emptyState.hidden = false;
    setStatus("Server unavailable", "error");
  }
}

player.addEventListener("loaded", (event) => {
  const detail = (event as CustomEvent<{
    manifest: RolloutManifest;
    summary: RolloutSummary;
  }>).detail;
  elements.timeline.max = String(Math.max(0, detail.manifest.frame_count - 1));
  elements.timeline.value = "0";
  elements.timeTotal.textContent = formatClock(
    Math.max(0, detail.manifest.frame_count - 1) * detail.manifest.timestep,
  );
  elements.trackKicker.textContent = `${detail.manifest.track.id} · ${detail.manifest.track.version}`;
  elements.runTitle.textContent = runTitle(detail.manifest.run_id, detail.manifest.created_at, detail.summary.termination_reason);
  elements.runTitle.title = detail.manifest.run_id;
  depthViewport.configure(detail.manifest, api);
  lidarPanel.configure(detail.manifest.config);
  scene.setAgents(agentsFromConfig(detail.manifest.config));
  agentsBar.configure(scene.agents);
  updatePlayerState({ playing: player.playing, speed: player.speed, loop: player.loop });
  const overlays = [
    [elements.toggleReference, "reference"],
    [elements.toggleCheckpoints, "checkpoints"],
    [elements.toggleSurface, "surface"],
    [elements.toggleFrustum, "frustum"],
  [elements.toggleFollowed, "followed"],
    [elements.toggleFollowed, "followed"],
  ] as const;
  for (const [input, overlay] of overlays) scene.setOverlay(overlay, input.checked);
});
const engineer = new RaceEngineer(required<HTMLElement>("engineer-bubble"));

/** Races: a chip per car (colour, name, lap, speed); click one to follow it. */
const agentsBar = (() => {
  const bar = required<HTMLElement>("agents-bar");
  let chips: HTMLButtonElement[] = [];
  let lastUpdate = 0;
  const highlight = (): void => {
    chips.forEach((chip, index) => chip.classList.toggle("focused", index === scene.focus));
  };
  return {
    /** Called on switching car; live races also tell the sim (its depth image). */
    onFollow: null as ((index: number) => void) | null,
    configure(agents: AgentInfo[] | null): void {
      bar.replaceChildren();
      chips = [];
      bar.hidden = !agents;
      if (!agents) return;
      chips = agents.map((agent, index) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.style.setProperty("--agent-colour", agent.colour);
        chip.title = `Follow ${agent.name} (${agent.kind})`;
        const dot = document.createElement("span");
        dot.className = "dot";
        const name = document.createElement("span");
        name.textContent = agent.name;
        const stats = document.createElement("span");
        stats.className = "stats";
        chip.append(dot, name, stats);
        chip.addEventListener("click", () => {
          chip.blur();
          scene.setFocus(index);
          highlight();
          this.onFollow?.(index);
          engineer.say(`Following ${agent.name}.`);
        });
        bar.append(chip);
        return chip;
      });
      highlight();
    },
    /** Lap and speed on each chip, a few times a second. */
    update(frame: ReplayFrame): void {
      const now = performance.now();
      if (!chips.length || now - lastUpdate < 200) return;
      lastUpdate = now;
      chips.forEach((chip, index) => {
        const fields = agentFields(frame, index);
        const lap = typeof fields.lap_count === "number" ? fields.lap_count : 0;
        const speed = typeof fields.speed === "number" ? fields.speed : 0;
        const stats = chip.querySelector<HTMLElement>(".stats");
        if (stats) stats.textContent = `lap ${lap} · ${Math.abs(speed).toFixed(1)} m/s`;
      });
      highlight();
    },
  };
})();
player.addEventListener("loaded", () => {
  engineer.reset();
  engineer.welcome();
});
player.addEventListener("frame", (event) => {
  const raw = (event as CustomEvent<PlayerFrameDetail>).detail;
  // Races: the telemetry and engineer follow the car being followed.
  const detail = { ...raw, frame: focusFrame(raw.frame, scene.focus) };
  updateTelemetry(detail);
  agentsBar.update(raw.frame);
  void depthViewport.update(detail.frameIndex);
  if (!scene.isPreview) engineer.observe(detail.frame, detail.frameIndex, player.playing);
});
player.addEventListener("state", (event) => {
  updatePlayerState((event as CustomEvent<PlayerStateDetail>).detail);
});
player.addEventListener("error", (event) => {
  console.error((event as CustomEvent<unknown>).detail);
  setStatus("Playback error", "error");
});

elements.rolloutSelect.addEventListener("change", () => void selectRun(elements.rolloutSelect.value));
elements.trackFilter.addEventListener("change", () => {
  const selected = populateRuns();
  if (selected) void selectRun(selected);
});
elements.downloadRun.addEventListener("click", () => {
  if (!player.manifest) return;
  const anchor = document.createElement("a");
  anchor.href = api.downloadURL(player.manifest.run_id);
  anchor.download = `${player.manifest.run_id}.zip`;
  anchor.click();
});
elements.restart.addEventListener("click", () => player.restart());
elements.stepBack.addEventListener("click", () => player.step(-1));
elements.stepForward.addEventListener("click", () => player.step(1));
elements.playToggle.addEventListener("click", () => player.playPause());
elements.timeline.addEventListener("input", () => {
  player.pause();
  void player.seek(Number(elements.timeline.value), { setClock: true })
    .catch((error: unknown) => player.fail(error));
});
elements.playbackSpeed.addEventListener("change", () => {
  player.setSpeed(Number(elements.playbackSpeed.value));
});
elements.loopToggle.addEventListener("change", () => player.setLoop(elements.loopToggle.checked));
elements.cameraMode.addEventListener("change", () => scene.setCameraMode(elements.cameraMode.value));
elements.trailLength.addEventListener("input", () => {
  scene.setTrailLength(Number(elements.trailLength.value));
});
const overlayBindings = [
  [elements.toggleReference, "reference"],
  [elements.toggleCheckpoints, "checkpoints"],
  [elements.toggleSurface, "surface"],
  [elements.toggleFrustum, "frustum"],
  [elements.toggleLidar, "lidar"],
] as const;
for (const [input, overlay] of overlayBindings) {
  input.addEventListener("change", () => scene.setOverlay(overlay, input.checked));
}
elements.refreshRuns.addEventListener("click", () => void refreshRuns());
elements.togglePhoto.addEventListener("change", () => {
  scene.setPhotoTerrain(elements.togglePhoto.checked);
  try {
    localStorage.setItem(PHOTO_KEY, elements.togglePhoto.checked ? "on" : "off");
  } catch {
    // Storage can be unavailable (private mode); the switch still works.
  }
});

document.addEventListener("keydown", (event) => {
  const typing = document.activeElement instanceof HTMLInputElement
    && ["text", "search", "number"].includes(document.activeElement.type);
  if ((pathEditor.active || eraseTool.active) && !typing && (event.ctrlKey || event.metaKey)
    && event.key.toLowerCase() === "z" && !event.shiftKey) {
    event.preventDefault();
    if (pathEditor.active) pathEditor.undo();
    else eraseTool.undo();
    return;
  }
  if (event.code === "Escape" && pathEditor.active) {
    pathEditor.close();
    return;
  }
  if (event.code === "Escape" && eraseTool.active) {
    eraseTool.close();
    return;
  }
  if (["INPUT", "SELECT", "BUTTON"].includes(document.activeElement?.tagName ?? "")) return;
  if (event.code === "Space") { event.preventDefault(); player.playPause(); }
  if (event.code === "ArrowLeft") { event.preventDefault(); player.step(-1); }
  if (event.code === "ArrowRight") { event.preventDefault(); player.step(1); }
});
// Live keyboard teleop (`roboracer-teleop`): the page loads the live run's
// track and car, then the car follows frames streamed from the running sim.
if (liveMode) {
  document.body.classList.add("live-mode");
  elements.cameraMode.value = "chase";
  const recordButton = required<HTMLButtonElement>("live-record");
  const waypointButton = required<HTMLButtonElement>("live-waypoints");
  const countdown = required<HTMLElement>("live-countdown");
  const badge = document.querySelector<HTMLElement>(".live-badge");
  recordButton.hidden = false;
  waypointButton.hidden = false;
  let drive: LiveDrive | null = null;
  let recording = false;
  let waypoints = false;
  let counting = 0;

  const showRecording = (): void => {
    recordButton.classList.toggle("recording", recording);
    recordButton.textContent = recording ? "■ Stop recording" : "● Record drive";
    waypointButton.classList.toggle("recording", waypoints);
    waypointButton.textContent = waypoints
      ? "■ Stop waypoint record"
      : counting
        ? "Starting…"
        : "Record waypoints";
    waypointButton.disabled = counting > 0;
    badge?.classList.toggle("recording", recording || waypoints);
  };

  recordButton.addEventListener("click", () => {
    recordButton.blur();
    drive?.command(recording ? "record_stop" : "record_start");
  });
  waypointButton.addEventListener("click", () => {
    waypointButton.blur();
    if (!drive || counting) return;
    if (waypoints) {
      drive.command("waypoints_stop");
      return;
    }
    engineer.say("All trajectory waypoints will be recorded now, with your speed at each one.");
    counting = 3;
    showRecording();
    const tick = (): void => {
      countdown.hidden = false;
      countdown.textContent = counting > 0 ? String(counting) : "GO";
      countdown.classList.remove("tick");
      void countdown.offsetWidth; // restart the animation
      countdown.classList.add("tick");
      if (counting === 0) {
        drive?.command("waypoints_start");
        window.setTimeout(() => { countdown.hidden = true; }, 700);
        showRecording();
        return;
      }
      counting -= 1;
      window.setTimeout(tick, 1000);
    };
    tick();
  });

  const describe = (event: LiveEvent): string | null => {
    const reason = String(event.reason ?? "").replaceAll("_", " ");
    switch (event.event) {
      case "ended":
        return event.name !== undefined
          ? `${String(event.name)}: run ended (${reason}). Back to the grid.`
          : `Drive ended (${reason}). Back to the start line.`;
      case "record_started":
        return "Recording this drive.";
      case "record_saved":
        return `Drive saved as ${String(event.run_id)} (${String(event.seconds)} s). Open it from the rollout list in roboracer-viewer.`;
      case "record_saving":
        return null;
      case "record_discarded":
        return "Recording stopped under a second in, so nothing was saved.";
      case "waypoints_started":
        return `Recording waypoints every ${String(event.spacing)} m. Press Stop waypoint record when done.`;
      case "waypoints_saved":
        return `Saved ${String(event.waypoints)} waypoints (${String(event.length_m)} m) as "${String(event.name)}" to ${String(event.file)}. Use it with run_pure_pursuit.py --path ${String(event.name)}.`;
      case "waypoints_discarded":
        return `Waypoints not saved: ${String(event.reason)}.`;
      case "placed": {
        // Yaw against the track: 0° points along it (forward), and by the
        // right-hand rule about the up axis, positive turns left
        // (counter-clockwise seen from above), negative turns right.
        // Same measure as the readout shown while aiming, so the two agree.
        const local = scene.trackRelativeYaw(Number(event.x), Number(event.y), Number(event.yaw));
        const relative = local !== null
          ? (local * 180) / Math.PI
          : Number(event.track_relative_deg ?? Number.NaN);
        const where = `x ${Number(event.x).toFixed(2)} m, y ${Number(event.y).toFixed(2)} m`;
        if (!Number.isFinite(relative)) return `Placed at ${where}.`;
        const yaw = Math.round(relative);
        const sense = yaw === 0 ? "pointing along the track" : yaw > 0 ? "turned left" : "turned right";
        const who = event.name !== undefined ? `${String(event.name)} placed` : "Car placed";
        return `${who} at ${where}, yaw ${yaw > 0 ? "+" : ""}${yaw}° (${sense}; 0° = forward along the track, + = counter-clockwise).`;
      }
      case "props_rebuilding":
        return "Making your props solid in the background. Keep driving.";
      case "props_applied":
        return event.restarted === true
          ? "Your props are solid now. Back to the start line."
          : "Your props are solid now.";
      case "error":
        return `Something went wrong (${String(event.command)}): ${String(event.reason)}`;
      default:
        return null;
    }
  };

  let started = false;
  const playControls = required<HTMLElement>("live-play");
  const pauseButton = required<HTMLButtonElement>("live-pause");
  const rateSelect = required<HTMLSelectElement>("live-rate");
  const achievedOutput = required<HTMLOutputElement>("live-achieved");
  const showPlayback = (rate: LiveRate, paused: boolean, achieved: number): void => {
    pauseButton.textContent = paused ? "▶ Resume" : "⏸ Pause";
    pauseButton.classList.toggle("paused", paused);
    const value = String(rate);
    if (rateSelect.value !== value && document.activeElement !== rateSelect) {
      if (![...rateSelect.options].some((option) => option.value === value)) {
        rateSelect.add(new Option(`${value}×`, value));
      }
      rateSelect.value = value;
    }
    const shown = achieved >= 10 ? achieved.toFixed(0) : achieved.toFixed(2);
    achievedOutput.textContent = paused
      ? "paused"
      : achieved > 0
        ? `running ${shown}× real time`
        : "—";
    // Red while the sim runs slower than the requested speed (∞ max has no target).
    const behind = !paused && achieved > 0 && typeof rate === "number" && Number(shown) < rate;
    achievedOutput.classList.toggle("behind", behind);
  };
  const tuneBox = required<HTMLElement>("live-tune");
  const speedOutput = required<HTMLOutputElement>("tune-speed");
  const sensitivityOutput = required<HTMLOutputElement>("tune-sensitivity");
  let shownLimits: LiveLimits | null = null;
  const showLimits = (limits: LiveLimits): void => {
    const changed = (kind: TuneKind): boolean => shownLimits !== null && (kind === "speed"
      ? shownLimits.speed_limit !== limits.speed_limit
      : shownLimits.sensitivity !== limits.sensitivity);
    speedOutput.textContent = `${limits.speed_limit.toFixed(1)} m/s`;
    sensitivityOutput.textContent = `${limits.sensitivity.toFixed(2)}×`;
    tuneBox.querySelectorAll<HTMLButtonElement>("[data-tune]").forEach((button) => {
      const up = button.dataset.step === "1";
      const atEdge = button.dataset.tune === "speed"
        ? (up ? limits.speed_limit >= limits.speed_ceiling : limits.speed_limit <= Math.min(0.5, limits.speed_ceiling))
        : (up ? limits.sensitivity >= SENSITIVITY_RANGE[1] : limits.sensitivity <= SENSITIVITY_RANGE[0]);
      button.disabled = atEdge;
      if (button.dataset.tune === "speed" && up) {
        button.title = atEdge
          ? `At the most this car was started with (${limits.speed_ceiling.toFixed(1)} m/s)`
          : "Raise top speed (+)";
      }
    });
    for (const kind of ["speed", "sensitivity"] as const) {
      if (!changed(kind)) continue;
      const group = (kind === "speed" ? speedOutput : sensitivityOutput).parentElement;
      group?.classList.remove("bumped");
      void group?.offsetWidth;
      group?.classList.add("bumped");
      window.setTimeout(() => group?.classList.remove("bumped"), 350);
    }
    shownLimits = limits;
  };
  player.addEventListener("loaded", async () => {
    if (started || !player.manifest) return;
    started = true;
    const timestep = player.manifest.timestep;
    // Live play of a policy, or keyboard teleop.
    const info = await fetch("/api/live")
      .then((response) => (response.ok ? response.json() : {}))
      .catch(() => ({})) as {
        mode?: string;
        policy?: string;
        rate?: LiveRate;
        paused?: boolean;
        agents?: AgentInfo[] | null;
        limits?: LiveLimits | null;
      };
    const race = info.mode === "race";
    const youDrive = race && (info.agents ?? []).some((agent) => agent.keyboard);
    // A policy drives every car: keys only pause and restart.
    const policyMode = info.mode === "policy" || (race && !youDrive);
    if (race) {
      // Follow your own car if you drive one.
      const yours = (info.agents ?? []).findIndex((agent) => agent.keyboard);
      if (yours > 0) {
        scene.setFocus(yours);
        agentsBar.configure(scene.agents);
      }
      agentsBar.onFollow = (index) => drive?.follow(index);
    }
    if (policyMode || race) {
      waypointButton.textContent = "Record waypoints";
      recordButton.textContent = "● Record run";
      playControls.hidden = false;
      showPlayback(info.rate ?? 1, info.paused === true, 0);
    }
    if (policyMode) {
      required<HTMLElement>("live-keys").hidden = true;
      required<HTMLElement>("live-help").hidden = true;
    }
    if (race) {
      const count = info.agents?.length ?? 0;
      engineer.say(
        youDrive
          ? `Race: you and ${count - 1} other car${count > 2 ? "s" : ""}. Drive with WASD; click a car below to follow it.`
          : `Race: ${count} cars. Click a car below to follow it; Space pauses.`,
      );
    } else if (policyMode) {
      engineer.say(`Live play: ${info.policy ?? "the policy"} is driving. Space pauses; pick a speed below.`);
    }
    let latestLive: { raw: ReplayFrame; frame: ReplayFrame; index: number; time: number } | null =
      null;
    let liveTelemetryPending = 0;
    drive = new LiveDrive(scene, required<HTMLElement>("live-hud"), timestep, {
      frame(raw, index) {
        const timestep = player.manifest?.timestep ?? 0.02;
        const frame = focusFrame(raw, scene.focus);
        player.chartLive(index * timestep, frame, scene.focus);
        if (!scene.isPreview) engineer.observe(frame, index, true);
        // The panel's numbers and the cars bar: once per screen frame with
        // the newest values, not on every streamed frame (up to 50 a second
        // of text rewrites and layout on the page's main thread).
        latestLive = { raw, frame, index, time: index * timestep };
        if (!liveTelemetryPending) {
          liveTelemetryPending = requestAnimationFrame(() => {
            liveTelemetryPending = 0;
            const latest = latestLive;
            if (!latest) return;
            updateTelemetry({ frame: latest.frame, frameIndex: latest.index, time: latest.time });
            agentsBar.update(latest.raw);
          });
        }
      },
      depth(values) {
        depthViewport.showValues(values);
      },
      event(event) {
        const text = describe(event);
        if (text) engineer.say(text);
      },
      recording(nowRecording, nowWaypoints) {
        recording = nowRecording;
        waypoints = nowWaypoints;
        if (nowWaypoints) counting = 0;
        showRecording();
      },
      status(text, state) {
        const label = race
          ? `Live · race of ${info.agents?.length ?? 0} cars`
          : `Live · ${info.policy ?? "policy"}`;
        setStatus((policyMode || race) && state === "ready" ? label : text, state);
      },
      playback(rate, paused, achieved) {
        if (policyMode) showPlayback(rate, paused, achieved);
      },
      limits(limits) {
        if (!policyMode) showLimits(limits);
      },
    }, policyMode ? "policy" : "teleop");
    if (policyMode && info.rate !== undefined) drive.setRate(info.rate);
    const playDrive = drive;
    if (!policyMode && info.limits) {
      tuneBox.hidden = false;
      drive.setLimits(info.limits);
      tuneBox.querySelectorAll<HTMLButtonElement>("[data-tune]").forEach((button) => {
        button.addEventListener("click", () => {
          playDrive.adjust(button.dataset.tune as TuneKind, button.dataset.step === "1" ? 1 : -1);
          // Keep keyboard focus on the scene so Space still brakes, not clicks.
          button.blur();
        });
      });
    }
    pauseButton.addEventListener("click", () => {
      pauseButton.blur();
      playDrive.setPaused(!playDrive.isPaused);
      showPlayback(rateSelect.value === "max" ? "max" : Number(rateSelect.value), playDrive.isPaused, 0);
    });
    rateSelect.addEventListener("change", () => {
      const rate: LiveRate = rateSelect.value === "max" ? "max" : Number(rateSelect.value);
      playDrive.setRate(rate);
      rateSelect.blur();
    });
    drive.start();
    const liveDrive = drive;
    scene.startPlacement(
      (x, y, yaw, agent) => liveDrive.place(x, y, yaw, scene.agents ? agent : undefined),
      (active) => {
        liveDrive.setPlacing(active);
        if (active) {
          engineer.say("Car picked up. Click where it should go, or press and drag to aim it. Esc cancels.");
        }
      },
    );
    showRecording();
  });
  window.addEventListener("beforeunload", () => drive?.stop());
}

window.addEventListener("beforeunload", () => {
  player.dispose();
  scene.dispose();
  depthViewport.dispose();
  elevation.destroy();
});

void detectImports();
void refreshRuns();
