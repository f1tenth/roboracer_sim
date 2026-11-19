import "./styles.css";

import { ReplayAPI } from "./api";
import { DepthViewport } from "./depth";
import { ElevationProfile } from "./elevation";
import { RaceEngineer } from "./engineer";
import { EraseTool } from "./erase";
import { MapImportDialog } from "./mapimport";
import { PathEditor } from "./patheditor";
import { latestPerTrack } from "./runs";
import { ReplayPlayer } from "./player";
import { ReplayScene } from "./scene";
import type {
  FrameValue,
  PlayerFrameDetail,
  PlayerStateDetail,
  ReplayFrame,
  RolloutManifest,
  RolloutSummary,
  RunDiscovery,
} from "./types";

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

function updateTelemetry({ frame, frameIndex, time }: PlayerFrameDetail): void {
  const lap = scalar(frame.lap_count);
  elements.metricSpeed.textContent = speed(frame)?.toFixed(2) ?? "—";
  elements.metricProgress.textContent = fixed(frame.progress, 3);
  const position = vector(frame.position);
  elevation.update(
    scalar(frame.progress),
    position && position[0] !== null && position[1] !== null
      ? [position[0] ?? 0, position[1] ?? 0]
      : null,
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
    history.replaceState(null, "", `?run=${encodeURIComponent(runID)}`);
    elements.downloadRun.disabled = false;
    setStatus("Local replay", "ready");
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
  },
  // Editing pauses playback so the car stays put.
  () => player.pause(),
);
// Double-click the centre line to edit it.
scene.onReferenceDoubleClick = () => {
  if (player.manifest) pathEditor.open(player.manifest.track.id);
};
player.addEventListener("loaded", () => pathEditor.close());

// Custom maps (editable on a local server) by track ID.
let customMapIDs = new Set<string>();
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
  (runID) => {
    history.replaceState(null, "", `?run=${encodeURIComponent(runID)}`);
    void refreshRuns();
  },
  () => {
    player.pause();
    pathEditor.close();
  },
);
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
  eraseTool.setTrack(trackID, custom);
  exportMap.hidden = !custom;
}
player.addEventListener("loaded", () => {
  const trackID = player.manifest?.track.id ?? "";
  offerMapTools(trackID);
  // A map preview is for exploring: free orbit over the whole map, no car.
  if (scene.isPreview) {
    elements.cameraMode.value = "orbit";
    scene.setCameraMode("orbit");
  }
});

async function detectImports(): Promise<void> {
  try {
    const imports = Boolean((await api.health()).imports);
    mapImport.setAvailable(imports);
    customMapIDs = new Set(imports ? (await api.listMaps()).map((map) => map.track_id) : []);
  } catch {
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
  elements.runTitle.textContent = `${detail.manifest.run_id} — ${detail.summary.termination_reason}`;
  depthViewport.configure(detail.manifest, api);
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
player.addEventListener("loaded", () => {
  engineer.reset();
  engineer.welcome();
});
player.addEventListener("frame", (event) => {
  const detail = (event as CustomEvent<PlayerFrameDetail>).detail;
  updateTelemetry(detail);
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
window.addEventListener("beforeunload", () => {
  player.dispose();
  scene.dispose();
  depthViewport.dispose();
  elevation.destroy();
});

void detectImports();
void refreshRuns();
