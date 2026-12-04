import type { ReplayAPI } from "./api";
import type { CheckpointEditLayer, PathEditLayer } from "./pathlayer";
import type { SavedPath } from "./types";

export interface PathEditorElements {
  panel: HTMLElement;
  close: HTMLButtonElement;
  count: HTMLElement;
  length: HTMLElement;
  /** Number of checkpoints being edited (optional). */
  checkpoints?: HTMLElement;
  countRange: HTMLInputElement;
  countInput: HTMLInputElement;
  name: HTMLInputElement;
  kind: HTMLSelectElement;
  overwrite: HTMLInputElement;
  save: HTMLButtonElement;
  status: HTMLElement;
  savedCount: HTMLElement;
  savedList: HTMLUListElement;
  reset: HTMLButtonElement;
  done: HTMLButtonElement;
  /** Starts and finishes drawing a new line by clicking (optional). */
  draw?: HTMLButtonElement;
}

/** Scene operations the editor needs (implemented by `ReplayScene`). */
export interface PathEditorScene {
  readonly reference: number[][] | null;
  startPathEdit(
    points: number[][] | null,
    onChange: (points: number[][]) => void,
  ): PathEditLayer | null;
  stopPathEdit(): void;
  readonly checkpointLayer?: CheckpointEditLayer | null;
  readonly checkpointFractions?: number[];
  onCheckpointsChange?: ((fractions: number[]) => void) | null;
  onCheckpointTripleClick?: (() => void) | null;
}

/** About one waypoint every two metres, within a hand-editable range. */
export function defaultWaypointCount(lengthMetres: number): number {
  return Math.max(12, Math.min(150, Math.round(lengthMetres / 2)));
}

/**
 * Left-side waypoint path editor: respace, drag, delete, insert, and save
 * a raceline or centre line by name for the run's track.
 */
export class PathEditor {
  private layer: PathEditLayer | null = null;
  private trackID = "";
  /** Shape that respacing starts from: the latest manual edit. */
  private base: number[][] = [];
  private respacing = false;

  constructor(
    private readonly api: ReplayAPI,
    private readonly scene: PathEditorScene,
    private readonly elements: PathEditorElements,
    private readonly onOpen: () => void = () => undefined,
  ) {
    elements.close.addEventListener("click", () => this.close());
    elements.done.addEventListener("click", () => this.close());
    elements.reset.addEventListener("click", () => this.resetToReference());
    elements.countRange.addEventListener("input", () => this.respace(Number(elements.countRange.value)));
    elements.countInput.addEventListener("change", () => this.respace(Number(elements.countInput.value)));
    elements.save.addEventListener("click", () => void this.save());
    elements.draw?.addEventListener("click", () => this.toggleDrawing());
    scene.onCheckpointsChange = (fractions) => this.syncCheckpoints(fractions.length);
    // A triple-click adds a checkpoint; its first double-click may have added
    // or removed a waypoint, which is undone.
    scene.onCheckpointTripleClick = () => {
      if (this.layer && performance.now() - this.layer.lastDoubleClickChange < 800) {
        this.layer.undo();
      }
    };
  }

  private syncCheckpoints(count: number): void {
    if (this.elements.checkpoints) this.elements.checkpoints.textContent = String(count);
  }

  get active(): boolean {
    return this.layer !== null;
  }

  /** Enter edit mode on the loaded run's reference line. */
  open(trackID: string): boolean {
    this.trackID = trackID;
    this.layer = this.scene.startPathEdit(null, (points) => this.changed(points));
    if (!this.layer) return false;
    this.layer.onNotice = (text) => this.setStatus(text);
    this.onOpen();
    this.elements.panel.hidden = false;
    this.base = this.layer.mujocoPoints();
    this.respace(defaultWaypointCount(this.layer.length));
    this.setStatus("");
    this.syncDrawButton();
    this.syncCheckpoints(this.scene.checkpointLayer?.fractions.length ?? 0);
    void this.refreshSaved();
    return true;
  }

  /** Start drawing a new line by clicking the ground, or finish it. */
  toggleDrawing(): void {
    if (!this.layer) return;
    if (this.layer.drawing) {
      this.layer.finishDrawing();
      this.setStatus(
        this.layer.count >= 3
          ? `New line: ${this.layer.count} waypoints. Drag to adjust, then save it.`
          : "A line needs at least 3 waypoints: Ctrl+Z brings the old one back.",
      );
    } else {
      this.layer.startDrawing();
      this.setStatus("Click the ground to place waypoints in driving order (drag still moves the camera). Double-click a waypoint or Ctrl+Z removes it.");
    }
    this.syncDrawButton();
  }

  private syncDrawButton(): void {
    const button = this.elements.draw;
    if (!button) return;
    const drawing = this.layer?.drawing ?? false;
    button.textContent = drawing ? "Finish drawing" : "Draw new line";
    button.classList.toggle("recording", drawing);
  }

  close(): void {
    this.scene.stopPathEdit();
    this.layer = null;
    this.elements.panel.hidden = true;
    this.syncDrawButton();
  }

  /** Undo the last waypoint drag, delete, or insert (Ctrl+Z). */
  undo(): boolean {
    const undone = this.layer?.undo() ?? false;
    if (undone) this.setStatus("Undid the last change.");
    return undone;
  }

  /** Points of the path being edited (MuJoCo coordinates). */
  points(): number[][] {
    return this.layer?.mujocoPoints() ?? [];
  }

  respace(count: number): void {
    if (!this.layer || !Number.isFinite(count)) return;
    const n = Math.max(3, Math.min(2000, Math.round(count)));
    this.respacing = true;
    this.layer.setPoints(this.base);
    this.layer.setCount(n);
    this.respacing = false;
    this.syncStats();
  }

  private changed(points: number[][]): void {
    // Manual edits (drag, delete, insert) become the new shape to respace.
    if (!this.respacing) this.base = points;
    this.syncStats();
  }

  private syncStats(): void {
    if (!this.layer) return;
    const count = this.layer.count;
    this.elements.count.textContent = String(count);
    this.elements.length.textContent = this.layer.length.toFixed(1);
    this.elements.countRange.max = String(Math.max(400, count));
    this.elements.countRange.value = String(count);
    this.elements.countInput.value = String(count);
  }

  private resetToReference(): void {
    const reference = this.scene.reference;
    if (!this.layer || !reference) return;
    if (this.layer.drawing) this.layer.finishDrawing();
    this.syncDrawButton();
    this.base = reference;
    this.respace(defaultWaypointCount(this.layer.length));
    this.scene.checkpointLayer?.setFractions(this.scene.checkpointFractions ?? []);
    this.setStatus("Reset to the run's centre line.");
  }

  private setStatus(text: string): void {
    this.elements.status.textContent = text;
  }

  async save(): Promise<SavedPath | null> {
    const name = this.elements.name.value.trim();
    if (!this.layer) return null;
    if (!name) {
      this.setStatus("Give the path a name first.");
      this.elements.name.focus();
      return null;
    }
    this.elements.save.disabled = true;
    try {
      const saved = await this.api.savePath(this.trackID, {
        name,
        kind: this.elements.kind.value,
        points: this.points(),
        overwrite: this.elements.overwrite.checked,
        checkpoints: this.scene.checkpointLayer?.fractions,
      });
      this.setStatus(
        `Saved “${saved.name}” · ${saved.kind} · ${saved.waypoints} waypoints · ${saved.length_m.toFixed(1)} m`,
      );
      void this.refreshSaved();
      return saved;
    } catch (error: unknown) {
      this.setStatus(error instanceof Error ? error.message : String(error));
      return null;
    } finally {
      this.elements.save.disabled = false;
    }
  }

  async refreshSaved(): Promise<void> {
    let saved: SavedPath[] = [];
    try {
      saved = await this.api.listPaths(this.trackID);
    } catch {
      saved = [];
    }
    this.elements.savedCount.textContent = saved.length ? `(${saved.length})` : "";
    this.elements.savedList.replaceChildren(
      ...saved.map((path) => {
        const row = document.createElement("li");
        const text = document.createElement("div");
        const title = document.createElement("strong");
        title.textContent = path.name;
        const meta = document.createElement("small");
        meta.textContent = `${path.kind} · ${path.waypoints} pts · ${path.length_m.toFixed(1)} m`;
        text.append(title, meta);
        const load = document.createElement("button");
        load.type = "button";
        load.className = "quiet-button small";
        load.textContent = "Edit";
        load.addEventListener("click", () => void this.loadSaved(path));
        row.append(text, load);
        return row;
      }),
    );
  }

  private async loadSaved(path: SavedPath): Promise<void> {
    if (!this.layer) return;
    try {
      const { points, checkpoints } = await this.api.loadSavedPath(this.trackID, path.name);
      if (checkpoints?.length) this.scene.checkpointLayer?.setFractions(checkpoints);
      this.base = points;
      this.respacing = true;
      this.layer.setPoints(points);
      this.respacing = false;
      this.syncStats();
      this.elements.name.value = path.name;
      this.elements.kind.value = path.kind;
      this.setStatus(`Editing saved path “${path.name}”.`);
    } catch (error: unknown) {
      this.setStatus(error instanceof Error ? error.message : String(error));
    }
  }
}
