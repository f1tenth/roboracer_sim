import type { ReplayAPI } from "./api";
import {
  PropEditLayer,
  type PropHost,
  type PropLayer,
  clampScale,
  wrapAngle,
} from "./props";
import type { PropPlacement, PropType } from "./types";

export interface PropToolElements {
  grid: HTMLElement;
  size: HTMLInputElement;
  sizeValue: HTMLElement;
  selected: HTMLElement;
  selectedName: HTMLElement;
  yaw: HTMLInputElement;
  yawValue: HTMLElement;
  scale: HTMLInputElement;
  scaleValue: HTMLElement;
  duplicate: HTMLButtonElement;
  remove: HTMLButtonElement;
  count: HTMLElement;
  status: HTMLElement;
  clear: HTMLButtonElement;
  apply: HTMLButtonElement;
}

const SAVE_DELAY_MS = 400;
const HISTORY = 50;

/**
 * The map editor's Assets tab: a library of trackside props to place on the
 * map. Every change saves itself (a moment later); in live teleop "Make solid
 * now" rebuilds the sim's physics with them.
 */
export class PropTool {
  private editor: PropEditLayer | null = null;
  private trackID = "";
  private cards = new Map<string, HTMLButtonElement>();
  private saveTimer = 0;
  private saving: Promise<void> = Promise.resolve();
  private history: PropPlacement[][] = [];
  private liveApply = false;

  constructor(
    private readonly api: ReplayAPI,
    private readonly host: () => PropHost | null,
    private readonly layer: PropLayer,
    private readonly elements: PropToolElements,
  ) {
    elements.size.addEventListener("input", () => {
      const scale = clampScale(Number(elements.size.value) || 1);
      elements.sizeValue.textContent = `${scale.toFixed(2)}×`;
      this.editor?.setScale(scale);
    });
    elements.sizeValue.textContent = `${Number(elements.size.value).toFixed(2)}×`;
    elements.yaw.addEventListener("input", () => {
      const degrees = Number(elements.yaw.value) || 0;
      elements.yawValue.textContent = `${degrees.toFixed(0)}°`;
      this.editor?.editSelected({ yaw: (degrees * Math.PI) / 180 });
    });
    elements.scale.addEventListener("input", () => {
      const scale = clampScale(Number(elements.scale.value) || 1);
      elements.scaleValue.textContent = `${scale.toFixed(2)}×`;
      this.editor?.editSelected({ scale });
    });
    elements.duplicate.addEventListener("click", () => this.editor?.duplicateSelected());
    elements.remove.addEventListener("click", () => this.editor?.deleteSelected());
    elements.clear.addEventListener("click", () => {
      if (!this.layer.placements.length) return;
      if (window.confirm(`Remove all ${this.layer.placements.length} props from this map?`)) {
        this.editor?.clearAll();
      }
    });
    elements.apply.addEventListener("click", () => void this.apply());
  }

  get active(): boolean {
    return this.editor !== null;
  }

  /** Show the library and edit `trackID`'s props. */
  async start(trackID: string): Promise<void> {
    this.stop();
    const host = this.host();
    if (!host) return;
    this.trackID = trackID;
    this.history = [];
    this.editor = new PropEditLayer(host, this.layer, {
      changed: (placements) => this.changed(placements),
      selected: (index) => this.showSelected(index),
      blocked: (message) => {
        this.elements.status.textContent = message;
      },
    });
    this.editor.setScale(Number(this.elements.size.value) || 1);
    this.showCount();
    this.showSelected(-1);
    try {
      const catalog = await this.layer.library.load();
      this.liveApply = catalog.live_apply;
      this.elements.apply.hidden = !this.liveApply;
      this.buildCards(catalog.categories, catalog.props);
    } catch (error: unknown) {
      this.elements.status.textContent = `Could not load the prop library: ${String(error)}`;
    }
  }

  stop(): void {
    this.editor?.dispose();
    this.editor = null;
    this.markArmed(null);
  }

  /** Ctrl+Z: back to the props before the last change. */
  undo(): void {
    const previous = this.history.pop();
    if (!previous || !this.editor) return;
    this.editor.select(-1);
    void this.layer.set(previous);
    this.scheduleSave(previous);
    this.showCount(previous.length);
  }

  private changed(placements: PropPlacement[]): void {
    this.history.push(this.lastSaved);
    if (this.history.length > HISTORY) this.history.shift();
    this.lastSaved = placements.map((placement) => ({ ...placement }));
    this.showCount(placements.length);
    this.scheduleSave(placements);
  }

  /** The placements as of the last change (the undo point for the next one). */
  private lastSaved: PropPlacement[] = [];

  /** The map's props were (re)loaded: they are the new undo baseline. */
  loaded(placements: PropPlacement[]): void {
    this.lastSaved = placements.map((placement) => ({ ...placement }));
    this.history = [];
    this.showCount(placements.length);
  }

  private scheduleSave(placements: PropPlacement[]): void {
    window.clearTimeout(this.saveTimer);
    this.elements.status.textContent = "Saving…";
    const trackID = this.trackID;
    this.saveTimer = window.setTimeout(() => {
      this.saving = this.saving.then(async () => {
        try {
          await this.api.saveTrackProps(trackID, placements);
          this.elements.status.textContent = this.liveApply
            ? `Saved. Make solid now to drive into ${placements.length === 1 ? "it" : "them"}.`
            : "Saved. Props are solid whenever this map is driven or trained on.";
        } catch (error: unknown) {
          this.elements.status.textContent = error instanceof Error ? error.message : String(error);
        }
      });
    }, SAVE_DELAY_MS);
  }

  private async apply(): Promise<void> {
    this.elements.apply.disabled = true;
    window.clearTimeout(this.saveTimer);
    try {
      await this.api.saveTrackProps(this.trackID, this.layer.placements);
      await this.saving;
      const result = await this.api.applyTrackProps(this.trackID);
      this.elements.status.textContent = result.status === "rebuilding"
        ? "Making your props solid in the background (10–40 s): keep driving. When they are ready, the view reloads with the car at the start line."
        : result.detail;
    } catch (error: unknown) {
      this.elements.status.textContent = error instanceof Error ? error.message : String(error);
    } finally {
      window.setTimeout(() => { this.elements.apply.disabled = false; }, 3000);
    }
  }

  private showCount(count = this.layer.placements.length): void {
    this.elements.count.textContent = String(count);
    this.elements.clear.disabled = count === 0;
  }

  private showSelected(index: number): void {
    const placement = this.layer.placements[index];
    const type = placement ? this.layer.library.type(placement.type) : undefined;
    this.elements.selected.hidden = !placement;
    if (!placement) {
      if (!this.editor?.armedType) this.markArmed(null);
      return;
    }
    this.markArmed(null);
    this.elements.selectedName.textContent = type?.name ?? placement.type;
    const degrees = Math.round((wrapAngle(placement.yaw) * 180) / Math.PI);
    // Leave a slider alone while it is being dragged (it is the source).
    if (document.activeElement !== this.elements.yaw) this.elements.yaw.value = String(degrees);
    this.elements.yawValue.textContent = `${degrees}°`;
    if (document.activeElement !== this.elements.scale) {
      this.elements.scale.value = String(placement.scale);
    }
    this.elements.scaleValue.textContent = `${placement.scale.toFixed(2)}×`;
  }

  private markArmed(type: string | null): void {
    for (const [id, card] of this.cards) {
      const on = id === type;
      card.classList.toggle("armed", on);
      card.setAttribute("aria-pressed", String(on));
    }
  }

  private buildCards(categories: string[], props: PropType[]): void {
    if (this.cards.size) return;
    const grid = this.elements.grid;
    grid.replaceChildren();
    for (const category of categories) {
      const members = props.filter((prop) => prop.category === category);
      if (!members.length) continue;
      const heading = document.createElement("p");
      heading.className = "props-category";
      heading.textContent = category;
      grid.append(heading);
      for (const prop of members) grid.append(this.card(prop));
    }
  }

  private card(prop: PropType): HTMLButtonElement {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "prop-card";
    card.draggable = true;
    card.setAttribute("aria-pressed", "false");
    const [x, y, z] = prop.size;
    card.title = `${prop.name}\n${prop.description}\n${x.toFixed(2)} × ${y.toFixed(2)} × ${z.toFixed(2)} m at 1×`;
    const picture = document.createElement("img");
    picture.alt = "";
    // Pre-rendered pictures: the page draws nothing to show the library.
    picture.loading = "lazy";
    picture.decoding = "async";
    picture.src = this.api.propThumbnailURL(prop.id);
    picture.width = 64;
    picture.height = 64;
    const label = document.createElement("span");
    label.textContent = prop.name;
    card.append(picture, label);
    card.addEventListener("click", () => {
      const next = this.editor?.armedType === prop.id ? null : prop.id;
      void this.editor?.arm(next);
      this.markArmed(next);
      card.blur();
    });
    card.addEventListener("dragstart", (event) => {
      event.dataTransfer?.setData("application/x-roboracer-prop", prop.id);
      if (event.dataTransfer) event.dataTransfer.effectAllowed = "copy";
      if (picture.src) event.dataTransfer?.setDragImage(picture, 32, 32);
    });
    this.cards.set(prop.id, card);
    return card;
  }
}
