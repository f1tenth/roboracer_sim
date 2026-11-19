import type { ReplayAPI } from "./api";
import type { ImportJob, ImportOptions } from "./types";

export interface MapImportElements {
  openButton: HTMLButtonElement;
  dialog: HTMLDialogElement;
  form: HTMLFormElement;
  file: HTMLInputElement;
  /** Optional Gaussian splat (.ply / .usdz) that colours the meshes. */
  splat?: HTMLInputElement;
  name: HTMLInputElement;
  up: HTMLSelectElement;
  units: HTMLSelectElement;
  route: HTMLSelectElement;
  submit: HTMLButtonElement;
  cancel: HTMLButtonElement;
  status: HTMLElement;
  bar: HTMLProgressElement;
  result: HTMLElement;
}

/** Map names become track IDs: lowercase letters, digits, and underscores. */
export function suggestedName(fileName: string): string {
  const stem = fileName.replace(/\.[^.]+$/, "");
  const slug = stem.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  return (/^\d/.test(slug) ? `map_${slug}` : slug).slice(0, 64);
}

/**
 * "Add Custom Map" dialog: upload one OBJ mesh, or several sharing one
 * coordinate frame to stitch, follow the conversion into a custom map, then
 * hand the finished preview run back to the replay list.
 */
export class MapImportDialog {
  private busy = false;

  constructor(
    private readonly api: ReplayAPI,
    private readonly elements: MapImportElements,
    private readonly onReady: (job: ImportJob) => void,
    private readonly pollMs = 1000,
  ) {
    elements.openButton.addEventListener("click", () => this.open());
    elements.cancel.addEventListener("click", () => this.close());
    elements.file.addEventListener("change", () => {
      const file = elements.file.files?.[0];
      if (file && !elements.name.value) elements.name.value = suggestedName(file.name);
    });
    elements.form.addEventListener("submit", (event) => {
      event.preventDefault();
      void this.submit();
    });
  }

  /** Show the button only when the server accepts imports. */
  setAvailable(available: boolean): void {
    this.elements.openButton.hidden = !available;
  }

  open(): void {
    if (this.busy) {
      this.showDialog();
      return;
    }
    this.elements.form.reset();
    this.elements.name.value = "";
    this.setStatus(
      "Choose one or more .obj meshes in the same coordinate frame (e.g. a ZED export, or a floor plus its walls).",
      0,
      false,
    );
    this.elements.result.textContent = "";
    this.elements.submit.disabled = false;
    this.showDialog();
  }

  close(): void {
    if (typeof this.elements.dialog.close === "function") this.elements.dialog.close();
    else this.elements.dialog.removeAttribute("open");
  }

  private showDialog(): void {
    if (typeof this.elements.dialog.showModal === "function") {
      if (!this.elements.dialog.open) this.elements.dialog.showModal();
    } else {
      this.elements.dialog.setAttribute("open", "");
    }
  }

  private setStatus(text: string, fraction: number, active: boolean): void {
    this.elements.status.textContent = text;
    this.elements.bar.value = Math.max(0, Math.min(1, fraction));
    this.elements.bar.hidden = !active;
  }

  /** Load a map exported with "Export Map". */
  private async restore(file: File, name: string): Promise<void> {
    try {
      this.setStatus("Loading exported map…", 0.5, true);
      const restored = await this.api.restoreMap(file, name);
      this.setStatus(`Map “${restored.track_id}” is ready.`, 1, false);
      this.elements.result.textContent = `Run any example on it with --track ${restored.track_id}`;
      this.onReady({
        job_id: "restore", name: restored.track_id, state: "done", stage: "Ready", progress: 1,
        message: "", track_id: restored.track_id, run_id: restored.run_id, lap_length_m: null,
        route: "restored",
      });
    } catch (error: unknown) {
      this.setStatus(error instanceof Error ? error.message : String(error), 0, false);
      this.elements.submit.disabled = false;
    } finally {
      this.busy = false;
    }
  }

  async submit(): Promise<void> {
    const meshes = Array.from(this.elements.file.files ?? []);
    const splat = this.elements.splat?.files?.[0];
    // Meshes first: the server checks the upload starts with OBJ vertices.
    const files = splat ? [...meshes, splat] : meshes;
    const file = meshes[0];
    const name = this.elements.name.value.trim() || (file ? suggestedName(file.name) : "");
    if (!file || !name) {
      this.setStatus("Choose .obj files and a map name.", 0, false);
      return;
    }
    const options: ImportOptions = {
      name,
      up: this.elements.up.value as ImportOptions["up"],
      units: this.elements.units.value as ImportOptions["units"],
      route: this.elements.route.value as ImportOptions["route"],
    };
    this.busy = true;
    this.elements.submit.disabled = true;
    if (meshes.length === 1 && /\.zip$/i.test(file.name)) {
      await this.restore(file, this.elements.name.value.trim());
      return;
    }
    try {
      const what = files.length === 1 ? "mesh" : `${files.length} files`;
      this.setStatus(`Uploading ${what}…`, 0, true);
      let job = await this.api.importMap(files.length === 1 ? file : files, options, (fraction) => {
        this.setStatus(`Uploading ${what}… ${Math.round(fraction * 100)}%`, 0.3 * fraction, true);
      });
      while (job.state === "queued" || job.state === "running") {
        this.setStatus(`${job.stage}…`, 0.3 + 0.7 * job.progress, true);
        await new Promise((resolve) => window.setTimeout(resolve, this.pollMs));
        job = await this.api.importStatus(job.job_id);
      }
      if (job.state === "failed") throw new Error(job.message || "Conversion failed");
      this.setStatus(`Map “${job.track_id}” is ready.`, 1, false);
      const lap = job.lap_length_m === null ? "" : ` · ${job.lap_length_m.toFixed(1)} m lap`;
      this.elements.result.textContent =
        `Route: ${job.route ?? "auto"}${lap}. Run any example on it with ` +
        `--track ${job.track_id}`;
      this.onReady(job);
    } catch (error: unknown) {
      this.setStatus(error instanceof Error ? error.message : String(error), 0, false);
      this.elements.submit.disabled = false;
    } finally {
      this.busy = false;
    }
  }
}
