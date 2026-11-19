import { describe, expect, it, vi } from "vitest";

import { MapImportDialog, suggestedName } from "../src/mapimport";
import type { ReplayAPI } from "../src/api";
import type { ImportJob } from "../src/types";

function job(state: ImportJob["state"], extra: Partial<ImportJob> = {}): ImportJob {
  return {
    job_id: "import-1", name: "pump", state, stage: "Building elevation map", progress: 0.4,
    message: "", track_id: null, run_id: null, lap_length_m: null, route: null, ...extra,
  };
}

function build(api: Partial<ReplayAPI>, onReady = vi.fn()) {
  document.body.innerHTML = `
    <button id="open" hidden></button>
    <dialog id="dialog"><form id="form">
      <input id="file" type="file" /><input id="name" />
      <select id="up"><option value="y">y</option><option value="z">z</option></select>
      <select id="units"><option value="m">m</option></select>
      <select id="route"><option value="auto">auto</option></select>
      <button id="submit" type="submit"></button><button id="cancel" type="button"></button>
      <p id="status"></p><progress id="bar"></progress><p id="result"></p>
    </form></dialog>`;
  const get = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
  const elements = {
    openButton: get<HTMLButtonElement>("open"),
    dialog: get<HTMLDialogElement>("dialog"),
    form: get<HTMLFormElement>("form"),
    file: get<HTMLInputElement>("file"),
    name: get<HTMLInputElement>("name"),
    up: get<HTMLSelectElement>("up"),
    units: get<HTMLSelectElement>("units"),
    route: get<HTMLSelectElement>("route"),
    submit: get<HTMLButtonElement>("submit"),
    cancel: get<HTMLButtonElement>("cancel"),
    status: get<HTMLElement>("status"),
    bar: get<HTMLProgressElement>("bar"),
    result: get<HTMLElement>("result"),
  };
  const dialog = new MapImportDialog(api as ReplayAPI, elements, onReady, 1);
  const file = new File(["v 0 0 0\n"], "My Pump-Track.obj");
  Object.defineProperty(elements.file, "files", { value: [file], configurable: true });
  return { dialog, elements, onReady, file };
}

describe("add custom map dialog", () => {
  it("suggests safe map names from file names", () => {
    expect(suggestedName("My Pump-Track.obj")).toBe("my_pump_track");
    expect(suggestedName("2026 scan.OBJ")).toBe("map_2026_scan");
  });

  it("shows the button only when the server accepts imports", () => {
    const { dialog, elements } = build({});
    dialog.setAvailable(true);
    expect(elements.openButton.hidden).toBe(false);
    dialog.setAvailable(false);
    expect(elements.openButton.hidden).toBe(true);
  });

  it("uploads, follows conversion, and hands back the ready map", async () => {
    const importMap = vi.fn().mockResolvedValue(job("queued"));
    const importStatus = vi.fn()
      .mockResolvedValueOnce(job("running"))
      .mockResolvedValueOnce(job("done", {
        stage: "Ready", progress: 1, track_id: "my_pump_track", run_id: "run-preview",
        lap_length_m: 50.9, route: "path-colour",
      }));
    const { dialog, elements, onReady, file } = build({ importMap, importStatus });
    elements.up.value = "z";
    await dialog.submit();
    expect(importMap).toHaveBeenCalledWith(
      file,
      { name: "my_pump_track", up: "z", units: "m", route: "auto" },
      expect.any(Function),
    );
    expect(importStatus).toHaveBeenCalledTimes(2);
    expect(onReady).toHaveBeenCalledWith(expect.objectContaining({ run_id: "run-preview" }));
    expect(elements.result.textContent).toContain("--track my_pump_track");
    expect(elements.result.textContent).toContain("50.9 m lap");
  });

  it("uploads several meshes together to stitch them", async () => {
    const importMap = vi.fn().mockResolvedValue(job("done", {
      stage: "Ready", progress: 1, track_id: "office", run_id: "run-office",
      lap_length_m: 62.2, route: "corridor",
    }));
    const { dialog, elements } = build({ importMap, importStatus: vi.fn() });
    const floor = new File(["v 0 0 0\n"], "floor.obj");
    const walls = new File(["v 0 0 1\n"], "walls.obj");
    Object.defineProperty(elements.file, "files", { value: [floor, walls] });
    elements.name.value = "office";
    await dialog.submit();
    expect(importMap).toHaveBeenCalledWith(
      [floor, walls],
      expect.objectContaining({ name: "office" }),
      expect.any(Function),
    );
    expect(elements.result.textContent).toContain("Route: corridor");
  });

  it("sends a colouring splat after the meshes", async () => {
    const importMap = vi.fn().mockResolvedValue(job("done", { track_id: "office", run_id: "r" }));
    const { dialog, elements, file } = build({ importMap, importStatus: vi.fn() });
    const splat = document.createElement("input");
    splat.type = "file";
    const capture = new File(["ply\n"], "hall.ply");
    Object.defineProperty(splat, "files", { value: [capture] });
    (dialog as unknown as { elements: { splat: HTMLInputElement } }).elements.splat = splat;
    elements.name.value = "office";
    await dialog.submit();
    expect(importMap.mock.calls[0]?.[0]).toEqual([file, capture]);
  });

  it("loads an exported map .zip instead of converting", async () => {
    const restoreMap = vi.fn().mockResolvedValue({ track_id: "hall_copy", run_id: "run-r" });
    const importMap = vi.fn();
    const { dialog, elements, onReady } = build({ restoreMap, importMap, importStatus: vi.fn() });
    const archive = new File(["PK"], "hall.zip");
    Object.defineProperty(elements.file, "files", { value: [archive], configurable: true });
    elements.name.value = "hall_copy";
    await dialog.submit();
    expect(restoreMap).toHaveBeenCalledWith(archive, "hall_copy");
    expect(importMap).not.toHaveBeenCalled();
    expect(onReady).toHaveBeenCalledWith(expect.objectContaining({ run_id: "run-r" }));
  });

  it("reports conversion failures and allows a retry", async () => {
    const { dialog, elements, onReady } = build({
      importMap: vi.fn().mockResolvedValue(job("failed", { message: "no drivable closed loop" })),
      importStatus: vi.fn(),
    });
    await dialog.submit();
    expect(elements.status.textContent).toBe("no drivable closed loop");
    expect(elements.submit.disabled).toBe(false);
    expect(onReady).not.toHaveBeenCalled();
  });
});
