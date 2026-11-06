import { describe, expect, it, vi } from "vitest";

import { EraseTool, type EraseLayer } from "../src/erase";
import type { ReplayAPI } from "../src/api";

function build(api: Partial<ReplayAPI>) {
  document.body.innerHTML = `
    <button id="open" hidden></button>
    <aside id="panel" hidden>
      <input id="radius" type="range" value="0.4" /><output id="radius-value"></output>
      <strong id="count"></strong>
      <button id="undo"></button><button id="clear"></button>
      <button id="apply"></button><button id="close"></button><p id="status"></p>
    </aside>`;
  const get = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
  const layer = { circles: [] as number[][], undo: vi.fn(), clear: vi.fn() };
  let notify: (count: number) => void = () => undefined;
  const scene = {
    startErase: vi.fn((_radius: () => number, onChange: (count: number) => void) => {
      notify = onChange;
      return layer as unknown as EraseLayer;
    }),
    stopErase: vi.fn(),
  };
  const onEdited = vi.fn();
  const elements = {
    open: get<HTMLButtonElement>("open"),
    panel: get<HTMLElement>("panel"),
    radius: get<HTMLInputElement>("radius"),
    radiusValue: get<HTMLElement>("radius-value"),
    count: get<HTMLElement>("count"),
    undo: get<HTMLButtonElement>("undo"),
    clear: get<HTMLButtonElement>("clear"),
    apply: get<HTMLButtonElement>("apply"),
    close: get<HTMLButtonElement>("close"),
    status: get<HTMLElement>("status"),
  };
  const tool = new EraseTool(api as ReplayAPI, scene, elements, onEdited);
  return { tool, elements, layer, scene, onEdited, mark: (circle: number[]) => {
    layer.circles.push(circle);
    notify(layer.circles.length);
  } };
}

describe("erase bumps tool", () => {
  it("is offered only on editable custom maps", () => {
    const { tool, elements } = build({});
    tool.setTrack("office", true);
    expect(elements.open.hidden).toBe(false);
    tool.setTrack("flat_debug", false);
    expect(elements.open.hidden).toBe(true);
  });

  it("sends the marked circles and opens the edited map", async () => {
    const eraseMap = vi.fn().mockResolvedValue("run-edited");
    const { tool, elements, scene, onEdited, mark } = build({ eraseMap });
    tool.setTrack("office", true);
    elements.open.click();
    expect(elements.panel.hidden).toBe(false);
    expect(elements.apply.disabled).toBe(true);
    mark([1, 2, 0.4]);
    expect(elements.count.textContent).toBe("1");
    await tool.apply();
    expect(eraseMap).toHaveBeenCalledWith("office", [[1, 2, 0.4]]);
    expect(onEdited).toHaveBeenCalledWith("run-edited");
    expect(scene.stopErase).toHaveBeenCalled();
    expect(elements.panel.hidden).toBe(true);
  });
});
