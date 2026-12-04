import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";

import { PathEditor, defaultWaypointCount } from "../src/patheditor";
import {
  CheckpointEditLayer,
  PathEditLayer,
  loopLength,
  respaceLoop,
  threeToMujoco,
} from "../src/pathlayer";
import { mujocoPositionToThree } from "../src/coordinates";
import type { ReplayAPI } from "../src/api";

// A 10 m x 4 m rectangle in MuJoCo coordinates, densely sampled.
function rectangle(): number[][] {
  const points: number[][] = [];
  for (let x = 0; x < 10; x += 0.5) points.push([x, 0, 0]);
  for (let y = 0; y < 4; y += 0.5) points.push([10, y, 0]);
  for (let x = 10; x > 0; x -= 0.5) points.push([x, 4, 0]);
  for (let y = 4; y > 0; y -= 0.5) points.push([0, y, 0]);
  return points;
}

describe("path geometry", () => {
  it("converts Three.js points back to MuJoCo coordinates", () => {
    const point = mujocoPositionToThree([1, 2, 3]);
    expect(threeToMujoco(point)).toEqual([1, 2, 3]);
  });

  it("respaces a loop evenly and keeps its size", () => {
    const loop = rectangle().map((point) => mujocoPositionToThree(point));
    const spaced = respaceLoop(loop, 28);
    expect(spaced).toHaveLength(28);
    expect(loopLength(spaced)).toBeGreaterThan(24);
    expect(loopLength(spaced)).toBeLessThan(29);
    const gaps = spaced.map((point, index) => point.distanceTo(spaced[(index + 1) % 28]!));
    expect(Math.max(...gaps) / Math.min(...gaps)).toBeLessThan(1.1);
    expect(defaultWaypointCount(50)).toBe(25);
    expect(defaultWaypointCount(5000)).toBe(150);
  });
});

function editorHarness() {
  document.body.innerHTML = `<aside id="panel" hidden></aside>
    <button id="close"></button><b id="count"></b><b id="length"></b>
    <input id="range" type="range" min="4" max="400" /><input id="input" type="number" />
    <input id="name" /><select id="kind"><option value="raceline">r</option><option value="centerline">c</option></select>
    <input id="overwrite" type="checkbox" /><button id="save"></button><p id="status"></p>
    <span id="saved-count"></span><ul id="saved"></ul><button id="reset"></button><button id="done"></button>
    <canvas id="canvas"></canvas>`;
  const get = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
  const scene3 = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera();
  let layer: PathEditLayer | null = null;
  const fakeScene = {
    reference: rectangle(),
    startPathEdit: vi.fn((points: number[][] | null, onChange: (p: number[][]) => void) => {
      layer = new PathEditLayer(
        { scene: scene3, camera, canvas: get<HTMLCanvasElement>("canvas"), controls: { enabled: true }, terrain: () => null },
        points ?? rectangle(),
        onChange,
      );
      return layer;
    }),
    stopPathEdit: vi.fn(() => layer?.dispose()),
  };
  const api = {
    listPaths: vi.fn().mockResolvedValue([]),
    savePath: vi.fn().mockImplementation(async (_track: string, body: { name: string; kind: string; points: number[][] }) => ({
      name: body.name, kind: body.kind, track_id: "oval", waypoints: body.points.length,
      length_m: 27.5, saved: 0, file: "x.csv",
    })),
  };
  const onOpen = vi.fn();
  const editor = new PathEditor(api as unknown as ReplayAPI, fakeScene, {
    panel: get("panel"), close: get("close"), count: get("count"), length: get("length"),
    countRange: get("range"), countInput: get("input"), name: get("name"), kind: get("kind"),
    overwrite: get("overwrite"), save: get("save"), status: get("status"),
    savedCount: get("saved-count"), savedList: get("saved"), reset: get("reset"), done: get("done"),
  }, onOpen);
  return { editor, api, onOpen, get, scene3, layer: () => layer };
}

describe("path editor panel", () => {
  it("opens on the centre line with an editable number of waypoints", () => {
    const { editor, onOpen, get } = editorHarness();
    expect(editor.open("oval")).toBe(true);
    expect(onOpen).toHaveBeenCalled();
    expect(get("panel").hidden).toBe(false);
    expect(get("count").textContent).toBe("14"); // 28 m loop -> one per 2 m, at least 12
    editor.respace(40);
    expect(editor.points()).toHaveLength(40);
    expect(get<HTMLInputElement>("input").value).toBe("40");
  });

  it("respaces from the latest manual edit and saves by name", async () => {
    const { editor, api, get, layer } = editorHarness();
    editor.open("oval");
    // A manual edit (as a drag would make) moves one corner outward.
    const moved = editor.points();
    moved[0] = [moved[0]![0]! - 2, moved[0]![1]! - 2, 0];
    layer()!.setPoints(moved);
    editor.respace(20);
    const xs = editor.points().map((point) => point[0]!);
    expect(Math.min(...xs)).toBeLessThan(-0.5); // the dragged corner is kept

    expect(await editor.save()).toBeNull();
    expect(get("status").textContent).toContain("name");
    get<HTMLInputElement>("name").value = "Fast Line";
    get<HTMLSelectElement>("kind").value = "centerline";
    const saved = await editor.save();
    expect(api.savePath).toHaveBeenCalledWith("oval", expect.objectContaining({
      name: "Fast Line", kind: "centerline", overwrite: false,
    }));
    expect((api.savePath.mock.calls[0]![1] as { points: number[][] }).points).toHaveLength(20);
    expect(saved?.waypoints).toBe(20);
    expect(get("status").textContent).toContain("Saved");

    editor.close();
    expect(get("panel").hidden).toBe(true);
    expect(editor.active).toBe(false);
  });
});

describe("waypoint hit testing", () => {
  it("finds freshly rebuilt handles before any render (double-click delete)", () => {
    const scene3 = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-20, 20, 20, -20, 0.1, 100);
    camera.position.set(5, 50, -2); // Three.js Y-up: looking straight down
    camera.lookAt(5, 0, -2);
    camera.updateMatrixWorld(true);
    const canvas = document.createElement("canvas");
    canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 400, right: 400, bottom: 400, x: 0, y: 0, toJSON: () => ({}) });
    const changes: number[][][] = [];
    const layer = new PathEditLayer(
      { scene: scene3, camera, canvas, controls: { enabled: true }, terrain: () => null },
      rectangle(),
      (points) => changes.push(points),
    );
    layer.setCount(20);
    const target = layer.mujocoPoints()[0]!; // MuJoCo (x, y); Three (x, -y)
    // Project the waypoint to canvas pixels and double-click it.
    const projected = mujocoPositionToThree(target).project(camera);
    const clientX = ((projected.x + 1) / 2) * 400;
    const clientY = ((1 - projected.y) / 2) * 400;
    canvas.dispatchEvent(new MouseEvent("dblclick", { clientX, clientY, bubbles: true }));
    expect(layer.count).toBe(19);
    // Ctrl+Z brings the deleted waypoint back; nothing further to undo.
    expect(layer.undo()).toBe(true);
    expect(layer.count).toBe(20);
    expect(layer.mujocoPoints()[0]).toEqual(target);
    expect(layer.undo()).toBe(false);
    layer.dispose();
  });
});


describe("drawing a new line", () => {
  it("clicks on the ground add waypoints in order; camera drags do not", () => {
    const scene3 = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-20, 20, 20, -20, 0.1, 100);
    camera.position.set(5, 50, -2);
    camera.lookAt(5, 0, -2);
    camera.updateMatrixWorld(true);
    const canvas = document.createElement("canvas");
    canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 400, right: 400, bottom: 400, x: 0, y: 0, toJSON: () => ({}) });
    const layer = new PathEditLayer(
      { scene: scene3, camera, canvas, controls: { enabled: true }, terrain: () => null },
      rectangle(),
      () => undefined,
    );
    const pixel = (x: number, y: number) => {
      const projected = mujocoPositionToThree([x, y, 0]).project(camera);
      return { clientX: ((projected.x + 1) / 2) * 400, clientY: ((1 - projected.y) / 2) * 400 };
    };
    const click = (x: number, y: number) => {
      canvas.dispatchEvent(new PointerEvent("pointerdown", { ...pixel(x, y), button: 0, bubbles: true }));
      canvas.dispatchEvent(new PointerEvent("pointerup", { ...pixel(x, y), button: 0, bubbles: true }));
    };
    layer.startDrawing();
    expect(layer.count).toBe(0);
    click(1, 1);
    click(8, 1);
    click(8, 1); // the second click of a double-click adds nothing
    // A drag (camera orbit) adds nothing.
    canvas.dispatchEvent(new PointerEvent("pointerdown", { ...pixel(2, 2), button: 0, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointerup", { ...pixel(6, 6), button: 0, bubbles: true }));
    click(5, 3);
    layer.finishDrawing();
    const points = layer.mujocoPoints();
    expect(points).toHaveLength(3);
    expect(points[0]![0]).toBeCloseTo(1, 1);
    expect(points[1]![0]).toBeCloseTo(8, 1);
    expect(points[2]![1]).toBeCloseTo(3, 1);
    // Clicks no longer add points once drawing is finished; undo steps back.
    click(2, 3);
    expect(layer.count).toBe(3);
    expect(layer.undo()).toBe(true);
    expect(layer.count).toBe(2);
    layer.dispose();
  });

  it("deletes waypoints by double-click while drawing and refuses walls", () => {
    const scene3 = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-20, 20, 20, -20, 0.1, 100);
    camera.position.set(5, 50, -2);
    camera.lookAt(5, 0, -2);
    camera.updateMatrixWorld(true);
    // Ground at 0 with a 1 m tall post around MuJoCo (5, 5).
    const terrain = new THREE.Group();
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(100, 100).rotateX(-Math.PI / 2));
    const post = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
    post.position.copy(mujocoPositionToThree([5, 5, 0.5]));
    terrain.add(ground, post);
    terrain.updateMatrixWorld(true);
    const canvas = document.createElement("canvas");
    canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 400, right: 400, bottom: 400, x: 0, y: 0, toJSON: () => ({}) });
    const notices: string[] = [];
    const layer = new PathEditLayer(
      { scene: scene3, camera, canvas, controls: { enabled: true }, terrain: () => terrain },
      rectangle(),
      () => undefined,
    );
    layer.onNotice = (text) => notices.push(text);
    const pixel = (x: number, y: number) => {
      const projected = mujocoPositionToThree([x, y, 0]).project(camera);
      return { clientX: ((projected.x + 1) / 2) * 400, clientY: ((1 - projected.y) / 2) * 400 };
    };
    const click = (x: number, y: number) => {
      canvas.dispatchEvent(new PointerEvent("pointerdown", { ...pixel(x, y), button: 0, bubbles: true }));
      canvas.dispatchEvent(new PointerEvent("pointerup", { ...pixel(x, y), button: 0, bubbles: true }));
    };
    layer.startDrawing();
    click(1, 1);
    click(5, 5); // on the post: refused
    expect(layer.count).toBe(1);
    expect(notices.at(-1)).toContain("wall");
    click(8, 1);
    click(4, 3);
    expect(layer.mujocoPoints().every((point) => Math.abs(point[2]!) < 1e-6)).toBe(true);
    canvas.dispatchEvent(new MouseEvent("dblclick", { ...pixel(8, 1), bubbles: true }));
    expect(layer.count).toBe(2);
    expect(layer.mujocoPoints()[1]![0]).toBeCloseTo(4, 1);
    layer.dispose();
  });

  it("draws handles after Gaussian splats (transparent pass)", () => {
    const scene3 = new THREE.Scene();
    const layer = new PathEditLayer(
      { scene: scene3, camera: new THREE.PerspectiveCamera(), canvas: document.createElement("canvas"), controls: { enabled: true }, terrain: () => null },
      rectangle(),
      () => undefined,
    );
    const handles: THREE.Mesh[] = [];
    scene3.traverse((object) => { if (object instanceof THREE.Mesh) handles.push(object); });
    expect(handles.length).toBeGreaterThan(0);
    for (const handle of handles) {
      const material = handle.material as THREE.MeshBasicMaterial;
      expect(material.transparent).toBe(true);
      expect(material.depthTest).toBe(false);
      expect(handle.renderOrder).toBeGreaterThan(0);
    }
    layer.dispose();
  });
});

describe("checkpoint editing", () => {
  function setup() {
    const scene3 = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-20, 20, 20, -20, 0.1, 100);
    camera.position.set(5, 50, -2);
    camera.lookAt(5, 0, -2);
    camera.updateMatrixWorld(true);
    const canvas = document.createElement("canvas");
    canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 400, right: 400, bottom: 400, x: 0, y: 0, toJSON: () => ({}) });
    const changes: number[][] = [];
    const triple = vi.fn();
    const layer = new CheckpointEditLayer(
      { scene: scene3, camera, canvas, controls: { enabled: true }, terrain: () => null },
      rectangle(),
      [0.25, 0.5, 0.75],
      (fractions) => changes.push(fractions),
      triple,
    );
    // MuJoCo (x, y) to canvas pixels for this top-down camera.
    const pixel = (x: number, y: number) => {
      const projected = mujocoPositionToThree([x, y, 0]).project(camera);
      return { clientX: ((projected.x + 1) / 2) * 400, clientY: ((1 - projected.y) / 2) * 400 };
    };
    return { layer, canvas, changes, triple, pixel };
  }

  it("deletes on double-click and adds on triple-click", () => {
    const { layer, canvas, triple, pixel } = setup();
    // 0.25 of the 28 m rectangle is 7 m along the first side: (7, 0).
    canvas.dispatchEvent(new MouseEvent("dblclick", { ...pixel(7, 0), bubbles: true }));
    expect(layer.fractions).toEqual([0.5, 0.75]);
    // Triple-click beside the far side, near (5, 4): 10 + 4 + 5 = 19 m, 0.679.
    canvas.dispatchEvent(new MouseEvent("click", { ...pixel(5, 4.3), detail: 3, bubbles: true }));
    expect(triple).toHaveBeenCalledOnce();
    expect(layer.fractions[1]).toBeCloseTo(19 / 28, 2);
    expect(layer.fractions).toHaveLength(3);
    layer.dispose();
  });

  it("drags a checkpoint along the line", () => {
    const { layer, canvas, changes, pixel } = setup();
    canvas.dispatchEvent(new PointerEvent("pointerdown", { ...pixel(7, 0), button: 0, bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointermove", { ...pixel(3, 0.2), bubbles: true }));
    canvas.dispatchEvent(new PointerEvent("pointerup", { ...pixel(3, 0.2), bubbles: true }));
    expect(layer.fractions[0]).toBeCloseTo(3 / 28, 2);
    expect(changes.at(-1)).toEqual(layer.fractions);
    layer.dispose();
  });
});
