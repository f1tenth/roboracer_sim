// Render the trackside prop thumbnails (props/assets/<id>.png) shown in the
// map editor's Custom assets tab, so the page never renders them itself.
//
//   node scripts/render-prop-thumbnails.mjs            (needs Chrome or Chromium)
//   CHROME=/path/to/chrome node scripts/render-prop-thumbnails.mjs
//
// Run it after `python -m roboracer_sim.props.build_assets` changes a mesh.
import { createReadStream, existsSync, readdirSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

const here = fileURLToPath(new URL(".", import.meta.url));
const three = resolve(here, "../node_modules/three");
const assets = resolve(here, "../../../props/assets");
const SIZE = 128;

const page = `<!doctype html><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script>
<script type="module">
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
const canvas = document.createElement("canvas");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(${SIZE}, ${SIZE}, false);
renderer.setClearColor(0x000000, 0);
const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.78, metalness: 0.04, side: THREE.DoubleSide });
const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight("#eef1ff", "#2a2d45", 2.2));
const sun = new THREE.DirectionalLight("#ffffff", 2.2);
sun.position.set(2, 3, 2.5);
scene.add(sun);
const camera = new THREE.PerspectiveCamera(30, 1, 0.001, 100);
window.renderProp = async (id) => {
  const gltf = await new GLTFLoader().loadAsync("/assets/" + id + ".glb");
  let geometry;
  gltf.scene.traverse((o) => { if (o.isMesh && !geometry) geometry = o.geometry; });
  geometry.rotateX(-Math.PI / 2);
  const colour = geometry.getAttribute("color");
  const linear = new Float32Array(colour.count * 3);
  const c = new THREE.Color();
  for (let i = 0; i < colour.count; i++) {
    c.setRGB(colour.getX(i), colour.getY(i), colour.getZ(i), THREE.SRGBColorSpace);
    linear.set([c.r, c.g, c.b], i * 3);
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(linear, 3));
  geometry.computeBoundingBox();
  const mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);
  const centre = geometry.boundingBox.getCenter(new THREE.Vector3());
  const radius = Math.max(geometry.boundingBox.getSize(new THREE.Vector3()).length() / 2, 1e-3);
  camera.near = radius / 50; camera.far = radius * 50; camera.updateProjectionMatrix();
  camera.position.copy(centre).addScaledVector(new THREE.Vector3(1, 0.7, 1.25).normalize(),
    (radius / Math.sin(THREE.MathUtils.degToRad(15))) * 1.02);
  camera.lookAt(centre);
  renderer.render(scene, camera);
  scene.remove(mesh);
  geometry.dispose();
  return canvas.toDataURL("image/png");
};
window.ready = true;
</script>`;

const types = { ".js": "text/javascript", ".glb": "model/gltf-binary" };
const server = createServer((request, response) => {
  const url = new URL(request.url ?? "/", "http://localhost");
  const [root, prefix] = url.pathname.startsWith("/three/") ? [three, "/three/"]
    : url.pathname.startsWith("/assets/") ? [assets, "/assets/"] : [null, ""];
  if (!root) {
    response.writeHead(200, { "Content-Type": "text/html" }).end(page);
    return;
  }
  const path = resolve(root, url.pathname.slice(prefix.length));
  if (!path.startsWith(root) || !existsSync(path)) {
    response.writeHead(404).end();
    return;
  }
  response.writeHead(200, { "Content-Type": types[extname(path)] ?? "application/octet-stream" });
  createReadStream(path).pipe(response);
});
await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
const { port } = server.address();

const browser = await chromium.launch({
  executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
try {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${port}/`);
  await tab.waitForFunction(() => window.ready === true);
  const ids = readdirSync(assets).filter((name) => name.endsWith(".glb")).map((name) => name.slice(0, -4));
  for (const id of ids.sort()) {
    const url = await tab.evaluate((prop) => window.renderProp(prop), id);
    writeFileSync(join(assets, `${id}.png`), Buffer.from(url.split(",")[1], "base64"));
    console.log(`${id}.png`);
  }
} finally {
  await browser.close();
  server.close();
}
