import * as THREE from "three";

/**
 * The terrain as a height grid, built once per terrain object: the top of the
 * mesh over each cell. Standing a prop or aiming the pointer is then a few
 * array reads, never a raycast through every triangle of a scanned map
 * (hundreds of thousands), which stalled the view each time a prop moved.
 */
export class TerrainHeights {
  readonly cell: number;
  readonly columns: number;
  readonly rows: number;
  readonly x0: number;
  readonly z0: number;
  readonly bounds: THREE.Box3;
  private readonly heights: Float32Array;

  constructor(terrain: THREE.Object3D) {
    terrain.updateWorldMatrix(true, true);
    const meshes: THREE.Mesh[] = [];
    let triangles = 0;
    terrain.traverse((object) => {
      if (!(object instanceof THREE.Mesh)) return;
      const geometry = object.geometry as THREE.BufferGeometry;
      const position = geometry.getAttribute("position");
      if (!position) return;
      meshes.push(object);
      triangles += (geometry.index ? geometry.index.count : position.count) / 3;
    });
    this.bounds = new THREE.Box3().setFromObject(terrain);
    const size = this.bounds.getSize(new THREE.Vector3());
    const area = Math.max(size.x * size.z, 1e-6);
    // About one cell per pair of triangles (a heightfield's own spacing), at
    // most two million cells.
    this.cell = Math.min(0.5, Math.max(0.02, Math.sqrt(area / Math.max(triangles / 2, 1)),
      Math.sqrt(area / 2e6)));
    this.x0 = this.bounds.min.x;
    this.z0 = this.bounds.min.z;
    this.columns = Math.max(2, Math.ceil(size.x / this.cell) + 1);
    this.rows = Math.max(2, Math.ceil(size.z / this.cell) + 1);
    this.heights = new Float32Array(this.columns * this.rows).fill(-Infinity);
    const world = new THREE.Vector3();
    for (const mesh of meshes) {
      const geometry = mesh.geometry as THREE.BufferGeometry;
      const position = geometry.getAttribute("position");
      const points = new Float32Array(position.count * 3);
      for (let index = 0; index < position.count; index += 1) {
        world.fromBufferAttribute(position, index).applyMatrix4(mesh.matrixWorld);
        points[index * 3] = world.x;
        points[index * 3 + 1] = world.y;
        points[index * 3 + 2] = world.z;
        this.stamp(world.x, world.z, world.y); // small triangles still mark their cell
      }
      const index = geometry.index;
      const count = index ? index.count : position.count;
      for (let corner = 0; corner + 2 < count; corner += 3) {
        const a = index ? index.getX(corner) : corner;
        const b = index ? index.getX(corner + 1) : corner + 1;
        const c = index ? index.getX(corner + 2) : corner + 2;
        this.rasterise(points, a * 3, b * 3, c * 3);
      }
    }
  }

  /** Ground height (Three.js y) at Three.js (x, z), or null off the terrain. */
  height(x: number, z: number): number | null {
    const u = (x - this.x0) / this.cell;
    const v = (z - this.z0) / this.cell;
    if (u < 0 || v < 0 || u > this.columns - 1 || v > this.rows - 1) return null;
    const c0 = Math.min(Math.floor(u), this.columns - 2);
    const r0 = Math.min(Math.floor(v), this.rows - 2);
    const fu = u - c0;
    const fv = v - r0;
    const h00 = this.heights[r0 * this.columns + c0] ?? -Infinity;
    const h10 = this.heights[r0 * this.columns + c0 + 1] ?? -Infinity;
    const h01 = this.heights[(r0 + 1) * this.columns + c0] ?? -Infinity;
    const h11 = this.heights[(r0 + 1) * this.columns + c0 + 1] ?? -Infinity;
    if (h00 > -Infinity && h10 > -Infinity && h01 > -Infinity && h11 > -Infinity) {
      return (h00 * (1 - fu) + h10 * fu) * (1 - fv) + (h01 * (1 - fu) + h11 * fu) * fv;
    }
    const known = Math.max(h00, h10, h01, h11); // an edge or hole: the nearest ground
    return known > -Infinity ? known : null;
  }

  /** Where `ray` first meets the ground, or null (a march over the grid, then bisection). */
  intersect(ray: THREE.Ray): THREE.Vector3 | null {
    const entry = ray.intersectBox(this.bounds, new THREE.Vector3());
    if (!entry) return null;
    let t = Math.max(0, entry.clone().sub(ray.origin).dot(ray.direction));
    const exit = new THREE.Ray(ray.at(1e6, new THREE.Vector3()), ray.direction.clone().negate())
      .intersectBox(this.bounds, new THREE.Vector3());
    const end = exit ? exit.sub(ray.origin).dot(ray.direction) : t + 1000;
    const step = Math.max(this.cell * 0.5, (end - t) / 4000);
    const point = new THREE.Vector3();
    let previous = t;
    for (; t <= end + step; t += step) {
      ray.at(t, point);
      const ground = this.height(point.x, point.z);
      if (ground !== null && point.y <= ground) {
        let low = previous;
        let high = t;
        for (let iteration = 0; iteration < 12; iteration += 1) {
          const middle = (low + high) / 2;
          ray.at(middle, point);
          const here = this.height(point.x, point.z);
          if (here !== null && point.y <= here) high = middle;
          else low = middle;
        }
        ray.at(high, point);
        point.y = this.height(point.x, point.z) ?? point.y;
        return point;
      }
      previous = t;
    }
    return null;
  }

  private stamp(x: number, z: number, y: number): void {
    const column = Math.round((x - this.x0) / this.cell);
    const row = Math.round((z - this.z0) / this.cell);
    if (column < 0 || row < 0 || column >= this.columns || row >= this.rows) return;
    const slot = row * this.columns + column;
    if (y > (this.heights[slot] ?? -Infinity)) this.heights[slot] = y;
  }

  private rasterise(points: Float32Array, a: number, b: number, c: number): void {
    const ax = points[a] ?? 0, ay = points[a + 1] ?? 0, az = points[a + 2] ?? 0;
    const bx = points[b] ?? 0, by = points[b + 1] ?? 0, bz = points[b + 2] ?? 0;
    const cx = points[c] ?? 0, cy = points[c + 1] ?? 0, cz = points[c + 2] ?? 0;
    const area = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
    if (Math.abs(area) < 1e-12) return; // a wall seen edge-on: its vertices are stamped
    const c0 = Math.max(0, Math.ceil((Math.min(ax, bx, cx) - this.x0) / this.cell));
    const c1 = Math.min(this.columns - 1, Math.floor((Math.max(ax, bx, cx) - this.x0) / this.cell));
    const r0 = Math.max(0, Math.ceil((Math.min(az, bz, cz) - this.z0) / this.cell));
    const r1 = Math.min(this.rows - 1, Math.floor((Math.max(az, bz, cz) - this.z0) / this.cell));
    for (let row = r0; row <= r1; row += 1) {
      const z = this.z0 + row * this.cell;
      for (let column = c0; column <= c1; column += 1) {
        const x = this.x0 + column * this.cell;
        const w0 = ((bx - x) * (cz - z) - (cx - x) * (bz - z)) / area;
        const w1 = ((cx - x) * (az - z) - (ax - x) * (cz - z)) / area;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
        const y = w0 * ay + w1 * by + w2 * cy;
        const slot = row * this.columns + column;
        if (y > (this.heights[slot] ?? -Infinity)) this.heights[slot] = y;
      }
    }
  }
}

const terrainGrids = new WeakMap<THREE.Object3D, TerrainHeights>();

/** The height grid of `terrain`, built on first use and kept with it. */
export function terrainHeights(terrain: THREE.Object3D | null): TerrainHeights | null {
  if (!terrain) return null;
  let grid = terrainGrids.get(terrain);
  if (!grid) {
    grid = new TerrainHeights(terrain);
    terrainGrids.set(terrain, grid);
  }
  return grid;
}

/** Where `ray` meets `terrain` (Three.js), or null: the shared fast pick for every tool. */
export function terrainHit(terrain: THREE.Object3D | null, ray: THREE.Ray): THREE.Vector3 | null {
  return terrainHeights(terrain)?.intersect(ray) ?? null;
}

/** Ground height (Three.js y) under MuJoCo (x, y), or `fallback` off the terrain. */
export function terrainHeightAt(
  terrain: THREE.Object3D | null,
  x: number,
  y: number,
  fallback = 0,
): number {
  return terrainHeights(terrain)?.height(x, -y) ?? fallback;
}
