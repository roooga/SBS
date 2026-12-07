import { EditableMeshData, MirrorAxes, ToolheadId } from '../types/studio';

export function voxelKey(x: number, y: number, z: number): string {
  return `${x},${y},${z}`;
}

export function parseVoxelKey(key: string): [number, number, number] {
  const parts = key.split(',');
  return [Number(parts[0]), Number(parts[1]), Number(parts[2])];
}

/**
 * Expands a voxel coordinate across active X / Y / Z mirror axes.
 * X mirrors around X=0 (-x - 1), Y mirrors around Y=0 (-y - 1),
 * Z mirrors around mirrorZPivot (default 0 -> keeps z >= 0 if symmetric around zPivot).
 */
export function getMirroredVoxelCoords(
  x: number,
  y: number,
  z: number,
  mirror: MirrorAxes,
  zMirrorPivot: number = 8
): Array<[number, number, number]> {
  const xs = mirror.x ? [x, -x - 1] : [x];
  const ys = mirror.y ? [y, -y - 1] : [y];
  const zs = mirror.z ? [z, Math.max(0, zMirrorPivot - z)] : [z];

  const seen = new Set<string>();
  const out: Array<[number, number, number]> = [];
  for (const cx of xs) {
    for (const cy of ys) {
      for (const cz of zs) {
        if (cz < 0) continue;
        const k = voxelKey(cx, cy, cz);
        if (!seen.has(k)) {
          seen.add(k);
          out.push([cx, cy, cz]);
        }
      }
    }
  }
  return out;
}

/**
 * Flood-fills coplanar connected surface voxels on the clicked face plane
 * and extrudes them by 1 voxel along the face normal.
 */
export function extrudeCoplanarVoxelFace(
  cells: Map<string, ToolheadId>,
  start: [number, number, number],
  normal: [number, number, number],
  activeToolhead: ToolheadId,
  mirror: MirrorAxes
): Map<string, ToolheadId> {
  const next = new Map(cells);
  const [nx, ny, nz] = normal;
  const axis = nx !== 0 ? 0 : ny !== 0 ? 1 : 2;
  const step = nx + ny + nz > 0 ? 1 : -1;

  // Tangent directions
  const tangents: Array<[number, number, number]> =
    axis === 0
      ? [
          [0, 1, 0],
          [0, -1, 0],
          [0, 0, 1],
          [0, 0, -1],
        ]
      : axis === 1
      ? [
          [1, 0, 0],
          [-1, 0, 0],
          [0, 0, 1],
          [0, 0, -1],
        ]
      : [
          [1, 0, 0],
          [-1, 0, 0],
          [0, 1, 0],
          [0, -1, 0],
        ];

  const startKey = voxelKey(start[0], start[1], start[2]);
  if (!cells.has(startKey)) return next;

  const targetColor = cells.get(startKey)!;
  const visited = new Set<string>([startKey]);
  const queue: Array<[number, number, number]> = [start];
  let head = 0;

  while (head < queue.length && visited.size < 2000) {
    const [cx, cy, cz] = queue[head++];
    const destZ = cz + nz;
    if (destZ >= 0) {
      const mirrored = getMirroredVoxelCoords(cx + nx, cy + ny, destZ, mirror);
      for (const [mx, my, mz] of mirrored) {
        const mk = voxelKey(mx, my, mz);
        if (!next.has(mk)) {
          next.set(mk, activeToolhead);
        }
      }
    }

    for (const [tx, ty, tz] of tangents) {
      const qx = cx + tx;
      const qy = cy + ty;
      const qz = cz + tz;
      const qk = voxelKey(qx, qy, qz);
      if (visited.has(qk)) continue;
      if (cells.get(qk) !== targetColor) continue;
      // Ensure this neighbor's face in direction `normal` is also exposed
      const frontKey = voxelKey(qx + nx, qy + ny, qz + nz);
      if (cells.has(frontKey)) continue;

      visited.add(qk);
      queue.push([qx, qy, qz]);
    }
  }

  void step;
  return next;
}

/**
 * Greedy-meshing algorithm (Mikola Lysenko style) extended for 4-toolhead materials.
 * Eliminates all internal faces between touching voxels and merges coplanar same-toolhead faces
 * into maximal rectangles, outputting a watertight Z-up EditableMeshData resting on Z >= 0.
 */
export function greedyMeshVoxels(
  cells: Map<string, ToolheadId>,
  voxelSizeMm: number,
  name: string = 'Voxel Model'
): EditableMeshData {
  if (cells.size === 0) {
    return {
      name,
      positions: new Float32Array(0),
      faceToolheads: new Uint8Array(0),
    };
  }

  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;

  const parsed: Array<[number, number, number, ToolheadId]> = [];
  for (const [key, th] of cells.entries()) {
    const [x, y, z] = parseVoxelKey(key);
    parsed.push([x, y, z, th]);
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  const sx = maxX - minX + 1;
  const sy = maxY - minY + 1;
  const sz = maxZ - minZ + 1;
  const dims = [sx, sy, sz];

  // Dense occupancy grid: 0 = empty, 1..4 = toolhead + 1
  const grid = new Uint8Array(sx * sy * sz);
  const idx = (x: number, y: number, z: number) =>
    (x - minX) + (y - minY) * sx + (z - minZ) * sx * sy;

  for (const [x, y, z, th] of parsed) {
    grid[idx(x, y, z)] = th + 1;
  }

  const getCell = (gx: number, gy: number, gz: number): number => {
    if (gx < 0 || gx >= sx || gy < 0 || gy >= sy || gz < 0 || gz >= sz) return 0;
    return grid[gx + gy * sx + gz * sx * sy];
  };

  const positionsList: number[] = [];
  const toolheadsList: number[] = [];

  const pushQuad = (
    p0: [number, number, number],
    p1: [number, number, number],
    p2: [number, number, number],
    p3: [number, number, number],
    th: ToolheadId,
    flipWinding: boolean
  ) => {
    const wx0 = (p0[0] + minX) * voxelSizeMm;
    const wy0 = (p0[1] + minY) * voxelSizeMm;
    const wz0 = (p0[2]) * voxelSizeMm; // shift base so minZ sits on Z=0

    const wx1 = (p1[0] + minX) * voxelSizeMm;
    const wy1 = (p1[1] + minY) * voxelSizeMm;
    const wz1 = (p1[2]) * voxelSizeMm;

    const wx2 = (p2[0] + minX) * voxelSizeMm;
    const wy2 = (p2[1] + minY) * voxelSizeMm;
    const wz2 = (p2[2]) * voxelSizeMm;

    const wx3 = (p3[0] + minX) * voxelSizeMm;
    const wy3 = (p3[1] + minY) * voxelSizeMm;
    const wz3 = (p3[2]) * voxelSizeMm;

    if (!flipWinding) {
      positionsList.push(wx0, wy0, wz0, wx1, wy1, wz1, wx2, wy2, wz2);
      positionsList.push(wx0, wy0, wz0, wx2, wy2, wz2, wx3, wy3, wz3);
    } else {
      positionsList.push(wx0, wy0, wz0, wx2, wy2, wz2, wx1, wy1, wz1);
      positionsList.push(wx0, wy0, wz0, wx3, wy3, wz3, wx2, wy2, wz2);
    }
    toolheadsList.push(th, th);
  };

  // Sweep along each axis d in {0: X, 1: Y, 2: Z}
  for (let d = 0; d < 3; d++) {
    const u = (d + 1) % 3;
    const v = (d + 2) % 3;
    const x = [0, 0, 0];
    const q = [0, 0, 0];
    q[d] = 1;

    const mask = new Int16Array(dims[u] * dims[v]);

    for (x[d] = -1; x[d] < dims[d]; ) {
      let n = 0;
      for (x[v] = 0; x[v] < dims[v]; x[v]++) {
        for (x[u] = 0; x[u] < dims[u]; x[u]++) {
          const a = x[d] >= 0 ? getCell(x[0], x[1], x[2]) : 0;
          const b = x[d] < dims[d] - 1 ? getCell(x[0] + q[0], x[1] + q[1], x[2] + q[2]) : 0;

          if (a !== 0 && b === 0) {
            // Exposed face pointing in +d direction with toolhead a
            mask[n++] = a;
          } else if (a === 0 && b !== 0) {
            // Exposed face pointing in -d direction with toolhead b
            mask[n++] = -b;
          } else {
            // Either both empty or both solid (internal overlapping face eliminated!)
            mask[n++] = 0;
          }
        }
      }

      x[d]++;
      n = 0;

      for (let j = 0; j < dims[v]; j++) {
        for (let i = 0; i < dims[u]; ) {
          const c = mask[n];
          if (c !== 0) {
            let w = 1;
            while (i + w < dims[u] && mask[n + w] === c) {
              w++;
            }

            let h = 1;
            let done = false;
            while (j + h < dims[v]) {
              for (let k = 0; k < w; k++) {
                if (mask[n + k + h * dims[u]] !== c) {
                  done = true;
                  break;
                }
              }
              if (done) break;
              h++;
            }

            x[u] = i;
            x[v] = j;

            const du = [0, 0, 0];
            const dv = [0, 0, 0];
            du[u] = w;
            dv[v] = h;

            const p0: [number, number, number] = [x[0], x[1], x[2]];
            const p1: [number, number, number] = [x[0] + du[0], x[1] + du[1], x[2] + du[2]];
            const p2: [number, number, number] = [
              x[0] + du[0] + dv[0],
              x[1] + du[1] + dv[1],
              x[2] + du[2] + dv[2],
            ];
            const p3: [number, number, number] = [x[0] + dv[0], x[1] + dv[1], x[2] + dv[2]];

            const th = (Math.abs(c) - 1) as ToolheadId;
            // For cyclic axes (u=(d+1)%3, v=(d+2)%3), (p1-p0)x(p3-p0) points along +d!
            // So c > 0 (+d face) uses !flipWinding, c < 0 (-d face) uses flipWinding.
            pushQuad(p0, p1, p2, p3, th, c < 0);

            for (let l = 0; l < h; l++) {
              for (let k = 0; k < w; k++) {
                mask[n + k + l * dims[u]] = 0;
              }
            }

            i += w;
            n += w;
          } else {
            i++;
            n++;
          }
        }
      }
    }
  }

  const mesh = {
    name,
    positions: new Float32Array(positionsList),
    faceToolheads: new Uint8Array(toolheadsList),
  };

  return resolveGreedyGridTJunctions(mesh, voxelSizeMm, minX, minY);
}

/**
 * Conforms T-junctions produced when greedy-merged quads meet smaller adjacent quads,
 * preserving merged interiors while guaranteeing 0 non-manifold boundary edges.
 */
function resolveGreedyGridTJunctions(
  mesh: EditableMeshData,
  voxelSizeMm: number,
  minX: number,
  minY: number
): EditableMeshData {
  const triCount = Math.floor(mesh.positions.length / 9);
  if (triCount === 0) return mesh;

  const toGrid = (wx: number, wy: number, wz: number): [number, number, number] => [
    Math.round(wx / voxelSizeMm - minX),
    Math.round(wy / voxelSizeMm - minY),
    Math.round(wz / voxelSizeMm),
  ];

  const toWorld = (gx: number, gy: number, gz: number): [number, number, number] => [
    (gx + minX) * voxelSizeMm,
    (gy + minY) * voxelSizeMm,
    gz * voxelSizeMm,
  ];

  const linesX = new Map<string, Set<number>>();
  const linesY = new Map<string, Set<number>>();
  const linesZ = new Map<string, Set<number>>();

  const addGridVertex = (gx: number, gy: number, gz: number) => {
    const kx = `${gy},${gz}`;
    let sx = linesX.get(kx);
    if (!sx) {
      sx = new Set();
      linesX.set(kx, sx);
    }
    sx.add(gx);

    const ky = `${gx},${gz}`;
    let sy = linesY.get(ky);
    if (!sy) {
      sy = new Set();
      linesY.set(ky, sy);
    }
    sy.add(gy);

    const kz = `${gx},${gy}`;
    let sz = linesZ.get(kz);
    if (!sz) {
      sz = new Set();
      linesZ.set(kz, sz);
    }
    sz.add(gz);
  };

  type GridTri = [
    [number, number, number],
    [number, number, number],
    [number, number, number],
    ToolheadId
  ];
  const queue: GridTri[] = [];

  for (let t = 0; t < triCount; t++) {
    const i = t * 9;
    const g0 = toGrid(mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2]);
    const g1 = toGrid(mesh.positions[i + 3], mesh.positions[i + 4], mesh.positions[i + 5]);
    const g2 = toGrid(mesh.positions[i + 6], mesh.positions[i + 7], mesh.positions[i + 8]);
    addGridVertex(g0[0], g0[1], g0[2]);
    addGridVertex(g1[0], g1[1], g1[2]);
    addGridVertex(g2[0], g2[1], g2[2]);
    queue.push([g0, g1, g2, (mesh.faceToolheads[t] ?? 0) as ToolheadId]);
  }

  const findEdgeSplit = (
    a: [number, number, number],
    b: [number, number, number]
  ): [number, number, number] | null => {
    const dx = a[0] !== b[0] ? 1 : 0;
    const dy = a[1] !== b[1] ? 1 : 0;
    const dz = a[2] !== b[2] ? 1 : 0;
    if (dx + dy + dz !== 1) return null; // diagonal interior edge

    if (dx === 1) {
      const lo = Math.min(a[0], b[0]);
      const hi = Math.max(a[0], b[0]);
      if (hi - lo <= 1) return null;
      const set = linesX.get(`${a[1]},${a[2]}`);
      if (!set) return null;
      let best: number | null = null;
      const mid = (lo + hi) / 2;
      for (const v of set) {
        if (v > lo && v < hi) {
          if (best === null || Math.abs(v - mid) < Math.abs(best - mid)) best = v;
        }
      }
      return best !== null ? [best, a[1], a[2]] : null;
    }

    if (dy === 1) {
      const lo = Math.min(a[1], b[1]);
      const hi = Math.max(a[1], b[1]);
      if (hi - lo <= 1) return null;
      const set = linesY.get(`${a[0]},${a[2]}`);
      if (!set) return null;
      let best: number | null = null;
      const mid = (lo + hi) / 2;
      for (const v of set) {
        if (v > lo && v < hi) {
          if (best === null || Math.abs(v - mid) < Math.abs(best - mid)) best = v;
        }
      }
      return best !== null ? [a[0], best, a[2]] : null;
    }

    const lo = Math.min(a[2], b[2]);
    const hi = Math.max(a[2], b[2]);
    if (hi - lo <= 1) return null;
    const set = linesZ.get(`${a[0]},${a[1]}`);
    if (!set) return null;
    let best: number | null = null;
    const mid = (lo + hi) / 2;
    for (const v of set) {
      if (v > lo && v < hi) {
        if (best === null || Math.abs(v - mid) < Math.abs(best - mid)) best = v;
      }
    }
    return best !== null ? [a[0], a[1], best] : null;
  };

  const outPositions: number[] = [];
  const outToolheads: number[] = [];

  while (queue.length > 0) {
    const [a, b, c, th] = queue.pop()!;
    const sAB = findEdgeSplit(a, b);
    if (sAB) {
      queue.push([a, sAB, c, th], [sAB, b, c, th]);
      continue;
    }
    const sBC = findEdgeSplit(b, c);
    if (sBC) {
      queue.push([b, sBC, a, th], [sBC, c, a, th]);
      continue;
    }
    const sCA = findEdgeSplit(c, a);
    if (sCA) {
      queue.push([c, sCA, b, th], [sCA, a, b, th]);
      continue;
    }

    const wa = toWorld(a[0], a[1], a[2]);
    const wb = toWorld(b[0], b[1], b[2]);
    const wc = toWorld(c[0], c[1], c[2]);
    outPositions.push(wa[0], wa[1], wa[2], wb[0], wb[1], wb[2], wc[0], wc[1], wc[2]);
    outToolheads.push(th);
  }

  return {
    name: mesh.name,
    positions: new Float32Array(outPositions),
    faceToolheads: new Uint8Array(outToolheads),
  };
}
