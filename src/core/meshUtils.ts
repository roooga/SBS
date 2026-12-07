import * as THREE from 'three';
import { SNAPMAKER_U1 } from '../constants/snapmakerU1';
import { EditableMeshData, MeshStats, PlateModelInfo, ToolheadId } from '../types/studio';

const WELD_PRECISION = 1e4; // 0.0001 mm quantization

export function quantizeVertexKey(x: number, y: number, z: number): string {
  const qx = Math.round(x * WELD_PRECISION);
  const qy = Math.round(y * WELD_PRECISION);
  const qz = Math.round(z * WELD_PRECISION);
  return `${qx},${qy},${qz}`;
}

export function cloneMeshData(mesh: EditableMeshData): EditableMeshData {
  return {
    name: mesh.name,
    positions: new Float32Array(mesh.positions),
    faceToolheads: new Uint8Array(mesh.faceToolheads),
    originalToolheads: mesh.originalToolheads ? new Uint8Array(mesh.originalToolheads) : undefined,
    faceParts: mesh.faceParts ? new Uint32Array(mesh.faceParts) : undefined,
    facePartNames: mesh.facePartNames ? { ...mesh.facePartNames } : undefined,
  };
}

export function getTriangleCount(mesh: EditableMeshData): number {
  return Math.floor(mesh.positions.length / 9);
}

/**
 * Computes per-triangle unit normals (length = triCount * 3).
 */
export function computePerTriangleNormals(positions: Float32Array): Float32Array {
  const triCount = Math.floor(positions.length / 9);
  const normals = new Float32Array(triCount * 3);

  for (let t = 0; t < triCount; t++) {
    const i = t * 9;
    const ax = positions[i];
    const ay = positions[i + 1];
    const az = positions[i + 2];

    const bx = positions[i + 3] - ax;
    const by = positions[i + 4] - ay;
    const bz = positions[i + 5] - az;

    const cx = positions[i + 6] - ax;
    const cy = positions[i + 7] - ay;
    const cz = positions[i + 8] - az;

    let nx = by * cz - bz * cy;
    let ny = bz * cx - bx * cz;
    let nz = bx * cy - by * cx;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      nx /= len;
      ny /= len;
      nz /= len;
    } else {
      nx = 0;
      ny = 0;
      nz = 1;
    }

    const ni = t * 3;
    normals[ni] = nx;
    normals[ni + 1] = ny;
    normals[ni + 2] = nz;
  }

  return normals;
}

export interface WeldedVertices {
  uniquePositions: Float32Array;
  uniqueVertCount: number;
  vertexIds: Int32Array;
}

/**
 * Zero-string flat typed-array spatial vertex welding at customizable precision (default 0.0001 mm).
 * Orders of magnitude faster and lower-memory than string-keyed Map<string, number>.
 */
export function weldVerticesFlat(
  positions: Float32Array,
  precision: number = WELD_PRECISION
): WeldedVertices {
  const totalVerts = Math.floor(positions.length / 3);
  const vertexIds = new Int32Array(totalVerts);
  if (totalVerts === 0) {
    return { uniquePositions: new Float32Array(0), uniqueVertCount: 0, vertexIds };
  }

  let vertCap = Math.max(64, Math.min(totalVerts, 4096));
  let uniqueArr = new Float32Array(vertCap * 3);
  let qxArr = new Int32Array(vertCap);
  let qyArr = new Int32Array(vertCap);
  let qzArr = new Int32Array(vertCap);
  let uniqueVertCount = 0;

  let tableCap = 128;
  while (tableCap < Math.min(totalVerts * 2, 16384)) tableCap <<= 1;
  let slots = new Int32Array(tableCap).fill(-1);
  let mask = tableCap - 1;

  const rehash = () => {
    tableCap <<= 1;
    mask = tableCap - 1;
    slots = new Int32Array(tableCap).fill(-1);
    for (let id = 0; id < uniqueVertCount; id++) {
      let h =
        (Math.imul(qxArr[id], 73856093) ^
          Math.imul(qyArr[id], 19349663) ^
          Math.imul(qzArr[id], 83492791)) &
        mask;
      while (slots[h] !== -1) h = (h + 1) & mask;
      slots[h] = id;
    }
  };

  for (let v = 0; v < totalVerts; v++) {
    const o = v * 3;
    const x = positions[o];
    const y = positions[o + 1];
    const z = positions[o + 2];
    const qx = Math.round(x * precision) | 0;
    const qy = Math.round(y * precision) | 0;
    const qz = Math.round(z * precision) | 0;

    if (uniqueVertCount * 2 >= tableCap) rehash();

    let h =
      (Math.imul(qx, 73856093) ^ Math.imul(qy, 19349663) ^ Math.imul(qz, 83492791)) & mask;
    let found = -1;
    while (true) {
      const cand = slots[h];
      if (cand === -1) break;
      if (qxArr[cand] === qx && qyArr[cand] === qy && qzArr[cand] === qz) {
        found = cand;
        break;
      }
      h = (h + 1) & mask;
    }

    if (found === -1) {
      found = uniqueVertCount++;
      if (uniqueVertCount > vertCap) {
        vertCap *= 2;
        const nextU = new Float32Array(vertCap * 3);
        nextU.set(uniqueArr);
        uniqueArr = nextU;
        const nextX = new Int32Array(vertCap);
        nextX.set(qxArr);
        qxArr = nextX;
        const nextY = new Int32Array(vertCap);
        nextY.set(qyArr);
        qyArr = nextY;
        const nextZ = new Int32Array(vertCap);
        nextZ.set(qzArr);
        qzArr = nextZ;
      }
      const uo = found * 3;
      uniqueArr[uo] = x;
      uniqueArr[uo + 1] = y;
      uniqueArr[uo + 2] = z;
      qxArr[found] = qx;
      qyArr[found] = qy;
      qzArr[found] = qz;
      slots[h] = found;
    }
    vertexIds[v] = found;
  }

  return {
    uniquePositions: uniqueArr.slice(0, uniqueVertCount * 3),
    uniqueVertCount,
    vertexIds,
  };
}

/**
 * Builds vertex-welded indexed representation and flat typed-array edge-adjacency
 * for Smart Fill, manifold repair, and topology diagnostics.
 */
export interface MeshTopology {
  triCount: number;
  vertexIds: Int32Array; // length = triCount * 3
  uniquePositions: Float32Array; // length = uniqueVertCount * 3
  uniqueVertCount: number;
  /** Compact manifold neighbor table: 3 slots per triangle (-1 = empty) */
  triNeighborsFlat: Int32Array;
  /** Rare overflow neighbors only for non-manifold edges with >= 3 incident triangles */
  extraNeighbors: Map<number, number[]> | null;
  nonManifoldEdges: number;
  invertedEdges: number;
  shellCount: number;
  /** Shell index (0..shellCount-1) for each triangle */
  triShellId: Int32Array;
  /** Number of triangles in each shell */
  shellSizes: Int32Array;
  /** One seed triangle per shell */
  shellSeeds: Int32Array;
}

const topologyCache = new WeakMap<Float32Array, MeshTopology>();

export function analyzeTopology(positions: Float32Array): MeshTopology {
  const cached = topologyCache.get(positions);
  if (cached) return cached;

  const triCount = Math.floor(positions.length / 9);
  const { uniquePositions, uniqueVertCount, vertexIds } = weldVerticesFlat(positions);

  const triNeighborsFlat = new Int32Array(triCount * 3);
  triNeighborsFlat.fill(-1);
  let extraNeighbors: Map<number, number[]> | null = null;

  const addNeighbor = (t: number, nb: number) => {
    const base = t * 3;
    if (triNeighborsFlat[base] === -1) {
      triNeighborsFlat[base] = nb;
    } else if (triNeighborsFlat[base + 1] === -1) {
      triNeighborsFlat[base + 1] = nb;
    } else if (triNeighborsFlat[base + 2] === -1) {
      triNeighborsFlat[base + 2] = nb;
    } else {
      if (!extraNeighbors) extraNeighbors = new Map<number, number[]>();
      let arr = extraNeighbors.get(t);
      if (!arr) {
        arr = [];
        extraNeighbors.set(t, arr);
      }
      arr.push(nb);
    }
  };

  // Flat open-addressing edge hash table (avoids Map<number, number> overhead on 1M+ tris)
  let edgeCap = 256;
  const targetEdges = Math.max(64, triCount * 3);
  while (edgeCap < targetEdges) edgeCap <<= 1;
  let edgeMask = edgeCap - 1;
  let edgeLo = new Int32Array(edgeCap).fill(-1);
  let edgeHi = new Int32Array(edgeCap);
  let edgeVal = new Int32Array(edgeCap);
  let uniqueEdgeCount = 0;

  let nonManifoldEdges = 0;
  let invertedEdges = 0;
  const extraNonManifoldTris = new Map<number, number[]>();
  const EDGE_STRIDE = 67108864; // safe exact integers up to 67M unique verts

  const rehashEdges = () => {
    const oldCap = edgeCap;
    const oldLo = edgeLo;
    const oldHi = edgeHi;
    const oldVal = edgeVal;
    edgeCap <<= 1;
    edgeMask = edgeCap - 1;
    edgeLo = new Int32Array(edgeCap).fill(-1);
    edgeHi = new Int32Array(edgeCap);
    edgeVal = new Int32Array(edgeCap);
    for (let i = 0; i < oldCap; i++) {
      const lo = oldLo[i];
      if (lo === -1) continue;
      const hi = oldHi[i];
      let h = (Math.imul(lo, 73856093) ^ Math.imul(hi, 19349663)) & edgeMask;
      while (edgeLo[h] !== -1) h = (h + 1) & edgeMask;
      edgeLo[h] = lo;
      edgeHi[h] = hi;
      edgeVal[h] = oldVal[i];
    }
  };

  const processEdge = (a: number, b: number, t: number) => {
    if (a === b) return;
    const forward = a < b;
    const lo = forward ? a : b;
    const hi = forward ? b : a;

    if (uniqueEdgeCount * 2 >= edgeCap) rehashEdges();

    let h = (Math.imul(lo, 73856093) ^ Math.imul(hi, 19349663)) & edgeMask;
    while (true) {
      const curLo = edgeLo[h];
      if (curLo === -1) {
        edgeLo[h] = lo;
        edgeHi[h] = hi;
        edgeVal[h] = t * 2 + (forward ? 1 : 0);
        uniqueEdgeCount++;
        return;
      }
      if (curLo === lo && edgeHi[h] === hi) {
        const prev = edgeVal[h];
        if (prev >= 0) {
          const t0 = prev >> 1;
          const fwd0 = (prev & 1) === 1;
          if (fwd0 === forward) {
            invertedEdges++;
          }
          if (t0 !== t) {
            addNeighbor(t0, t);
            addNeighbor(t, t0);
          }
          edgeVal[h] = -2;
        } else if (prev === -2) {
          nonManifoldEdges++;
          edgeVal[h] = -3;
          extraNonManifoldTris.set(hi * EDGE_STRIDE + lo, [t]);
        } else {
          extraNonManifoldTris.get(hi * EDGE_STRIDE + lo)?.push(t);
        }
        return;
      }
      h = (h + 1) & edgeMask;
    }
  };

  for (let t = 0; t < triCount; t++) {
    const base = t * 3;
    const v0 = vertexIds[base];
    const v1 = vertexIds[base + 1];
    const v2 = vertexIds[base + 2];
    processEdge(v0, v1, t);
    processEdge(v1, v2, t);
    processEdge(v2, v0, t);
  }

  for (let i = 0; i < edgeCap; i++) {
    if (edgeLo[i] !== -1 && edgeVal[i] >= 0) {
      nonManifoldEdges++; // boundary edge (only 1 triangle)
    }
  }

  // Connect non-manifold fan triangles in O(k) star topology via tris[0] instead of O(k^2) all-pairs
  for (const tris of extraNonManifoldTris.values()) {
    const hub = tris[0];
    for (let i = 1; i < tris.length; i++) {
      const tb = tris[i];
      if (hub !== tb) {
        addNeighbor(hub, tb);
        addNeighbor(tb, hub);
      }
    }
  }

  // Connected shells via BFS using flat Int32Arrays (zero per-shell JS arrays)
  const triShellId = new Int32Array(triCount);
  triShellId.fill(-1);
  const queue = new Int32Array(triCount);
  const shellSizesList: number[] = [];
  const shellSeedsList: number[] = [];
  let shellCount = 0;

  for (let t = 0; t < triCount; t++) {
    if (triShellId[t] !== -1) continue;
    const sid = shellCount++;
    let head = 0;
    let tail = 0;
    queue[tail++] = t;
    triShellId[t] = sid;

    while (head < tail) {
      const curr = queue[head++];
      const base = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = triNeighborsFlat[base + k];
        if (nb === -1) break;
        if (triShellId[nb] === -1) {
          triShellId[nb] = sid;
          queue[tail++] = nb;
        }
      }
      const extraMap = extraNeighbors as Map<number, number[]> | null;
      if (extraMap) {
        const ex = extraMap.get(curr);
        if (ex) {
          for (let i = 0; i < ex.length; i++) {
            const nb = ex[i];
            if (triShellId[nb] === -1) {
              triShellId[nb] = sid;
              queue[tail++] = nb;
            }
          }
        }
      }
    }
    shellSizesList.push(tail);
    shellSeedsList.push(t);
  }

  const result: MeshTopology = {
    triCount,
    vertexIds,
    uniquePositions,
    uniqueVertCount,
    triNeighborsFlat,
    extraNeighbors,
    nonManifoldEdges,
    invertedEdges,
    shellCount,
    triShellId,
    shellSizes: Int32Array.from(shellSizesList),
    shellSeeds: Int32Array.from(shellSeedsList),
  };

  topologyCache.set(positions, result);
  return result;
}

export function computeMeshStats(
  mesh: EditableMeshData,
  overhangDeg: number = SNAPMAKER_U1.overhangThresholdDeg
): MeshStats {
  const triCount = getTriangleCount(mesh);
  const pos = mesh.positions;
  const normals = computePerTriangleNormals(pos);

  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;

  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i];
    const y = pos[i + 1];
    const z = pos[i + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  if (triCount === 0) {
    minX = minY = minZ = 0;
    maxX = maxY = maxZ = 0;
  }

  const toolheadTriangles: [number, number, number, number] = [0, 0, 0, 0];
  let overhangTriangles = 0;
  const sinThreshold = Math.sin((overhangDeg * Math.PI) / 180);

  for (let t = 0; t < triCount; t++) {
    const th = mesh.faceToolheads[t] ?? 0;
    if (th >= 0 && th <= 3) toolheadTriangles[th]++;

    const nz = normals[t * 3 + 2];
    // Overhang if normal points downward steeper than threshold, excluding faces resting on build plate
    const z0 = pos[t * 9 + 2];
    const z1 = pos[t * 9 + 5];
    const z2 = pos[t * 9 + 8];
    const avgZ = (z0 + z1 + z2) / 3;
    const onPlate = avgZ <= minZ + 0.08 && nz < -0.95;
    if (!onPlate && nz < -sinThreshold) {
      overhangTriangles++;
    }
  }

  const topo = analyzeTopology(pos);

  const dimX = maxX - minX;
  const dimY = maxY - minY;
  const dimZ = maxZ - minZ;

  const halfX = SNAPMAKER_U1.buildVolume.x / 2;
  const halfY = SNAPMAKER_U1.buildVolume.y / 2;
  const fitsBuildVolume =
    minX >= -halfX - 0.01 &&
    maxX <= halfX + 0.01 &&
    minY >= -halfY - 0.01 &&
    maxY <= halfY + 0.01 &&
    minZ >= -0.05 &&
    maxZ <= SNAPMAKER_U1.buildVolume.z + 0.01;

  let partCount = topo.shellCount;
  if (mesh.faceParts && mesh.faceParts.length === triCount && triCount > 0) {
    const seenParts = new Set<number>();
    const fp = mesh.faceParts;
    const ts = topo.triShellId;
    for (let t = 0; t < triCount; t++) {
      seenParts.add(fp[t] * 1048576 + ts[t]);
    }
    partCount = seenParts.size;
  }

  return {
    triangleCount: triCount,
    vertexCount: topo.uniqueVertCount,
    boundsMin: [minX, minY, minZ],
    boundsMax: [maxX, maxY, maxZ],
    dimensions: [dimX, dimY, dimZ],
    toolheadTriangles,
    overhangTriangles,
    nonManifoldEdges: topo.nonManifoldEdges,
    invertedNormals: topo.invertedEdges,
    shellCount: topo.shellCount,
    partCount,
    fitsBuildVolume,
  };
}

/**
 * Repairs degenerate faces, tiny debris shells, inconsistent triangle winding,
 * and inverted shell normals while preserving toolhead assignments.
 */
export function repairMeshData(mesh: EditableMeshData): {
  repaired: EditableMeshData;
  removedDegenerate: number;
  removedDuplicates: number;
  removedTinyShells: number;
  flippedTriangles: number;
  filledHoleTriangles: number;
} {
  const srcTriCount = getTriangleCount(mesh);
  const { vertexIds: rawVertIds } = weldVerticesFlat(mesh.positions);
  const cleanPos: number[] = [];
  const cleanTh: number[] = [];
  const cleanParts: number[] = [];
  const cleanOrig: number[] = [];
  const hasParts = Boolean(mesh.faceParts && mesh.faceParts.length === srcTriCount);
  const hasOrig = Boolean(mesh.originalToolheads && mesh.originalToolheads.length === srcTriCount);
  let removedDegenerate = 0;
  let removedDuplicates = 0;
  const seenTriKeys = new Set<string>();

  // 1. Remove zero-area / degenerate triangles and exact duplicate faces
  for (let t = 0; t < srcTriCount; t++) {
    const i = t * 9;
    const ax = mesh.positions[i],
      ay = mesh.positions[i + 1],
      az = mesh.positions[i + 2];
    const bx = mesh.positions[i + 3],
      by = mesh.positions[i + 4],
      bz = mesh.positions[i + 5];
    const cx = mesh.positions[i + 6],
      cy = mesh.positions[i + 7],
      cz = mesh.positions[i + 8];

    const ux = bx - ax,
      uy = by - ay,
      uz = bz - az;
    const vx = cx - ax,
      vy = cy - ay,
      vz = cz - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const area2 = Math.hypot(nx, ny, nz);

    if (area2 < 1e-8) {
      removedDegenerate++;
      continue;
    }

    const v0 = rawVertIds[t * 3];
    const v1 = rawVertIds[t * 3 + 1];
    const v2 = rawVertIds[t * 3 + 2];
    if (v0 === v1 || v1 === v2 || v2 === v0) {
      removedDegenerate++;
      continue;
    }
    const s0 = Math.min(v0, v1, v2);
    const s2 = Math.max(v0, v1, v2);
    const s1 = v0 + v1 + v2 - s0 - s2;
    const triKey = `${s0},${s1},${s2}`;
    if (seenTriKeys.has(triKey)) {
      removedDuplicates++;
      continue;
    }
    seenTriKeys.add(triKey);

    cleanPos.push(ax, ay, az, bx, by, bz, cx, cy, cz);
    cleanTh.push(mesh.faceToolheads[t] ?? 0);
    if (hasParts) cleanParts.push(mesh.faceParts![t]);
    if (hasOrig) cleanOrig.push(mesh.originalToolheads![t]);
  }

  let positions = new Float32Array(cleanPos);
  let faceToolheads = new Uint8Array(cleanTh);
  let faceParts = hasParts ? new Uint32Array(cleanParts) : undefined;
  let originalToolheads = hasOrig ? new Uint8Array(cleanOrig) : undefined;

  // 2. Analyze shells and remove tiny disconnected debris (< 4 tris or < 0.2% of largest shell when multi-shell)
  const topo = analyzeTopology(positions);
  let removedTinyShells = 0;
  if (topo.shellCount > 1) {
    let maxShellSize = 0;
    for (let s = 0; s < topo.shellCount; s++) {
      if (topo.shellSizes[s] > maxShellSize) maxShellSize = topo.shellSizes[s];
    }
    const minShellKeep = maxShellSize >= 100 ? Math.max(4, maxShellSize * 0.002) : 4;
    const dropShell = new Uint8Array(topo.shellCount);
    for (let s = 0; s < topo.shellCount; s++) {
      if (topo.shellSizes[s] < minShellKeep) {
        dropShell[s] = 1;
        removedTinyShells++;
      }
    }

    if (removedTinyShells > 0) {
      let keptCount = 0;
      for (let t = 0; t < topo.triCount; t++) {
        if (!dropShell[topo.triShellId[t]]) keptCount++;
      }
      const nextPos = new Float32Array(keptCount * 9);
      const nextTh = new Uint8Array(keptCount);
      const nextParts = faceParts ? new Uint32Array(keptCount) : undefined;
      const nextOrig = originalToolheads ? new Uint8Array(keptCount) : undefined;
      let k = 0;
      for (let t = 0; t < topo.triCount; t++) {
        if (dropShell[topo.triShellId[t]]) continue;
        const srcOff = t * 9;
        const dstOff = k * 9;
        nextPos[dstOff] = positions[srcOff];
        nextPos[dstOff + 1] = positions[srcOff + 1];
        nextPos[dstOff + 2] = positions[srcOff + 2];
        nextPos[dstOff + 3] = positions[srcOff + 3];
        nextPos[dstOff + 4] = positions[srcOff + 4];
        nextPos[dstOff + 5] = positions[srcOff + 5];
        nextPos[dstOff + 6] = positions[srcOff + 6];
        nextPos[dstOff + 7] = positions[srcOff + 7];
        nextPos[dstOff + 8] = positions[srcOff + 8];
        nextTh[k] = faceToolheads[t];
        if (nextParts && faceParts) nextParts[k] = faceParts[t];
        if (nextOrig && originalToolheads) nextOrig[k] = originalToolheads[t];
        k++;
      }
      positions = nextPos;
      faceToolheads = nextTh;
      faceParts = nextParts;
      originalToolheads = nextOrig;
    }
  }

  // 3. Enforce consistent winding per shell and positive signed volume
  const topo2 = analyzeTopology(positions);
  const visited = new Uint8Array(topo2.triCount);
  const queue = new Int32Array(topo2.triCount);
  let flippedTriangles = 0;

  const flipTri = (t: number) => {
    const i = t * 9;
    const tx = positions[i + 3],
      ty = positions[i + 4],
      tz = positions[i + 5];
    positions[i + 3] = positions[i + 6];
    positions[i + 4] = positions[i + 7];
    positions[i + 5] = positions[i + 8];
    positions[i + 6] = tx;
    positions[i + 7] = ty;
    positions[i + 8] = tz;
    const v1 = topo2.vertexIds[t * 3 + 1];
    topo2.vertexIds[t * 3 + 1] = topo2.vertexIds[t * 3 + 2];
    topo2.vertexIds[t * 3 + 2] = v1;
    flippedTriangles++;
  };

  const getEdgeDir = (t: number, a: number, b: number): number => {
    const v0 = topo2.vertexIds[t * 3];
    const v1 = topo2.vertexIds[t * 3 + 1];
    const v2 = topo2.vertexIds[t * 3 + 2];
    if ((v0 === a && v1 === b) || (v1 === a && v2 === b) || (v2 === a && v0 === b)) return 1;
    if ((v1 === a && v0 === b) || (v2 === a && v1 === b) || (v0 === a && v2 === b)) return -1;
    return 0;
  };

  const checkAndQueueNeighbor = (
    nb: number,
    cv0: number,
    cv1: number,
    cv2: number,
    tailRef: { v: number }
  ) => {
    if (visited[nb]) return;
    visited[nb] = 1;
    const d0 = getEdgeDir(nb, cv0, cv1);
    if (d0 === 1) flipTri(nb);
    else if (d0 === 0) {
      const d1 = getEdgeDir(nb, cv1, cv2);
      if (d1 === 1) flipTri(nb);
      else if (d1 === 0 && getEdgeDir(nb, cv2, cv0) === 1) flipTri(nb);
    }
    queue[tailRef.v++] = nb;
  };

  for (let s = 0; s < topo2.shellCount; s++) {
    const seed = topo2.shellSeeds[s];
    let head = 0;
    const tailRef = { v: 0 };
    queue[tailRef.v++] = seed;
    visited[seed] = 1;
    while (head < tailRef.v) {
      const curr = queue[head++];
      const cv0 = topo2.vertexIds[curr * 3];
      const cv1 = topo2.vertexIds[curr * 3 + 1];
      const cv2 = topo2.vertexIds[curr * 3 + 2];
      const nBase = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = topo2.triNeighborsFlat[nBase + k];
        if (nb === -1) break;
        checkAndQueueNeighbor(nb, cv0, cv1, cv2, tailRef);
      }
      if (topo2.extraNeighbors) {
        const ex = topo2.extraNeighbors.get(curr);
        if (ex) {
          for (let i = 0; i < ex.length; i++) {
            checkAndQueueNeighbor(ex[i], cv0, cv1, cv2, tailRef);
          }
        }
      }
    }

    // Check signed volume of shell
    let signedVol6 = 0;
    for (let idx = 0; idx < tailRef.v; idx++) {
      const t = queue[idx];
      const i = t * 9;
      const ax = positions[i], ay = positions[i + 1], az = positions[i + 2];
      const bx = positions[i + 3], by = positions[i + 4], bz = positions[i + 5];
      const cx = positions[i + 6], cy = positions[i + 7], cz = positions[i + 8];
      signedVol6 +=
        ax * (by * cz - bz * cy) +
        ay * (bz * cx - bx * cz) +
        az * (bx * cy - by * cx);
    }
    if (signedVol6 < -1e-6) {
      for (let idx = 0; idx < tailRef.v; idx++) {
        flipTri(queue[idx]);
      }
    }
  }

  if (flippedTriangles > 0) {
    topologyCache.delete(positions);
  }

  // 4. Cap closed boundary holes (edges referenced by only 1 triangle) while matching surrounding paint & winding
  let filledHoleTriangles = 0;
  const topo3 = flippedTriangles > 0 ? analyzeTopology(positions) : topo2;
  if (topo3.nonManifoldEdges > 0 && topo3.triCount > 0) {
    const edgeCounts = new Map<string, number>();
    const directedTri = new Map<string, number>();
    const vIds = topo3.vertexIds;
    const uPos = topo3.uniquePositions;

    for (let t = 0; t < topo3.triCount; t++) {
      const b = t * 3;
      const vs = [vIds[b], vIds[b + 1], vIds[b + 2]];
      for (let k = 0; k < 3; k++) {
        const a = vs[k];
        const c = vs[(k + 1) % 3];
        const uKey = a < c ? `${a}_${c}` : `${c}_${a}`;
        edgeCounts.set(uKey, (edgeCounts.get(uKey) ?? 0) + 1);
        directedTri.set(`${a}_${c}`, t);
      }
    }

    interface BoundaryEdge {
      from: number;
      to: number;
      tri: number;
      used: boolean;
    }
    const boundaryEdges: BoundaryEdge[] = [];
    const outgoing = new Map<number, number[]>();

    for (const [uKey, cnt] of edgeCounts.entries()) {
      if (cnt !== 1) continue;
      const sep = uKey.indexOf('_');
      const a = Number(uKey.slice(0, sep));
      const c = Number(uKey.slice(sep + 1));
      let from = a;
      let to = c;
      let tri = directedTri.get(`${a}_${c}`);
      if (tri === undefined) {
        from = c;
        to = a;
        tri = directedTri.get(`${c}_${a}`);
      }
      if (tri === undefined) continue;
      const idx = boundaryEdges.length;
      boundaryEdges.push({ from, to, tri, used: false });
      let list = outgoing.get(from);
      if (!list) {
        list = [];
        outgoing.set(from, list);
      }
      list.push(idx);
    }

    if (boundaryEdges.length >= 3) {
      const holePos: number[] = [];
      const holeTh: number[] = [];
      const holeParts: number[] = [];
      const holeOrig: number[] = [];

      for (let startIdx = 0; startIdx < boundaryEdges.length; startIdx++) {
        const startEdge = boundaryEdges[startIdx];
        if (startEdge.used) continue;

        const loopEdges: BoundaryEdge[] = [startEdge];
        startEdge.used = true;
        let currVert = startEdge.to;
        let closed = false;
        const maxLoop = Math.min(2000, boundaryEdges.length + 1);

        while (loopEdges.length < maxLoop) {
          if (currVert === startEdge.from) {
            closed = true;
            break;
          }
          const candList = outgoing.get(currVert);
          if (!candList) break;
          let picked: BoundaryEdge | null = null;
          for (let ci = 0; ci < candList.length; ci++) {
            const be = boundaryEdges[candList[ci]];
            if (!be.used) {
              picked = be;
              break;
            }
          }
          if (!picked) break;
          picked.used = true;
          loopEdges.push(picked);
          currVert = picked.to;
        }

        if (!closed || loopEdges.length < 3) continue;

        if (loopEdges.length === 3) {
          const v0 = loopEdges[0].from;
          const v1 = loopEdges[1].from;
          const v2 = loopEdges[2].from;
          const refTri = loopEdges[0].tri;
          // Reverse order relative to boundary chain so cap edge opposes each boundary half-edge
          holePos.push(
            uPos[v0 * 3], uPos[v0 * 3 + 1], uPos[v0 * 3 + 2],
            uPos[v2 * 3], uPos[v2 * 3 + 1], uPos[v2 * 3 + 2],
            uPos[v1 * 3], uPos[v1 * 3 + 1], uPos[v1 * 3 + 2]
          );
          holeTh.push(faceToolheads[refTri] ?? 0);
          if (faceParts) holeParts.push(faceParts[refTri] ?? 0);
          if (originalToolheads) holeOrig.push(originalToolheads[refTri] ?? 0);
          filledHoleTriangles++;
        } else {
          let cx = 0, cy = 0, cz = 0;
          for (let li = 0; li < loopEdges.length; li++) {
            const v = loopEdges[li].from;
            cx += uPos[v * 3];
            cy += uPos[v * 3 + 1];
            cz += uPos[v * 3 + 2];
          }
          cx /= loopEdges.length;
          cy /= loopEdges.length;
          cz /= loopEdges.length;

          for (let li = 0; li < loopEdges.length; li++) {
            const be = loopEdges[li];
            const refTri = be.tri;
            // Edge runs be.to -> be.from -> centroid so every edge has opposite partner
            holePos.push(
              uPos[be.to * 3], uPos[be.to * 3 + 1], uPos[be.to * 3 + 2],
              uPos[be.from * 3], uPos[be.from * 3 + 1], uPos[be.from * 3 + 2],
              cx, cy, cz
            );
            holeTh.push(faceToolheads[refTri] ?? 0);
            if (faceParts) holeParts.push(faceParts[refTri] ?? 0);
            if (originalToolheads) holeOrig.push(originalToolheads[refTri] ?? 0);
            filledHoleTriangles++;
          }
        }
      }

      if (filledHoleTriangles > 0) {
        const mergedPos = new Float32Array(positions.length + holePos.length);
        mergedPos.set(positions);
        mergedPos.set(holePos, positions.length);
        positions = mergedPos;

        const mergedTh = new Uint8Array(faceToolheads.length + holeTh.length);
        mergedTh.set(faceToolheads);
        mergedTh.set(holeTh, faceToolheads.length);
        faceToolheads = mergedTh;

        if (faceParts) {
          const mergedParts = new Uint32Array(faceParts.length + holeParts.length);
          mergedParts.set(faceParts);
          mergedParts.set(holeParts, faceParts.length);
          faceParts = mergedParts;
        }
        if (originalToolheads) {
          const mergedOrig = new Uint8Array(originalToolheads.length + holeOrig.length);
          mergedOrig.set(originalToolheads);
          mergedOrig.set(holeOrig, originalToolheads.length);
          originalToolheads = mergedOrig;
        }
        topologyCache.delete(positions);
      }
    }
  }

  return {
    repaired: {
      name: mesh.name,
      positions,
      faceToolheads,
      faceParts,
      originalToolheads,
      facePartNames: mesh.facePartNames ? { ...mesh.facePartNames } : undefined,
    },
    removedDegenerate,
    removedDuplicates,
    removedTinyShells,
    flippedTriangles,
    filledHoleTriangles,
  };
}

/**
 * Centers the model in X/Y and places its bottom-most vertex onto Z = 0.
 */
export function centerAndDropToPlate(
  mesh: EditableMeshData,
  inPlace: boolean = false
): EditableMeshData {
  const copy = inPlace ? mesh : cloneMeshData(mesh);
  const pos = copy.positions;
  if (pos.length === 0) return copy;

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i], y = pos[i + 1], z = pos[i + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  for (let i = 0; i < pos.length; i += 3) {
    pos[i] -= cx;
    pos[i + 1] -= cy;
    pos[i + 2] -= minZ;
  }
  return copy;
}

/**
 * Rotates the mesh so that the selected triangle's face lies flat on Z = 0.
 */
export function layFaceFlatOnPlate(
  mesh: EditableMeshData,
  triangleIndex: number
): EditableMeshData {
  const triCount = getTriangleCount(mesh);
  if (triangleIndex < 0 || triangleIndex >= triCount) return cloneMeshData(mesh);

  const normals = computePerTriangleNormals(mesh.positions);
  const nx = normals[triangleIndex * 3];
  const ny = normals[triangleIndex * 3 + 1];
  const nz = normals[triangleIndex * 3 + 2];

  const faceNormal = new THREE.Vector3(nx, ny, nz).normalize();
  const down = new THREE.Vector3(0, 0, -1);

  const quat = new THREE.Quaternion();
  if (faceNormal.dot(down) < -0.99999) {
    quat.setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
  } else {
    quat.setFromUnitVectors(faceNormal, down);
  }

  const copy = cloneMeshData(mesh);
  const pos = copy.positions;

  // Compute centroid so rotation stays near origin
  let cx = 0, cy = 0, cz = 0;
  const vCount = pos.length / 3;
  for (let i = 0; i < pos.length; i += 3) {
    cx += pos[i];
    cy += pos[i + 1];
    cz += pos[i + 2];
  }
  cx /= vCount;
  cy /= vCount;
  cz /= vCount;

  const v = new THREE.Vector3();
  let minZ = Infinity;
  for (let i = 0; i < pos.length; i += 3) {
    v.set(pos[i] - cx, pos[i + 1] - cy, pos[i + 2] - cz).applyQuaternion(quat);
    pos[i] = v.x + cx;
    pos[i + 1] = v.y + cy;
    pos[i + 2] = v.z + cz;
    if (pos[i + 2] < minZ) minZ = pos[i + 2];
  }

  for (let i = 0; i < pos.length; i += 3) {
    pos[i + 2] -= minZ;
  }

  return copy;
}

/**
 * Scales a mesh uniformly around its XY center and bottom Z anchor (`minZ`),
 * optionally restricted to triangles where `allowedMask[t] !== 0`.
 */
export function scaleMeshUniform(
  mesh: EditableMeshData,
  factor: number,
  allowedMask: Uint8Array | null = null
): EditableMeshData {
  return scaleMeshAxes(mesh, factor, factor, factor, allowedMask);
}

/**
 * Scales a mesh independently along X, Y, and Z around its XY center and bottom Z anchor (`minZ`),
 * optionally restricted to triangles where `allowedMask[t] !== 0`.
 */
export function scaleMeshAxes(
  mesh: EditableMeshData,
  sx: number,
  sy: number,
  sz: number,
  allowedMask: Uint8Array | null = null
): EditableMeshData {
  const copy = cloneMeshData(mesh);
  const pos = copy.positions;
  const triCount = Math.floor(pos.length / 9);
  if (triCount === 0) return copy;
  if (
    !Number.isFinite(sx) || sx <= 1e-5 ||
    !Number.isFinite(sy) || sy <= 1e-5 ||
    !Number.isFinite(sz) || sz <= 1e-5
  ) {
    return copy;
  }

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity;
  let count = 0;
  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    count++;
    const base = t * 9;
    for (let v = 0; v < 9; v += 3) {
      const x = pos[base + v], y = pos[base + v + 1], z = pos[base + v + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
    }
  }
  if (count === 0) return copy;

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const anchorZ = allowedMask ? minZ : 0;

  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    const base = t * 9;
    for (let v = 0; v < 9; v += 3) {
      pos[base + v] = cx + (pos[base + v] - cx) * sx;
      pos[base + v + 1] = cy + (pos[base + v + 1] - cy) * sy;
      pos[base + v + 2] = anchorZ + (pos[base + v + 2] - minZ) * sz;
    }
  }
  return copy;
}

export function scaleMeshNonUniform(
  mesh: EditableMeshData,
  sx: number,
  sy: number,
  sz: number,
  allowedMask: Uint8Array | null = null
): EditableMeshData {
  return scaleMeshAxes(mesh, sx, sy, sz, allowedMask);
}

export function translateMesh(
  mesh: EditableMeshData,
  dx: number,
  dy: number,
  dz: number,
  allowedMask: Uint8Array | null = null
): EditableMeshData {
  const copy = cloneMeshData(mesh);
  const pos = copy.positions;
  const triCount = Math.floor(pos.length / 9);
  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    const base = t * 9;
    for (let v = 0; v < 9; v += 3) {
      pos[base + v] += dx;
      pos[base + v + 1] += dy;
      pos[base + v + 2] += dz;
    }
  }
  return copy;
}

/**
 * Moves the active model (or whole plate) so its XY bounding box center is at
 * `(targetCenterX, targetCenterY)` and optionally sets its lowest Z to `targetMinZ`.
 */
export function moveMeshToPlatePoint(
  mesh: EditableMeshData,
  targetCenterX: number,
  targetCenterY: number,
  targetMinZ: number | null = null,
  allowedMask: Uint8Array | null = null
): EditableMeshData {
  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);
  if (triCount === 0) return cloneMeshData(mesh);

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity;
  let count = 0;
  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    count++;
    const base = t * 9;
    for (let v = 0; v < 9; v += 3) {
      const x = pos[base + v], y = pos[base + v + 1], z = pos[base + v + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
    }
  }
  if (count === 0) return cloneMeshData(mesh);

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const dx = targetCenterX - cx;
  const dy = targetCenterY - cy;
  const dz = targetMinZ !== null && Number.isFinite(targetMinZ) ? targetMinZ - minZ : 0;
  return translateMesh(mesh, dx, dy, dz, allowedMask);
}

/**
 * Rotates the mesh (or active model triangles) around its bounding center on axis `'x' | 'y' | 'z'`.
 * When `dropToPlate` is true and axis is X or Y, aligns the resulting lowest point back to `Z = 0`.
 */
export function rotateMeshAxis(
  mesh: EditableMeshData,
  axis: 'x' | 'y' | 'z',
  degrees: number,
  dropToPlate: boolean = true,
  allowedMask: Uint8Array | null = null
): EditableMeshData {
  const copy = cloneMeshData(mesh);
  const pos = copy.positions;
  const triCount = Math.floor(pos.length / 9);
  if (triCount === 0 || !Number.isFinite(degrees)) return copy;

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  let count = 0;
  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    count++;
    const base = t * 9;
    for (let v = 0; v < 9; v += 3) {
      const x = pos[base + v], y = pos[base + v + 1], z = pos[base + v + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }
  if (count === 0) return copy;

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const cz = (minZ + maxZ) / 2;
  const rad = (degrees * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);

  let newMinZ = Infinity;
  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    const base = t * 9;
    for (let v = 0; v < 9; v += 3) {
      const dx = pos[base + v] - cx;
      const dy = pos[base + v + 1] - cy;
      const dz = pos[base + v + 2] - cz;
      let rx = dx, ry = dy, rz = dz;
      if (axis === 'x') {
        ry = dy * cos - dz * sin;
        rz = dy * sin + dz * cos;
      } else if (axis === 'y') {
        rx = dx * cos + dz * sin;
        rz = -dx * sin + dz * cos;
      } else {
        rx = dx * cos - dy * sin;
        ry = dx * sin + dy * cos;
      }
      const nx = cx + rx;
      const ny = cy + ry;
      const nz = cz + rz;
      pos[base + v] = nx;
      pos[base + v + 1] = ny;
      pos[base + v + 2] = nz;
      if (nz < newMinZ) newMinZ = nz;
    }
  }

  if (dropToPlate && axis !== 'z' && Number.isFinite(newMinZ)) {
    const targetFloor = allowedMask ? minZ : 0;
    const shiftZ = targetFloor - newMinZ;
    if (Math.abs(shiftZ) > 1e-6) {
      for (let t = 0; t < triCount; t++) {
        if (allowedMask && allowedMask[t] === 0) continue;
        const base = t * 9;
        pos[base + 2] += shiftZ;
        pos[base + 5] += shiftZ;
        pos[base + 8] += shiftZ;
      }
    }
  }

  return copy;
}

export function rotateMeshZ(
  mesh: EditableMeshData,
  degrees: number,
  allowedMask: Uint8Array | null = null
): EditableMeshData {
  return rotateMeshAxis(mesh, 'z', degrees, false, allowedMask);
}

/**
 * Converts a Three.js BufferGeometry (indexed or non-indexed, assumed already in Z-up mm)
 * into EditableMeshData.
 */
export function bufferGeometryToEditableMesh(
  geometry: THREE.BufferGeometry,
  name: string,
  defaultToolhead: ToolheadId = 0
): EditableMeshData {
  const nonIndexed = geometry.index ? geometry.toNonIndexed() : geometry;
  const posAttr = nonIndexed.getAttribute('position');
  const positions = new Float32Array(posAttr.array as ArrayLike<number>);
  const triCount = Math.floor(positions.length / 9);
  const faceToolheads = new Uint8Array(triCount);
  faceToolheads.fill(defaultToolhead);

  if (geometry.index) {
    nonIndexed.dispose();
  }

  return {
    name,
    positions,
    faceToolheads,
  };
}

/**
 * Builds a Three.js BufferGeometry with `position`, flat `normal`, `aToolhead`, and `aOverhang`
 * attributes, ready for the custom multi-material GLSL shader + three-mesh-bvh.
 */
export function buildViewportGeometry(
  mesh: EditableMeshData,
  overhangDeg: number = SNAPMAKER_U1.overhangThresholdDeg
): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  const triCount = getTriangleCount(mesh);
  const positions = new Float32Array(mesh.positions);
  const faceNormals = computePerTriangleNormals(positions);

  const normals = new Float32Array(triCount * 9);
  const toolheads = new Float32Array(triCount * 3);
  const overhang = new Float32Array(triCount * 3);
  const preview = new Float32Array(triCount * 3);
  const border = new Float32Array(triCount * 3);
  const modelDim = new Float32Array(triCount * 3);

  let minZ = Infinity;
  for (let i = 2; i < positions.length; i += 3) {
    if (positions[i] < minZ) minZ = positions[i];
  }
  const sinThreshold = Math.sin((overhangDeg * Math.PI) / 180);

  for (let t = 0; t < triCount; t++) {
    const nx = faceNormals[t * 3];
    const ny = faceNormals[t * 3 + 1];
    const nz = faceNormals[t * 3 + 2];

    const avgZ = (positions[t * 9 + 2] + positions[t * 9 + 5] + positions[t * 9 + 8]) / 3;
    const onPlate = avgZ <= minZ + 0.08 && nz < -0.95;
    let overhangStrength = 0;
    if (!onPlate && nz < -sinThreshold) {
      overhangStrength = Math.min(1, (-nz - sinThreshold) / Math.max(0.05, 1 - sinThreshold));
    }

    const th = mesh.faceToolheads[t] ?? 0;

    for (let k = 0; k < 3; k++) {
      const vo = t * 9 + k * 3;
      normals[vo] = nx;
      normals[vo + 1] = ny;
      normals[vo + 2] = nz;

      const ao = t * 3 + k;
      toolheads[ao] = th;
      overhang[ao] = overhangStrength;
    }
  }

  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setAttribute('aToolhead', new THREE.BufferAttribute(toolheads, 1));
  geometry.setAttribute('aOverhang', new THREE.BufferAttribute(overhang, 1));
  geometry.setAttribute('aPreview', new THREE.BufferAttribute(preview, 1));
  geometry.setAttribute('aBorder', new THREE.BufferAttribute(border, 1));
  geometry.setAttribute('aModelDim', new THREE.BufferAttribute(modelDim, 1));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  return geometry;
}

/**
 * Detects separate paintable models on the current plate, preferring imported `faceParts`
 * (multi-object/multi-part 3MFs) and falling back to disconnected topological shells (`shellCount > 1`).
 * Returns `models` only when 2+ distinct models (>= 4 triangles each) exist on the plate.
 */
export function extractPlateModels(mesh: EditableMeshData): {
  models: PlateModelInfo[];
  triModelIds: Int32Array;
} {
  const triCount = getTriangleCount(mesh);
  if (triCount === 0) {
    return { models: [], triModelIds: new Int32Array(0) };
  }

  const pos = mesh.positions;
  const hasParts = Boolean(mesh.faceParts && mesh.faceParts.length === triCount);
  let source: 'part' | 'shell' = 'shell';
  const triModelIds = new Int32Array(triCount);

  if (hasParts) {
    const uniqueParts = new Set<number>();
    const parts = mesh.faceParts!;
    for (let t = 0; t < triCount; t++) {
      if (parts[t] > 0) uniqueParts.add(parts[t]);
    }
    if (uniqueParts.size > 1) {
      source = 'part';
      for (let t = 0; t < triCount; t++) {
        triModelIds[t] = parts[t];
      }
    }
  }

  if (source === 'shell') {
    const topo = analyzeTopology(pos);
    if (topo.shellCount <= 1) {
      return { models: [], triModelIds: new Int32Array(0) };
    }
    let validShells = 0;
    for (let s = 0; s < topo.shellCount; s++) {
      if (topo.shellSizes[s] >= 4) validShells++;
    }
    if (validShells <= 1) {
      return { models: [], triModelIds: new Int32Array(0) };
    }
    for (let t = 0; t < triCount; t++) {
      triModelIds[t] = topo.triShellId[t];
    }
  }

  interface Accum {
    id: number;
    triCount: number;
    minX: number;
    minY: number;
    minZ: number;
    maxX: number;
    maxY: number;
    maxZ: number;
    thCounts: [number, number, number, number];
  }
  const map = new Map<number, Accum>();

  for (let t = 0; t < triCount; t++) {
    const id = triModelIds[t];
    let acc = map.get(id);
    if (!acc) {
      acc = {
        id,
        triCount: 0,
        minX: Infinity,
        minY: Infinity,
        minZ: Infinity,
        maxX: -Infinity,
        maxY: -Infinity,
        maxZ: -Infinity,
        thCounts: [0, 0, 0, 0],
      };
      map.set(id, acc);
    }
    acc.triCount++;
    const th = (mesh.faceToolheads[t] ?? 0) & 3;
    acc.thCounts[th]++;

    const p9 = t * 9;
    for (let k = 0; k < 3; k++) {
      const vx = pos[p9 + k * 3];
      const vy = pos[p9 + k * 3 + 1];
      const vz = pos[p9 + k * 3 + 2];
      if (vx < acc.minX) acc.minX = vx;
      if (vy < acc.minY) acc.minY = vy;
      if (vz < acc.minZ) acc.minZ = vz;
      if (vx > acc.maxX) acc.maxX = vx;
      if (vy > acc.maxY) acc.maxY = vy;
      if (vz > acc.maxZ) acc.maxZ = vz;
    }
  }

  const rawList = Array.from(map.values()).filter((a) => a.triCount >= 4);
  if (rawList.length <= 1) {
    return { models: [], triModelIds: new Int32Array(0) };
  }

  // Sort left-to-right (X) then front-to-back (Y) for predictable order
  rawList.sort((a, b) => {
    const cxA = (a.minX + a.maxX) * 0.5;
    const cxB = (b.minX + b.maxX) * 0.5;
    if (Math.abs(cxA - cxB) > 2) return cxA - cxB;
    return (a.minY + a.maxY) * 0.5 - (b.minY + b.maxY) * 0.5;
  });

  const models: PlateModelInfo[] = rawList.map((a, idx) => {
    let domTh: ToolheadId = 0;
    let bestCount = -1;
    for (let k = 0; k < 4; k++) {
      if (a.thCounts[k] > bestCount) {
        bestCount = a.thCounts[k];
        domTh = k as ToolheadId;
      }
    }
    const named = source === 'part' ? mesh.facePartNames?.[a.id]?.trim() : undefined;
    return {
      id: a.id,
      source,
      name: named || `Model ${idx + 1}`,
      triangleCount: a.triCount,
      boundsMin: [a.minX, a.minY, a.minZ],
      boundsMax: [a.maxX, a.maxY, a.maxZ],
      dimensions: [a.maxX - a.minX, a.maxY - a.minY, a.maxZ - a.minZ],
      dominantToolhead: domTh,
    };
  });

  return { models, triModelIds };
}

/**
 * Builds a per-triangle mask (1 = editable, 0 = locked) when one or more specific plate models
 * are selected, or returns `null` when all models on the plate are editable.
 */
export function buildModelSelectionMask(
  mesh: EditableMeshData,
  selectedModelIds: number | number[] | ReadonlySet<number> | null,
  extracted?: { models: PlateModelInfo[]; triModelIds: Int32Array }
): Uint8Array | null {
  if (selectedModelIds === null) return null;
  const info = extracted ?? extractPlateModels(mesh);
  if (info.models.length <= 1 || info.triModelIds.length === 0) return null;

  const validModelSet = new Set(info.models.map((m) => m.id));
  const pickedSet = new Set<number>();
  if (typeof selectedModelIds === 'number') {
    if (validModelSet.has(selectedModelIds)) pickedSet.add(selectedModelIds);
  } else {
    for (const id of selectedModelIds) {
      if (validModelSet.has(id)) pickedSet.add(id);
    }
  }

  if (pickedSet.size === 0 || pickedSet.size >= info.models.length) return null;

  const mask = new Uint8Array(info.triModelIds.length);
  for (let t = 0; t < info.triModelIds.length; t++) {
    if (pickedSet.has(info.triModelIds[t])) mask[t] = 1;
  }
  return mask;
}
