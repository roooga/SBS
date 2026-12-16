import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';
import {
  analyzeTopology,
  computePerTriangleNormals,
  MeshTopology,
  quantizeVertexKey,
} from './meshUtils';
import { EditableMeshData, ToolheadId } from '../types/studio';

export interface BorderStroke {
  /** Ordered smoothed 3D surface polyline points [x0,y0,z0, x1,y1,z1, ...] */
  points: Float32Array;
  widthMm: number;
  closed: boolean;
}

/**
 * Reusable centroid helper from triangle index without allocations.
 */
function triCentroid(pos: Float32Array, tri: number, out: [number, number, number]): void {
  const i = tri * 9;
  out[0] = (pos[i] + pos[i + 3] + pos[i + 6]) / 3;
  out[1] = (pos[i + 1] + pos[i + 4] + pos[i + 7]) / 3;
  out[2] = (pos[i + 2] + pos[i + 5] + pos[i + 8]) / 3;
}

/**
 * Traces an unbroken edge-connected path of triangles across `topology.triNeighborsFlat`
 * from `startTri` to `endTri` using heuristic-guided Best-First Search.
 * Guarantees zero pinholes even during fast cursor drags on 1.6M+ triangle meshes.
 */
export function traceSurfaceBorderPath(
  positions: Float32Array,
  topology: MeshTopology,
  startTri: number,
  endTri: number,
  maxVisited: number = 4000
): Int32Array {
  const triCount = topology.triCount;
  if (startTri < 0 || startTri >= triCount || endTri < 0 || endTri >= triCount) {
    return new Int32Array(0);
  }
  if (startTri === endTri) {
    return new Int32Array([startTri]);
  }

  const endC: [number, number, number] = [0, 0, 0];
  triCentroid(positions, endTri, endC);
  const startC: [number, number, number] = [0, 0, 0];
  triCentroid(positions, startTri, startC);

  const visited = new Set<number>([startTri]);
  const parentMap = new Map<number, number>();
  const heapTri: number[] = [startTri];
  const heapScore: number[] = [
    Math.hypot(endC[0] - startC[0], endC[1] - startC[1], endC[2] - startC[2]),
  ];

  const swapHeap = (a: number, b: number) => {
    const t = heapTri[a];
    heapTri[a] = heapTri[b];
    heapTri[b] = t;
    const s = heapScore[a];
    heapScore[a] = heapScore[b];
    heapScore[b] = s;
  };

  const pushHeap = (tri: number, score: number) => {
    let i = heapTri.length;
    heapTri.push(tri);
    heapScore.push(score);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heapScore[p] <= heapScore[i]) break;
      swapHeap(p, i);
      i = p;
    }
  };

  const popHeap = (): number => {
    const top = heapTri[0];
    const lastT = heapTri.pop()!;
    const lastS = heapScore.pop()!;
    if (heapTri.length > 0) {
      heapTri[0] = lastT;
      heapScore[0] = lastS;
      let i = 0;
      const n = heapTri.length;
      while (true) {
        const l = i * 2 + 1;
        const r = l + 1;
        let smallest = i;
        if (l < n && heapScore[l] < heapScore[smallest]) smallest = l;
        if (r < n && heapScore[r] < heapScore[smallest]) smallest = r;
        if (smallest === i) break;
        swapHeap(i, smallest);
        i = smallest;
      }
    }
    return top;
  };

  const nbsFlat = topology.triNeighborsFlat;
  const cTmp: [number, number, number] = [0, 0, 0];
  let found = false;

  while (heapTri.length > 0 && visited.size < maxVisited) {
    const curr = popHeap();
    if (curr === endTri) {
      found = true;
      break;
    }
    const base = curr * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[base + k];
      if (nb === -1) break;
      if (visited.has(nb)) continue;
      visited.add(nb);
      parentMap.set(nb, curr);
      if (nb === endTri) {
        found = true;
        break;
      }
      triCentroid(positions, nb, cTmp);
      const distEnd = Math.hypot(endC[0] - cTmp[0], endC[1] - cTmp[1], endC[2] - cTmp[2]);
      pushHeap(nb, distEnd);
    }
    if (found) break;
  }

  if (!found) {
    return new Int32Array([startTri, endTri]);
  }

  const rev: number[] = [endTri];
  let cur = endTri;
  while (cur !== startTri) {
    const p = parentMap.get(cur);
    if (p === undefined) break;
    rev.push(p);
    cur = p;
  }
  rev.reverse();
  return new Int32Array(rev);
}

/**
 * Stamps or erases a smooth geodesic ribbon around `centerTris` into `borderMask`
 * within `radiusMm`, writing changed triangle indices into `outChanged` if provided.
 */
export function stampBorderRibbon(
  positions: Float32Array,
  topology: MeshTopology,
  borderMask: Uint8Array,
  centerTris: ArrayLike<number>,
  radiusMm: number,
  value: 0 | 1,
  outChanged?: number[]
): void {
  const triCount = topology.triCount;
  const radSq = Math.max(0.04, radiusMm * radiusMm * 0.25);
  const nbsFlat = topology.triNeighborsFlat;
  const cSeed: [number, number, number] = [0, 0, 0];
  const cNb: [number, number, number] = [0, 0, 0];

  const mark = (tri: number) => {
    if (tri < 0 || tri >= triCount) return;
    if (borderMask[tri] !== value) {
      borderMask[tri] = value;
      outChanged?.push(tri);
    }
  };

  for (let i = 0; i < centerTris.length; i++) {
    const seed = centerTris[i];
    if (seed < 0 || seed >= triCount) continue;
    mark(seed);

    triCentroid(positions, seed, cSeed);
    const localVisited = new Set<number>([seed]);
    const q: number[] = [seed];
    let head = 0;

    while (head < q.length && localVisited.size < 180) {
      const curr = q[head++];
      const b = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (localVisited.has(nb)) continue;
        triCentroid(positions, nb, cNb);
        const dx = cNb[0] - cSeed[0];
        const dy = cNb[1] - cSeed[1];
        const dz = cNb[2] - cSeed[2];
        if (dx * dx + dy * dy + dz * dz <= radSq) {
          localVisited.add(nb);
          q.push(nb);
          mark(nb);
        }
      }
    }
  }
}

/**
 * Trims overshoot/pigtail hooks when the user's stroke loops back past its start point,
 * returning the clean trimmed polyline and whether it formed a closed loop.
 */
export function trimOverlappingStrokeEnds(
  rawPoints: Float32Array,
  snapRadiusMm: number
): { points: Float32Array; autoClosed: boolean } {
  const count = Math.floor(rawPoints.length / 3);
  if (count < 6) return { points: new Float32Array(rawPoints), autoClosed: false };

  const fx = rawPoints[0], fy = rawPoints[1], fz = rawPoints[2];
  const lx = rawPoints[(count - 1) * 3], ly = rawPoints[(count - 1) * 3 + 1], lz = rawPoints[(count - 1) * 3 + 2];
  const endDist = Math.hypot(lx - fx, ly - fy, lz - fz);

  if (count >= 10) {
    const minLoopPts = Math.max(6, Math.floor(count * 0.35));
    const maxHead = Math.floor(count * 0.4);
    const minTail = Math.floor(count * 0.6);
    const rSq = snapRadiusMm * snapRadiusMm;
    let bestSq = rSq;
    let bestHead = -1;
    let bestTail = -1;

    for (let i = 0; i <= maxHead; i++) {
      const ix = rawPoints[i * 3], iy = rawPoints[i * 3 + 1], iz = rawPoints[i * 3 + 2];
      for (let j = count - 1; j >= minTail; j--) {
        if (j - i < minLoopPts) break;
        const dx = rawPoints[j * 3] - ix;
        const dy = rawPoints[j * 3 + 1] - iy;
        const dz = rawPoints[j * 3 + 2] - iz;
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq <= bestSq) {
          bestSq = dSq;
          bestHead = i;
          bestTail = j;
        }
      }
    }

    if (bestHead !== -1 && (bestHead > 0 || bestTail < count - 1)) {
      const sliceLen = bestTail - bestHead + 1;
      const trimmed = new Float32Array(sliceLen * 3);
      for (let k = 0; k < sliceLen; k++) {
        const src = (bestHead + k) * 3;
        trimmed[k * 3] = rawPoints[src];
        trimmed[k * 3 + 1] = rawPoints[src + 1];
        trimmed[k * 3 + 2] = rawPoints[src + 2];
      }
      return { points: trimmed, autoClosed: true };
    }
  }

  return {
    points: new Float32Array(rawPoints),
    autoClosed: endDist <= snapRadiusMm,
  };
}

function resamplePolylinePoints3D(
  rawPoints: Float32Array,
  closed: boolean,
  stepMm: number
): Array<[number, number, number]> {
  const count = Math.floor(rawPoints.length / 3);
  const pts: Array<[number, number, number]> = [];
  for (let i = 0; i < count; i++) {
    pts.push([rawPoints[i * 3], rawPoints[i * 3 + 1], rawPoints[i * 3 + 2]]);
  }
  if (closed && pts.length > 3) {
    const first = pts[0];
    const last = pts[pts.length - 1];
    if (Math.hypot(first[0] - last[0], first[1] - last[1], first[2] - last[2]) < 1e-3) {
      pts.pop();
    }
  }
  if (pts.length < 3) return pts;

  const resampled: Array<[number, number, number]> = [pts[0]];
  const limit = closed ? pts.length : pts.length - 1;
  let accum = 0;
  for (let i = 0; i < limit; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const segLen = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    if (segLen < 1e-5) continue;
    let tDist = stepMm - accum;
    while (tDist <= segLen) {
      const f = tDist / segLen;
      resampled.push([
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
      ]);
      tDist += stepMm;
    }
    accum = segLen - (tDist - stepMm);
  }
  if (!closed && resampled.length > 0) {
    const last = pts[pts.length - 1];
    const tail = resampled[resampled.length - 1];
    if (Math.hypot(last[0] - tail[0], last[1] - tail[1], last[2] - tail[2]) > stepMm * 0.25) {
      resampled.push(last);
    }
  }
  return resampled.length >= 3 ? resampled : pts;
}

/**
 * Uniformly resamples and applies volume-preserving Taubin smoothing to a 3D surface polyline.
 */
export function smoothPolyline3D(
  rawPoints: Float32Array,
  closed: boolean,
  stepMm: number = 1.2,
  smoothPasses: number = 6
): Float32Array {
  if (Math.floor(rawPoints.length / 3) < 3) return new Float32Array(rawPoints);
  let cur = resamplePolylinePoints3D(rawPoints, closed, stepMm);
  const n = cur.length;
  if (n < 3) return new Float32Array(rawPoints);

  for (let pass = 0; pass < smoothPasses; pass++) {
    const next: Array<[number, number, number]> = cur.map((p) => [p[0], p[1], p[2]]);
    const w = pass % 2 === 0 ? 0.55 : -0.28;
    for (let i = 0; i < n; i++) {
      if (!closed && (i === 0 || i === n - 1)) continue;
      const prev = cur[(i - 1 + n) % n];
      const self = cur[i];
      const nxt = cur[(i + 1) % n];
      next[i] = [
        self[0] + w * ((prev[0] + nxt[0]) * 0.5 - self[0]),
        self[1] + w * ((prev[1] + nxt[1]) * 0.5 - self[1]),
        self[2] + w * ((prev[2] + nxt[2]) * 0.5 - self[2]),
      ];
    }
    cur = next;
  }

  const out = new Float32Array(cur.length * 3);
  for (let i = 0; i < cur.length; i++) {
    out[i * 3] = cur[i][0];
    out[i * 3 + 1] = cur[i][1];
    out[i * 3 + 2] = cur[i][2];
  }
  return out;
}

/**
 * Heavy C2 geometric spline smoother for sculpted/fuzzy meshes: uses pure Gaussian Laplacian
 * relaxation (with closed-loop centroid/radius preservation) so hand wobble and hooks melt into linear curves.
 */
export function smoothGeometricSpline3D(
  rawPoints: Float32Array,
  closed: boolean,
  stepMm: number = 0.8,
  smoothPasses: number = 24
): Float32Array {
  if (Math.floor(rawPoints.length / 3) < 3) return new Float32Array(rawPoints);
  let cur = resamplePolylinePoints3D(rawPoints, closed, stepMm);
  const n = cur.length;
  if (n < 4) return new Float32Array(rawPoints);

  let cx0 = 0, cy0 = 0, cz0 = 0, r0 = 0;
  if (closed) {
    for (let i = 0; i < n; i++) {
      cx0 += cur[i][0]; cy0 += cur[i][1]; cz0 += cur[i][2];
    }
    cx0 /= n; cy0 /= n; cz0 /= n;
    for (let i = 0; i < n; i++) {
      r0 += Math.hypot(cur[i][0] - cx0, cur[i][1] - cy0, cur[i][2] - cz0);
    }
    r0 /= n;
  }

  for (let pass = 0; pass < smoothPasses; pass++) {
    const next: Array<[number, number, number]> = cur.map((p) => [p[0], p[1], p[2]]);
    for (let i = 0; i < n; i++) {
      if (!closed && (i === 0 || i === n - 1)) continue;
      const prev = cur[(i - 1 + n) % n];
      const self = cur[i];
      const nxt = cur[(i + 1) % n];
      next[i] = [
        self[0] + 0.52 * ((prev[0] + nxt[0]) * 0.5 - self[0]),
        self[1] + 0.52 * ((prev[1] + nxt[1]) * 0.5 - self[1]),
        self[2] + 0.52 * ((prev[2] + nxt[2]) * 0.5 - self[2]),
      ];
    }
    cur = next;
  }

  if (closed && r0 > 1e-4) {
    let cx1 = 0, cy1 = 0, cz1 = 0, r1 = 0;
    for (let i = 0; i < n; i++) {
      cx1 += cur[i][0]; cy1 += cur[i][1]; cz1 += cur[i][2];
    }
    cx1 /= n; cy1 /= n; cz1 /= n;
    for (let i = 0; i < n; i++) {
      r1 += Math.hypot(cur[i][0] - cx1, cur[i][1] - cy1, cur[i][2] - cz1);
    }
    r1 /= n;
    const scale = r1 > 1e-4 ? r0 / r1 : 1;
    for (let i = 0; i < n; i++) {
      cur[i] = [
        cx0 + (cur[i][0] - cx1) * scale,
        cy0 + (cur[i][1] - cy1) * scale,
        cz0 + (cur[i][2] - cz1) * scale,
      ];
    }
  }

  const out = new Float32Array(cur.length * 3);
  for (let i = 0; i < cur.length; i++) {
    out[i * 3] = cur[i][0];
    out[i * 3 + 1] = cur[i][1];
    out[i * 3 + 2] = cur[i][2];
  }
  return out;
}

function closestPointOnTriangle3D(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number
): [number, number, number, number] {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) return [ax, ay, az, apx * apx + apy * apy + apz * apz];

  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) return [bx, by, bz, bpx * bpx + bpy * bpy + bpz * bpz];

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / Math.max(1e-12, d1 - d3);
    const qx = ax + v * abx, qy = ay + v * aby, qz = az + v * abz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    return [qx, qy, qz, dx * dx + dy * dy + dz * dz];
  }

  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) return [cx, cy, cz, cpx * cpx + cpy * cpy + cpz * cpz];

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / Math.max(1e-12, d2 - d6);
    const qx = ax + w * acx, qy = ay + w * acy, qz = az + w * acz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    return [qx, qy, qz, dx * dx + dy * dy + dz * dz];
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / Math.max(1e-12, (d4 - d3) + (d5 - d6));
    const qx = bx + w * (cx - bx), qy = by + w * (cy - by), qz = bz + w * (cz - bz);
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    return [qx, qy, qz, dx * dx + dy * dy + dz * dz];
  }

  const denom = 1 / Math.max(1e-12, va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  const qx = ax + abx * v + acx * w;
  const qy = ay + aby * v + acy * w;
  const qz = az + abz * v + acz * w;
  const dx = px - qx, dy = py - qy, dz = pz - qz;
  return [qx, qy, qz, dx * dx + dy * dy + dz * dz];
}

/**
 * Rebuilds the entire `borderMask` cleanly from a list of smoothed `BorderStroke` entries
 * by projecting each smoothed polyline onto the 3D surface via BVH and tracing contiguous
 * edge-connected surface paths (zero pinholes, smooth curved borders).
 */
export function rasterizeBorderStrokes(
  positions: Float32Array,
  topology: MeshTopology,
  bvh: MeshBVH | null,
  strokes: BorderStroke[],
  outMask?: Uint8Array
): Uint8Array {
  const triCount = topology.triCount;
  const mask = outMask && outMask.length === triCount ? outMask : new Uint8Array(triCount);
  mask.fill(0);
  if (!bvh || strokes.length === 0) return mask;

  const queryPt = new THREE.Vector3();
  const targetInfo = { point: new THREE.Vector3(), distance: 0, faceIndex: 0 };

  for (let s = 0; s < strokes.length; s++) {
    const stroke = strokes[s];
    const pts = stroke.points;
    const n = Math.floor(pts.length / 3);
    if (n === 0) continue;

    const hitTris: number[] = [];
    for (let i = 0; i < n; i++) {
      queryPt.set(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]);
      const hit = bvh.closestPointToPoint(queryPt, targetInfo as any);
      if (hit && hit.faceIndex != null && hit.faceIndex >= 0 && hit.faceIndex < triCount) {
        if (hitTris.length === 0 || hitTris[hitTris.length - 1] !== hit.faceIndex) {
          hitTris.push(hit.faceIndex);
        }
      }
    }
    if (hitTris.length === 0) continue;

    const centerline: number[] = [hitTris[0]];
    for (let i = 0; i < hitTris.length - 1; i++) {
      const seg = traceSurfaceBorderPath(positions, topology, hitTris[i], hitTris[i + 1]);
      for (let j = 1; j < seg.length; j++) centerline.push(seg[j]);
    }
    if (stroke.closed && hitTris.length > 2) {
      const seg = traceSurfaceBorderPath(
        positions,
        topology,
        hitTris[hitTris.length - 1],
        hitTris[0]
      );
      for (let j = 1; j < seg.length; j++) centerline.push(seg[j]);
    }

    stampBorderRibbon(positions, topology, mask, centerline, stroke.widthMm, 1);
  }

  return mask;
}

const TRI_PAIR_STRIDE = 16777216;
const blockedPairsCache = new WeakMap<Float32Array, WeakMap<Float32Array, Set<number>>>();

/**
 * Resolves `cutSegments` (`[ax,ay,az, bx,by,bz, ...]`) into a fast `Set<number>` of blocked
 * triangle adjacency pairs `(hiTri * STRIDE + loTri)` for O(1) BFS barrier checks.
 */
export function getBlockedTriPairs(
  positions: Float32Array,
  topology: MeshTopology,
  cutSegments: Float32Array | null | undefined
): Set<number> | null {
  if (!cutSegments || cutSegments.length < 6) return null;
  let byCut = blockedPairsCache.get(positions);
  if (byCut) {
    const hit = byCut.get(cutSegments);
    if (hit) return hit;
  }

  // Compute bounding box of cut segments so only local vertices are indexed
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < cutSegments.length; i += 3) {
    const x = cutSegments[i], y = cutSegments[i + 1], z = cutSegments[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const pad = 0.05;
  minX -= pad; minY -= pad; minZ -= pad;
  maxX += pad; maxY += pad; maxZ += pad;

  const uv = topology.uniquePositions;
  const uCount = topology.uniqueVertCount;
  const vertByKey = new Map<string, number>();
  for (let v = 0; v < uCount; v++) {
    const o = v * 3;
    const x = uv[o], y = uv[o + 1], z = uv[o + 2];
    if (x >= minX && x <= maxX && y >= minY && y <= maxY && z >= minZ && z <= maxZ) {
      vertByKey.set(quantizeVertexKey(x, y, z), v);
    }
  }

  const cutVertSet = new Set<number>();
  const cutEdgeSet = new Set<number>();
  const VERT_STRIDE = 16777216;
  for (let i = 0; i < cutSegments.length; i += 6) {
    const va = vertByKey.get(quantizeVertexKey(cutSegments[i], cutSegments[i + 1], cutSegments[i + 2]));
    const vb = vertByKey.get(quantizeVertexKey(cutSegments[i + 3], cutSegments[i + 4], cutSegments[i + 5]));
    if (va !== undefined && vb !== undefined && va !== vb) {
      cutVertSet.add(va);
      cutVertSet.add(vb);
      const lo = va < vb ? va : vb;
      const hi = va < vb ? vb : va;
      cutEdgeSet.add(hi * VERT_STRIDE + lo);
    }
  }

  const blocked = new Set<number>();
  if (cutEdgeSet.size > 0) {
    const vIds = topology.vertexIds;
    const nbsFlat = topology.triNeighborsFlat;
    const triCount = topology.triCount;
    for (let t = 0; t < triCount; t++) {
      const b = t * 3;
      const a = vIds[b], vb = vIds[b + 1], vc = vIds[b + 2];
      if (!cutVertSet.has(a) && !cutVertSet.has(vb) && !cutVertSet.has(vc)) continue;

      const edges: Array<[number, number]> = [
        [a, vb],
        [vb, vc],
        [vc, a],
      ];
      for (let e = 0; e < 3; e++) {
        const u = edges[e][0], v = edges[e][1];
        const eKey = (u < v ? v : u) * VERT_STRIDE + (u < v ? u : v);
        if (!cutEdgeSet.has(eKey)) continue;
        // Block any neighbor triangle sharing both u and v (manifold + overflow non-manifold neighbors)
        const checkNb = (nb: number) => {
          if (nb <= t) return;
          const nbB = nb * 3;
          const na = vIds[nbB], nbb = vIds[nbB + 1], nc = vIds[nbB + 2];
          if ((na === u || nbb === u || nc === u) && (na === v || nbb === v || nc === v)) {
            blocked.add(nb * TRI_PAIR_STRIDE + t);
          }
        };
        for (let k = 0; k < 3; k++) {
          const nb = nbsFlat[b + k];
          if (nb === -1) break;
          checkNb(nb);
        }
        if (topology.extraNeighbors) {
          const ex = topology.extraNeighbors.get(t);
          if (ex) {
            for (let k = 0; k < ex.length; k++) checkNb(ex[k]);
          }
        }
      }
    }
  }

  if (!byCut) {
    byCut = new WeakMap();
    blockedPairsCache.set(positions, byCut);
  }
  byCut.set(cutSegments, blocked);
  return blocked;
}

/**
 * Flood-fills the region enclosed by `borderMask` and/or zero-width linear `cutSegments`
 * starting from `startTri`.
 */
export function collectBorderedPartTriangles(
  mesh: EditableMeshData,
  topology: MeshTopology,
  borderMask: Uint8Array | null,
  startTri: number,
  matchExistingColor: boolean = false,
  cutSegments: Float32Array | null = null
): Int32Array {
  const triCount = topology.triCount;
  if (startTri < 0 || startTri >= triCount) {
    return new Int32Array(0);
  }
  const activeMask = borderMask && borderMask.length === triCount ? borderMask : null;
  const blockedPairs = getBlockedTriPairs(mesh.positions, topology, cutSegments);
  const nbsFlat = topology.triNeighborsFlat;

  // If user clicked directly on a mask triangle, step to nearest non-mask neighbor
  let seedTri = startTri;
  if (activeMask && activeMask[seedTri] === 1) {
    const q: number[] = [seedTri];
    const vis = new Set<number>([seedTri]);
    let found = -1;
    let head = 0;
    while (head < q.length && vis.size < 256) {
      const curr = q[head++];
      const b = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (vis.has(nb)) continue;
        if (activeMask[nb] === 0) {
          found = nb;
          break;
        }
        vis.add(nb);
        q.push(nb);
      }
      if (found !== -1) break;
    }
    if (found === -1) return new Int32Array(0);
    seedTri = found;
  }

  const faceParts = mesh.faceParts && mesh.faceParts.length === triCount ? mesh.faceParts : null;
  const startPart = faceParts ? faceParts[seedTri] : 0;
  const startShell = topology.triShellId[seedTri];
  const startColor = (mesh.faceToolheads[seedTri] ?? 0) as ToolheadId;

  const isPairBlocked = (a: number, b: number) => {
    if (!blockedPairs) return false;
    const key = a < b ? b * TRI_PAIR_STRIDE + a : a * TRI_PAIR_STRIDE + b;
    return blockedPairs.has(key);
  };

  // 1) Flood interior triangles bounded by both zero-width linear cut edges and optional open borderMask
  const inRegion = new Uint8Array(triCount);
  inRegion[seedTri] = 1;
  const regionList: number[] = [seedTri];
  let head = 0;

  while (head < regionList.length) {
    const curr = regionList[head++];
    const b = curr * 3;
    const tryVisit = (nb: number) => {
      if (inRegion[nb]) return;
      if (activeMask && activeMask[nb] === 1) return;
      if (isPairBlocked(curr, nb)) return;
      if (faceParts && faceParts[nb] !== startPart) return;
      if (topology.triShellId[nb] !== startShell) return;
      if (matchExistingColor && mesh.faceToolheads[nb] !== startColor) return;
      inRegion[nb] = 1;
      regionList.push(nb);
    };
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      tryVisit(nb);
    }
    if (topology.extraNeighbors) {
      const ex = topology.extraNeighbors.get(curr);
      if (ex) {
        for (let i = 0; i < ex.length; i++) tryVisit(ex[i]);
      }
    }
  }

  // 2) If there are remaining active borderMask faces (e.g. unsplit open mask), split cleanly at centerline
  if (!activeMask) {
    return new Int32Array(regionList);
  }
  let hasMaskFaces = false;
  for (let i = 0; i < triCount; i++) {
    if (activeMask[i] === 1) { hasMaskFaces = true; break; }
  }
  if (!hasMaskFaces) {
    return new Int32Array(regionList);
  }

  const borderOwner = new Uint8Array(triCount); // 1 = ours, 2 = outside
  const bfsQ: number[] = [];

  for (let i = 0; i < regionList.length; i++) {
    const t = regionList[i];
    const b = t * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (activeMask[nb] === 1 && borderOwner[nb] === 0 && !isPairBlocked(t, nb)) {
        borderOwner[nb] = 1;
        bfsQ.push(nb);
      }
    }
  }

  for (let t = 0; t < triCount; t++) {
    if (activeMask[t] !== 1 || borderOwner[t] !== 0) continue;
    const b = t * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (activeMask[nb] === 0 && !inRegion[nb]) {
        borderOwner[t] = 2;
        bfsQ.push(t);
        break;
      }
    }
  }

  let bHead = 0;
  while (bHead < bfsQ.length) {
    const curr = bfsQ[bHead++];
    const owner = borderOwner[curr];
    const b = curr * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (activeMask[nb] === 1 && borderOwner[nb] === 0 && !isPairBlocked(curr, nb)) {
        borderOwner[nb] = owner;
        bfsQ.push(nb);
      }
    }
  }

  for (let t = 0; t < triCount; t++) {
    if (activeMask[t] === 1 && borderOwner[t] === 1 && !inRegion[t]) {
      let touchesOtherPainted = false;
      const b = t * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (!inRegion[nb] && activeMask[nb] === 0 && mesh.faceToolheads[nb] !== startColor) {
          touchesOtherPainted = true;
          break;
        }
      }
      if (!touchesOtherPainted && (!matchExistingColor || mesh.faceToolheads[t] === startColor)) {
        inRegion[t] = 1;
        regionList.push(t);
      }
    }
  }

  return new Int32Array(regionList);
}

/**
 * Stitches a smoothed stroke's start/end triangles to any nearby existing border triangles
 * within `snapRadiusMm` (so multi-stroke loops drawn while orbiting seal cleanly with zero gaps).
 */
export function stitchStrokeEndpoints(
  positions: Float32Array,
  topology: MeshTopology,
  existingMask: Uint8Array,
  strokeCenterTris: number[],
  snapRadiusMm: number
): number[] {
  if (strokeCenterTris.length === 0) return strokeCenterTris;
  const nbsFlat = topology.triNeighborsFlat;
  const radSq = snapRadiusMm * snapRadiusMm;
  const cSeed: [number, number, number] = [0, 0, 0];
  const cNb: [number, number, number] = [0, 0, 0];

  const findNearestExistingBorder = (seedTri: number): number => {
    triCentroid(positions, seedTri, cSeed);
    const vis = new Set<number>([seedTri]);
    const q: number[] = [seedTri];
    let head = 0;
    let bestTri = -1;
    let bestD2 = radSq;
    while (head < q.length && vis.size < 450) {
      const curr = q[head++];
      const b = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (vis.has(nb)) continue;
        vis.add(nb);
        triCentroid(positions, nb, cNb);
        const dx = cNb[0] - cSeed[0];
        const dy = cNb[1] - cSeed[1];
        const dz = cNb[2] - cSeed[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= radSq) {
          q.push(nb);
          if (existingMask[nb] === 1 && d2 < bestD2) {
            bestD2 = d2;
            bestTri = nb;
          }
        }
      }
    }
    return bestTri;
  };

  const out = strokeCenterTris.slice();
  const snapStart = findNearestExistingBorder(strokeCenterTris[0]);
  if (snapStart !== -1 && snapStart !== strokeCenterTris[0]) {
    const bridge = traceSurfaceBorderPath(positions, topology, snapStart, strokeCenterTris[0]);
    for (let i = bridge.length - 2; i >= 0; i--) {
      out.unshift(bridge[i]);
    }
  }
  const lastTri = strokeCenterTris[strokeCenterTris.length - 1];
  const snapEnd = findNearestExistingBorder(lastTri);
  if (snapEnd !== -1 && snapEnd !== lastTri) {
    const bridge = traceSurfaceBorderPath(positions, topology, lastTri, snapEnd);
    for (let i = 1; i < bridge.length; i++) {
      out.push(bridge[i]);
    }
  }
  return out;
}

/**
 * Smooths any closed loops formed by `borderMask` using multi-pass active-boundary relaxation
 * over the enclosed mesh regions, then re-stamps a crisp uniform border ribbon along the smoothed seams.
 * Open non-enclosing strokes are preserved untouched.
 */
export function smoothEnclosedBorders(
  positions: Float32Array,
  topology: MeshTopology,
  borderMask: Uint8Array,
  ribbonWidthMm: number,
  passes: number = 10
): { mask: Uint8Array; regionCount: number } {
  const triCount = topology.triCount;
  const nbsFlat = topology.triNeighborsFlat;
  if (triCount === 0 || borderMask.length !== triCount) {
    return { mask: new Uint8Array(borderMask), regionCount: 0 };
  }

  // Partition non-border faces into connected regions
  const regionId = new Int32Array(triCount);
  let nextRegion = 1;
  const q = new Int32Array(triCount);

  for (let t = 0; t < triCount; t++) {
    if (borderMask[t] === 1 || regionId[t] !== 0) continue;
    const rid = nextRegion++;
    regionId[t] = rid;
    let head = 0;
    let tail = 0;
    q[tail++] = t;
    while (head < tail) {
      const curr = q[head++];
      const b = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (regionId[nb] === 0 && borderMask[nb] === 0) {
          regionId[nb] = rid;
          q[tail++] = nb;
        }
      }
    }
  }

  const regionCount = nextRegion - 1;
  if (regionCount < 2) {
    return { mask: new Uint8Array(borderMask), regionCount };
  }

  // Preserve open (non-enclosing) border strokes whose connected border component touches <= 1 region
  const preservedOpenTris: number[] = [];
  const visitedBorderComp = new Uint8Array(triCount);
  const compQueue: number[] = [];
  for (let t = 0; t < triCount; t++) {
    if (borderMask[t] !== 1 || visitedBorderComp[t]) continue;
    visitedBorderComp[t] = 1;
    compQueue.length = 0;
    compQueue.push(t);
    let cHead = 0;
    const touchedRegions = new Set<number>();
    while (cHead < compQueue.length) {
      const curr = compQueue[cHead++];
      const b = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (borderMask[nb] === 1) {
          if (!visitedBorderComp[nb]) {
            visitedBorderComp[nb] = 1;
            compQueue.push(nb);
          }
        } else if (regionId[nb] !== 0) {
          touchedRegions.add(regionId[nb]);
        }
      }
    }
    if (touchedRegions.size <= 1) {
      for (let i = 0; i < compQueue.length; i++) {
        preservedOpenTris.push(compQueue[i]);
      }
    }
  }

  // Fill border faces into nearest region ID via BFS so regions partition 100% of enclosed shells
  let bHead = 0;
  let bTail = 0;
  for (let t = 0; t < triCount; t++) {
    if (regionId[t] === 0) continue;
    const b = t * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (regionId[nb] === 0) {
        regionId[nb] = regionId[t];
        q[bTail++] = nb;
      }
    }
  }
  while (bHead < bTail) {
    const curr = q[bHead++];
    const rid = regionId[curr];
    const b = curr * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (regionId[nb] === 0) {
        regionId[nb] = rid;
        q[bTail++] = nb;
      }
    }
  }

  // Active boundary-band weighted relaxation straightens hand wobble into smooth closed loops
  const isQueued = new Uint8Array(triCount);
  let frontier: number[] = [];
  for (let t = 0; t < triCount; t++) {
    const self = regionId[t];
    if (self === 0) continue;
    const b = t * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (regionId[nb] !== self && regionId[nb] !== 0) {
        isQueued[t] = 1;
        frontier.push(t);
        break;
      }
    }
  }

  const changes: Array<[number, number]> = [];
  for (let pass = 0; pass < passes && frontier.length > 0; pass++) {
    changes.length = 0;
    for (let fi = 0; fi < frontier.length; fi++) {
      const t = frontier[fi];
      const self = regionId[t];
      const b = t * 3;
      const counts = new Map<number, number>();
      counts.set(self, 0.75);
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        const pNb = regionId[nb];
        if (pNb === 0) continue;
        counts.set(pNb, (counts.get(pNb) ?? 0) + 1.0);
        const nbBase = nb * 3;
        for (let m = 0; m < 3; m++) {
          const nb2 = nbsFlat[nbBase + m];
          if (nb2 === -1 || nb2 === t) break;
          const pNb2 = regionId[nb2];
          if (pNb2 !== 0) counts.set(pNb2, (counts.get(pNb2) ?? 0) + 0.4);
        }
      }
      let best = self;
      let bestScore = counts.get(self) ?? 0;
      for (const [rid, sc] of counts.entries()) {
        if (rid !== self && sc > bestScore * 1.1) {
          bestScore = sc;
          best = rid;
        }
      }
      if (best !== self) changes.push([t, best]);
    }
    if (changes.length === 0) break;
    isQueued.fill(0);
    const nextFrontier: number[] = [];
    for (let i = 0; i < changes.length; i++) {
      regionId[changes[i][0]] = changes[i][1];
    }
    for (let i = 0; i < changes.length; i++) {
      const t = changes[i][0];
      if (!isQueued[t]) { isQueued[t] = 1; nextFrontier.push(t); }
      const b = t * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (!isQueued[nb]) { isQueued[nb] = 1; nextFrontier.push(nb); }
      }
    }
    frontier = nextFrontier;
  }

  // Extract crisp seam boundary triangles between distinct smoothed regions + preserve any open strokes
  const outMask = new Uint8Array(triCount);
  const seamTris: number[] = [];
  for (let t = 0; t < triCount; t++) {
    const self = regionId[t];
    if (self === 0) continue;
    const b = t * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (regionId[nb] !== self && regionId[nb] !== 0) {
        seamTris.push(t);
        break;
      }
    }
  }
  stampBorderRibbon(positions, topology, outMask, seamTris, Math.max(0.6, ribbonWidthMm * 0.7), 1);
  for (let i = 0; i < preservedOpenTris.length; i++) {
    outMask[preservedOpenTris[i]] = 1;
  }

  return { mask: outMask, regionCount };
}

export interface LinearContourCutResult {
  /** Watertight subdivided mesh with razor-smooth linear seam edges cut along phi=0 */
  mesh: EditableMeshData | null;
  /** Remaining unclosed open border strokes (if any) mapped onto the split mesh */
  openMask: Uint8Array | null;
  /** 3D edge segments [ax,ay,az, bx,by,bz, ...] representing all active smooth linear cut loops */
  cutSegments: Float32Array | null;
  regionCount: number;
}

/**
 * Computes a multi-label harmonic field over vertices surrounding closed borderMask loops,
 * performs a watertight marching-triangles edge split along the C2-smooth zero level set,
 * and returns a clean subdivided mesh whose boundaries are truly linear and smooth.
 */
export function cutMeshAlongSmoothContours(
  mesh: EditableMeshData,
  topology: MeshTopology,
  borderMask: Uint8Array | null,
  existingCutSegments: Float32Array | null = null,
  smoothPasses: number = 18,
  reSmoothExisting: boolean = false
): LinearContourCutResult {
  const triCount = topology.triCount;
  if (triCount === 0) {
    return { mesh: null, openMask: borderMask, cutSegments: existingCutSegments, regionCount: 0 };
  }
  const hasMask = !!(borderMask && borderMask.length === triCount);
  if (!hasMask && !reSmoothExisting) {
    return { mesh: null, openMask: borderMask, cutSegments: existingCutSegments, regionCount: 0 };
  }

  const nbsFlat = topology.triNeighborsFlat;
  const vIds = topology.vertexIds;
  const uv = topology.uniquePositions;
  const uCount = topology.uniqueVertCount;
  const existingBlocked = getBlockedTriPairs(mesh.positions, topology, existingCutSegments);

  // Measure physical average triangle edge length to scale harmonic smoothing to ~6 mm width
  let edgeSum = 0;
  let edgeSamples = 0;
  const sampleStride = Math.max(1, Math.floor(triCount / 1500));
  for (let t = 0; t < triCount; t += sampleStride) {
    const p9 = t * 9;
    const d = Math.hypot(
      mesh.positions[p9 + 3] - mesh.positions[p9],
      mesh.positions[p9 + 4] - mesh.positions[p9 + 1],
      mesh.positions[p9 + 5] - mesh.positions[p9 + 2]
    );
    if (d > 1e-5) {
      edgeSum += d;
      edgeSamples++;
    }
  }
  const avgEdge = edgeSamples > 0 ? edgeSum / edgeSamples : 0.5;
  const targetBandMm = 6.0;
  const MAX_RING = Math.max(8, Math.min(36, Math.round(targetBandMm / Math.max(0.05, avgEdge))));
  const effectiveSmoothPasses = Math.max(smoothPasses, Math.min(96, MAX_RING * 3));

  const isEdgeBlocked = (a: number, b: number) => {
    if (!existingBlocked) return false;
    const k = a < b ? b * TRI_PAIR_STRIDE + a : a * TRI_PAIR_STRIDE + b;
    return existingBlocked.has(k);
  };

  // 1) Partition non-border faces into connected regions
  const regionId = new Int32Array(triCount);
  let nextRegion = 1;
  const q = new Int32Array(triCount);

  for (let t = 0; t < triCount; t++) {
    if ((hasMask && borderMask![t] === 1) || regionId[t] !== 0) continue;
    const rid = nextRegion++;
    regionId[t] = rid;
    let head = 0;
    let tail = 0;
    q[tail++] = t;
    while (head < tail) {
      const curr = q[head++];
      const b = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (
          regionId[nb] === 0 &&
          (!hasMask || borderMask![nb] === 0) &&
          !isEdgeBlocked(curr, nb)
        ) {
          regionId[nb] = rid;
          q[tail++] = nb;
        }
      }
    }
  }

  const regionCount = nextRegion - 1;
  if (regionCount < 2) {
    return {
      mesh: null,
      openMask: hasMask ? new Uint8Array(borderMask!) : null,
      cutSegments: existingCutSegments,
      regionCount,
    };
  }

  // Preserve open non-enclosing strokes whose border component touches <= 1 region
  const preservedOpenSet = new Uint8Array(triCount);
  if (hasMask) {
    const visitedBorderComp = new Uint8Array(triCount);
    const compQ: number[] = [];
    for (let t = 0; t < triCount; t++) {
      if (borderMask![t] !== 1 || visitedBorderComp[t]) continue;
      visitedBorderComp[t] = 1;
      compQ.length = 0;
      compQ.push(t);
      let ch = 0;
      const touched = new Set<number>();
      while (ch < compQ.length) {
        const curr = compQ[ch++];
        const b = curr * 3;
        for (let k = 0; k < 3; k++) {
          const nb = nbsFlat[b + k];
          if (nb === -1) break;
          if (borderMask![nb] === 1) {
            if (!visitedBorderComp[nb]) {
              visitedBorderComp[nb] = 1;
              compQ.push(nb);
            }
          } else if (regionId[nb] !== 0) {
            touched.add(regionId[nb]);
          }
        }
      }
      if (touched.size <= 1) {
        for (let i = 0; i < compQ.length; i++) preservedOpenSet[compQ[i]] = 1;
      }
    }
  }

  // Expand regions cleanly into borderMask ribbons via BFS
  let bHead = 0;
  let bTail = 0;
  for (let t = 0; t < triCount; t++) {
    if (regionId[t] === 0) continue;
    const b = t * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (regionId[nb] === 0 && !isEdgeBlocked(t, nb)) {
        regionId[nb] = regionId[t];
        q[bTail++] = nb;
      }
    }
  }
  while (bHead < bTail) {
    const curr = q[bHead++];
    const rid = regionId[curr];
    const b = curr * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (regionId[nb] === 0 && !isEdgeBlocked(curr, nb)) {
        regionId[nb] = rid;
        q[bTail++] = nb;
      }
    }
  }

  // 2) Collect local triangle/vertex band around active seams (ignoring already-cut seams unless reSmoothing)
  const vertAdj = new Map<number, number[]>();
  const ringDist = new Int8Array(uCount).fill(-1);
  const bandVerts: number[] = [];
  const bandTriSet = new Uint8Array(triCount);
  const bandTris: number[] = [];
  const triHopDist = new Int16Array(triCount).fill(-1);
  let bandHead = 0;

  for (let t = 0; t < triCount; t++) {
    const self = regionId[t];
    if (self === 0) continue;
    const b = t * 3;
    let isTargetSeam = false;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (regionId[nb] !== self && regionId[nb] !== 0) {
        if (reSmoothExisting || !isEdgeBlocked(t, nb)) {
          isTargetSeam = true;
          break;
        }
      }
    }
    if (isTargetSeam) {
      triHopDist[t] = 0;
      bandTriSet[t] = 1;
      bandTris.push(t);
      for (let k = 0; k < 3; k++) {
        const v = vIds[b + k];
        if (ringDist[v] === -1) {
          ringDist[v] = 0;
          bandVerts.push(v);
        }
      }
    }
  }

  if (bandVerts.length === 0) {
    return {
      mesh: null,
      openMask: hasMask ? new Uint8Array(borderMask!) : null,
      cutSegments: existingCutSegments,
      regionCount,
    };
  }

  while (bandHead < bandTris.length) {
    const curr = bandTris[bandHead++];
    const d = triHopDist[curr];
    if (d >= MAX_RING) continue;
    const b = curr * 3;
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb === -1) break;
      if (triHopDist[nb] !== -1) continue;
      if (!reSmoothExisting && isEdgeBlocked(curr, nb)) continue;
      triHopDist[nb] = d + 1;
      bandTriSet[nb] = 1;
      bandTris.push(nb);
      const nbB = nb * 3;
      for (let m = 0; m < 3; m++) {
        const v = vIds[nbB + m];
        if (ringDist[v] === -1) {
          ringDist[v] = Math.min(120, d + 1);
          bandVerts.push(v);
        }
      }
    }
  }

  for (let i = 0; i < bandTris.length; i++) {
    const t = bandTris[i];
    const b = t * 3;
    const v0 = vIds[b], v1 = vIds[b + 1], v2 = vIds[b + 2];
    const addEdge = (a: number, bv: number) => {
      let list = vertAdj.get(a);
      if (!list) { list = []; vertAdj.set(a, list); }
      if (!list.includes(bv)) list.push(bv);
    };
    addEdge(v0, v1); addEdge(v1, v0);
    addEdge(v1, v2); addEdge(v2, v1);
    addEdge(v2, v0); addEdge(v0, v2);
  }

  // Initialize region weights per vertex in bandVerts
  let vertWeights = new Map<number, Map<number, number>>();
  for (let i = 0; i < bandVerts.length; i++) {
    vertWeights.set(bandVerts[i], new Map());
  }
  for (let i = 0; i < bandTris.length; i++) {
    const t = bandTris[i];
    const rid = regionId[t];
    if (rid === 0) continue;
    const b = t * 3;
    for (let k = 0; k < 3; k++) {
      const wm = vertWeights.get(vIds[b + k]);
      if (wm) wm.set(rid, (wm.get(rid) ?? 0) + 1);
    }
  }
  for (const wm of vertWeights.values()) {
    let sum = 0;
    for (const val of wm.values()) sum += val;
    if (sum > 0) {
      for (const [k, val] of wm.entries()) wm.set(k, val / sum);
    }
  }

  // Pin outer band rim (ringDist >= MAX_RING - 1) AND the deepest interior core of every small region
  // so small/narrow enclosed parts (ears, teardrops) never dissolve during harmonic diffusion.
  const maxDistByRegion = new Map<number, number>();
  for (let i = 0; i < bandVerts.length; i++) {
    const v = bandVerts[i];
    const wm = vertWeights.get(v);
    if (!wm || wm.size !== 1) continue;
    const onlyReg = wm.keys().next().value as number;
    const d = ringDist[v];
    if (d > (maxDistByRegion.get(onlyReg) ?? -1)) {
      maxDistByRegion.set(onlyReg, d);
    }
  }
  const exteriorRimVerts = new Uint8Array(uCount);
  const pinnedCoreVerts = new Uint8Array(uCount);
  for (let i = 0; i < bandTris.length; i++) {
    const t = bandTris[i];
    if (triHopDist[t] < MAX_RING) continue;
    const b = t * 3;
    const va = vIds[b], vb = vIds[b + 1], vc = vIds[b + 2];
    for (let k = 0; k < 3; k++) {
      const nb = nbsFlat[b + k];
      if (nb !== -1 && !bandTriSet[nb] && (reSmoothExisting || !isEdgeBlocked(t, nb))) {
        const nbB = nb * 3;
        const na = vIds[nbB], nbb = vIds[nbB + 1], nc = vIds[nbB + 2];
        if (va === na || va === nbb || va === nc) exteriorRimVerts[va] = 1;
        if (vb === na || vb === nbb || vb === nc) exteriorRimVerts[vb] = 1;
        if (vc === na || vc === nbb || vc === nc) exteriorRimVerts[vc] = 1;
      }
    }
  }
  for (let i = 0; i < bandVerts.length; i++) {
    const v = bandVerts[i];
    if (ringDist[v] >= MAX_RING - 1) {
      pinnedCoreVerts[v] = 1;
      continue;
    }
    const wm = vertWeights.get(v);
    if (wm && wm.size === 1) {
      const onlyReg = wm.keys().next().value as number;
      const rMax = maxDistByRegion.get(onlyReg) ?? MAX_RING;
      if (rMax < MAX_RING - 1 && ringDist[v] >= Math.max(1, rMax)) {
        pinnedCoreVerts[v] = 1;
      }
    }
  }

  for (let pass = 0; pass < effectiveSmoothPasses; pass++) {
    const nextW = new Map<number, Map<number, number>>();
    for (let i = 0; i < bandVerts.length; i++) {
      const v = bandVerts[i];
      const curM = vertWeights.get(v)!;
      if (pinnedCoreVerts[v]) {
        nextW.set(v, curM);
        continue;
      }
      const nbs = vertAdj.get(v);
      if (!nbs || nbs.length === 0) {
        nextW.set(v, curM);
        continue;
      }
      const acc = new Map<number, number>();
      for (const [rk, rv] of curM.entries()) acc.set(rk, rv * 0.45);
      const nbW = 0.55 / nbs.length;
      for (let j = 0; j < nbs.length; j++) {
        const nbM = vertWeights.get(nbs[j]);
        if (!nbM) continue;
        for (const [rk, rv] of nbM.entries()) {
          acc.set(rk, (acc.get(rk) ?? 0) + rv * nbW);
        }
      }
      nextW.set(v, acc);
    }
    vertWeights = nextW;
  }

  // Strictly local vertex region assignment inside bandTris
  const domReg = new Int32Array(uCount);
  for (const [v, wm] of vertWeights.entries()) {
    let bestR = 0;
    let bestVal = -1;
    for (const [r, val] of wm.entries()) {
      if (val > bestVal) { bestVal = val; bestR = r; }
    }
    if (bestR !== 0) domReg[v] = bestR;
  }

  // 2B) Pure Geometric 1D Spline & Concave-Profile Refinement + Euclidean Signed-Distance Field
  // Turns jagged fuzzy-mesh/hand contours into smooth, hook-free geometric curves aligned to local curvature.
  const VERT_STRIDE = 16777216;
  {
    const tempEdgeCache = new Map<number, [number, number, number]>();
    const sampleSplit = (va: number, vb: number, rA: number, rB: number): [number, number, number] => {
      const lo = va < vb ? va : vb;
      const hi = va < vb ? vb : va;
      const k = hi * VERT_STRIDE + lo;
      const c = tempEdgeCache.get(k);
      if (c) return c;
      const wLo = vertWeights.get(lo);
      const wHi = vertWeights.get(hi);
      const pLo = wLo ? (wLo.get(rA) ?? 0) - (wLo.get(rB) ?? 0) : 0;
      const pHi = wHi ? (wHi.get(rA) ?? 0) - (wHi.get(rB) ?? 0) : 0;
      const f = Math.max(0.05, Math.min(0.95, Math.abs(pLo) / Math.max(1e-4, Math.abs(pLo) + Math.abs(pHi))));
      const pt: [number, number, number] = [
        uv[lo * 3] + (uv[hi * 3] - uv[lo * 3]) * f,
        uv[lo * 3 + 1] + (uv[hi * 3 + 1] - uv[lo * 3 + 1]) * f,
        uv[lo * 3 + 2] + (uv[hi * 3 + 2] - uv[lo * 3 + 2]) * f,
      ];
      tempEdgeCache.set(k, pt);
      return pt;
    };

    interface RawSeg {
      kA: number;
      kB: number;
      ax: number; ay: number; az: number;
      bx: number; by: number; bz: number;
    }
    const segsByPair = new Map<string, { regA: number; regB: number; segs: RawSeg[] }>();
    for (let i = 0; i < bandTris.length; i++) {
      const t = bandTris[i];
      const b = t * 3;
      const va = vIds[b], vb = vIds[b + 1], vc = vIds[b + 2];
      const ra = domReg[va], rb = domReg[vb], rc = domReg[vc];
      if (ra === 0 || rb === 0 || rc === 0) continue;
      let s0: number, o1: number, o2: number, rS: number, rO: number;
      if (ra !== rb && rb === rc) { s0 = va; o1 = vb; o2 = vc; rS = ra; rO = rb; }
      else if (rb !== ra && ra === rc) { s0 = vb; o1 = vc; o2 = va; rS = rb; rO = ra; }
      else if (rc !== ra && ra === rb) { s0 = vc; o1 = va; o2 = vb; rS = rc; rO = ra; }
      else continue;

      const m1 = sampleSplit(s0, o1, rS, rO);
      const m2 = sampleSplit(s0, o2, rS, rO);
      const k1 = (s0 < o1 ? o1 * VERT_STRIDE + s0 : s0 * VERT_STRIDE + o1);
      const k2 = (s0 < o2 ? o2 * VERT_STRIDE + s0 : s0 * VERT_STRIDE + o2);
      const rLo = rS < rO ? rS : rO;
      const rHi = rS < rO ? rO : rS;
      const pKey = `${rLo}_${rHi}`;
      let entry = segsByPair.get(pKey);
      if (!entry) {
        entry = { regA: rLo, regB: rHi, segs: [] };
        segsByPair.set(pKey, entry);
      }
      entry.segs.push({ kA: k1, kB: k2, ax: m1[0], ay: m1[1], az: m1[2], bx: m2[0], by: m2[1], bz: m2[2] });
    }

    // Compute smooth macro vertex normals & concavity scores in bandVerts for gentle valley alignment
    const bandVertNorms = new Map<number, [number, number, number]>();
    for (let i = 0; i < bandVerts.length; i++) {
      bandVertNorms.set(bandVerts[i], [0, 0, 0]);
    }
    for (let i = 0; i < bandTris.length; i++) {
      const t = bandTris[i];
      const b = t * 3;
      const v0 = vIds[b], v1 = vIds[b + 1], v2 = vIds[b + 2];
      const o0 = v0 * 3, o1 = v1 * 3, o2 = v2 * 3;
      const ux = uv[o1] - uv[o0], uy = uv[o1 + 1] - uv[o0 + 1], uz = uv[o1 + 2] - uv[o0 + 2];
      const vx = uv[o2] - uv[o0], vy = uv[o2 + 1] - uv[o0 + 1], vz = uv[o2 + 2] - uv[o0 + 2];
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      for (const vid of [v0, v1, v2]) {
        const curN = bandVertNorms.get(vid);
        if (curN) { curN[0] += nx; curN[1] += ny; curN[2] += nz; }
      }
    }
    for (const [vid, nVec] of bandVertNorms.entries()) {
      const len = Math.hypot(nVec[0], nVec[1], nVec[2]);
      if (len > 1e-8) { nVec[0] /= len; nVec[1] /= len; nVec[2] /= len; }
    }
    const bandConcaveAttractorVerts: number[] = [];
    for (let i = 0; i < bandVerts.length; i++) {
      const v = bandVerts[i];
      if (ringDist[v] >= MAX_RING - 2) continue;
      const nbs = vertAdj.get(v);
      const nV = bandVertNorms.get(v);
      if (!nbs || !nV || nbs.length === 0) continue;
      const ov = v * 3;
      let cScore = 0;
      for (let j = 0; j < nbs.length; j++) {
        const nb = nbs[j];
        const nNb = bandVertNorms.get(nb);
        if (!nNb) continue;
        const on = nb * 3;
        const dx = uv[on] - uv[ov], dy = uv[on + 1] - uv[ov + 1], dz = uv[on + 2] - uv[ov + 2];
        const dl = Math.hypot(dx, dy, dz) || 1;
        cScore += ((nV[0] - nNb[0]) * dx + (nV[1] - nNb[1]) * dy + (nV[2] - nNb[2]) * dz) / dl;
      }
      if (cScore / nbs.length > 0.08) bandConcaveAttractorVerts.push(v);
    }

    for (const { regA, regB, segs } of segsByPair.values()) {
      if (segs.length < 8) continue;

      // Chain segments by exact edge key: first trace from any degree-1 endpoints (and bridge tiny gaps), then trace pure closed cycles
      const nodePos = new Map<number, [number, number, number]>();
      const nodeEdges = new Map<number, Array<{ to: number; segIdx: number }>>();
      for (let i = 0; i < segs.length; i++) {
        const s = segs[i];
        if (s.kA === s.kB) continue;
        if (!nodePos.has(s.kA)) nodePos.set(s.kA, [s.ax, s.ay, s.az]);
        if (!nodePos.has(s.kB)) nodePos.set(s.kB, [s.bx, s.by, s.bz]);
        let ea = nodeEdges.get(s.kA); if (!ea) { ea = []; nodeEdges.set(s.kA, ea); }
        let eb = nodeEdges.get(s.kB); if (!eb) { eb = []; nodeEdges.set(s.kB, eb); }
        ea.push({ to: s.kB, segIdx: i });
        eb.push({ to: s.kA, segIdx: i });
      }

      const loops: Array<Array<[number, number, number]>> = [];
      const usedSegs = new Uint8Array(segs.length);
      const walkChain = (startKey: number) => {
        const startList = nodeEdges.get(startKey);
        if (!startList || !startList.some((e) => !usedSegs[e.segIdx])) return;
        const pts: Array<[number, number, number]> = [nodePos.get(startKey)!];
        let curKey = startKey;
        let isClosed = false;
        while (true) {
          const list = nodeEdges.get(curKey);
          if (!list) break;
          let picked: number | null = null;
          for (let i = 0; i < list.length; i++) {
            const e = list[i];
            if (!usedSegs[e.segIdx]) {
              usedSegs[e.segIdx] = 1;
              picked = e.to;
              break;
            }
          }
          if (picked === null) break;
          if (picked === startKey) {
            isClosed = true;
            break;
          }
          pts.push(nodePos.get(picked)!);
          curKey = picked;
        }
        if (!isClosed && pts.length >= 8) {
          const first = pts[0];
          const last = pts[pts.length - 1];
          const gapSq = (first[0] - last[0]) ** 2 + (first[1] - last[1]) ** 2 + (first[2] - last[2]) ** 2;
          const maxBridge = Math.max(4.0, avgEdge * 2.5);
          if (gapSq <= maxBridge * maxBridge) {
            isClosed = true;
          }
        }
        if (isClosed && pts.length >= 8) {
          loops.push(pts);
        }
      };

      for (const [k, list] of nodeEdges.entries()) {
        if (list.length === 1) walkChain(k);
      }
      for (const k of nodeEdges.keys()) {
        walkChain(k);
      }

      // Helper: project smoothed 3D curve points back onto bandTris surface so curves never drift inside saddle regions
      const projectCurveToBandTris = (pts: Array<[number, number, number]>) => {
        for (let i = 0; i < pts.length; i++) {
          const px = pts[i][0], py = pts[i][1], pz = pts[i][2];
          let bestD2 = Infinity;
          let qx = px, qy = py, qz = pz;
          for (let ti = 0; ti < bandTris.length; ti++) {
            const b = bandTris[ti] * 3;
            const va = vIds[b] * 3, vb = vIds[b + 1] * 3, vc = vIds[b + 2] * 3;
            const ax = uv[va], ay = uv[va + 1], az = uv[va + 2];
            const bx = uv[vb], by = uv[vb + 1], bz = uv[vb + 2];
            const cx = uv[vc], cy = uv[vc + 1], cz = uv[vc + 2];
            const minX = Math.min(ax, bx, cx), maxX = Math.max(ax, bx, cx);
            const minY = Math.min(ay, by, cy), maxY = Math.max(ay, by, cy);
            const minZ = Math.min(az, bz, cz), maxZ = Math.max(az, bz, cz);
            const dxBox = px < minX ? minX - px : px > maxX ? px - maxX : 0;
            const dyBox = py < minY ? minY - py : py > maxY ? py - maxY : 0;
            const dzBox = pz < minZ ? minZ - pz : pz > maxZ ? pz - maxZ : 0;
            if (dxBox * dxBox + dyBox * dyBox + dzBox * dzBox >= bestD2) continue;
            const hit = closestPointOnTriangle3D(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz);
            if (hit[3] < bestD2) {
              bestD2 = hit[3];
              qx = hit[0]; qy = hit[1]; qz = hit[2];
            }
          }
          pts[i][0] = qx; pts[i][1] = qy; pts[i][2] = qz;
        }
      };

      for (let li = 0; li < loops.length; li++) {
        const rawLoop = loops[li];
        const rawFlat = new Float32Array(rawLoop.length * 3);
        let perim = 0;
        for (let i = 0; i < rawLoop.length; i++) {
          rawFlat[i * 3] = rawLoop[i][0];
          rawFlat[i * 3 + 1] = rawLoop[i][1];
          rawFlat[i * 3 + 2] = rawLoop[i][2];
          const nxt = rawLoop[(i + 1) % rawLoop.length];
          perim += Math.hypot(nxt[0] - rawLoop[i][0], nxt[1] - rawLoop[i][1], nxt[2] - rawLoop[i][2]);
        }
        const step = Math.max(0.55, Math.min(2.6, perim / 44));
        const stagePasses = Math.max(12, Math.min(40, Math.round(perim * 0.6)));
        // Two-stage geodesic C2 geometric spline flow + surface snap eliminates hooks & macro-wiggles
        const smoothFlat1 = smoothGeometricSpline3D(rawFlat, true, step, stagePasses);
        const sLen1 = Math.floor(smoothFlat1.length / 3);
        if (sLen1 < 6) continue;

        const smoothPts: Array<[number, number, number]> = [];
        for (let i = 0; i < sLen1; i++) {
          smoothPts.push([smoothFlat1[i * 3], smoothFlat1[i * 3 + 1], smoothFlat1[i * 3 + 2]]);
        }
        projectCurveToBandTris(smoothPts);

        const midFlat = new Float32Array(smoothPts.length * 3);
        for (let i = 0; i < smoothPts.length; i++) {
          midFlat[i * 3] = smoothPts[i][0];
          midFlat[i * 3 + 1] = smoothPts[i][1];
          midFlat[i * 3 + 2] = smoothPts[i][2];
        }
        const smoothFlat2 = smoothGeometricSpline3D(midFlat, true, step, stagePasses);
        const sLen = Math.floor(smoothFlat2.length / 3);
        if (sLen < 6) continue;
        smoothPts.length = 0;
        for (let i = 0; i < sLen; i++) {
          smoothPts.push([smoothFlat2[i * 3], smoothFlat2[i * 3 + 1], smoothFlat2[i * 3 + 2]]);
        }
        projectCurveToBandTris(smoothPts);

        // Gentle curvature-profile alignment toward nearby concave crease vertices (max 2.0 mm pull)
        if (bandConcaveAttractorVerts.length > 0) {
          for (let i = 0; i < sLen; i++) {
            const p = smoothPts[i];
            let bestDistSq = 4.0;
            let bestV = -1;
            for (let k = 0; k < bandConcaveAttractorVerts.length; k++) {
              const av = bandConcaveAttractorVerts[k];
              const oa = av * 3;
              const d2 = (uv[oa] - p[0]) ** 2 + (uv[oa + 1] - p[1]) ** 2 + (uv[oa + 2] - p[2]) ** 2;
              if (d2 < bestDistSq) { bestDistSq = d2; bestV = av; }
            }
            if (bestV !== -1) {
              const oa = bestV * 3;
              p[0] = p[0] * 0.78 + uv[oa] * 0.22;
              p[1] = p[1] * 0.78 + uv[oa + 1] * 0.22;
              p[2] = p[2] * 0.78 + uv[oa + 2] * 0.22;
            }
          }
          const pulledFlat = new Float32Array(sLen * 3);
          for (let i = 0; i < sLen; i++) {
            pulledFlat[i * 3] = smoothPts[i][0];
            pulledFlat[i * 3 + 1] = smoothPts[i][1];
            pulledFlat[i * 3 + 2] = smoothPts[i][2];
          }
          const finalCurve = smoothGeometricSpline3D(pulledFlat, true, step, 16);
          const fLen = Math.floor(finalCurve.length / 3);
          smoothPts.length = 0;
          for (let i = 0; i < fLen; i++) {
            smoothPts.push([finalCurve[i * 3], finalCurve[i * 3 + 1], finalCurve[i * 3 + 2]]);
          }
          projectCurveToBandTris(smoothPts);
        }

        const cCount = smoothPts.length;
        if (cCount < 6) continue;

        // Precompute segment tangents & approximate curve surface normals from nearest band vertex
        const segTangents: Array<[number, number, number]> = [];
        const segNormals: Array<[number, number, number]> = [];
        for (let i = 0; i < cCount; i++) {
          const prev = smoothPts[(i - 1 + cCount) % cCount];
          const nxt = smoothPts[(i + 1) % cCount];
          let tx = nxt[0] - prev[0], ty = nxt[1] - prev[1], tz = nxt[2] - prev[2];
          const tLen = Math.hypot(tx, ty, tz) || 1;
          tx /= tLen; ty /= tLen; tz /= tLen;
          segTangents.push([tx, ty, tz]);

          const p = smoothPts[i];
          let bestD2 = Infinity;
          let bn: [number, number, number] = [0, 0, 1];
          for (let bi = 0; bi < bandVerts.length; bi++) {
            const bv = bandVerts[bi];
            const ob = bv * 3;
            const d2 = (uv[ob] - p[0]) ** 2 + (uv[ob + 1] - p[1]) ** 2 + (uv[ob + 2] - p[2]) ** 2;
            if (d2 < bestD2) {
              bestD2 = d2;
              const nv = bandVertNorms.get(bv);
              if (nv) bn = nv;
            }
          }
          segNormals.push(bn);
        }

        // Helper: closest point, tangent, normal on smooth loop to any 3D point
        const closestOnCurve = (px: number, py: number, pz: number) => {
          let bestDistSq = Infinity;
          let bestIdx = 0;
          let qx = smoothPts[0][0], qy = smoothPts[0][1], qz = smoothPts[0][2];
          for (let i = 0; i < cCount; i++) {
            const a = smoothPts[i];
            const b = smoothPts[(i + 1) % cCount];
            const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
            const ab2 = abx * abx + aby * aby + abz * abz;
            const f = ab2 > 1e-8
              ? Math.max(0, Math.min(1, ((px - a[0]) * abx + (py - a[1]) * aby + (pz - a[2]) * abz) / ab2))
              : 0;
            const cx = a[0] + abx * f, cy = a[1] + aby * f, cz = a[2] + abz * f;
            const d2 = (px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2;
            if (d2 < bestDistSq) {
              bestDistSq = d2;
              bestIdx = i;
              qx = cx; qy = cy; qz = cz;
            }
          }
          return { bestDistSq, bestIdx, qx, qy, qz };
        };

        // Determine canonical binormal orientation (regA = positive, regB = negative) using clear interior/exterior votes
        let orientVote = 0;
        const influenceRadius = Math.max(1.0, Math.min(3.9, targetBandMm * 0.65, perim / 10));
        const influenceSq = influenceRadius * influenceRadius;
        for (let bi = 0; bi < bandVerts.length; bi++) {
          const v = bandVerts[bi];
          if (ringDist[v] >= MAX_RING - 2) continue;
          const rCur = domReg[v];
          if (rCur !== regA && rCur !== regB) continue;
          const ov = v * 3;
          const px = uv[ov], py = uv[ov + 1], pz = uv[ov + 2];
          const hit = closestOnCurve(px, py, pz);
          if (hit.bestDistSq < Math.min(0.4, influenceRadius * 0.25) ** 2 || hit.bestDistSq > influenceSq) continue;
          const T = segTangents[hit.bestIdx];
          const N = segNormals[hit.bestIdx];
          const bx = N[1] * T[2] - N[2] * T[1];
          const by = N[2] * T[0] - N[0] * T[2];
          const bz = N[0] * T[1] - N[1] * T[0];
          const dot = (px - hit.qx) * bx + (py - hit.qy) * by + (pz - hit.qz) * bz;
          orientVote += rCur === regA ? dot : -dot;
        }
        const orientSign = orientVote >= 0 ? 1 : -1;

        // Re-assign smooth C2 signed Euclidean distance phi(v) within the inner contour band
        for (let bi = 0; bi < bandVerts.length; bi++) {
          const v = bandVerts[bi];
          if (ringDist[v] >= MAX_RING - 2 || pinnedCoreVerts[v] || exteriorRimVerts[v]) continue;
          const wm = vertWeights.get(v);
          if (!wm) continue;
          // Only refine vertices belonging purely to this {regA, regB} pair (keeps triple junctions safe)
          let hasOther = false;
          for (const rk of wm.keys()) {
            if (rk !== regA && rk !== regB && (wm.get(rk) ?? 0) > 0.05) {
              hasOther = true;
              break;
            }
          }
          if (hasOther) continue;

          const ov = v * 3;
          const px = uv[ov], py = uv[ov + 1], pz = uv[ov + 2];
          const hit = closestOnCurve(px, py, pz);
          if (hit.bestDistSq > influenceSq) continue;

          const T = segTangents[hit.bestIdx];
          const N = segNormals[hit.bestIdx];
          let bx = (N[1] * T[2] - N[2] * T[1]) * orientSign;
          let by = (N[2] * T[0] - N[0] * T[2]) * orientSign;
          let bz = (N[0] * T[1] - N[1] * T[0]) * orientSign;
          const bLen = Math.hypot(bx, by, bz) || 1;
          bx /= bLen; by /= bLen; bz /= bLen;

          const signedDist = (px - hit.qx) * bx + (py - hit.qy) * by + (pz - hit.qz) * bz;
          const wA = Math.max(0, Math.min(1, 0.5 + signedDist / (influenceRadius * 1.5)));
          wm.clear();
          wm.set(regA, wA);
          wm.set(regB, 1 - wA);
          domReg[v] = signedDist >= 0 ? regA : regB;
        }
      }
    }
  }
  const existingVertByKey = new Map<string, number>();
  const existingCutEdgeKeys = new Set<number>();
  if (!reSmoothExisting && existingCutSegments && existingCutSegments.length >= 6) {
    for (let i = 0; i < bandVerts.length; i++) {
      const v = bandVerts[i];
      const o = v * 3;
      existingVertByKey.set(quantizeVertexKey(uv[o], uv[o + 1], uv[o + 2]), v);
    }
    for (let i = 0; i < existingCutSegments.length; i += 6) {
      const va = existingVertByKey.get(quantizeVertexKey(existingCutSegments[i], existingCutSegments[i + 1], existingCutSegments[i + 2]));
      const vb = existingVertByKey.get(quantizeVertexKey(existingCutSegments[i + 3], existingCutSegments[i + 4], existingCutSegments[i + 5]));
      if (va !== undefined && vb !== undefined && va !== vb) {
        const lo = va < vb ? va : vb;
        const hi = va < vb ? vb : va;
        existingCutEdgeKeys.add(hi * VERT_STRIDE + lo);
      }
    }
  }

  // 3A) Precompute ALL split points ONLY on edges inside bandTris where domReg flips
  const edgeSplitCache = new Map<number, [number, number, number]>();
  const getOrCreateSplit = (
    vA: number,
    vB: number,
    regA: number,
    regB: number
  ): [number, number, number] => {
    const lo = vA < vB ? vA : vB;
    const hi = vA < vB ? vB : vA;
    const key = hi * VERT_STRIDE + lo;
    const cached = edgeSplitCache.get(key);
    if (cached) return cached;

    const wLo = vertWeights.get(lo);
    const wHi = vertWeights.get(hi);
    const pLo = wLo
      ? (wLo.get(regA) ?? 0) - (wLo.get(regB) ?? 0)
      : (domReg[lo] === regA ? 1 : domReg[lo] === regB ? -1 : 0);
    const pHi = wHi
      ? (wHi.get(regA) ?? 0) - (wHi.get(regB) ?? 0)
      : (domReg[hi] === regA ? 1 : domReg[hi] === regB ? -1 : 0);
    const absLo = Math.max(1e-4, Math.abs(pLo));
    const absHi = Math.max(1e-4, Math.abs(pHi));
    const t = Math.max(0.05, Math.min(0.95, absLo / (absLo + absHi)));

    const oLo = lo * 3;
    const oHi = hi * 3;
    const pt: [number, number, number] = [
      uv[oLo] + (uv[oHi] - uv[oLo]) * t,
      uv[oLo + 1] + (uv[oHi + 1] - uv[oLo + 1]) * t,
      uv[oLo + 2] + (uv[oHi + 2] - uv[oLo + 2]) * t,
    ];
    edgeSplitCache.set(key, pt);
    return pt;
  };

  for (let i = 0; i < bandTris.length; i++) {
    const t = bandTris[i];
    const b = t * 3;
    const va = vIds[b], vb = vIds[b + 1], vc = vIds[b + 2];
    const ra = domReg[va], rb = domReg[vb], rc = domReg[vc];
    if (ra === 0 || rb === 0 || rc === 0) continue;
    if (ra !== rb) getOrCreateSplit(va, vb, ra, rb);
    if (rb !== rc) getOrCreateSplit(vb, vc, rb, rc);
    if (rc !== ra) getOrCreateSplit(vc, va, rc, ra);
  }

  // 3B) Universal conformal edge-split emission (0, 1, 2, or 3 split edges per tri -> guaranteed 0 T-junctions!)
  const outPositions: number[] = [];
  const outToolheads: number[] = [];
  const hasOriginalToolheads = !!(mesh.originalToolheads && mesh.originalToolheads.length === triCount);
  const outOriginalToolheads: number[] = [];
  const hasFaceParts = !!(mesh.faceParts && mesh.faceParts.length === triCount);
  const outFaceParts: number[] = [];
  const newCutSegs: number[] =
    !reSmoothExisting && existingCutSegments ? Array.from(existingCutSegments) : [];
  const newOpenMaskFlags: number[] = [];

  const pushTri = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    th: number,
    origTh: number,
    fp: number,
    isOpen: number
  ) => {
    outPositions.push(ax, ay, az, bx, by, bz, cx, cy, cz);
    outToolheads.push(th);
    if (hasOriginalToolheads) outOriginalToolheads.push(origTh);
    if (hasFaceParts) outFaceParts.push(fp);
    newOpenMaskFlags.push(isOpen);
  };

  const getEdgeKey = (a: number, b: number) => (a < b ? b * VERT_STRIDE + a : a * VERT_STRIDE + b);

  for (let t = 0; t < triCount; t++) {
    const b = t * 3;
    const th = mesh.faceToolheads[t] ?? 0;
    const origTh = hasOriginalToolheads ? mesh.originalToolheads![t] : 0;
    const fp = hasFaceParts ? mesh.faceParts![t] : 0;
    const isOpen = preservedOpenSet[t];

    const va = vIds[b], vb = vIds[b + 1], vc = vIds[b + 2];
    const k01 = getEdgeKey(va, vb);
    const k12 = getEdgeKey(vb, vc);
    const k20 = getEdgeKey(vc, va);
    const s01 = edgeSplitCache.get(k01);
    const s12 = edgeSplitCache.get(k12);
    const s20 = edgeSplitCache.get(k20);
    const splitCount = (s01 ? 1 : 0) + (s12 ? 1 : 0) + (s20 ? 1 : 0);

    if (splitCount === 0) {
      const p9 = t * 9;
      pushTri(
        mesh.positions[p9], mesh.positions[p9 + 1], mesh.positions[p9 + 2],
        mesh.positions[p9 + 3], mesh.positions[p9 + 4], mesh.positions[p9 + 5],
        mesh.positions[p9 + 6], mesh.positions[p9 + 7], mesh.positions[p9 + 8],
        th, origTh, fp, isOpen
      );
      continue;
    }

    const oa = va * 3, ob = vb * 3, oc = vc * 3;
    if (splitCount === 1) {
      // Conformal 1-edge bisection on adjacent non-band triangle sharing an intersected edge
      let p0: number, p1: number, p2: number;
      let mid: [number, number, number];
      let ek: number;
      if (s01) { p0 = oa; p1 = ob; p2 = oc; mid = s01; ek = k01; }
      else if (s12) { p0 = ob; p1 = oc; p2 = oa; mid = s12; ek = k12; }
      else { p0 = oc; p1 = oa; p2 = ob; mid = s20!; ek = k20; }

      pushTri(uv[p0], uv[p0 + 1], uv[p0 + 2], mid[0], mid[1], mid[2], uv[p2], uv[p2 + 1], uv[p2 + 2], th, origTh, fp, isOpen);
      pushTri(mid[0], mid[1], mid[2], uv[p1], uv[p1 + 1], uv[p1 + 2], uv[p2], uv[p2 + 1], uv[p2 + 2], th, origTh, fp, isOpen);
      if (existingCutEdgeKeys.has(ek)) {
        newCutSegs.push(uv[p0], uv[p0 + 1], uv[p0 + 2], mid[0], mid[1], mid[2]);
        newCutSegs.push(mid[0], mid[1], mid[2], uv[p1], uv[p1 + 1], uv[p1 + 2]);
      }
      continue;
    }

    if (splitCount === 3) {
      pushTri(uv[oa], uv[oa + 1], uv[oa + 2], s01![0], s01![1], s01![2], s20![0], s20![1], s20![2], th, origTh, fp, isOpen);
      pushTri(s01![0], s01![1], s01![2], uv[ob], uv[ob + 1], uv[ob + 2], s12![0], s12![1], s12![2], th, origTh, fp, isOpen);
      pushTri(s20![0], s20![1], s20![2], s12![0], s12![1], s12![2], uv[oc], uv[oc + 1], uv[oc + 2], th, origTh, fp, isOpen);
      pushTri(s01![0], s01![1], s01![2], s12![0], s12![1], s12![2], s20![0], s20![1], s20![2], th, origTh, fp, isOpen);
      newCutSegs.push(s01![0], s01![1], s01![2], s20![0], s20![1], s20![2]);
      newCutSegs.push(s01![0], s01![1], s01![2], s12![0], s12![1], s12![2]);
      newCutSegs.push(s12![0], s12![1], s12![2], s20![0], s20![1], s20![2]);
      continue;
    }

    // Standard 2-edge crossing (splitCount === 2): rotate so solo vertex sits between the 2 split edges
    let oS: number, o1: number, o2: number;
    let m1: [number, number, number], m2: [number, number, number];
    let ek1: number, ek2: number;
    if (s01 && s20) {
      oS = oa; o1 = ob; o2 = oc; m1 = s01; m2 = s20; ek1 = k01; ek2 = k20;
    } else if (s01 && s12) {
      oS = ob; o1 = oc; o2 = oa; m1 = s12; m2 = s01; ek1 = k12; ek2 = k01;
    } else {
      oS = oc; o1 = oa; o2 = ob; m1 = s20!; m2 = s12!; ek1 = k20; ek2 = k12;
    }

    pushTri(uv[oS], uv[oS + 1], uv[oS + 2], m1[0], m1[1], m1[2], m2[0], m2[1], m2[2], th, origTh, fp, isOpen);
    pushTri(m1[0], m1[1], m1[2], uv[o1], uv[o1 + 1], uv[o1 + 2], uv[o2], uv[o2 + 1], uv[o2 + 2], th, origTh, fp, isOpen);
    pushTri(m1[0], m1[1], m1[2], uv[o2], uv[o2 + 1], uv[o2 + 2], m2[0], m2[1], m2[2], th, origTh, fp, isOpen);
    newCutSegs.push(m1[0], m1[1], m1[2], m2[0], m2[1], m2[2]);

    if (existingCutEdgeKeys.has(ek1)) {
      newCutSegs.push(uv[oS], uv[oS + 1], uv[oS + 2], m1[0], m1[1], m1[2]);
      newCutSegs.push(m1[0], m1[1], m1[2], uv[o1], uv[o1 + 1], uv[o1 + 2]);
    }
    if (existingCutEdgeKeys.has(ek2)) {
      newCutSegs.push(uv[oS], uv[oS + 1], uv[oS + 2], m2[0], m2[1], m2[2]);
      newCutSegs.push(m2[0], m2[1], m2[2], uv[o2], uv[o2 + 1], uv[o2 + 2]);
    }
  }

  // Deduplicate cut segments by quantized endpoints
  const seenSeg = new Set<string>();
  const finalSegs: number[] = [];
  for (let i = 0; i < newCutSegs.length; i += 6) {
    const ka = quantizeVertexKey(newCutSegs[i], newCutSegs[i + 1], newCutSegs[i + 2]);
    const kb = quantizeVertexKey(newCutSegs[i + 3], newCutSegs[i + 4], newCutSegs[i + 5]);
    if (ka === kb) continue;
    const sk = ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
    if (seenSeg.has(sk)) continue;
    seenSeg.add(sk);
    finalSegs.push(
      newCutSegs[i], newCutSegs[i + 1], newCutSegs[i + 2],
      newCutSegs[i + 3], newCutSegs[i + 4], newCutSegs[i + 5]
    );
  }

  let hasOpen = false;
  for (let i = 0; i < newOpenMaskFlags.length; i++) {
    if (newOpenMaskFlags[i] === 1) { hasOpen = true; break; }
  }

  const nextMesh: EditableMeshData = {
    name: mesh.name,
    positions: new Float32Array(outPositions),
    faceToolheads: new Uint8Array(outToolheads),
    originalToolheads: hasOriginalToolheads ? new Uint8Array(outOriginalToolheads) : undefined,
    faceParts: hasFaceParts ? new Uint32Array(outFaceParts) : undefined,
  };

  return {
    mesh: nextMesh,
    openMask: hasOpen ? new Uint8Array(newOpenMaskFlags) : null,
    cutSegments: finalSegs.length >= 6 ? new Float32Array(finalSegs) : null,
    regionCount,
  };
}

export interface SmoothSeamCutResult {
  mesh: EditableMeshData;
  changed: boolean;
  despeckledTriangles: number;
  seamTrianglesBefore: number;
  seamTrianglesAfter: number;
  cutEdgesCount: number;
}

/**
 * Despeckles stray colour islands / crumbs by true physical surface area (mm²) and runs
 * crease-aware majority-vote seam smoothing over existing mesh triangles without subdividing
 * or altering the triangle count.
 */
export function smoothSeamCutAndDespeckle(
  mesh: EditableMeshData,
  options?: {
    smoothPasses?: number;
    maxIslandTriangles?: number;
    maxIslandAreaMm2?: number;
    creaseAngleDeg?: number;
    bandMm?: number;
    topology?: MeshTopology;
    regionMask?: Uint8Array | null;
    expandSlot?: ToolheadId | null;
    expandBoost?: number;
  }
): SmoothSeamCutResult {
  const triCount = Math.floor(mesh.positions.length / 9);
  if (triCount === 0) {
    return {
      mesh,
      changed: false,
      despeckledTriangles: 0,
      seamTrianglesBefore: 0,
      seamTrianglesAfter: 0,
      cutEdgesCount: 0,
    };
  }

  const pos = mesh.positions;
  const initSlots = new Uint8Array(triCount);
  const srcSlotArr =
    mesh.triangleSlot && mesh.triangleSlot.length === triCount ? mesh.triangleSlot : null;
  for (let t = 0; t < triCount; t++) {
    const rs = srcSlotArr && srcSlotArr[t] >= 0 && srcSlotArr[t] <= 3
      ? srcSlotArr[t]
      : (mesh.faceToolheads[t] ?? 0);
    initSlots[t] = rs >= 0 && rs <= 3 ? rs : 0;
  }

  const topo = options?.topology ?? analyzeTopology(pos);
  const nbsFlat = topo.triNeighborsFlat;
  const extraNbs = topo.extraNeighbors;
  const normals = computePerTriangleNormals(pos);

  const countSeams = (slotBuf: Uint8Array, triAdjFlat: Int32Array, count: number): number => {
    let seams = 0;
    for (let t = 0; t < count; t++) {
      const s = slotBuf[t];
      const b = t * 3;
      if (
        (triAdjFlat[b] !== -1 && slotBuf[triAdjFlat[b]] !== s) ||
        (triAdjFlat[b + 1] !== -1 && slotBuf[triAdjFlat[b + 1]] !== s) ||
        (triAdjFlat[b + 2] !== -1 && slotBuf[triAdjFlat[b + 2]] !== s)
      ) {
        seams++;
      }
    }
    return seams;
  };

  const seamTrianglesBefore = countSeams(initSlots, nbsFlat, triCount);
  if (seamTrianglesBefore === 0) {
    return {
      mesh,
      changed: false,
      despeckledTriangles: 0,
      seamTrianglesBefore: 0,
      seamTrianglesAfter: 0,
      cutEdgesCount: 0,
    };
  }

  // Compute true per-triangle physical surface area (mm²) for density-independent despeckling
  const triAreas = new Float32Array(triCount);
  for (let t = 0; t < triCount; t++) {
    const p9 = t * 9;
    const ax = pos[p9], ay = pos[p9 + 1], az = pos[p9 + 2];
    const ux = pos[p9 + 3] - ax, uy = pos[p9 + 4] - ay, uz = pos[p9 + 5] - az;
    const vx = pos[p9 + 6] - ax, vy = pos[p9 + 7] - ay, vz = pos[p9 + 8] - az;
    const cx = uy * vz - uz * vy;
    const cy = uz * vx - ux * vz;
    const cz = ux * vy - uy * vx;
    triAreas[t] = 0.5 * Math.hypot(cx, cy, cz);
  }

  const maxEnclosedAreaMm2 = Math.max(0.02, options?.maxIslandAreaMm2 ?? 0.15);
  const maxCrumbAreaMm2 = maxEnclosedAreaMm2 * 0.53;
  const maxIslandTriCap = options?.maxIslandTriangles ?? 12;
  const creaseAngleDeg = Math.max(5, Math.min(175, options?.creaseAngleDeg ?? 55));
  const creaseCos = Math.cos((creaseAngleDeg * Math.PI) / 180);

  const effSlots = new Uint8Array(initSlots);
  const regionMask =
    options?.regionMask && options.regionMask.length === triCount ? options.regionMask : null;
  const expandSlot =
    options?.expandSlot !== undefined &&
    options.expandSlot !== null &&
    options.expandSlot >= 0 &&
    options.expandSlot <= 3
      ? options.expandSlot
      : -1;

  // 1) Despeckle Phase A: Absorb micro-islands by true physical area (mm²) while respecting raised 3D creases
  const absorbSmallIslands = (
    maxAreaMm2: number,
    maxTriCap: number,
    requireEnclosed: boolean
  ) => {
    const visited = new Uint8Array(triCount);
    const compQueue: number[] = [];
    const votes = new Float64Array(4);
    for (let t = 0; t < triCount; t++) {
      if (visited[t] || (regionMask && regionMask[t] === 0)) continue;
      const curSlot = effSlots[t];
      visited[t] = 1;
      compQueue.length = 0;
      compQueue.push(t);
      let compArea = triAreas[t];
      let head = 0;
      let abortedLarge = compArea > maxAreaMm2;
      while (head < compQueue.length) {
        const curr = compQueue[head++];
        const b = curr * 3;
        for (let k = 0; k < 3; k++) {
          const nb = nbsFlat[b + k];
          if (nb !== -1 && !visited[nb] && effSlots[nb] === curSlot) {
            if (regionMask && regionMask[nb] === 0) {
              abortedLarge = true;
              continue;
            }
            visited[nb] = 1;
            compQueue.push(nb);
            compArea += triAreas[nb];
            if (compQueue.length > maxTriCap || compArea > maxAreaMm2) abortedLarge = true;
          }
        }
        if (extraNbs) {
          const ex = extraNbs.get(curr);
          if (ex) {
            for (let k = 0; k < ex.length; k++) {
              const nb = ex[k];
              if (!visited[nb] && effSlots[nb] === curSlot) {
                if (regionMask && regionMask[nb] === 0) {
                  abortedLarge = true;
                  continue;
                }
                visited[nb] = 1;
                compQueue.push(nb);
                compArea += triAreas[nb];
                if (compQueue.length > maxTriCap || compArea > maxAreaMm2) abortedLarge = true;
              }
            }
          }
        }
      }
      if (abortedLarge || compQueue.length > maxTriCap || compArea > maxAreaMm2) continue;

      votes.fill(0);
      let distinctOthers = 0;
      let smoothBoundaryEdges = 0;
      for (let i = 0; i < compQueue.length; i++) {
        const curr = compQueue[i];
        const b = curr * 3;
        const cnx = normals[b];
        const cny = normals[b + 1];
        const cnz = normals[b + 2];
        for (let k = 0; k < 3; k++) {
          const nb = nbsFlat[b + k];
          if (nb === -1) continue;
          const ns = effSlots[nb];
          if (ns === curSlot) continue;
          if (votes[ns] === 0) distinctOthers++;
          const nbB = nb * 3;
          const dot = cnx * normals[nbB] + cny * normals[nbB + 1] + cnz * normals[nbB + 2];
          if (dot >= creaseCos) {
            smoothBoundaryEdges++;
            votes[ns] += 1.0 + dot;
          } else {
            votes[ns] += 0.15 * Math.max(0.05, 1.0 + dot);
          }
        }
      }
      if (distinctOthers === 0) continue;
      // Preserve distinct raised 3D features (e.g. buttons/studs bounded entirely by sharp creases)
      if (smoothBoundaryEdges === 0 && compArea > 0.15 && compQueue.length > 1) continue;
      if (expandSlot !== -1 && curSlot === expandSlot && compQueue.length > 3) continue;
      if (requireEnclosed && distinctOthers !== 1 && compQueue.length > 2) continue;
      if (expandSlot !== -1 && votes[expandSlot] > 0) {
        votes[expandSlot] *= 1.35;
      }
      let bestSlot = curSlot;
      let bestScore = -1;
      for (let s = 0; s < 4; s++) {
        if (s !== curSlot && votes[s] > bestScore) {
          bestScore = votes[s];
          bestSlot = s;
        }
      }
      if (bestSlot !== curSlot) {
        for (let i = 0; i < compQueue.length; i++) {
          effSlots[compQueue[i]] = bestSlot;
        }
      }
    }
  };

  absorbSmallIslands(maxEnclosedAreaMm2, maxIslandTriCap, true);
  absorbSmallIslands(maxCrumbAreaMm2, Math.min(maxIslandTriCap, 8), false);

  // 2) Despeckle Phase B: crease-aware majority smoothing (4 simultaneous + 2 in-place Gauss-Seidel passes)
  const nextBuf = new Uint8Array(triCount);
  const allCounts = new Int32Array(4);
  const smoothCounts = new Int32Array(4);
  const allDots = new Float64Array(4);
  const smoothDots = new Float64Array(4);
  const totalPasses = options?.smoothPasses ?? 6;
  const inPlaceStart = Math.max(2, totalPasses - 2);
  for (let pass = 0; pass < totalPasses; pass++) {
    const inPlace = pass >= inPlaceStart;
    if (!inPlace) nextBuf.set(effSlots);
    let flipped = false;
    for (let t = 0; t < triCount; t++) {
      if (regionMask && regionMask[t] === 0) continue;
      const cur = effSlots[t];
      const b = t * 3;
      const nb0 = nbsFlat[b];
      const nb1 = nbsFlat[b + 1];
      const nb2 = nbsFlat[b + 2];
      const d0 = nb0 !== -1 && effSlots[nb0] !== cur;
      const d1 = nb1 !== -1 && effSlots[nb1] !== cur;
      const d2 = nb2 !== -1 && effSlots[nb2] !== cur;
      if (!d0 && !d1 && !d2) continue;

      allCounts.fill(0);
      smoothCounts.fill(0);
      allDots.fill(0);
      smoothDots.fill(0);
      const nx = normals[b], ny = normals[b + 1], nz = normals[b + 2];
      let totalNbs = 0;
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) continue;
        totalNbs++;
        const ns = effSlots[nb];
        const nbB = nb * 3;
        const dot = nx * normals[nbB] + ny * normals[nbB + 1] + nz * normals[nbB + 2];
        const w = Math.max(0.05, 1.0 + dot);
        allCounts[ns]++;
        allDots[ns] += w;
        if (dot >= creaseCos) {
          smoothCounts[ns]++;
          smoothDots[ns] += w;
        }
      }

      // Case 1: Completely isolated 1-triangle speck (0 same-slot edge neighbours) -> always absorb
      let targetSlot = cur;
      if (allCounts[cur] === 0 && totalNbs > 0) {
        let bestS = cur;
        let bestSmooth = -1;
        let bestAll = -1;
        let bestDot = -1;
        for (let s = 0; s < 4; s++) {
          if (s === cur || allCounts[s] === 0) continue;
          const sc = smoothCounts[s];
          const ac = allCounts[s];
          const dsScore = sc > 0 ? smoothDots[s] : allDots[s];
          if (
            sc > bestSmooth ||
            (sc === bestSmooth && ac > bestAll) ||
            (sc === bestSmooth && ac === bestAll && dsScore > bestDot)
          ) {
            bestSmooth = sc;
            bestAll = ac;
            bestDot = dsScore;
            bestS = s;
          }
        }
        targetSlot = bestS;
      } else {
        // Case 2: Crease-aware majority vote across smooth (non-crease) neighbours only
        let bestOther = cur;
        let bestCnt = 0;
        let bestDot = -1;
        for (let s = 0; s < 4; s++) {
          if (s === cur || smoothCounts[s] === 0) continue;
          const prefersExpand = expandSlot !== -1 && s === expandSlot && smoothCounts[s] === bestCnt;
          if (
            smoothCounts[s] > bestCnt ||
            prefersExpand ||
            (smoothCounts[s] === bestCnt && bestOther !== expandSlot && smoothDots[s] > bestDot)
          ) {
            bestCnt = smoothCounts[s];
            bestDot = smoothDots[s];
            bestOther = s;
          }
        }
        if (
          bestOther !== cur &&
          (bestCnt >= 2 ||
            (expandSlot !== -1 &&
              bestOther === expandSlot &&
              smoothCounts[cur] <= 1 &&
              smoothCounts[expandSlot] >= 1))
        ) {
          targetSlot = bestOther;
        }
      }

      if (targetSlot !== cur) {
        if (inPlace) effSlots[t] = targetSlot;
        else nextBuf[t] = targetSlot;
        flipped = true;
      }
    }
    if (!inPlace) effSlots.set(nextBuf);
    if (!flipped) break;
  }

  absorbSmallIslands(maxEnclosedAreaMm2, maxIslandTriCap, true);
  absorbSmallIslands(maxCrumbAreaMm2 * 0.75, Math.min(maxIslandTriCap, 16), false);

  let despeckledTriangles = 0;
  for (let t = 0; t < triCount; t++) {
    if (effSlots[t] !== initSlots[t]) despeckledTriangles++;
  }

  if (despeckledTriangles === 0) {
    return {
      mesh,
      changed: false,
      despeckledTriangles: 0,
      seamTrianglesBefore,
      seamTrianglesAfter: seamTrianglesBefore,
      cutEdgesCount: 0,
    };
  }

  const seamTrianglesAfter = countSeams(effSlots, nbsFlat, triCount);
  const nextFaceToolheads = new Uint8Array(effSlots);
  const nextMesh: EditableMeshData = {
    name: mesh.name,
    positions: mesh.positions,
    faceToolheads: nextFaceToolheads,
    originalToolheads: mesh.originalToolheads ? new Uint8Array(mesh.originalToolheads) : undefined,
    faceParts: mesh.faceParts ? new Uint32Array(mesh.faceParts) : undefined,
    facePartNames: mesh.facePartNames ? { ...mesh.facePartNames } : undefined,
    triangleSlot: new Int8Array(effSlots),
    triangleManual: mesh.triangleManual ? new Uint8Array(mesh.triangleManual) : undefined,
  };

  return {
    mesh: nextMesh,
    changed: true,
    despeckledTriangles,
    seamTrianglesBefore,
    seamTrianglesAfter,
    cutEdgesCount: 0,
  };
}
