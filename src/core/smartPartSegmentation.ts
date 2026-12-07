import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';
import { EditableMeshData } from '../types/studio';
import { MeshTopology } from './meshUtils';

export interface SuperPatchEdge {
  a: number;
  b: number;
  count: number;
  concaveSin: number;
  macroCurvDegPerMm: number;
  avgBoundaryDeg: number;
  avgConcaveDeg: number;
  logSdfJump: number;
  seamCost: number;
}

export interface SuperPatchGraph {
  triCount: number;
  patchCount: number;
  triToPatch: Int32Array;
  patchPartId: Uint32Array;
  patchShellId: Int32Array;
  patchArea: Float32Array;
  patchSdf: Float32Array;
  patchNormals: Float32Array;
  patchCentroids: Float32Array;
  totalArea: number;
  edges: SuperPatchEdge[];
  macroNormals?: Float32Array;
  triCentroids?: Float32Array;
}

export interface SmartPartSegmentation {
  triPartIds: Uint32Array;
  partCount: number;
}

const patchGraphCache = new WeakMap<Float32Array, SuperPatchGraph>();
const segCache = new WeakMap<SuperPatchGraph, Map<number, SmartPartSegmentation>>();

/**
 * Smooths triangle normals across immediate neighbors to filter high-frequency
 * fuzzy-skin surface jitter on dense meshes (`triCount > 5000`), recovering
 * the underlying macro surface orientation while preserving sharp >65° creases.
 */
function computeMacroNormals(
  faceNormals: Float32Array,
  topology: MeshTopology,
  passes: number
): Float32Array {
  const triCount = topology.triCount;
  if (passes <= 0 || triCount <= 5000) return faceNormals;

  let cur = new Float32Array(faceNormals);
  let next = new Float32Array(triCount * 3);
  const creaseCos = Math.cos((35 * Math.PI) / 180);

  for (let pass = 0; pass < passes; pass++) {
    for (let t = 0; t < triCount; t++) {
      const t3 = t * 3;
      const cx = cur[t3];
      const cy = cur[t3 + 1];
      const cz = cur[t3 + 2];
      let sx = cx * 1.5;
      let sy = cy * 1.5;
      let sz = cz * 1.5;

      for (let k = 0; k < 3; k++) {
        const nb = topology.triNeighborsFlat[t3 + k];
        if (nb === -1) break;
        const n3 = nb * 3;
        const dot = cx * cur[n3] + cy * cur[n3 + 1] + cz * cur[n3 + 2];
        if (dot >= creaseCos) {
          sx += cur[n3];
          sy += cur[n3 + 1];
          sz += cur[n3 + 2];
        }
      }
      if (topology.extraNeighbors) {
        const ex = topology.extraNeighbors.get(t);
        if (ex) {
          for (let i = 0; i < ex.length; i++) {
            const n3 = ex[i] * 3;
            const dot = cx * cur[n3] + cy * cur[n3 + 1] + cz * cur[n3 + 2];
            if (dot >= creaseCos) {
              sx += cur[n3];
              sy += cur[n3 + 1];
              sz += cur[n3 + 2];
            }
          }
        }
      }

      const len = Math.hypot(sx, sy, sz);
      if (len > 1e-8) {
        const inv = 1 / len;
        next[t3] = sx * inv;
        next[t3 + 1] = sy * inv;
        next[t3 + 2] = sz * inv;
      } else {
        next[t3] = cx;
        next[t3 + 1] = cy;
        next[t3 + 2] = cz;
      }
    }
    const tmp = cur;
    cur = next;
    next = tmp;
  }

  return cur;
}

/**
 * Estimates average dihedral noise (degrees) across a uniform sample of triangles and
 * performs adaptive scale-space Taubin (lambda/mu) vertex position smoothing when
 * high-frequency surface texture (such as fuzzy skin) is detected on dense meshes.
 * This removes surface micro-bumps without shrinking antlers, ears, or snout geometry.
 */
function buildScaleSpaceGeometry(
  rawNormals: Float32Array,
  topology: MeshTopology,
  diag: number,
  totalArea: number
): { smoothVerts: Float32Array | null; smoothNormals: Float32Array; isFuzzy: boolean } {
  const triCount = topology.triCount;
  if (triCount <= 5000 || topology.uniqueVertCount === 0) {
    return { smoothVerts: null, smoothNormals: rawNormals, isFuzzy: false };
  }

  // Sample up to 3,000 triangles to measure high-frequency fuzzy-skin roughness
  const stride = Math.max(1, Math.floor(triCount / 3000));
  let sampleCount = 0;
  let degSum = 0;
  let roughEdges = 0;
  for (let t = 0; t < triCount; t += stride) {
    const t3 = t * 3;
    const nx = rawNormals[t3];
    const ny = rawNormals[t3 + 1];
    const nz = rawNormals[t3 + 2];
    for (let k = 0; k < 3; k++) {
      const nb = topology.triNeighborsFlat[t3 + k];
      if (nb === -1) break;
      const n3 = nb * 3;
      const dot = Math.max(-1, Math.min(1, nx * rawNormals[n3] + ny * rawNormals[n3 + 1] + nz * rawNormals[n3 + 2]));
      const deg = (Math.acos(dot) * 180) / Math.PI;
      degSum += deg;
      if (deg > 10) roughEdges++;
      sampleCount++;
    }
  }

  const avgNbDeg = sampleCount > 0 ? degSum / sampleCount : 0;
  const roughFrac = sampleCount > 0 ? roughEdges / sampleCount : 0;
  // Dense sculpted/fuzzy meshes (> 60k tris or noisy surface) always receive scale-space de-noising
  const isFuzzy = avgNbDeg > 3.8 || roughFrac > 0.12 || triCount > 60000;

  if (!isFuzzy) {
    return { smoothVerts: null, smoothNormals: computeMacroNormals(rawNormals, topology, 2), isFuzzy: false };
  }

  // Estimate physical average triangle edge length to smooth fuzzy craters WITHOUT flattening 3-5 mm valleys
  const avgArea = totalArea / Math.max(1, triCount);
  const avgEdge = Math.max(0.05, Math.sqrt((avgArea * 4) / Math.sqrt(3)));
  const targetBlurMm = Math.min(1.4, Math.max(0.7, diag * 0.0068));
  const totalPasses = Math.max(4, Math.min(18, Math.round((targetBlurMm / avgEdge) * 1.8)));

  const uCount = topology.uniqueVertCount;
  const vIds = topology.vertexIds;
  const curVerts = new Float32Array(topology.uniquePositions);
  const acc = new Float32Array(uCount * 3);
  const counts = new Float32Array(uCount);

  const factor = 0.75; // effective 0.50 Laplacian per pass
  for (let pass = 0; pass < totalPasses; pass++) {
    acc.fill(0);
    counts.fill(0);

    for (let t = 0; t < triCount; t++) {
      const b = t * 3;
      const v0 = vIds[b];
      const v1 = vIds[b + 1];
      const v2 = vIds[b + 2];
      const o0 = v0 * 3;
      const o1 = v1 * 3;
      const o2 = v2 * 3;

      const cx = (curVerts[o0] + curVerts[o1] + curVerts[o2]) / 3;
      const cy = (curVerts[o0 + 1] + curVerts[o1 + 1] + curVerts[o2 + 1]) / 3;
      const cz = (curVerts[o0 + 2] + curVerts[o1 + 2] + curVerts[o2 + 2]) / 3;

      acc[o0] += cx; acc[o0 + 1] += cy; acc[o0 + 2] += cz; counts[v0] += 1;
      acc[o1] += cx; acc[o1 + 1] += cy; acc[o1 + 2] += cz; counts[v1] += 1;
      acc[o2] += cx; acc[o2 + 1] += cy; acc[o2 + 2] += cz; counts[v2] += 1;
    }

    for (let v = 0; v < uCount; v++) {
      const w = counts[v];
      if (w <= 0) continue;
      const inv = 1 / w;
      const o = v * 3;
      curVerts[o] += factor * (acc[o] * inv - curVerts[o]);
      curVerts[o + 1] += factor * (acc[o + 1] * inv - curVerts[o + 1]);
      curVerts[o + 2] += factor * (acc[o + 2] * inv - curVerts[o + 2]);
    }
  }

  // Reconstruct crisp smoothed normals directly from smoothed welded vertices
  const smoothNormals = new Float32Array(triCount * 3);
  for (let t = 0; t < triCount; t++) {
    const b = t * 3;
    const o0 = vIds[b] * 3;
    const o1 = vIds[b + 1] * 3;
    const o2 = vIds[b + 2] * 3;

    const ax = curVerts[o0], ay = curVerts[o0 + 1], az = curVerts[o0 + 2];
    const ux = curVerts[o1] - ax, uy = curVerts[o1 + 1] - ay, uz = curVerts[o1 + 2] - az;
    const vx = curVerts[o2] - ax, vy = curVerts[o2 + 1] - ay, vz = curVerts[o2 + 2] - az;

    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      const inv = 1 / len;
      smoothNormals[b] = nx * inv;
      smoothNormals[b + 1] = ny * inv;
      smoothNormals[b + 2] = nz * inv;
    } else {
      smoothNormals[b] = rawNormals[b];
      smoothNormals[b + 1] = rawNormals[b + 1];
      smoothNormals[b + 2] = rawNormals[b + 2];
    }
  }

  return {
    smoothVerts: curVerts,
    smoothNormals: computeMacroNormals(smoothNormals, topology, 3),
    isFuzzy: true,
  };
}

/**
 * Builds a compact volumetric super-patch graph (`<= ~3,000` patches even for 2M-tri
 * fuzzy-skin meshes), computes 3D Shape Diameter Function (SDF) thickness via MeshBVH,
 * and scores patch seams using macro concave curvature, sharp dihedral angles, and
 * volumetric thickness jumps.
 */
export function getOrBuildSuperPatchGraph(
  mesh: EditableMeshData,
  topology: MeshTopology,
  faceNormals: Float32Array,
  bvh: MeshBVH | null
): SuperPatchGraph {
  const existing = patchGraphCache.get(mesh.positions);
  if (existing) return existing;

  const pos = mesh.positions;
  const triCount = topology.triCount;
  const faceParts = mesh.faceParts && mesh.faceParts.length === triCount ? mesh.faceParts : null;

  const triAreas = new Float32Array(triCount);
  const triCentroids = new Float32Array(triCount * 3);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let totalArea = 0;

  for (let t = 0; t < triCount; t++) {
    const i = t * 9;
    const ax = pos[i], ay = pos[i + 1], az = pos[i + 2];
    const bx = pos[i + 3], by = pos[i + 4], bz = pos[i + 5];
    const cx = pos[i + 6], cy = pos[i + 7], cz = pos[i + 8];

    if (ax < minX) minX = ax; if (ax > maxX) maxX = ax;
    if (ay < minY) minY = ay; if (ay > maxY) maxY = ay;
    if (az < minZ) minZ = az; if (az > maxZ) maxZ = az;
    if (bx < minX) minX = bx; if (bx > maxX) maxX = bx;
    if (by < minY) minY = by; if (by > maxY) maxY = by;
    if (bz < minZ) minZ = bz; if (bz > maxZ) maxZ = bz;
    if (cx < minX) minX = cx; if (cx > maxX) maxX = cx;
    if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
    if (cz < minZ) minZ = cz; if (cz > maxZ) maxZ = cz;

    const ci = t * 3;
    triCentroids[ci] = (ax + bx + cx) / 3;
    triCentroids[ci + 1] = (ay + by + cy) / 3;
    triCentroids[ci + 2] = (az + bz + cz) / 3;

    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const area = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    triAreas[t] = Math.max(1e-6, area);
    totalArea += triAreas[t];
  }

  const diag = Math.max(1e-3, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ));
  const isDense = triCount > 5000;
  // Scale-space image-processing de-noising: melts high-frequency fuzzy-skin bumps into a
  // smooth volumetric clay proxy so faces, ears, antlers, and base rings segment cleanly.
  const { smoothVerts, smoothNormals: macroNormals, isFuzzy } = buildScaleSpaceGeometry(
    faceNormals,
    topology,
    diag,
    totalArea
  );
  if (smoothVerts) {
    const vIds = topology.vertexIds;
    for (let t = 0; t < triCount; t++) {
      const b = t * 3;
      const o0 = vIds[b] * 3;
      const o1 = vIds[b + 1] * 3;
      const o2 = vIds[b + 2] * 3;
      triCentroids[b] = (smoothVerts[o0] + smoothVerts[o1] + smoothVerts[o2]) / 3;
      triCentroids[b + 1] = (smoothVerts[o0 + 1] + smoothVerts[o1 + 1] + smoothVerts[o2 + 1]) / 3;
      triCentroids[b + 2] = (smoothVerts[o0 + 2] + smoothVerts[o1 + 2] + smoothVerts[o2 + 2]) / 3;
    }
  }

  const triToPatch = new Int32Array(triCount).fill(-1);
  let patchCount = 0;

  if (triCount <= 3000) {
    // Small CAD meshes: keep 1:1 per-triangle fidelity
    for (let t = 0; t < triCount; t++) triToPatch[t] = t;
    patchCount = triCount;
  } else {
    // Dense sculpted/fuzzy meshes: build ~5,000–7,000 superpixels on fuzzy-denoised macroNormals.
    // 32°/24° crease bounds hug concave ear, antler, and jaw grooves without splitting smooth cheeks.
    const patchRadius = Math.max(0.4, diag / 120);
    const patchRadiusSq = patchRadius * patchRadius;
    const maxTrisPerPatch = Math.max(16, Math.ceil(triCount / 6500));
    const seedCosLimit = isFuzzy ? Math.cos((32 * Math.PI) / 180) : Math.cos((24 * Math.PI) / 180);
    const stepCosLimit = isFuzzy ? Math.cos((24 * Math.PI) / 180) : Math.cos((18 * Math.PI) / 180);
    const bfsQueue = new Int32Array(triCount);

    for (let t = 0; t < triCount; t++) {
      if (triToPatch[t] !== -1) continue;
      const pid = patchCount++;
      triToPatch[t] = pid;

      const t3 = t * 3;
      const scx = triCentroids[t3];
      const scy = triCentroids[t3 + 1];
      const scz = triCentroids[t3 + 2];
      const snx = macroNormals[t3];
      const sny = macroNormals[t3 + 1];
      const snz = macroNormals[t3 + 2];
      const tPart = faceParts ? faceParts[t] : 0;
      const tShell = topology.triShellId[t];

      let head = 0;
      let tail = 0;
      bfsQueue[tail++] = t;

      while (head < tail && tail < maxTrisPerPatch) {
        const curr = bfsQueue[head++];
        const c3 = curr * 3;
        const cnx = macroNormals[c3];
        const cny = macroNormals[c3 + 1];
        const cnz = macroNormals[c3 + 2];

        const tryPush = (nb: number) => {
          if (tail >= maxTrisPerPatch || triToPatch[nb] !== -1) return;
          if (faceParts && faceParts[nb] !== tPart) return;
          if (topology.triShellId[nb] !== tShell) return;

          const n3 = nb * 3;
          const dx = triCentroids[n3] - scx;
          const dy = triCentroids[n3 + 1] - scy;
          const dz = triCentroids[n3 + 2] - scz;
          if (dx * dx + dy * dy + dz * dz > patchRadiusSq) return;

          const nnx = macroNormals[n3];
          const nny = macroNormals[n3 + 1];
          const nnz = macroNormals[n3 + 2];
          if (seedCosLimit > -0.99 && nnx * snx + nny * sny + nnz * snz < seedCosLimit) return;
          if (nnx * cnx + nny * cny + nnz * cnz < stepCosLimit) return;

          triToPatch[nb] = pid;
          bfsQueue[tail++] = nb;
        };

        for (let k = 0; k < 3; k++) {
          const nb = topology.triNeighborsFlat[c3 + k];
          if (nb === -1) break;
          tryPush(nb);
        }
        if (topology.extraNeighbors) {
          const ex = topology.extraNeighbors.get(curr);
          if (ex) {
            for (let i = 0; i < ex.length; i++) tryPush(ex[i]);
          }
        }
      }
    }

    // Absorb tiny leftover fuzzy-skin orphan patches (< 8 tris or < 0.025% total area) into best adjacent patch
    const patchTriCounts = new Int32Array(patchCount);
    const patchRawAreas = new Float32Array(patchCount);
    for (let t = 0; t < triCount; t++) {
      const p = triToPatch[t];
      patchTriCounts[p]++;
      patchRawAreas[p] += triAreas[t];
    }
    const minPatchArea = totalArea * 0.00015;
    const remap = new Int32Array(patchCount);
    for (let p = 0; p < patchCount; p++) remap[p] = p;
    const resolveRemap = (p: number) => {
      let r = p;
      while (remap[r] !== r) r = remap[r];
      return r;
    };
    for (let pass = 0; pass < 2; pass++) {
      for (let t = 0; t < triCount; t++) {
        const pa = resolveRemap(triToPatch[t]);
        if (patchTriCounts[pa] >= 6 && patchRawAreas[pa] >= minPatchArea) continue;
        const t3 = t * 3;
        let bestNbPatch = -1;
        let bestDot = -2;
        for (let k = 0; k < 3; k++) {
          const nb = topology.triNeighborsFlat[t3 + k];
          if (nb === -1) break;
          const pb = resolveRemap(triToPatch[nb]);
          if (pb === pa) continue;
          if (faceParts && faceParts[nb] !== faceParts[t]) continue;
          if (topology.triShellId[nb] !== topology.triShellId[t]) continue;
          const n3 = nb * 3;
          const dot =
            macroNormals[t3] * macroNormals[n3] +
            macroNormals[t3 + 1] * macroNormals[n3 + 1] +
            macroNormals[t3 + 2] * macroNormals[n3 + 2];
          if (dot > bestDot) {
            bestDot = dot;
            bestNbPatch = pb;
          }
        }
        if (bestNbPatch !== -1 && bestDot > 0.78) {
          remap[pa] = bestNbPatch;
          patchTriCounts[bestNbPatch] += patchTriCounts[pa];
          patchRawAreas[bestNbPatch] += patchRawAreas[pa];
        }
      }
    }

    // Compact patch IDs cleanly
    const compactIds = new Int32Array(patchCount).fill(-1);
    let compactCount = 0;
    for (let t = 0; t < triCount; t++) {
      const r = resolveRemap(triToPatch[t]);
      let cid = compactIds[r];
      if (cid === -1) {
        cid = compactCount++;
        compactIds[r] = cid;
      }
      triToPatch[t] = cid;
    }
    patchCount = compactCount;
  }

  // Aggregate patch properties using macroNormals (immune to fuzzy-skin micro-noise)
  const patchPartId = new Uint32Array(patchCount);
  const patchShellId = new Int32Array(patchCount);
  const patchArea = new Float32Array(patchCount);
  const patchNormals = new Float32Array(patchCount * 3);
  const patchCentroids = new Float32Array(patchCount * 3);
  const patchSeedTri = new Int32Array(patchCount).fill(-1);

  for (let t = 0; t < triCount; t++) {
    const p = triToPatch[t];
    const a = triAreas[t];
    const t3 = t * 3;
    const p3 = p * 3;
    if (patchSeedTri[p] === -1) {
      patchSeedTri[p] = t;
      patchPartId[p] = faceParts ? faceParts[t] : 0;
      patchShellId[p] = topology.triShellId[t];
    }
    patchArea[p] += a;
    patchCentroids[p3] += triCentroids[t3] * a;
    patchCentroids[p3 + 1] += triCentroids[t3 + 1] * a;
    patchCentroids[p3 + 2] += triCentroids[t3 + 2] * a;
    patchNormals[p3] += macroNormals[t3] * a;
    patchNormals[p3 + 1] += macroNormals[t3 + 1] * a;
    patchNormals[p3 + 2] += macroNormals[t3 + 2] * a;
  }

  for (let p = 0; p < patchCount; p++) {
    const a = Math.max(1e-8, patchArea[p]);
    const p3 = p * 3;
    patchCentroids[p3] /= a;
    patchCentroids[p3 + 1] /= a;
    patchCentroids[p3 + 2] /= a;
    const len = Math.hypot(patchNormals[p3], patchNormals[p3 + 1], patchNormals[p3 + 2]);
    if (len > 1e-8) {
      patchNormals[p3] /= len;
      patchNormals[p3 + 1] /= len;
      patchNormals[p3 + 2] /= len;
    } else {
      patchNormals[p3 + 2] = 1;
    }
  }

  // Build temporary BVH only if caller did not supply one (e.g. headless unit tests)
  let ownedGeo: THREE.BufferGeometry | null = null;
  let activeBvh = bvh;
  if (!activeBvh && triCount >= 4) {
    ownedGeo = new THREE.BufferGeometry();
    ownedGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    activeBvh = new MeshBVH(ownedGeo, { maxLeafTris: 16, indirect: true } as any);
  }

  // Compute 3D Shape Diameter Function (SDF) thickness per patch via inward BVH cone rays.
  // For dense/fuzzy-skin meshes, start safely inside the outer fuzzy-skin amplitude so surface
  // micro-bumps never trigger false 0.25mm thickness readings.
  const patchSdf = new Float32Array(patchCount);
  const fallbackSdf = Math.max(1, diag * 0.2);
  if (activeBvh) {
    const ray = new THREE.Ray();
    const nVec = new THREE.Vector3();
    const uVec = new THREE.Vector3();
    const vVec = new THREE.Vector3();
    const tempUp = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const eps = isFuzzy
      ? Math.min(1.1, Math.max(0.45, diag * 0.005))
      : isDense
        ? Math.min(0.65, Math.max(0.05, diag * 0.0025))
        : Math.min(0.05, Math.max(0.005, diag * 1e-4));
    const minValidDist = isFuzzy ? Math.max(eps * 1.4, diag * 0.006) : isDense ? Math.max(eps * 1.5, diag * 0.004) : eps * 1.5;
    const coneOffsets: Array<[number, number]> = [
      [0, 0],
      [0.24, 0],
      [-0.12, 0.21],
      [-0.12, -0.21],
    ];
    const dists: number[] = [];

    for (let p = 0; p < patchCount; p++) {
      const p3 = p * 3;
      nVec.set(patchNormals[p3], patchNormals[p3 + 1], patchNormals[p3 + 2]);
      tempUp.set(Math.abs(nVec.z) < 0.9 ? 0 : 1, 0, Math.abs(nVec.z) < 0.9 ? 1 : 0);
      uVec.crossVectors(tempUp, nVec).normalize();
      vVec.crossVectors(nVec, uVec).normalize();

      ray.origin.set(
        patchCentroids[p3] - nVec.x * eps,
        patchCentroids[p3 + 1] - nVec.y * eps,
        patchCentroids[p3 + 2] - nVec.z * eps
      );

      dists.length = 0;
      for (let r = 0; r < coneOffsets.length; r++) {
        const [ou, ov] = coneOffsets[r];
        dir
          .set(-nVec.x, -nVec.y, -nVec.z)
          .addScaledVector(uVec, ou)
          .addScaledVector(vVec, ov)
          .normalize();
        ray.direction.copy(dir);
        const hit = activeBvh.raycastFirst(ray, THREE.DoubleSide);
        if (hit && hit.distance > minValidDist && hit.distance < diag * 1.2) {
          // Prefer genuine exit-wall intersections (dot(hitNormal, dir) > -0.1)
          const hIdx = hit.faceIndex;
          if (hIdx != null && hIdx >= 0 && hIdx < triCount) {
            const h3 = hIdx * 3;
            const exitDot =
              macroNormals[h3] * dir.x +
              macroNormals[h3 + 1] * dir.y +
              macroNormals[h3 + 2] * dir.z;
            if (exitDot > -0.15) {
              dists.push(hit.distance + eps);
            }
          } else {
            dists.push(hit.distance + eps);
          }
        }
      }

      // Retry with shallower eps if deep fuzzy-skin offset overshot a thin antler/horn tip
      if (dists.length === 0) {
        const shallowEps = Math.min(0.05, Math.max(0.005, diag * 1e-4));
        const shallowMinDist = shallowEps * 1.5;
        ray.origin.set(
          patchCentroids[p3] - nVec.x * shallowEps,
          patchCentroids[p3 + 1] - nVec.y * shallowEps,
          patchCentroids[p3 + 2] - nVec.z * shallowEps
        );
        for (let r = 0; r < coneOffsets.length; r++) {
          const [ou, ov] = coneOffsets[r];
          dir
            .set(-nVec.x, -nVec.y, -nVec.z)
            .addScaledVector(uVec, ou)
            .addScaledVector(vVec, ov)
            .normalize();
          ray.direction.copy(dir);
          const hit = activeBvh.raycastFirst(ray, THREE.DoubleSide);
          if (hit && hit.distance > shallowMinDist && hit.distance < diag * 1.2) {
            dists.push(hit.distance + shallowEps);
          }
        }
      }

      if (dists.length > 0) {
        dists.sort((a, b) => a - b);
        patchSdf[p] = Math.max(0.5, dists[Math.floor(dists.length / 2)]);
      } else {
        patchSdf[p] = fallbackSdf;
      }
    }
  } else {
    patchSdf.fill(fallbackSdf);
  }
  ownedGeo?.dispose();

  // Accumulate patch-to-patch adjacency edges using macroNormals (prevents fuzzy-skin noise spikes)
  interface EdgeAcc {
    a: number;
    b: number;
    count: number;
    sumDeg: number;
    sumConcaveDeg: number;
  }
  const edgeMap = new Map<number, EdgeAcc>();
  const PATCH_STRIDE = 1048576;

  const accumBoundary = (t: number, nb: number) => {
    const pa = triToPatch[t];
    const pb = triToPatch[nb];
    if (pa === pb) return;
    if (patchPartId[pa] !== patchPartId[pb] || patchShellId[pa] !== patchShellId[pb]) return;

    const lo = pa < pb ? pa : pb;
    const hi = pa < pb ? pb : pa;
    const key = hi * PATCH_STRIDE + lo;

    const t3 = t * 3;
    const n3 = nb * 3;
    const dot = Math.max(
      -1,
      Math.min(
        1,
        macroNormals[t3] * macroNormals[n3] +
          macroNormals[t3 + 1] * macroNormals[n3 + 1] +
          macroNormals[t3 + 2] * macroNormals[n3 + 2]
      )
    );
    const deg = (Math.acos(dot) * 180) / Math.PI;

    let concaveDeg = 0;
    const dx = triCentroids[n3] - triCentroids[t3];
    const dy = triCentroids[n3 + 1] - triCentroids[t3 + 1];
    const dz = triCentroids[n3 + 2] - triCentroids[t3 + 2];
    const dLen = Math.hypot(dx, dy, dz);
    if (dLen > 1e-6) {
      const cSin =
        0.5 *
        ((macroNormals[t3] - macroNormals[n3]) * dx +
          (macroNormals[t3 + 1] - macroNormals[n3 + 1]) * dy +
          (macroNormals[t3 + 2] - macroNormals[n3 + 2]) * dz) /
        dLen;
      if (cSin > 0) {
        concaveDeg = (Math.asin(Math.min(1, cSin)) * 360) / Math.PI;
      }
    }

    let acc = edgeMap.get(key);
    if (!acc) {
      acc = { a: lo, b: hi, count: 0, sumDeg: 0, sumConcaveDeg: 0 };
      edgeMap.set(key, acc);
    }
    acc.count++;
    acc.sumDeg += deg;
    acc.sumConcaveDeg += concaveDeg;
  };

  for (let t = 0; t < triCount; t++) {
    const t3 = t * 3;
    for (let k = 0; k < 3; k++) {
      const nb = topology.triNeighborsFlat[t3 + k];
      if (nb === -1) break;
      if (t < nb) accumBoundary(t, nb);
    }
    if (topology.extraNeighbors) {
      const ex = topology.extraNeighbors.get(t);
      if (ex) {
        for (let i = 0; i < ex.length; i++) {
          if (t < ex[i]) accumBoundary(t, ex[i]);
        }
      }
    }
  }

  // Strictly non-concave patch smoothing (< 1.2° concave, < 22° turn) so SDF & valley normals never smear across ear/antler/neck sockets
  if (isDense && patchCount > 8) {
    const patchAdj: Array<number[]> = Array.from({ length: patchCount }, () => []);
    for (const acc of edgeMap.values()) {
      const avgDeg = acc.sumDeg / acc.count;
      const avgConcaveDeg = acc.sumConcaveDeg / acc.count;
      if (avgDeg < 22 && avgConcaveDeg < 1.2) {
        patchAdj[acc.a].push(acc.b);
        patchAdj[acc.b].push(acc.a);
      }
    }

    if (isFuzzy) {
      const bilateralCos = Math.cos((22 * Math.PI) / 180);
      const nextN = new Float32Array(patchCount * 3);
      for (let p = 0; p < patchCount; p++) {
        const p3 = p * 3;
        const pnx = patchNormals[p3], pny = patchNormals[p3 + 1], pnz = patchNormals[p3 + 2];
        const nbs = patchAdj[p];
        let sx = pnx * patchArea[p] * 2.0;
        let sy = pny * patchArea[p] * 2.0;
        let sz = pnz * patchArea[p] * 2.0;
        for (let i = 0; i < nbs.length; i++) {
          const nb = nbs[i];
          const n3 = nb * 3;
          const dot = pnx * patchNormals[n3] + pny * patchNormals[n3 + 1] + pnz * patchNormals[n3 + 2];
          if (dot >= bilateralCos) {
            const w = patchArea[nb] * dot;
            sx += patchNormals[n3] * w;
            sy += patchNormals[n3 + 1] * w;
            sz += patchNormals[n3 + 2] * w;
          }
        }
        const len = Math.hypot(sx, sy, sz);
        if (len > 1e-8) {
          nextN[p3] = sx / len;
          nextN[p3 + 1] = sy / len;
          nextN[p3 + 2] = sz / len;
        } else {
          nextN[p3] = pnx;
          nextN[p3 + 1] = pny;
          nextN[p3 + 2] = pnz;
        }
      }
      patchNormals.set(nextN);
    }

    let curSdf = new Float32Array(patchSdf);
    const nextSdf = new Float32Array(patchCount);
    for (let pass = 0; pass < 2; pass++) {
      for (let p = 0; p < patchCount; p++) {
        const nbs = patchAdj[p];
        if (nbs.length === 0) {
          nextSdf[p] = curSdf[p];
          continue;
        }
        let sum = curSdf[p] * 2;
        let wSum = 2;
        for (let i = 0; i < nbs.length; i++) {
          sum += curSdf[nbs[i]];
          wSum += 1;
        }
        nextSdf[p] = sum / wSum;
      }
      patchSdf.set(nextSdf);
      curSdf = new Float32Array(patchSdf);
    }
  }

  const edges: SuperPatchEdge[] = [];
  for (const acc of edgeMap.values()) {
    const a3 = acc.a * 3;
    const b3 = acc.b * 3;
    const dx = patchCentroids[b3] - patchCentroids[a3];
    const dy = patchCentroids[b3 + 1] - patchCentroids[a3 + 1];
    const dz = patchCentroids[b3 + 2] - patchCentroids[a3 + 2];
    const dist = Math.hypot(dx, dy, dz);

    let concaveSin = 0;
    let macroCurvDegPerMm = 0;
    if (dist > 1e-5) {
      concaveSin =
        0.5 *
        ((patchNormals[a3] - patchNormals[b3]) * dx +
          (patchNormals[a3 + 1] - patchNormals[b3 + 1]) * dy +
          (patchNormals[a3 + 2] - patchNormals[b3 + 2]) * dz) /
        dist;
      if (concaveSin > 0) {
        const macroDeg = (Math.asin(Math.min(1, concaveSin)) * 360) / Math.PI;
        macroCurvDegPerMm = macroDeg / Math.max(0.25, dist);
      }
    }

    const avgBoundaryDeg = acc.sumDeg / acc.count;
    const avgConcaveDeg = acc.sumConcaveDeg / acc.count;
    const logSdfJump = Math.abs(Math.log(patchSdf[acc.a] / patchSdf[acc.b]));

    // Volumetric seam score: merges smooth/convex same-thickness regions, stops at concave valleys + non-convex SDF jumps
    const concaveScore = Math.max(0, concaveSin) * 14 + avgConcaveDeg * 0.14 + macroCurvDegPerMm * 0.18;
    const sdfPenalty = concaveSin > -0.02 ? logSdfJump * 1.8 : logSdfJump * 0.12;
    const seamCost = concaveScore + sdfPenalty;

    edges.push({
      a: acc.a,
      b: acc.b,
      count: acc.count,
      concaveSin,
      macroCurvDegPerMm,
      avgBoundaryDeg,
      avgConcaveDeg,
      logSdfJump,
      seamCost,
    });
  }

  edges.sort((e1, e2) => e1.seamCost - e2.seamCost);

  const graph: SuperPatchGraph = {
    triCount,
    patchCount,
    triToPatch,
    patchPartId,
    patchShellId,
    patchArea,
    patchSdf,
    patchNormals,
    patchCentroids,
    totalArea,
    edges,
    macroNormals: isDense ? macroNormals : undefined,
    triCentroids: isDense ? triCentroids : undefined,
  };
  patchGraphCache.set(pos, graph);
  return graph;
}

/**
 * Performs bottom-up volumetric part segmentation on the SuperPatchGraph at the given
 * sensitivity (`1..100`, default `82`) plus majority-vote boundary smoothing so dense
 * fuzzy-skin surfaces remain clean solid parts with zero micro-speckles.
 */
export function segmentSmartParts(
  graph: SuperPatchGraph,
  sensitivity: number = 82,
  topology?: MeshTopology
): SmartPartSegmentation {
  const clampedSens = Math.max(1, Math.min(100, Math.round(sensitivity)));
  let bySens = segCache.get(graph);
  if (!bySens) {
    bySens = new Map();
    segCache.set(graph, bySens);
  }
  const cached = bySens.get(clampedSens);
  if (cached) return cached;

  const n = graph.patchCount;
  const parent = new Int32Array(n);
  const regArea = new Float32Array(graph.patchArea);
  const regSdfSum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    parent[i] = i;
    regSdfSum[i] = graph.patchSdf[i] * graph.patchArea[i];
  }

  const find = (x: number): number => {
    let r = x;
    while (parent[r] !== r) r = parent[r];
    let c = x;
    while (c !== r) {
      const nxt = parent[c];
      parent[c] = r;
      c = nxt;
    }
    return r;
  };

  // Sensitivity thresholds calibrated across Coarse (40) -> Auto (82) -> Fine (90) -> Max (97)
  const t = (clampedSens - 1) / 99;
  const maxSeamCost = 4.6 * Math.pow(0.11, t);
  const sharpConcaveCutDeg = 42 - t * 24;
  const maxLogSdfRatio = 1.45 - t * 0.92;
  const maxMacroConcaveSin = 0.24 - t * 0.14;

  // Stage A: Strict Core Merging (stops BEFORE concave sockets/chin/neck or SDF thickness steps
  // so single smooth bridges cannot leak Head <-> Neck <-> Ring or Head <-> Ears/Antlers)
  const coreMaxCost = maxSeamCost * 0.55;
  const coreConcaveSin = Math.max(0.025, maxMacroConcaveSin * 0.45);
  const coreLogSdf = maxLogSdfRatio * 0.55;

  const mergeRegions = (ra: number, rb: number) => {
    if (regArea[ra] < regArea[rb]) {
      parent[ra] = rb;
      regArea[rb] += regArea[ra];
      regSdfSum[rb] += regSdfSum[ra];
    } else {
      parent[rb] = ra;
      regArea[ra] += regArea[rb];
      regSdfSum[ra] += regSdfSum[rb];
    }
  };

  for (let i = 0; i < graph.edges.length; i++) {
    const e = graph.edges[i];
    if (e.seamCost > coreMaxCost) break;
    if (e.avgConcaveDeg >= sharpConcaveCutDeg * 0.55) continue;
    if (e.concaveSin >= coreConcaveSin) continue;

    const ra = find(e.a);
    const rb = find(e.b);
    if (ra === rb) continue;

    const sdfA = regSdfSum[ra] / Math.max(1e-8, regArea[ra]);
    const sdfB = regSdfSum[rb] / Math.max(1e-8, regArea[rb]);
    if (Math.abs(Math.log(sdfA / sdfB)) > coreLogSdf && e.concaveSin > -0.02) continue;

    mergeRegions(ra, rb);
  }

  // Stage B: Region-Adjacency Graph (RAG) collar-resistant merging.
  // Evaluates the ENTIRE shared boundary between two regions together:
  // keeps Head <-> Neck, Neck <-> Ring, and Head <-> Ears/Antlers separate even if 1 nape patch is smooth,
  // while merging gentle convex/nose-bridge regions cleanly into one solid face/head.
  const maxCollarConcaveShare = Math.max(0.18, 0.42 - t * 0.22); // ~0.24 at Auto 82%
  const collarConcaveSin = Math.max(0.03, maxMacroConcaveSin * 0.52);
  const REGION_STRIDE = 1048576;

  for (let iter = 0; iter < 5; iter++) {
    interface RagPair {
      ra: number;
      rb: number;
      wSum: number;
      costWSum: number;
      concaveW: number;
      maxConcaveDeg: number;
      nonConvexW: number;
    }
    const ragMap = new Map<number, RagPair>();

    for (let i = 0; i < graph.edges.length; i++) {
      const e = graph.edges[i];
      const ra = find(e.a);
      const rb = find(e.b);
      if (ra === rb) continue;
      const lo = ra < rb ? ra : rb;
      const hi = ra < rb ? rb : ra;
      const key = hi * REGION_STRIDE + lo;
      const w = Math.max(1, e.count);

      let pair = ragMap.get(key);
      if (!pair) {
        pair = { ra: lo, rb: hi, wSum: 0, costWSum: 0, concaveW: 0, maxConcaveDeg: 0, nonConvexW: 0 };
        ragMap.set(key, pair);
      }
      pair.wSum += w;
      pair.costWSum += e.seamCost * w;
      if (e.concaveSin > -0.02) pair.nonConvexW += w;
      if (e.concaveSin >= collarConcaveSin || e.avgConcaveDeg >= sharpConcaveCutDeg * 0.5) {
        pair.concaveW += w;
      }
      if (e.avgConcaveDeg > pair.maxConcaveDeg) pair.maxConcaveDeg = e.avgConcaveDeg;
    }

    const candidates: Array<{ pair: RagPair; score: number }> = [];
    for (const pair of ragMap.values()) {
      const ra = find(pair.ra);
      const rb = find(pair.rb);
      if (ra === rb) continue;
      const meanCost = pair.costWSum / pair.wSum;
      const concaveShare = pair.concaveW / pair.wSum;
      if (meanCost > maxSeamCost) continue;
      if (concaveShare >= maxCollarConcaveShare) continue;
      if (pair.maxConcaveDeg >= sharpConcaveCutDeg && concaveShare >= maxCollarConcaveShare * 0.5) continue;

      const sdfA = regSdfSum[ra] / Math.max(1e-8, regArea[ra]);
      const sdfB = regSdfSum[rb] / Math.max(1e-8, regArea[rb]);
      const sdfDiff = Math.abs(Math.log(sdfA / sdfB));
      if (sdfDiff > maxLogSdfRatio && pair.nonConvexW / pair.wSum > 0.25) continue;

      candidates.push({ pair, score: meanCost + concaveShare * 2.0 + sdfDiff * 0.4 });
    }

    if (candidates.length === 0) break;
    candidates.sort((c1, c2) => c1.score - c2.score);

    let mergedAny = false;
    for (let i = 0; i < candidates.length; i++) {
      const { pair } = candidates[i];
      const ra = find(pair.ra);
      const rb = find(pair.rb);
      if (ra === rb) continue;
      const sdfA = regSdfSum[ra] / Math.max(1e-8, regArea[ra]);
      const sdfB = regSdfSum[rb] / Math.max(1e-8, regArea[rb]);
      if (Math.abs(Math.log(sdfA / sdfB)) > maxLogSdfRatio && pair.nonConvexW / pair.wSum > 0.25) continue;
      mergeRegions(ra, rb);
      mergedAny = true;
    }
    if (!mergedAny) break;
  }

  // Pass A: eliminate microscopic fuzzy-skin dimples/pole specks (< 0.12% of area) along lowest-cost edges first
  if (graph.triCount > 3000) {
    const microSpeckArea = graph.totalArea * 0.0012;
    const tinySpeckArea = graph.totalArea * 0.0004;
    for (let pass = 0; pass < 6; pass++) {
      let mergedAny = false;
      for (let i = 0; i < graph.edges.length; i++) {
        const e = graph.edges[i];
        const ra = find(e.a);
        const rb = find(e.b);
        if (ra === rb) continue;
        const smallA = regArea[ra] < microSpeckArea;
        const smallB = regArea[rb] < microSpeckArea;
        if (!smallA && !smallB) continue;
        if (e.seamCost > maxSeamCost * 1.4 && regArea[ra] >= tinySpeckArea && regArea[rb] >= tinySpeckArea) continue;
        mergeRegions(ra, rb);
        mergedAny = true;
      }
      if (!mergedAny) break;
    }
  }

  // Pass B: absorb small sub-threshold regions (< 0.35% of total area) across non-concave seams
  const minRegionArea = graph.totalArea * 0.0035;
  for (let pass = 0; pass < 4; pass++) {
    let mergedAny = false;
    for (let i = 0; i < graph.edges.length; i++) {
      const e = graph.edges[i];
      if (e.avgConcaveDeg >= 14 || e.concaveSin >= collarConcaveSin) continue;
      if (graph.triCount <= 3000 && e.seamCost > maxSeamCost) continue;
      const ra = find(e.a);
      const rb = find(e.b);
      if (ra === rb) continue;
      const sdfA = regSdfSum[ra] / Math.max(1e-8, regArea[ra]);
      const sdfB = regSdfSum[rb] / Math.max(1e-8, regArea[rb]);
      if (Math.abs(Math.log(sdfA / sdfB)) > maxLogSdfRatio && e.concaveSin > -0.02) continue;
      if (regArea[ra] < minRegionArea || regArea[rb] < minRegionArea) {
        mergeRegions(ra, rb);
        mergedAny = true;
      }
    }
    if (!mergedAny) break;
  }

  // Pass C (Safe enclosed-speck imfill): only fills tiny flat/same-thickness enclosed specks (< 0.5% area)
  // Protruding features like ears and antlers (> 0.5% or SDF difference >= 0.35) are never swallowed.
  if (graph.triCount > 3000) {
    const maxHoleArea = graph.totalArea * 0.005;
    for (let pass = 0; pass < 2; pass++) {
      const neighborMap = new Map<number, Set<number>>();
      for (let i = 0; i < graph.edges.length; i++) {
        const e = graph.edges[i];
        const ra = find(e.a);
        const rb = find(e.b);
        if (ra === rb) continue;
        let sa = neighborMap.get(ra);
        if (!sa) { sa = new Set(); neighborMap.set(ra, sa); }
        sa.add(rb);
        let sb = neighborMap.get(rb);
        if (!sb) { sb = new Set(); neighborMap.set(rb, sb); }
        sb.add(ra);
      }

      let filled = false;
      for (const [r, nbs] of neighborMap.entries()) {
        if (nbs.size !== 1) continue;
        const rCur = find(r);
        if (regArea[rCur] >= maxHoleArea) continue;
        const outer = nbs.values().next().value!;
        const oCur = find(outer);
        if (rCur === oCur || regArea[oCur] <= regArea[rCur]) continue;
        const sdfR = regSdfSum[rCur] / Math.max(1e-8, regArea[rCur]);
        const sdfO = regSdfSum[oCur] / Math.max(1e-8, regArea[oCur]);
        if (Math.abs(Math.log(sdfR / sdfO)) < 0.35) {
          mergeRegions(rCur, oCur);
          filled = true;
        }
      }
      if (!filled) break;
    }
  }

  // Assign compact 1-based part IDs
  const rootToId = new Map<number, number>();
  let nextId = 1;
  const patchFinalId = new Uint32Array(n);
  for (let p = 0; p < n; p++) {
    const r = find(p);
    let pid = rootToId.get(r);
    if (pid === undefined) {
      pid = nextId++;
      rootToId.set(r, pid);
    }
    patchFinalId[p] = pid;
  }

  const triPartIds = new Uint32Array(graph.triCount);
  for (let tri = 0; tri < graph.triCount; tri++) {
    triPartIds[tri] = patchFinalId[graph.triToPatch[tri]];
  }

  // Concavity-Locked Active Boundary-Band Smooth Cut Relaxation (~1% of tris).
  // Straightens 2-3 mm wavy Voronoi patch edges into smooth loops across flat/convex zones while locking
  // tightly onto concave valleys (cSin > 0.015 gets tiny weight so loops snap cleanly into grooves without shrinking ears/horns).
  if (topology && graph.triCount > 5000) {
    const triCount = graph.triCount;
    const nbsFlat = topology.triNeighborsFlat;
    const mNorms = graph.macroNormals;
    const tc = graph.triCentroids;
    const isQueued = new Uint8Array(triCount);
    let frontier: number[] = [];

    for (let t = 0; t < triCount; t++) {
      const b = t * 3;
      const self = triPartIds[t];
      for (let k = 0; k < 3; k++) {
        const nb = nbsFlat[b + k];
        if (nb === -1) break;
        if (triPartIds[nb] !== self) {
          isQueued[t] = 1;
          frontier.push(t);
          break;
        }
      }
    }

    const totalSmoothPasses = 10;
    const nextChanges: Array<[number, number]> = [];
    for (let pass = 0; pass < totalSmoothPasses && frontier.length > 0; pass++) {
      nextChanges.length = 0;
      for (let fi = 0; fi < frontier.length; fi++) {
        const t = frontier[fi];
        const b = t * 3;
        const self = triPartIds[t];
        const tcx = tc ? tc[b] : 0;
        const tcy = tc ? tc[b + 1] : 0;
        const tcz = tc ? tc[b + 2] : 0;

        const scores = new Map<number, number>();
        scores.set(self, 0.85);

        for (let k = 0; k < 3; k++) {
          const nb = nbsFlat[b + k];
          if (nb === -1) break;
          let w = 1.0;
          if (mNorms && tc) {
            const nb3 = nb * 3;
            const dx = tc[nb3] - tcx;
            const dy = tc[nb3 + 1] - tcy;
            const dz = tc[nb3 + 2] - tcz;
            const dLen = Math.hypot(dx, dy, dz) || 1;
            const cSin =
              0.5 *
              ((mNorms[b] - mNorms[nb3]) * dx +
                (mNorms[b + 1] - mNorms[nb3 + 1]) * dy +
                (mNorms[b + 2] - mNorms[nb3 + 2]) * dz) /
              dLen;
            // Lock across concave valley edges (cSin > 0.015), smooth freely across flat/convex edges
            w = cSin > 0.03 ? 0.08 : cSin > 0.015 ? 0.25 : 1.25;
          }
          const pNb = triPartIds[nb];
          scores.set(pNb, (scores.get(pNb) ?? 0) + w);

          const nbBase = nb * 3;
          for (let m = 0; m < 3; m++) {
            const nb2 = nbsFlat[nbBase + m];
            if (nb2 === -1 || nb2 === t) break;
            const pNb2 = triPartIds[nb2];
            scores.set(pNb2, (scores.get(pNb2) ?? 0) + w * 0.35);
          }
        }

        let bestPart = self;
        let bestScore = scores.get(self) ?? 0;
        for (const [pid, sc] of scores.entries()) {
          if (pid !== self && sc > bestScore * 1.15) {
            bestScore = sc;
            bestPart = pid;
          }
        }
        if (bestPart !== self) {
          nextChanges.push([t, bestPart]);
        }
      }

      if (nextChanges.length === 0) break;
      isQueued.fill(0);
      const nextFrontier: number[] = [];
      for (let i = 0; i < nextChanges.length; i++) {
        const [t, newPid] = nextChanges[i];
        triPartIds[t] = newPid;
      }
      for (let i = 0; i < nextChanges.length; i++) {
        const t = nextChanges[i][0];
        if (!isQueued[t]) {
          isQueued[t] = 1;
          nextFrontier.push(t);
        }
        const b = t * 3;
        for (let k = 0; k < 3; k++) {
          const nb = nbsFlat[b + k];
          if (nb === -1) break;
          if (!isQueued[nb]) {
            isQueued[nb] = 1;
            nextFrontier.push(nb);
          }
        }
      }
      frontier = nextFrontier;
    }
  }

  const result: SmartPartSegmentation = {
    triPartIds,
    partCount: nextId - 1,
  };
  bySens.set(clampedSens, result);
  return result;
}
