import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';
import {
  CursorAreaShape,
  EditableMeshData,
  HeightBand,
  RangeAxis,
  RangeBand,
  SmartFillMode,
  ToolheadId,
} from '../types/studio';
import { ensureModelSlotArrays, MeshTopology } from './meshUtils';
import { getOrBuildSuperPatchGraph, segmentSmartParts } from './smartPartSegmentation';
import { collectBorderedPartTriangles } from './partBoundaryEngine';

const _closest = new THREE.Vector3();
const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _tri = new THREE.Triangle();
const _sphere = new THREE.Sphere();

/**
 * Collects triangle indices within the sphere brush radius and surface-angle falloff.
 * Shared by both live hover preview and actual brush painting.
 */
export function collectBrushTrianglesBVH(
  mesh: EditableMeshData,
  bvh: MeshBVH | null,
  faceNormals: Float32Array,
  hitPoint: THREE.Vector3,
  hitNormal: THREE.Vector3,
  radiusMm: number,
  angleLimitDeg: number,
  allowedMask: Uint8Array | null = null
): number[] {
  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);
  const cosLimit = Math.cos((Math.min(180, Math.max(1, angleLimitDeg)) * Math.PI) / 180);
  const rSq = radiusMm * radiusMm;
  const selected: number[] = [];

  const testTriangle = (triIndex: number) => {
    if (triIndex < 0 || triIndex >= triCount) return;
    if (allowedMask && allowedMask[triIndex] === 0) return;

    const ni = triIndex * 3;
    const dot =
      faceNormals[ni] * hitNormal.x +
      faceNormals[ni + 1] * hitNormal.y +
      faceNormals[ni + 2] * hitNormal.z;

    if (dot < cosLimit) return;

    const pi = triIndex * 9;
    _vA.set(pos[pi], pos[pi + 1], pos[pi + 2]);
    _vB.set(pos[pi + 3], pos[pi + 4], pos[pi + 5]);
    _vC.set(pos[pi + 6], pos[pi + 7], pos[pi + 8]);
    _tri.set(_vA, _vB, _vC);
    _tri.closestPointToPoint(hitPoint, _closest);

    if (_closest.distanceToSquared(hitPoint) <= rSq) {
      selected.push(triIndex);
    }
  };

  if (bvh) {
    _sphere.center.copy(hitPoint);
    _sphere.radius = radiusMm;

    bvh.shapecast({
      intersectsBounds: (box) => _sphere.intersectsBox(box),
      intersectsTriangle: (_triObj, triIndex) => {
        testTriangle(triIndex);
        return false;
      },
    });
  } else {
    for (let t = 0; t < triCount; t++) {
      testTriangle(t);
    }
  }

  return selected;
}

/**
 * Fast BVH-accelerated sphere brush paint onto triangle faces.
 */
export function paintSphereBrushBVH(
  mesh: EditableMeshData,
  bvh: MeshBVH | null,
  faceNormals: Float32Array,
  hitPoint: THREE.Vector3,
  hitNormal: THREE.Vector3,
  radiusMm: number,
  angleLimitDeg: number,
  toolhead: ToolheadId,
  allowedMask: Uint8Array | null = null
): boolean {
  const selected = collectBrushTrianglesBVH(
    mesh,
    bvh,
    faceNormals,
    hitPoint,
    hitNormal,
    radiusMm,
    angleLimitDeg,
    allowedMask
  );
  const { slots, manual } = ensureModelSlotArrays(mesh);
  let changed = false;
  for (let i = 0; i < selected.length; i++) {
    const t = selected[i];
    if (mesh.faceToolheads[t] !== toolhead || slots[t] !== toolhead || manual[t] !== 1) {
      mesh.faceToolheads[t] = toolhead;
      slots[t] = toolhead;
      manual[t] = 1;
      changed = true;
    }
  }
  return changed;
}

/**
 * Applies Precision Edit paint or erase (restoring `originalToolheads[t]` or T0) to a list of triangles.
 * Returns the list of triangle indices whose toolhead changed.
 */
export function applyPrecisionEditTriangles(
  mesh: EditableMeshData,
  triIndices: ArrayLike<number>,
  toolhead: ToolheadId,
  eraseToOriginal: boolean,
  allowedMask: Uint8Array | null = null
): number[] {
  const { slots, manual } = ensureModelSlotArrays(mesh);
  const changedTris: number[] = [];
  const orig = mesh.originalToolheads;
  const triCount = mesh.faceToolheads.length;
  for (let i = 0; i < triIndices.length; i++) {
    const t = triIndices[i];
    if (t < 0 || t >= triCount) continue;
    if (allowedMask && allowedMask[t] === 0) continue;
    const target = eraseToOriginal ? ((orig && t < orig.length ? orig[t] : 0) as ToolheadId) : toolhead;
    const targetManual = eraseToOriginal ? 0 : 1;
    if (
      mesh.faceToolheads[t] !== target ||
      slots[t] !== target ||
      manual[t] !== targetManual
    ) {
      mesh.faceToolheads[t] = target;
      slots[t] = target;
      manual[t] = targetManual;
      changedTris.push(t);
    }
  }
  return changedTris;
}

/**
 * Collects connected triangle indices for Smart Fill:
 * - `'smart'` mode: Minima-Rule segmentation — respects imported `faceParts` + `triShellId` AND
 *   stops at concave creases/valleys (antlers, ears, embossed letters, CAD corners) while
 *   wrapping smoothly around convex parts (`sensitivity` 1..100, default 65).
 * - `'part'` mode: selects the whole imported part (`faceParts`) & connected geometric shell (`triShellId`).
 * - `'angle'` mode: flood-fills connected faces bounded by `angleThresholdDeg` AND imported part boundaries.
 * Shared by both live hover preview and actual Smart Fill painting.
 */
export function collectSmartFillTriangles(
  mesh: EditableMeshData,
  topology: MeshTopology,
  faceNormals: Float32Array,
  startTri: number,
  angleThresholdDeg: number,
  matchExistingColor: boolean = false,
  fillMode: SmartFillMode = 'angle',
  smartSensitivity: number = 82,
  bvh: MeshBVH | null = null,
  partBorders: Uint8Array | null = null,
  cutSegments: Float32Array | null = null,
  allowedMask: Uint8Array | null = null,
  fillEnclosedHoles: boolean = false
): Int32Array {
  const triCount = topology.triCount;
  if (startTri < 0 || startTri >= triCount) return new Int32Array(0);
  if (allowedMask && allowedMask[startTri] === 0) return new Int32Array(0);

  const faceParts = mesh.faceParts && mesh.faceParts.length === triCount ? mesh.faceParts : null;
  const startPart = faceParts ? faceParts[startTri] : 0;
  const startShell = topology.triShellId[startTri];
  const startColor = mesh.faceToolheads[startTri];

  // If user drew custom part borders or smooth linear cut loops, fill strictly inside them
  const hasCutSegs = !!(cutSegments && cutSegments.length >= 6);
  let hasBorders = false;
  if (fillMode === 'smart' && partBorders && partBorders.length === triCount) {
    for (let i = 0; i < triCount; i++) {
      if (partBorders[i] === 1) {
        hasBorders = true;
        break;
      }
    }
  }
  if (fillMode === 'smart' && (hasCutSegs || hasBorders)) {
    const raw = collectBorderedPartTriangles(
      mesh,
      topology,
      hasBorders ? partBorders : null,
      startTri,
      matchExistingColor,
      cutSegments
    );
    if (!allowedMask) return raw;
    const filtered = new Int32Array(raw.length);
    let fc = 0;
    for (let i = 0; i < raw.length; i++) {
      if (allowedMask[raw[i]] !== 0) filtered[fc++] = raw[i];
    }
    return filtered.subarray(0, fc);
  }

  // Volumetric SDF + Concave-Valley Smart Part recognition
  if (fillMode === 'smart') {
    const graph = getOrBuildSuperPatchGraph(mesh, topology, faceNormals, bvh);
    const seg = segmentSmartParts(graph, smartSensitivity, topology);
    const targetSegId = seg.triPartIds[startTri];
    if (!matchExistingColor) {
      const out = new Int32Array(triCount);
      let count = 0;
      const ids = seg.triPartIds;
      for (let t = 0; t < triCount; t++) {
        if (ids[t] === targetSegId && (!allowedMask || allowedMask[t] !== 0)) {
          out[count++] = t;
        }
      }
      return out.subarray(0, count);
    }
    const visited = new Uint8Array(triCount);
    const queue = new Int32Array(triCount);
    let head = 0;
    let tail = 0;
    queue[tail++] = startTri;
    visited[startTri] = 1;
    while (head < tail) {
      const curr = queue[head++];
      const nBase = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = topology.triNeighborsFlat[nBase + k];
        if (nb === -1) break;
        if (
          !visited[nb] &&
          (!allowedMask || allowedMask[nb] !== 0) &&
          seg.triPartIds[nb] === targetSegId &&
          mesh.faceToolheads[nb] === startColor
        ) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
      if (topology.extraNeighbors) {
        const ex = topology.extraNeighbors.get(curr);
        if (ex) {
          for (let i = 0; i < ex.length; i++) {
            const nb = ex[i];
            if (
              !visited[nb] &&
              (!allowedMask || allowedMask[nb] !== 0) &&
              seg.triPartIds[nb] === targetSegId &&
              mesh.faceToolheads[nb] === startColor
            ) {
              visited[nb] = 1;
              queue[tail++] = nb;
            }
          }
        }
      }
    }
    return queue.subarray(0, tail);
  }

  // Whole-shell recognition without color split: fast linear collect of every triangle in this part & shell
  if (fillMode === 'part' && !matchExistingColor) {
    const out = new Int32Array(triCount);
    let count = 0;
    const ts = topology.triShellId;
    if (faceParts) {
      for (let t = 0; t < triCount; t++) {
        if (
          faceParts[t] === startPart &&
          ts[t] === startShell &&
          (!allowedMask || allowedMask[t] !== 0)
        ) {
          out[count++] = t;
        }
      }
    } else {
      for (let t = 0; t < triCount; t++) {
        if (ts[t] === startShell && (!allowedMask || allowedMask[t] !== 0)) {
          out[count++] = t;
        }
      }
    }
    return out.subarray(0, count);
  }

  const ignoreEdgeAngles = fillMode === 'part';
  const cosThreshold = Math.cos((angleThresholdDeg * Math.PI) / 180);

  const visited = new Uint8Array(triCount);
  const queue = new Int32Array(triCount);
  let head = 0;
  let tail = 0;
  queue[tail++] = startTri;
  visited[startTri] = 1;

  while (head < tail) {
    const curr = queue[head++];
    const cni = curr * 3;
    const cnx = faceNormals[cni];
    const cny = faceNormals[cni + 1];
    const cnz = faceNormals[cni + 2];

    const checkNeighbor = (nb: number) => {
      if (visited[nb]) return;
      if (allowedMask && allowedMask[nb] === 0) return;
      if (faceParts && faceParts[nb] !== startPart) return;
      if (topology.triShellId[nb] !== startShell) return;
      if (matchExistingColor && mesh.faceToolheads[nb] !== startColor) return;

      if (!ignoreEdgeAngles) {
        const nni = nb * 3;
        const dot =
          cnx * faceNormals[nni] +
          cny * faceNormals[nni + 1] +
          cnz * faceNormals[nni + 2];
        if (dot < cosThreshold) return;
      }

      visited[nb] = 1;
      queue[tail++] = nb;
    };

    const nBase = curr * 3;
    for (let k = 0; k < 3; k++) {
      const nb = topology.triNeighborsFlat[nBase + k];
      if (nb === -1) break;
      checkNeighbor(nb);
    }
    if (topology.extraNeighbors) {
      const extra = topology.extraNeighbors.get(curr);
      if (extra) {
        for (let i = 0; i < extra.length; i++) {
          checkNeighbor(extra[i]);
        }
      }
    }
  }

  if (fillEnclosedHoles && fillMode === 'angle' && tail > 0) {
    const shellSize = topology.shellSizes[startShell] ?? triCount;
    const remainingInShell = shellSize - tail;
    if (remainingInShell > 0) {
      // Phase 1: Topological Morphological Closing (Dilate R rings -> Erode R rings).
      // Bridges narrow cracks/crevices up to 2*R triangles wide (even when they open at one end
      // to the exterior) while shrinking smooth outer borders back by the exact same R rings (0 net creep).
      const CLOSE_RINGS = 3;
      const dilated = new Uint8Array(visited);
      const addedDuringDilate: number[] = [];
      let dilateFrontier: number[] = [];

      const canIncludeTri = (nb: number) =>
        (!allowedMask || allowedMask[nb] !== 0) &&
        (!faceParts || faceParts[nb] === startPart) &&
        topology.triShellId[nb] === startShell;

      // Seed ring 0 from currently selected boundary triangles
      for (let i = 0; i < tail; i++) {
        const curr = queue[i];
        const nBase = curr * 3;
        let hasUnselectedNb = false;
        for (let k = 0; k < 3; k++) {
          const nb = topology.triNeighborsFlat[nBase + k];
          if (nb === -1) break;
          if (!dilated[nb]) {
            hasUnselectedNb = true;
            break;
          }
        }
        if (!hasUnselectedNb && topology.extraNeighbors) {
          const ex = topology.extraNeighbors.get(curr);
          if (ex) {
            for (let ei = 0; ei < ex.length; ei++) {
              if (!dilated[ex[ei]]) {
                hasUnselectedNb = true;
                break;
              }
            }
          }
        }
        if (hasUnselectedNb) dilateFrontier.push(curr);
      }

      // Dilate outward by CLOSE_RINGS rings
      for (let ring = 0; ring < CLOSE_RINGS && dilateFrontier.length > 0; ring++) {
        const nextFrontier: number[] = [];
        for (let i = 0; i < dilateFrontier.length; i++) {
          const curr = dilateFrontier[i];
          const nBase = curr * 3;
          for (let k = 0; k < 3; k++) {
            const nb = topology.triNeighborsFlat[nBase + k];
            if (nb === -1) break;
            if (!dilated[nb] && canIncludeTri(nb)) {
              dilated[nb] = 1;
              addedDuringDilate.push(nb);
              nextFrontier.push(nb);
            }
          }
          if (topology.extraNeighbors) {
            const ex = topology.extraNeighbors.get(curr);
            if (ex) {
              for (let ei = 0; ei < ex.length; ei++) {
                const nb = ex[ei];
                if (!dilated[nb] && canIncludeTri(nb)) {
                  dilated[nb] = 1;
                  addedDuringDilate.push(nb);
                  nextFrontier.push(nb);
                }
              }
            }
          }
        }
        dilateFrontier = nextFrontier;
      }

      // Erode inward by CLOSE_RINGS rings from the outer boundary of `dilated` (only eroding
      // triangles that were added during dilation — original selected triangles are never removed).
      if (addedDuringDilate.length > 0) {
        let erodeFrontier: number[] = [];
        const erodedMark = new Uint8Array(triCount);

        const isOuterDilated = (tri: number) => {
          const nBase = tri * 3;
          for (let k = 0; k < 3; k++) {
            const nb = topology.triNeighborsFlat[nBase + k];
            if (nb === -1) break;
            if (!dilated[nb]) return true;
          }
          if (topology.extraNeighbors) {
            const ex = topology.extraNeighbors.get(tri);
            if (ex) {
              for (let ei = 0; ei < ex.length; ei++) {
                if (!dilated[ex[ei]]) return true;
              }
            }
          }
          return false;
        };

        for (let i = 0; i < addedDuringDilate.length; i++) {
          const tri = addedDuringDilate[i];
          if (isOuterDilated(tri)) {
            erodedMark[tri] = 1;
            erodeFrontier.push(tri);
          }
        }

        for (let ring = 0; ring < CLOSE_RINGS && erodeFrontier.length > 0; ring++) {
          for (let i = 0; i < erodeFrontier.length; i++) {
            dilated[erodeFrontier[i]] = 0;
          }
          if (ring === CLOSE_RINGS - 1) break;
          const nextErode: number[] = [];
          for (let i = 0; i < erodeFrontier.length; i++) {
            const curr = erodeFrontier[i];
            const nBase = curr * 3;
            for (let k = 0; k < 3; k++) {
              const nb = topology.triNeighborsFlat[nBase + k];
              if (nb === -1) break;
              if (dilated[nb] && !visited[nb] && !erodedMark[nb]) {
                erodedMark[nb] = 1;
                nextErode.push(nb);
              }
            }
            if (topology.extraNeighbors) {
              const ex = topology.extraNeighbors.get(curr);
              if (ex) {
                for (let ei = 0; ei < ex.length; ei++) {
                  const nb = ex[ei];
                  if (dilated[nb] && !visited[nb] && !erodedMark[nb]) {
                    erodedMark[nb] = 1;
                    nextErode.push(nb);
                  }
                }
              }
            }
          }
          erodeFrontier = nextErode;
        }

        // Commit surviving dilated triangles (narrow crevices/cracks that closed shut)
        for (let i = 0; i < addedDuringDilate.length; i++) {
          const tri = addedDuringDilate[i];
          if (dilated[tri] && !visited[tri]) {
            visited[tri] = 1;
            queue[tail++] = tri;
          }
        }
      }

      // Phase 2: Fill any connected unselected pocket completely surrounded by the selected region
      // (including pockets whose narrow neck was just zipped shut in Phase 1).
      const remainingAfterZip = shellSize - tail;
      const maxHoleSize =
        remainingAfterZip > 0
          ? Math.min(
              Math.max(tail * 4, 256),
              Math.floor(remainingAfterZip * 0.45),
              50000
            )
          : 0;
      if (maxHoleSize > 0) {
        // 0 = unvisited, 1 = selected, 2 = known exterior (aborted), 3 = exploring current pocket
        const holeState = new Uint8Array(visited);
        const holeQueue = new Int32Array(maxHoleSize + 1);
        const initialTail = tail;

        const tryFillPocketFromSeed = (seed: number) => {
          if (holeState[seed] !== 0) return;
          if (allowedMask && allowedMask[seed] === 0) return;
          if (faceParts && faceParts[seed] !== startPart) return;
          if (topology.triShellId[seed] !== startShell) return;

          let hHead = 0;
          let hTail = 0;
          holeQueue[hTail++] = seed;
          holeState[seed] = 3;
          let isExterior = false;

          while (hHead < hTail && !isExterior) {
            const c = holeQueue[hHead++];
            const nbBase = c * 3;
            for (let k = 0; k < 3; k++) {
              const nb = topology.triNeighborsFlat[nbBase + k];
              if (nb === -1) break;
              const st = holeState[nb];
              if (st === 1 || st === 3) continue;
              if (
                st === 2 ||
                (allowedMask && allowedMask[nb] === 0) ||
                (faceParts && faceParts[nb] !== startPart) ||
                topology.triShellId[nb] !== startShell
              ) {
                isExterior = true;
                break;
              }
              if (hTail >= maxHoleSize) {
                isExterior = true;
                break;
              }
              holeState[nb] = 3;
              holeQueue[hTail++] = nb;
            }
            if (!isExterior && topology.extraNeighbors) {
              const ex = topology.extraNeighbors.get(c);
              if (ex) {
                for (let ei = 0; ei < ex.length; ei++) {
                  const nb = ex[ei];
                  const st = holeState[nb];
                  if (st === 1 || st === 3) continue;
                  if (
                    st === 2 ||
                    (allowedMask && allowedMask[nb] === 0) ||
                    (faceParts && faceParts[nb] !== startPart) ||
                    topology.triShellId[nb] !== startShell
                  ) {
                    isExterior = true;
                    break;
                  }
                  if (hTail >= maxHoleSize) {
                    isExterior = true;
                    break;
                  }
                  holeState[nb] = 3;
                  holeQueue[hTail++] = nb;
                }
              }
            }
          }

          if (isExterior) {
            for (let i = 0; i < hTail; i++) {
              holeState[holeQueue[i]] = 2;
            }
          } else {
            for (let i = 0; i < hTail; i++) {
              const tri = holeQueue[i];
              holeState[tri] = 1;
              visited[tri] = 1;
              queue[tail++] = tri;
            }
          }
        };

        for (let i = 0; i < initialTail; i++) {
          const curr = queue[i];
          const nBase = curr * 3;
          for (let k = 0; k < 3; k++) {
            const nb = topology.triNeighborsFlat[nBase + k];
            if (nb === -1) break;
            if (holeState[nb] === 0) tryFillPocketFromSeed(nb);
          }
          if (topology.extraNeighbors) {
            const extra = topology.extraNeighbors.get(curr);
            if (extra) {
              for (let ei = 0; ei < extra.length; ei++) {
                const nb = extra[ei];
                if (holeState[nb] === 0) tryFillPocketFromSeed(nb);
              }
            }
          }
        }
      }
    }
  }

  return queue.subarray(0, tail);
}

/**
 * Smart Fill (Bucket Tool): fills volumetric/concave-segmented parts (`'smart'`),
 * whole imported components/shells (`'part'`), or edge-angle regions (`'angle'`).
 */
export function smartFillByAngle(
  mesh: EditableMeshData,
  topology: MeshTopology,
  faceNormals: Float32Array,
  startTri: number,
  angleThresholdDeg: number,
  toolhead: ToolheadId,
  matchExistingColor: boolean = false,
  fillMode: SmartFillMode = 'angle',
  smartSensitivity: number = 82,
  bvh: MeshBVH | null = null,
  partBorders: Uint8Array | null = null,
  cutSegments: Float32Array | null = null,
  allowedMask: Uint8Array | null = null,
  fillEnclosedHoles: boolean = false
): { changed: boolean; paintedCount: number } {
  const region = collectSmartFillTriangles(
    mesh,
    topology,
    faceNormals,
    startTri,
    angleThresholdDeg,
    matchExistingColor,
    fillMode,
    smartSensitivity,
    bvh,
    partBorders,
    cutSegments,
    allowedMask,
    fillEnclosedHoles
  );

  const { slots, manual } = ensureModelSlotArrays(mesh);
  let changed = false;
  for (let i = 0; i < region.length; i++) {
    const t = region[i];
    if (mesh.faceToolheads[t] !== toolhead || slots[t] !== toolhead || manual[t] !== 1) {
      mesh.faceToolheads[t] = toolhead;
      slots[t] = toolhead;
      manual[t] = 1;
      changed = true;
    }
  }

  return { changed, paintedCount: region.length };
}

export interface CursorScreenAreaRegion {
  shape: CursorAreaShape;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  points?: Array<{ x: number; y: number }>;
}

export interface ScreenVisibilityBuffer {
  bufW: number;
  bufH: number;
  scaleX: number;
  scaleY: number;
  viewportWidth: number;
  viewportHeight: number;
  isPerspective: boolean;
  pxWorldFactor: number;
  invWBuf: Float32Array;
  ndcZBuf: Float32Array;
}

/**
 * Rasterizes all visible mesh triangles into a compact screen-space depth buffer
 * so area selection projects strictly onto camera-visible foreground surfaces
 * without bleeding through onto occluded body/back surfaces.
 */
export function buildScreenVisibilityBuffer(
  mesh: EditableMeshData,
  viewProjElements: ArrayLike<number>,
  viewportWidth: number,
  viewportHeight: number,
  hiddenMask: Uint8Array | null = null
): ScreenVisibilityBuffer {
  const scale = Math.min(1, 720 / Math.max(1, viewportWidth, viewportHeight));
  const bufW = Math.max(1, Math.round(viewportWidth * scale));
  const bufH = Math.max(1, Math.round(viewportHeight * scale));
  const scaleX = bufW / Math.max(1, viewportWidth);
  const scaleY = bufH / Math.max(1, viewportHeight);
  const halfBW = bufW * 0.5;
  const halfBH = bufH * 0.5;
  const m = viewProjElements;

  const isPerspective =
    Math.abs(m[3]) > 1e-6 || Math.abs(m[7]) > 1e-6 || Math.abs(m[11]) > 1e-6;
  const pxWorldFactor = Math.max(0.1, Math.hypot(m[1], m[5], m[9]));

  const invWBuf = isPerspective ? new Float32Array(bufW * bufH) : new Float32Array(0);
  const ndcZBuf = isPerspective
    ? new Float32Array(0)
    : new Float32Array(bufW * bufH).fill(2);

  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);

  for (let t = 0; t < triCount; t++) {
    if (hiddenMask && hiddenMask[t] === 1) continue;
    const o = t * 9;
    const ax = pos[o], ay = pos[o + 1], az = pos[o + 2];
    const bx = pos[o + 3], by = pos[o + 4], bz = pos[o + 5];
    const cx = pos[o + 6], cy = pos[o + 7], cz = pos[o + 8];

    const w0 = m[3] * ax + m[7] * ay + m[11] * az + m[15];
    const w1 = m[3] * bx + m[7] * by + m[11] * bz + m[15];
    const w2 = m[3] * cx + m[7] * cy + m[11] * cz + m[15];
    if (isPerspective && (w0 <= 1e-4 || w1 <= 1e-4 || w2 <= 1e-4)) continue;

    const iw0 = Math.abs(w0) > 1e-8 ? 1 / w0 : 1;
    const iw1 = Math.abs(w1) > 1e-8 ? 1 / w1 : 1;
    const iw2 = Math.abs(w2) > 1e-8 ? 1 / w2 : 1;

    const sx0 = ((m[0] * ax + m[4] * ay + m[8] * az + m[12]) * iw0 + 1) * halfBW;
    const sy0 = (1 - (m[1] * ax + m[5] * ay + m[9] * az + m[13]) * iw0) * halfBH;
    const sx1 = ((m[0] * bx + m[4] * by + m[8] * bz + m[12]) * iw1 + 1) * halfBW;
    const sy1 = (1 - (m[1] * bx + m[5] * by + m[9] * bz + m[13]) * iw1) * halfBH;
    const sx2 = ((m[0] * cx + m[4] * cy + m[8] * cz + m[12]) * iw2 + 1) * halfBW;
    const sy2 = (1 - (m[1] * cx + m[5] * cy + m[9] * cz + m[13]) * iw2) * halfBH;

    const minPx = Math.max(0, Math.floor(Math.min(sx0, sx1, sx2)));
    const maxPx = Math.min(bufW - 1, Math.floor(Math.max(sx0, sx1, sx2)));
    const minPy = Math.max(0, Math.floor(Math.min(sy0, sy1, sy2)));
    const maxPy = Math.min(bufH - 1, Math.floor(Math.max(sy0, sy1, sy2)));
    if (maxPx < 0 || minPx >= bufW || maxPy < 0 || minPy >= bufH) continue;

    const z0 = isPerspective ? 0 : (m[2] * ax + m[6] * ay + m[10] * az + m[14]) * iw0;
    const z1 = isPerspective ? 0 : (m[2] * bx + m[6] * by + m[10] * bz + m[14]) * iw1;
    const z2 = isPerspective ? 0 : (m[2] * cx + m[6] * cy + m[10] * cz + m[14]) * iw2;

    // Always splat centroid pixel so sub-pixel triangles still occlude properly
    const csx = (sx0 + sx1 + sx2) / 3;
    const csy = (sy0 + sy1 + sy2) / 3;
    const cpx = Math.floor(csx);
    const cpy = Math.floor(csy);
    if (cpx >= 0 && cpx < bufW && cpy >= 0 && cpy < bufH) {
      const cIdx = cpy * bufW + cpx;
      if (isPerspective) {
        const iwC = (iw0 + iw1 + iw2) / 3;
        if (iwC > invWBuf[cIdx]) invWBuf[cIdx] = iwC;
      } else {
        const zC = (z0 + z1 + z2) / 3;
        if (zC < ndcZBuf[cIdx]) ndcZBuf[cIdx] = zC;
      }
    }

    if (minPx === maxPx && minPy === maxPy) continue;

    const area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
    if (Math.abs(area2) < 1e-6) continue;
    const invArea = 1 / area2;

    for (let py = minPy; py <= maxPy; py++) {
      const pyC = py + 0.5;
      const rowOff = py * bufW;
      for (let px = minPx; px <= maxPx; px++) {
        const pxC = px + 0.5;
        const w0p = ((sx1 - pxC) * (sy2 - pyC) - (sy1 - pyC) * (sx2 - pxC)) * invArea;
        const w1p = ((sx2 - pxC) * (sy0 - pyC) - (sy2 - pyC) * (sx0 - pxC)) * invArea;
        const w2p = 1 - w0p - w1p;
        if (w0p >= -0.02 && w1p >= -0.02 && w2p >= -0.02) {
          const cw0 = w0p > 0 ? w0p : 0;
          const cw1 = w1p > 0 ? w1p : 0;
          const cw2 = w2p > 0 ? w2p : 0;
          const wSum = cw0 + cw1 + cw2;
          const invS = wSum > 1e-8 ? 1 / wSum : 1;
          const idx = rowOff + px;
          if (isPerspective) {
            const iw = (cw0 * iw0 + cw1 * iw1 + cw2 * iw2) * invS;
            if (iw > invWBuf[idx]) invWBuf[idx] = iw;
          } else {
            const z = (cw0 * z0 + cw1 * z1 + cw2 * z2) * invS;
            if (z < ndcZBuf[idx]) ndcZBuf[idx] = z;
          }
        }
      }
    }
  }

  return {
    bufW,
    bufH,
    scaleX,
    scaleY,
    viewportWidth,
    viewportHeight,
    isPerspective,
    pxWorldFactor,
    invWBuf,
    ndcZBuf,
  };
}

function isScreenSampleVisible(
  vis: ScreenVisibilityBuffer,
  pxCss: number,
  pyCss: number,
  triIw: number,
  triZ: number
): boolean {
  const bx = Math.max(0, Math.min(vis.bufW - 1, Math.floor(pxCss * vis.scaleX)));
  const by = Math.max(0, Math.min(vis.bufH - 1, Math.floor(pyCss * vis.scaleY)));
  const idx = by * vis.bufW + bx;
  if (vis.isPerspective) {
    const bufIw = vis.invWBuf[idx];
    if (bufIw <= 0) return true;
    const frontDepth = 1 / bufIw;
    const triDepth = 1 / Math.max(1e-8, triIw);
    const pxWorld = (2 * frontDepth) / (vis.bufH * vis.pxWorldFactor);
    const tol = Math.max(0.45, Math.min(3.0, pxWorld * 3.5));
    return triDepth <= frontDepth + tol;
  }
  const bufZ = vis.ndcZBuf[idx];
  if (bufZ > 1.5) return true;
  return triZ <= bufZ + 0.005;
}

function pointInScreenPoly(
  px: number,
  py: number,
  poly: Array<{ x: number; y: number }>
): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect =
      yi > py !== yj > py &&
      px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Selects visible, direct-faced surface triangles projected inside a cursor-drawn screen area,
 * using camera depth occlusion, facing-angle filtering, and optional contiguous surface isolation
 * from the drag seed triangle.
 */
export function collectAreaTrianglesInScreenRegion(
  mesh: EditableMeshData,
  faceNormals: Float32Array,
  viewProjElements: ArrayLike<number>,
  cameraPos: readonly [number, number, number],
  viewportWidth: number,
  viewportHeight: number,
  region: CursorScreenAreaRegion,
  options: {
    frontFacingOnly?: boolean;
    minFacingCos?: number;
    occludeHidden?: boolean;
    visibilityBuffer?: ScreenVisibilityBuffer | null;
    allowedMask?: Uint8Array | null;
    hiddenMask?: Uint8Array | null;
    seedFaceIndex?: number | null;
    topology?: MeshTopology | null;
    maxSeedNormalAngleDeg?: number;
    expandByAngle?: {
      topology: MeshTopology;
      angleThresholdDeg: number;
      matchExistingColor?: boolean;
    } | null;
  } = {}
): Int32Array {
  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);
  if (triCount === 0 || viewportWidth <= 0 || viewportHeight <= 0) {
    return new Int32Array(0);
  }
  if (region.shape === 'lasso' && (!region.points || region.points.length < 3)) {
    return new Int32Array(0);
  }

  const frontFacingOnly = options.frontFacingOnly ?? true;
  const baseMinFacingCos = options.minFacingCos ?? (frontFacingOnly ? 0.45 : -1);
  const occludeHidden = options.occludeHidden ?? true;
  const allowedMask = options.allowedMask ?? null;
  const hiddenMask = options.hiddenMask ?? null;
  const topology = options.topology ?? null;
  const rawSeed = options.seedFaceIndex ?? null;
  const seedFaceIndex =
    rawSeed !== null && rawSeed >= 0 && rawSeed < triCount ? rawSeed : null;
  const useSeedBfs = seedFaceIndex !== null && topology !== null && topology.triCount === triCount;

  const halfW = viewportWidth * 0.5;
  const halfH = viewportHeight * 0.5;
  const m = viewProjElements;

  const vis = occludeHidden
    ? options.visibilityBuffer ??
      buildScreenVisibilityBuffer(mesh, m, viewportWidth, viewportHeight, hiddenMask)
    : null;
  const isPerspective =
    vis?.isPerspective ??
    (Math.abs(m[3]) > 1e-6 || Math.abs(m[7]) > 1e-6 || Math.abs(m[11]) > 1e-6);

  const minX = region.minX;
  const maxX = region.maxX;
  const minY = region.minY;
  const maxY = region.maxY;
  const camX = cameraPos[0];
  const camY = cameraPos[1];
  const camZ = cameraPos[2];

  let effectiveMinFacingCos = baseMinFacingCos;
  let snx = 0;
  let sny = 0;
  let snz = 1;
  let hasSeedNormal = false;
  const minSeedNormalCos = Math.cos(
    (Math.max(10, Math.min(179, options.maxSeedNormalAngleDeg ?? 80)) * Math.PI) / 180
  );

  if (seedFaceIndex !== null && faceNormals.length >= seedFaceIndex * 3 + 3) {
    hasSeedNormal = true;
    snx = faceNormals[seedFaceIndex * 3];
    sny = faceNormals[seedFaceIndex * 3 + 1];
    snz = faceNormals[seedFaceIndex * 3 + 2];
    const so = seedFaceIndex * 9;
    const smx = (pos[so] + pos[so + 3] + pos[so + 6]) / 3;
    const smy = (pos[so + 1] + pos[so + 4] + pos[so + 7]) / 3;
    const smz = (pos[so + 2] + pos[so + 5] + pos[so + 8]) / 3;
    const sdx = camX - smx;
    const sdy = camY - smy;
    const sdz = camZ - smz;
    const sLen = Math.hypot(sdx, sdy, sdz) || 1;
    const seedCamDot = (snx * sdx + sny * sdy + snz * sdz) / sLen;
    if (frontFacingOnly && seedCamDot > 0) {
      effectiveMinFacingCos = Math.min(baseMinFacingCos, Math.max(0.2, seedCamDot * 0.8));
    }
  }

  const inBox = (x: number, y: number) =>
    x >= minX && x <= maxX && y >= minY && y <= maxY;

  const selected: number[] = [];
  const bridgeMask = useSeedBfs ? new Uint8Array(triCount) : null;
  const directMask = useSeedBfs ? new Uint8Array(triCount) : null;
  const poly = region.points;

  const sampleVisible = (px: number, py: number, iw: number, z: number): boolean => {
    const inside = region.shape === 'box' ? inBox(px, py) : pointInScreenPoly(px, py, poly!);
    if (!inside) return false;
    return vis ? isScreenSampleVisible(vis, px, py, iw, z) : true;
  };

  for (let t = 0; t < triCount; t++) {
    if (hiddenMask && hiddenMask[t] === 1) continue;
    if (allowedMask && allowedMask[t] === 0) continue;
    const o = t * 9;
    const ax = pos[o], ay = pos[o + 1], az = pos[o + 2];
    const bx = pos[o + 3], by = pos[o + 4], bz = pos[o + 5];
    const cx = pos[o + 6], cy = pos[o + 7], cz = pos[o + 8];

    let camDot = 1;
    let seedNormalDot = 1;
    if (faceNormals.length >= t * 3 + 3) {
      const fnx = faceNormals[t * 3];
      const fny = faceNormals[t * 3 + 1];
      const fnz = faceNormals[t * 3 + 2];
      const mx = (ax + bx + cx) / 3;
      const my = (ay + by + cy) / 3;
      const mz = (az + bz + cz) / 3;
      const dx = camX - mx;
      const dy = camY - my;
      const dz = camZ - mz;
      const dLen = Math.hypot(dx, dy, dz) || 1;
      camDot = (fnx * dx + fny * dy + fnz * dz) / dLen;
      if (frontFacingOnly && camDot <= 0) continue;
      if (hasSeedNormal) {
        seedNormalDot = fnx * snx + fny * sny + fnz * snz;
      }
      if (!useSeedBfs) {
        if (camDot < effectiveMinFacingCos) continue;
        if (hasSeedNormal && seedNormalDot < minSeedNormalCos) continue;
      } else {
        // Keep moderately sloped creases (>= ~84 deg) for topological continuity, filter strict direct-facing after BFS
        if (frontFacingOnly && camDot < 0.1) continue;
        if (hasSeedNormal && seedNormalDot < Math.max(-0.1, minSeedNormalCos - 0.18)) continue;
      }
    }

    const w0 = m[3] * ax + m[7] * ay + m[11] * az + m[15];
    const w1 = m[3] * bx + m[7] * by + m[11] * bz + m[15];
    const w2 = m[3] * cx + m[7] * cy + m[11] * cz + m[15];
    if (isPerspective && (w0 <= 1e-4 || w1 <= 1e-4 || w2 <= 1e-4)) continue;

    const iw0 = Math.abs(w0) > 1e-8 ? 1 / w0 : 1;
    const iw1 = Math.abs(w1) > 1e-8 ? 1 / w1 : 1;
    const iw2 = Math.abs(w2) > 1e-8 ? 1 / w2 : 1;

    const sx0 = ((m[0] * ax + m[4] * ay + m[8] * az + m[12]) * iw0 + 1) * halfW;
    const sy0 = (1 - (m[1] * ax + m[5] * ay + m[9] * az + m[13]) * iw0) * halfH;
    const sx1 = ((m[0] * bx + m[4] * by + m[8] * bz + m[12]) * iw1 + 1) * halfW;
    const sy1 = (1 - (m[1] * bx + m[5] * by + m[9] * bz + m[13]) * iw1) * halfH;
    const sx2 = ((m[0] * cx + m[4] * cy + m[8] * cz + m[12]) * iw2 + 1) * halfW;
    const sy2 = (1 - (m[1] * cx + m[5] * cy + m[9] * cz + m[13]) * iw2) * halfH;

    const triMinX = Math.min(sx0, sx1, sx2);
    const triMaxX = Math.max(sx0, sx1, sx2);
    const triMinY = Math.min(sy0, sy1, sy2);
    const triMaxY = Math.max(sy0, sy1, sy2);
    if (triMaxX < minX || triMinX > maxX || triMaxY < minY || triMinY > maxY) {
      continue;
    }

    const z0 = isPerspective ? 0 : (m[2] * ax + m[6] * ay + m[10] * az + m[14]) * iw0;
    const z1 = isPerspective ? 0 : (m[2] * bx + m[6] * by + m[10] * bz + m[14]) * iw1;
    const z2 = isPerspective ? 0 : (m[2] * cx + m[6] * cy + m[10] * cz + m[14]) * iw2;

    const csx = (sx0 + sx1 + sx2) / 3;
    const csy = (sy0 + sy1 + sy2) / 3;
    const iwC = (iw0 + iw1 + iw2) / 3;
    const zC = (z0 + z1 + z2) / 3;

    // Test centroid + inset interior points so occluded triangles never leak via a shared silhouette edge vertex
    let hit =
      sampleVisible(csx, csy, iwC, zC) ||
      sampleVisible(
        0.35 * csx + 0.65 * sx0,
        0.35 * csy + 0.65 * sy0,
        0.35 * iwC + 0.65 * iw0,
        0.35 * zC + 0.65 * z0
      ) ||
      sampleVisible(
        0.35 * csx + 0.65 * sx1,
        0.35 * csy + 0.65 * sy1,
        0.35 * iwC + 0.65 * iw1,
        0.35 * zC + 0.65 * z1
      ) ||
      sampleVisible(
        0.35 * csx + 0.65 * sx2,
        0.35 * csy + 0.65 * sy2,
        0.35 * iwC + 0.65 * iw2,
        0.35 * zC + 0.65 * z2
      );

    // Handle large triangles whose vertices & centroid sit outside a smaller screen box
    if (!hit && (triMaxX - triMinX > 4 || triMaxY - triMinY > 4)) {
      const area2 = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
      if (Math.abs(area2) >= 1e-6) {
        const invArea = 1 / area2;
        const ovMinX = Math.max(minX, triMinX);
        const ovMaxX = Math.min(maxX, triMaxX);
        const ovMinY = Math.max(minY, triMinY);
        const ovMaxY = Math.min(maxY, triMaxY);
        const probes: Array<[number, number]> = [
          [(ovMinX + ovMaxX) * 0.5, (ovMinY + ovMaxY) * 0.5],
          [ovMinX + (ovMaxX - ovMinX) * 0.25, ovMinY + (ovMaxY - ovMinY) * 0.25],
          [ovMinX + (ovMaxX - ovMinX) * 0.75, ovMinY + (ovMaxY - ovMinY) * 0.25],
          [ovMinX + (ovMaxX - ovMinX) * 0.25, ovMinY + (ovMaxY - ovMinY) * 0.75],
          [ovMinX + (ovMaxX - ovMinX) * 0.75, ovMinY + (ovMaxY - ovMinY) * 0.75],
        ];
        for (let k = 0; k < probes.length; k++) {
          const px = probes[k][0];
          const py = probes[k][1];
          const w0p = ((sx1 - px) * (sy2 - py) - (sy1 - py) * (sx2 - px)) * invArea;
          const w1p = ((sx2 - px) * (sy0 - py) - (sy2 - py) * (sx0 - px)) * invArea;
          const w2p = 1 - w0p - w1p;
          if (w0p >= -1e-4 && w1p >= -1e-4 && w2p >= -1e-4) {
            const iwP = w0p * iw0 + w1p * iw1 + w2p * iw2;
            const zP = w0p * z0 + w1p * z1 + w2p * z2;
            if (sampleVisible(px, py, iwP, zP)) {
              hit = true;
              break;
            }
          }
        }
      }
    }

    if (hit) {
      if (useSeedBfs && bridgeMask && directMask) {
        bridgeMask[t] = 1;
        if (
          camDot >= effectiveMinFacingCos &&
          (!hasSeedNormal || seedNormalDot >= minSeedNormalCos)
        ) {
          directMask[t] = 1;
        }
      } else {
        selected.push(t);
      }
    }
  }

  if (useSeedBfs && bridgeMask && directMask && topology && seedFaceIndex !== null) {
    if ((!hiddenMask || hiddenMask[seedFaceIndex] === 0) && (!allowedMask || allowedMask[seedFaceIndex] !== 0)) {
      bridgeMask[seedFaceIndex] = 1;
      const visited = new Uint8Array(triCount);
      const queue = new Int32Array(triCount);
      let qh = 0;
      let qt = 0;
      visited[seedFaceIndex] = 1;
      queue[qt++] = seedFaceIndex;

      while (qh < qt) {
        const curr = queue[qh++];
        if (directMask[curr] === 1) {
          selected.push(curr);
        }
        const nBase = curr * 3;
        for (let k = 0; k < 3; k++) {
          const nb = topology.triNeighborsFlat[nBase + k];
          if (nb === -1) break;
          if (!visited[nb] && bridgeMask[nb] === 1) {
            visited[nb] = 1;
            queue[qt++] = nb;
          }
        }
        if (topology.extraNeighbors) {
          const ex = topology.extraNeighbors.get(curr);
          if (ex) {
            for (let i = 0; i < ex.length; i++) {
              const nb = ex[i];
              if (!visited[nb] && bridgeMask[nb] === 1) {
                visited[nb] = 1;
                queue[qt++] = nb;
              }
            }
          }
        }
      }
    }
  }

  const seedArr = new Int32Array(selected);
  if (options.expandByAngle && seedArr.length > 0) {
    return expandSelectionByAngle(
      mesh,
      options.expandByAngle.topology,
      faceNormals,
      seedArr,
      options.expandByAngle.angleThresholdDeg,
      options.expandByAngle.matchExistingColor ?? false,
      allowedMask
    );
  }
  return seedArr;
}

/**
 * Multi-source By-Angle expansion: grows from `seedTris` across neighbor edges whose
 * dihedral angle is within `angleThresholdDeg`.
 */
export function expandSelectionByAngle(
  mesh: EditableMeshData,
  topology: MeshTopology,
  faceNormals: Float32Array,
  seedTris: ArrayLike<number>,
  angleThresholdDeg: number,
  matchExistingColor: boolean = false,
  allowedMask: Uint8Array | null = null
): Int32Array {
  const triCount = topology.triCount;
  if (triCount === 0 || seedTris.length === 0) return new Int32Array(0);

  const cosThresh = Math.cos((Math.max(1, Math.min(180, angleThresholdDeg)) * Math.PI) / 180);
  const faceParts = mesh.faceParts && mesh.faceParts.length === triCount ? mesh.faceParts : null;
  const visited = new Uint8Array(triCount);
  const queue = new Int32Array(triCount);
  let head = 0;
  let tail = 0;

  for (let i = 0; i < seedTris.length; i++) {
    const t = seedTris[i];
    if (t >= 0 && t < triCount && !visited[t] && (!allowedMask || allowedMask[t] !== 0)) {
      visited[t] = 1;
      queue[tail++] = t;
    }
  }

  const canTraverse = (curr: number, nb: number): boolean => {
    if (visited[nb]) return false;
    if (allowedMask && allowedMask[nb] === 0) return false;
    if (faceParts && faceParts[nb] !== faceParts[curr]) return false;
    if (topology.triShellId[nb] !== topology.triShellId[curr]) return false;
    if (matchExistingColor && mesh.faceToolheads[nb] !== mesh.faceToolheads[curr]) return false;
    const cOff = curr * 3;
    const nOff = nb * 3;
    const dot =
      faceNormals[cOff] * faceNormals[nOff] +
      faceNormals[cOff + 1] * faceNormals[nOff + 1] +
      faceNormals[cOff + 2] * faceNormals[nOff + 2];
    return dot >= cosThresh;
  };

  while (head < tail) {
    const curr = queue[head++];
    const nBase = curr * 3;
    for (let k = 0; k < 3; k++) {
      const nb = topology.triNeighborsFlat[nBase + k];
      if (nb === -1) break;
      if (canTraverse(curr, nb)) {
        visited[nb] = 1;
        queue[tail++] = nb;
      }
    }
    if (topology.extraNeighbors) {
      const ex = topology.extraNeighbors.get(curr);
      if (ex) {
        for (let i = 0; i < ex.length; i++) {
          const nb = ex[i];
          if (canTraverse(curr, nb)) {
            visited[nb] = 1;
            queue[tail++] = nb;
          }
        }
      }
    }
  }

  return queue.subarray(0, tail);
}

/**
 * Paints an explicit list/array of triangle indices with `toolhead`.
 */
export function applyToolheadToTriangles(
  mesh: EditableMeshData,
  triIndices: ArrayLike<number>,
  toolhead: ToolheadId,
  allowedMask: Uint8Array | null = null
): { changed: boolean; paintedCount: number } {
  const { slots, manual } = ensureModelSlotArrays(mesh);
  const triCount = mesh.faceToolheads.length;
  let changed = false;
  let paintedCount = 0;
  for (let i = 0; i < triIndices.length; i++) {
    const t = triIndices[i];
    if (t < 0 || t >= triCount) continue;
    if (allowedMask && allowedMask[t] === 0) continue;
    paintedCount++;
    if (mesh.faceToolheads[t] !== toolhead || slots[t] !== toolhead || manual[t] !== 1) {
      mesh.faceToolheads[t] = toolhead;
      slots[t] = toolhead;
      manual[t] = 1;
      changed = true;
    }
  }
  return { changed, paintedCount };
}

/**
 * Collects triangle indices whose centroids along `axis` lie within `[minVal, maxVal]`.
 * Used for live Range Pick hover/drag preview in the 3D viewport.
 */
export function collectAxisRangeTriangles(
  mesh: EditableMeshData,
  axis: RangeAxis,
  minVal: number,
  maxVal: number,
  allowedMask: Uint8Array | null = null
): number[] {
  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);
  const axisOffset = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
  const lo = Math.min(minVal, maxVal) - 1e-4;
  const hi = Math.max(minVal, maxVal) + 1e-4;
  const selected: number[] = [];

  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    const i = t * 9;
    const avgCoord =
      (pos[i + axisOffset] + pos[i + 3 + axisOffset] + pos[i + 6 + axisOffset]) / 3;
    if (avgCoord >= lo && avgCoord <= hi) {
      selected.push(t);
    }
  }

  return selected;
}

type Pt3 = [number, number, number];

function comparePt3(a: Pt3, b: Pt3): number {
  if (a[0] !== b[0]) return a[0] < b[0] ? -1 : 1;
  if (a[1] !== b[1]) return a[1] < b[1] ? -1 : 1;
  if (a[2] !== b[2]) return a[2] < b[2] ? -1 : 1;
  return 0;
}

/**
 * Computes the exact canonical intersection point of segment (a, b) with axis plane `coord = planeVal`.
 * Ordering endpoints canonically guarantees shared edges between adjacent triangles produce
 * bit-for-bit identical cut vertices (zero T-junctions or hairline gaps).
 */
function cutEdgeCanonicalAtPlane(
  a: Pt3,
  b: Pt3,
  axisIdx: 0 | 1 | 2,
  planeVal: number
): Pt3 {
  let lo = a;
  let hi = b;
  if (a[axisIdx] > b[axisIdx] || (a[axisIdx] === b[axisIdx] && comparePt3(a, b) > 0)) {
    lo = b;
    hi = a;
  }
  const denom = hi[axisIdx] - lo[axisIdx];
  const t = Math.abs(denom) > 1e-12 ? Math.max(0, Math.min(1, (planeVal - lo[axisIdx]) / denom)) : 0.5;
  const res: Pt3 = [
    lo[0] + (hi[0] - lo[0]) * t,
    lo[1] + (hi[1] - lo[1]) * t,
    lo[2] + (hi[2] - lo[2]) * t,
  ];
  res[axisIdx] = planeVal;
  return res;
}

/**
 * Splits a single triangle `[p0, p1, p2]` cleanly at `coord = planeVal` while preserving
 * exact winding order and watertight edge topology.
 */
function splitTriAtAxisPlane(
  p0: Pt3,
  p1: Pt3,
  p2: Pt3,
  axisIdx: 0 | 1 | 2,
  planeVal: number
): Array<[Pt3, Pt3, Pt3]> {
  const EPS = 1e-4;
  const cls = (d: number) => (Math.abs(d) <= EPS ? 0 : d > 0 ? 1 : -1);
  const s0 = cls(p0[axisIdx] - planeVal);
  const s1 = cls(p1[axisIdx] - planeVal);
  const s2 = cls(p2[axisIdx] - planeVal);

  if (s0 >= 0 && s1 >= 0 && s2 >= 0) return [[p0, p1, p2]];
  if (s0 <= 0 && s1 <= 0 && s2 <= 0) return [[p0, p1, p2]];

  const verts: [Pt3, Pt3, Pt3] = [p0, p1, p2];
  const signs: [number, number, number] = [s0, s1, s2];

  // Case A: One vertex sits on the plane (s === 0) and the opposite edge crosses it
  const zeroIdx = signs.indexOf(0);
  if (zeroIdx !== -1) {
    const v0 = verts[zeroIdx];
    const v1 = verts[(zeroIdx + 1) % 3];
    const v2 = verts[(zeroIdx + 2) % 3];
    const m = cutEdgeCanonicalAtPlane(v1, v2, axisIdx, planeVal);
    return [
      [v0, v1, m],
      [v0, m, v2],
    ];
  }

  // Case B: One vertex is alone on one side, two share the opposite side
  const soloIdx = s0 !== s1 && s0 !== s2 ? 0 : s1 !== s0 && s1 !== s2 ? 1 : 2;
  const v0 = verts[soloIdx];
  const v1 = verts[(soloIdx + 1) % 3];
  const v2 = verts[(soloIdx + 2) % 3];
  const i1 = cutEdgeCanonicalAtPlane(v0, v1, axisIdx, planeVal);
  const i2 = cutEdgeCanonicalAtPlane(v0, v2, axisIdx, planeVal);
  return [
    [v0, i1, i2],
    [i1, v1, v2],
    [i1, v2, i2],
  ];
}

/**
 * Slices all straddling triangles cleanly along axis cut planes so range boundaries are razor-straight.
 */
function sliceMeshAtAxisPlanes(
  mesh: EditableMeshData,
  cutPlanes: number[],
  axisIdx: 0 | 1 | 2,
  allowedMask: Uint8Array | null
): { sliced: boolean; nextAllowedMask: Uint8Array | null } {
  if (cutPlanes.length === 0) {
    return { sliced: false, nextAllowedMask: allowedMask };
  }

  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);
  if (triCount === 0) return { sliced: false, nextAllowedMask: allowedMask };

  // Fast pre-check: see if any allowed triangle actually straddles a cut plane
  const EPS = 1e-4;
  let needsSlice = false;
  for (let t = 0; t < triCount; t++) {
    if (allowedMask && allowedMask[t] === 0) continue;
    const i = t * 9;
    const a = pos[i + axisIdx];
    const b = pos[i + 3 + axisIdx];
    const c = pos[i + 6 + axisIdx];
    const tMin = Math.min(a, b, c) + EPS;
    const tMax = Math.max(a, b, c) - EPS;
    for (let p = 0; p < cutPlanes.length; p++) {
      if (cutPlanes[p] > tMin && cutPlanes[p] < tMax) {
        needsSlice = true;
        break;
      }
    }
    if (needsSlice) break;
  }

  if (!needsSlice) {
    return { sliced: false, nextAllowedMask: allowedMask };
  }

  const hasSlots = !!(mesh.triangleSlot && mesh.triangleSlot.length === triCount);
  const hasManual = !!(mesh.triangleManual && mesh.triangleManual.length === triCount);
  const hasOrig = !!(mesh.originalToolheads && mesh.originalToolheads.length === triCount);
  const hasParts = !!(mesh.faceParts && mesh.faceParts.length === triCount);
  const outPos: number[] = [];
  const outTh: number[] = [];
  const outSlots: number[] = [];
  const outManual: number[] = [];
  const outOrig: number[] = [];
  const outParts: number[] = [];
  const outMask: number[] = [];

  for (let t = 0; t < triCount; t++) {
    const i = t * 9;
    const th = mesh.faceToolheads[t] ?? 0;
    const sl = hasSlots ? mesh.triangleSlot![t] : th;
    const man = hasManual ? mesh.triangleManual![t] : 0;
    const oTh = hasOrig ? mesh.originalToolheads![t] : 0;
    const fp = hasParts ? mesh.faceParts![t] : 0;
    const allowed = allowedMask ? allowedMask[t] : 1;

    const p0: Pt3 = [pos[i], pos[i + 1], pos[i + 2]];
    const p1: Pt3 = [pos[i + 3], pos[i + 4], pos[i + 5]];
    const p2: Pt3 = [pos[i + 6], pos[i + 7], pos[i + 8]];

    let polys: Array<[Pt3, Pt3, Pt3]> = [[p0, p1, p2]];
    if (allowed !== 0) {
      for (let p = 0; p < cutPlanes.length; p++) {
        const planeVal = cutPlanes[p];
        const nextPolys: Array<[Pt3, Pt3, Pt3]> = [];
        for (let k = 0; k < polys.length; k++) {
          const tri = polys[k];
          const tMin = Math.min(tri[0][axisIdx], tri[1][axisIdx], tri[2][axisIdx]) + EPS;
          const tMax = Math.max(tri[0][axisIdx], tri[1][axisIdx], tri[2][axisIdx]) - EPS;
          if (planeVal > tMin && planeVal < tMax) {
            const parts = splitTriAtAxisPlane(tri[0], tri[1], tri[2], axisIdx, planeVal);
            for (let m = 0; m < parts.length; m++) nextPolys.push(parts[m]);
          } else {
            nextPolys.push(tri);
          }
        }
        polys = nextPolys;
      }
    }

    for (let k = 0; k < polys.length; k++) {
      const [a, b, c] = polys[k];
      outPos.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
      outTh.push(th);
      if (hasSlots) outSlots.push(sl);
      if (hasManual) outManual.push(man);
      if (hasOrig) outOrig.push(oTh);
      if (hasParts) outParts.push(fp);
      if (allowedMask) outMask.push(allowed);
    }
  }

  mesh.positions = new Float32Array(outPos);
  mesh.faceToolheads = new Uint8Array(outTh);
  if (hasSlots) {
    mesh.triangleSlot =
      mesh.triangleSlot instanceof Int8Array
        ? new Int8Array(outSlots)
        : new Uint8Array(outSlots);
  }
  if (hasManual) mesh.triangleManual = new Uint8Array(outManual);
  if (hasOrig) mesh.originalToolheads = new Uint8Array(outOrig);
  if (hasParts) mesh.faceParts = new Uint32Array(outParts);

  return {
    sliced: true,
    nextAllowedMask: allowedMask ? new Uint8Array(outMask) : null,
  };
}

/**
 * Assigns toolhead colors across X, Y, or Z coordinate intervals (stripes, Hueforge, left/right splits).
 * Automatically slices straddling triangles along band boundary planes so edges are razor-straight and watertight.
 */
export function applyAxisRangePaint(
  mesh: EditableMeshData,
  bands: RangeBand[],
  axis: RangeAxis = 'z',
  allowedMask: Uint8Array | null = null
): boolean {
  if (bands.length === 0) return false;
  const axisOffset = (axis === 'x' ? 0 : axis === 'y' ? 1 : 2) as 0 | 1 | 2;
  const normalizedBands: RangeBand[] = bands.map((b) => ({
    ...b,
    min: Math.min(b.min, b.max),
    max: Math.max(b.min, b.max),
  }));

  // Collect deduplicated boundary planes so crossing triangles split cleanly along every band edge
  const rawPlanes: number[] = [];
  for (let i = 0; i < normalizedBands.length; i++) {
    const b = normalizedBands[i];
    if (Number.isFinite(b.min)) rawPlanes.push(b.min);
    if (Number.isFinite(b.max)) rawPlanes.push(b.max);
  }
  rawPlanes.sort((a, b) => a - b);
  const cutPlanes: number[] = [];
  for (let i = 0; i < rawPlanes.length; i++) {
    if (cutPlanes.length === 0 || Math.abs(rawPlanes[i] - cutPlanes[cutPlanes.length - 1]) > 1e-4) {
      cutPlanes.push(rawPlanes[i]);
    }
  }

  const { sliced, nextAllowedMask } = sliceMeshAtAxisPlanes(mesh, cutPlanes, axisOffset, allowedMask);

  const pos = mesh.positions;
  const triCount = Math.floor(pos.length / 9);
  const sorted = [...normalizedBands]
    .map((band, orderIdx) => ({ band, orderIdx }))
    .sort((a, b) => a.band.min - b.band.min);
  let globalMax = -Infinity;
  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i].band.max > globalMax) globalMax = sorted[i].band.max;
  }
  const { slots, manual } = ensureModelSlotArrays(mesh);
  let changed = sliced;

  for (let t = 0; t < triCount; t++) {
    if (nextAllowedMask && nextAllowedMask[t] === 0) continue;
    const i = t * 9;
    const avgCoord =
      (pos[i + axisOffset] + pos[i + 3 + axisOffset] + pos[i + 6 + axisOffset]) / 3;

    let assigned: ToolheadId | null = null;
    let bestSpan = Infinity;
    let bestOrder = -1;
    for (let b = 0; b < sorted.length; b++) {
      const { band, orderIdx } = sorted[b];
      const isGlobalMax = band.max >= globalMax - 1e-6;
      const inRange =
        avgCoord >= band.min - 1e-4 &&
        (isGlobalMax ? avgCoord <= band.max + 1e-4 : avgCoord < band.max);
      if (!inRange) continue;
      const span = Math.max(0, band.max - band.min);
      // Narrower (more specific picked) band wins over wider band; ties go to later band
      if (span < bestSpan - 1e-5 || (Math.abs(span - bestSpan) <= 1e-5 && orderIdx > bestOrder)) {
        bestSpan = span;
        bestOrder = orderIdx;
        assigned = band.toolhead;
      }
    }
    if (
      assigned !== null &&
      (mesh.faceToolheads[t] !== assigned || slots[t] !== assigned || manual[t] !== 1)
    ) {
      mesh.faceToolheads[t] = assigned;
      slots[t] = assigned;
      manual[t] = 1;
      changed = true;
    }
  }

  return changed;
}

/**
 * Assigns toolhead colors across Z-height intervals (Hueforge / lithophane / striped prints).
 */
export function applyHeightRangePaint(
  mesh: EditableMeshData,
  bands: HeightBand[]
): boolean {
  return applyAxisRangePaint(
    mesh,
    bands.map((b) => ({ id: b.id, min: b.minZ, max: b.maxZ, toolhead: b.toolhead })),
    'z'
  );
}

let nextRangeBandUid = 1;

export function generateDefaultRangeBands(
  minVal: number,
  maxVal: number,
  bandCount: number = 4
): RangeBand[] {
  const safeMax = maxVal > minVal + 0.1 ? maxVal : minVal + 20;
  const step = (safeMax - minVal) / bandCount;
  const bands: RangeBand[] = [];
  for (let i = 0; i < bandCount; i++) {
    bands.push({
      id: `band-${i}-${nextRangeBandUid++}`,
      min: Number((minVal + i * step).toFixed(2)),
      max: Number((minVal + (i + 1) * step).toFixed(2)),
      toolhead: (i % 4) as ToolheadId,
    });
  }
  return bands;
}

export function generateDefaultHeightBands(
  minZ: number,
  maxZ: number,
  bandCount: number = 4
): HeightBand[] {
  return generateDefaultRangeBands(minZ, maxZ, bandCount).map((b) => ({
    id: b.id,
    minZ: b.min,
    maxZ: b.max,
    toolhead: b.toolhead,
  }));
}
