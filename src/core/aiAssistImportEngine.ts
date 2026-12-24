import * as THREE from 'three';
import {
  AI_ASSIST_RESOLUTION,
  AI_ASSIST_VIEWS,
  AiAssistCapturedView,
  AiAssistViewName,
  computeAiAssistViewCamera,
} from './aiAssistEngine';
import {
  analyzeTopology,
  computePerTriangleNormals,
  getTriangleCount,
} from './meshUtils';
import { parseHexBytes } from './texturePaintEngine';
import { EditableMeshData } from '../types/studio';

export type PaletteRgb = [number, number, number];

/**
 * Snaps an RGB triplet to exact integer bytes [0..255] before any palette matching or fill runs.
 */
export function snapRgbByteTriplet(rgb: readonly [number, number, number]): PaletteRgb {
  return [
    Math.max(0, Math.min(255, Math.round(rgb[0]))),
    Math.max(0, Math.min(255, Math.round(rgb[1]))),
    Math.max(0, Math.min(255, Math.round(rgb[2]))),
  ];
}

/**
 * Builds a fixed array of exact integer RGB palette entries from cluster hex/RGB definitions.
 */
export function buildSnappedPalette(
  entries: ReadonlyArray<string | readonly [number, number, number]>
): PaletteRgb[] {
  return entries.map((e) =>
    typeof e === 'string' ? snapRgbByteTriplet(parseHexBytes(e)) : snapRgbByteTriplet(e)
  );
}

export const BACKGROUND_MAX_CHANNEL_DIST = 6;
export const BACKGROUND_R = 240;
export const BACKGROUND_G = 240;
export const BACKGROUND_B = 240;

/**
 * Samples the four 8x8 corner regions of an RGBA image and returns the per-channel
 * median RGB triplet as the detected background colour.
 */
export function detectBackgroundRgb(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): PaletteRgb {
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return [BACKGROUND_R, BACKGROUND_G, BACKGROUND_B];
  }
  const cw = Math.min(8, Math.max(1, Math.floor(width / 16)));
  const ch = Math.min(8, Math.max(1, Math.floor(height / 16)));
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];

  const sampleRegion = (xStart: number, xEnd: number, yStart: number, yEnd: number) => {
    for (let y = yStart; y < yEnd; y++) {
      const row = y * width;
      for (let x = xStart; x < xEnd; x++) {
        const o = (row + x) * 4;
        rs.push(rgba[o]);
        gs.push(rgba[o + 1]);
        bs.push(rgba[o + 2]);
      }
    }
  };

  sampleRegion(0, cw, 0, ch);
  sampleRegion(Math.max(0, width - cw), width, 0, ch);
  sampleRegion(0, cw, Math.max(0, height - ch), height);
  sampleRegion(Math.max(0, width - cw), width, Math.max(0, height - ch), height);

  if (rs.length === 0) {
    return [BACKGROUND_R, BACKGROUND_G, BACKGROUND_B];
  }

  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  const mid = rs.length >> 1;
  const medianOf = (arr: number[]) =>
    arr.length & 1 ? arr[mid] : Math.round((arr[mid - 1] + arr[mid]) * 0.5);

  return [medianOf(rs), medianOf(gs), medianOf(bs)];
}

/**
 * Returns true iff the pixel matches the detected background colour within
 * max-channel distance <= 6. Never rejects bright, pale or low-contrast model colours.
 */
export function isBackgroundRgb(
  r: number,
  g: number,
  b: number,
  backgroundRgb: readonly [number, number, number] = [BACKGROUND_R, BACKGROUND_G, BACKGROUND_B]
): boolean {
  return (
    Math.max(
      Math.abs(r - backgroundRgb[0]),
      Math.abs(g - backgroundRgb[1]),
      Math.abs(b - backgroundRgb[2])
    ) <= BACKGROUND_MAX_CHANNEL_DIST
  );
}

/**
 * Computes the smallest max-channel distance between any two distinct entries in `palette`.
 * Returns 255 if fewer than 2 entries exist.
 */
export function computePaletteMinDist(
  palette: readonly (readonly [number, number, number])[]
): number {
  if (palette.length < 2) return 255;
  let minDist = Infinity;
  for (let i = 0; i < palette.length; i++) {
    const pi = palette[i];
    for (let j = i + 1; j < palette.length; j++) {
      const pj = palette[j];
      const d = Math.max(
        Math.abs(pi[0] - pj[0]),
        Math.abs(pi[1] - pj[1]),
        Math.abs(pi[2] - pj[2])
      );
      if (d < minDist) minDist = d;
    }
  }
  return Number.isFinite(minDist) ? minDist : 255;
}

/**
 * Derived snap radius = minDist / 2 so no two palette entries ever collapse into one.
 */
export function computeDerivedSnapRadius(
  palette: readonly (readonly [number, number, number])[]
): number {
  return computePaletteMinDist(palette) / 2;
}

/**
 * Snaps an arbitrary RGB triplet to the nearest palette entry using max-channel distance.
 * Always returns the index of the nearest entry (never an "unknown colour" outcome).
 */
export function snapToPalette(
  rgb: readonly [number, number, number],
  palette: readonly (readonly [number, number, number])[]
): number {
  if (palette.length === 0) return 0;
  const r = rgb[0];
  const g = rgb[1];
  const b = rgb[2];
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < palette.length; i++) {
    const p = palette[i];
    const dist = Math.max(Math.abs(r - p[0]), Math.abs(g - p[1]), Math.abs(b - p[2]));
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Asserts that every non-manual slot in `slots` is a valid palette index AND every palette
 * entry has at least one assigned triangle. Logs warnings naming any offending values.
 */
export function assertSlotsInPalette(
  slots: ArrayLike<number>,
  validPaletteIndices: readonly number[],
  manualMarks?: ReadonlyMap<number, number> | Uint8Array | null
): number[] {
  const allowed = new Set<number>(validPaletteIndices);
  const invalidValues = new Set<number>();
  const triCounts = new Map<number, number>();
  for (const idx of allowed) {
    triCounts.set(idx, 0);
  }
  const isManualMap = manualMarks instanceof Map;
  const manualArr = !isManualMap && manualMarks ? (manualMarks as Uint8Array) : null;

  for (let t = 0; t < slots.length; t++) {
    if (isManualMap && manualMarks.has(t)) continue;
    if (manualArr && manualArr[t] === 1) continue;
    const s = slots[t];
    if (!allowed.has(s)) {
      invalidValues.add(s);
    } else {
      triCounts.set(s, (triCounts.get(s) ?? 0) + 1);
    }
  }

  const out = Array.from(invalidValues).sort((a, b) => a - b);
  if (out.length > 0) {
    console.warn(
      `[AI Assist Fill] Assignment buffer contains slot index/indices outside palette [${Array.from(allowed).join(', ')}]: ${out.join(', ')}`
    );
  }
  if (slots.length > 0 && allowed.size > 0) {
    const emptyEntries = Array.from(triCounts.entries())
      .filter(([, cnt]) => cnt === 0)
      .map(([idx]) => idx);
    if (emptyEntries.length > 0) {
      console.warn(
        `[AI Assist Fill] Palette entry/entries have 0 triangles after fill: ${emptyEntries.map((i) => `slot${i}`).join(', ')}`
      );
    }
  }
  return out;
}

/**
 * Logs per-view, per-slot pixel sample counts in the format:
 * `[samples view=front] slot0 120441 slot1 22031 slot2 8102 slot3 640`
 */
export function logViewSlotSamples(
  viewInputs: readonly BackProjectViewInput[],
  triSlots: ArrayLike<number>,
  slotCount: number
): void {
  if (slotCount <= 0 || viewInputs.length === 0) return;
  for (let v = 0; v < viewInputs.length; v++) {
    const inp = viewInputs[v];
    const counts = new Uint32Array(slotCount);
    const { idBuffer, rgba, width, height, viewName, rowId } = inp;
    const len = width * height;
    if (idBuffer.length === len && rgba.length >= len * 4) {
      const bg = detectBackgroundRgb(rgba, width, height);
      for (let p = 0; p < len; p++) {
        const id = idBuffer[p];
        if (id === 0 || id > triSlots.length) continue;
        const po = p * 4;
        if (isBackgroundRgb(rgba[po], rgba[po + 1], rgba[po + 2], bg)) continue;
        const s = triSlots[id - 1];
        if (s >= 0 && s < slotCount) {
          counts[s]++;
        }
      }
    }
    const label = (viewName ?? rowId ?? `view${v}`).toLowerCase();
    const slotParts = Array.from(counts, (cnt, idx) => `slot${idx} ${cnt}`).join(' ');
    console.log(`[samples view=${label}] ${slotParts}`);
  }
}

function findNearestSeedTrisBy3D(
  positions: Float32Array,
  triCount: number,
  seedList: readonly number[],
  needsAssign: (t: number) => boolean,
  onAssign: (t: number, bestSeedIdx: number) => void
): void {
  const sLen = seedList.length;
  if (sLen === 0) return;
  const scx = new Float32Array(sLen);
  const scy = new Float32Array(sLen);
  const scz = new Float32Array(sLen);
  for (let i = 0; i < sLen; i++) {
    const o = seedList[i] * 9;
    scx[i] = (positions[o] + positions[o + 3] + positions[o + 6]) / 3;
    scy[i] = (positions[o + 1] + positions[o + 4] + positions[o + 7]) / 3;
    scz[i] = (positions[o + 2] + positions[o + 5] + positions[o + 8]) / 3;
  }
  const stride = sLen > 4000 ? Math.ceil(sLen / 2000) : 1;
  for (let t = 0; t < triCount; t++) {
    if (!needsAssign(t)) continue;
    const o = t * 9;
    const cx = (positions[o] + positions[o + 3] + positions[o + 6]) / 3;
    const cy = (positions[o + 1] + positions[o + 4] + positions[o + 7]) / 3;
    const cz = (positions[o + 2] + positions[o + 5] + positions[o + 8]) / 3;
    let bestSeedIdx = seedList[0];
    let bestD2 = Infinity;
    for (let i = 0; i < sLen; i += stride) {
      const dx = cx - scx[i];
      const dy = cy - scy[i];
      const dz = cz - scz[i];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestSeedIdx = seedList[i];
      }
    }
    onAssign(t, bestSeedIdx);
  }
}

export interface MultiSourceSlotBfsOptions {
  positions: Float32Array;
  faceParts?: Uint32Array | null;
  /** Target slot buffer mutated in-place (seeded triangles must already hold their valid slot index). */
  slots: Int8Array | Uint8Array | Int16Array;
  /** Optional single-writer callback `setSlot(triIdx, slotIdx)` invoked on every slot write. */
  setSlot?: (triIdx: number, slotIdx: number) => void;
  /** 1 = seeded triangle from direct import samples, 0 = unassigned triangle to fill. */
  seededMask: Uint8Array;
  /** Optional per-triangle accepted sample counts used as secondary tie-breaker after graph distance. */
  sampleCounts?: Uint32Array | null;
  /** Optional manual marks that computed BFS fill must never overwrite. */
  manualMarks?: ReadonlyMap<number, number> | Uint8Array | null;
  /** Optional valid slot indices asserted after fill. */
  validPaletteIndices?: readonly number[] | null;
}

/**
 * Multi-source BFS / distance-transform fill over the mesh triangle adjacency graph.
 * Propagates ONLY slot indices from seeded triangles to unassigned triangles:
 * - Primary key: smaller graph distance
 * - Tie-breaker: higher sample count at the originating seed
 * Disconnected unseeded shells fall back to the nearest seeded triangle in 3D so all valid triangles carry a palette slot.
 */
export function fillSlotsMultiSourceBFS(opts: MultiSourceSlotBfsOptions): {
  seededCount: number;
  filledCount: number;
  stillUnassignedCount: number;
  invalidValues: number[];
} {
  const triCount = Math.floor(opts.positions.length / 9);
  if (triCount === 0) {
    return { seededCount: 0, filledCount: 0, stillUnassignedCount: 0, invalidValues: [] };
  }

  const writeSlot = (triIdx: number, slotIdx: number) => {
    if (opts.setSlot) {
      opts.setSlot(triIdx, slotIdx);
    } else {
      opts.slots[triIdx] = slotIdx;
    }
  };

  const topo = analyzeTopology(opts.positions);
  const hasParts = Boolean(opts.faceParts && opts.faceParts.length === triCount);
  const isManualMap = opts.manualMarks instanceof Map;
  const manualArr = !isManualMap && opts.manualMarks ? (opts.manualMarks as Uint8Array) : null;
  const isManual = (t: number): boolean => {
    if (isManualMap) return (opts.manualMarks as ReadonlyMap<number, number>).has(t);
    return Boolean(manualArr && manualArr[t] === 1);
  };

  const segId = new Int32Array(triCount);
  const segHasSeed = new Set<number>();
  for (let t = 0; t < triCount; t++) {
    const s = hasParts ? opts.faceParts![t] : topo.triShellId[t];
    segId[t] = s;
    if (opts.seededMask[t] === 1 && !isManual(t) && opts.slots[t] >= 0) {
      segHasSeed.add(s);
    }
  }

  const dist = new Int32Array(triCount).fill(-1);
  const bestSamples = new Uint32Array(triCount);
  const queue = new Int32Array(triCount);
  let qHead = 0;
  let qTail = 0;
  let seededCount = 0;

  for (let t = 0; t < triCount; t++) {
    if (isManual(t)) continue;
    if (opts.seededMask[t] === 1 && opts.slots[t] >= 0) {
      dist[t] = 0;
      bestSamples[t] = opts.sampleCounts ? opts.sampleCounts[t] : 1;
      queue[qTail++] = t;
      seededCount++;
    } else {
      opts.slots[t] = -1;
    }
  }

  const runBfs = (allowCrossSegment: boolean) => {
    while (qHead < qTail) {
      const curr = queue[qHead++];
      const cSeg = segId[curr];
      const nextDist = dist[curr] + 1;
      const currSlot = opts.slots[curr];
      const currSamples = bestSamples[curr];

      const tryNeighbor = (nb: number) => {
        if (nb < 0 || nb >= triCount || isManual(nb)) return;
        const nSeg = segId[nb];
        if (nSeg !== cSeg) {
          if (!allowCrossSegment || segHasSeed.has(nSeg)) return;
        }
        const prevDist = dist[nb];
        if (prevDist === -1) {
          dist[nb] = nextDist;
          bestSamples[nb] = currSamples;
          writeSlot(nb, currSlot);
          queue[qTail++] = nb;
        } else if (nextDist === prevDist && currSamples > bestSamples[nb]) {
          bestSamples[nb] = currSamples;
          writeSlot(nb, currSlot);
        }
      };

      const nBase = curr * 3;
      for (let k = 0; k < 3; k++) {
        const nb = topo.triNeighborsFlat[nBase + k];
        if (nb === -1) break;
        tryNeighbor(nb);
      }
      if (topo.extraNeighbors) {
        const ex = topo.extraNeighbors.get(curr);
        if (ex) {
          for (let i = 0; i < ex.length; i++) {
            tryNeighbor(ex[i]);
          }
        }
      }
    }
  };

  // Pass 1: Propagate within segments that contain seeded triangles
  runBfs(false);

  // Pass 2: Any segment with zero seeds adopts from nearest neighboring seeded segment
  let hasEmptySegment = false;
  for (let t = 0; t < triCount; t++) {
    if (!isManual(t) && dist[t] === -1 && !segHasSeed.has(segId[t])) {
      hasEmptySegment = true;
      break;
    }
  }
  if (hasEmptySegment) {
    qHead = 0;
    qTail = 0;
    for (let t = 0; t < triCount; t++) {
      if (!isManual(t) && dist[t] === 0) {
        queue[qTail++] = t;
      }
    }
    runBfs(true);
  }

  // Pass 3: Any detached shell unreachable via edges adopts nearest seeded triangle in 3D
  const seedList: number[] = [];
  let hasRemaining = false;
  for (let t = 0; t < triCount; t++) {
    if (isManual(t)) continue;
    if (dist[t] === 0 && opts.slots[t] >= 0) seedList.push(t);
    else if (dist[t] === -1 || opts.slots[t] < 0) hasRemaining = true;
  }
  if (hasRemaining && seedList.length > 0) {
    findNearestSeedTrisBy3D(
      opts.positions,
      triCount,
      seedList,
      (t) => !isManual(t) && (dist[t] === -1 || opts.slots[t] < 0),
      (t, bestSeedIdx) => {
        dist[t] = 1;
        writeSlot(t, opts.slots[bestSeedIdx]);
      }
    );
  }

  let filledCount = 0;
  let stillUnassignedCount = 0;
  const usedSlots = new Set<number>();
  let checkedTris = 0;
  for (let t = 0; t < triCount; t++) {
    if (isManual(t)) continue;
    checkedTris++;
    if (opts.slots[t] >= 0) {
      usedSlots.add(opts.slots[t]);
    }
    if (dist[t] > 0 && opts.slots[t] >= 0) {
      filledCount++;
    } else if (dist[t] === -1 || opts.slots[t] < 0) {
      stillUnassignedCount++;
    }
  }

  let invalidValues: number[] = [];
  if (opts.validPaletteIndices && opts.validPaletteIndices.length > 0) {
    invalidValues = assertSlotsInPalette(
      opts.slots,
      opts.validPaletteIndices,
      opts.manualMarks
    );
    const denom = Math.max(1, checkedTris);
    const seededPct = (seededCount / denom) * 100;
    const filledPct = (filledCount / denom) * 100;
    console.log(
      `[fill] seeded ${seededPct.toFixed(1)}% filled ${filledPct.toFixed(1)}% slots used ${usedSlots.size}/${opts.validPaletteIndices.length}`
    );
  }

  return { seededCount, filledCount, stillUnassignedCount, invalidValues };
}

export const ASPECT_RATIO_TOLERANCE = 0.01;
export const REGISTRATION_IOU_THRESHOLD = 0.95;
export const BACKGROUND_RGB_TOLERANCE = 12; // sum(|R-240|, |G-240|, |B-240|)
export const COLOR_BLEND_RANGE_MAX = 25;
export const COLOR_BLEND_NEIGHBOR_DIFF_MAX = 25;
export const CROSS_VIEW_SHADOW_DELTA_L_MAX = 10;
export const OUTLIER_RGB_DISTANCE_MAX = 40;
export const MIN_SHADING_FACTOR = 0.45;
export const SHADING_DIVISOR_FLOOR = 0.2;
export const NEIGHBOR_BRIGHT_OUTLIER_DELTA_L = 12;
export const SMOOTH_PASS_COUNT = 0;

const L1_LEN = Math.hypot(0.55, -0.45, 0.72);
const LIGHT_L1 = [0.55 / L1_LEN, -0.45 / L1_LEN, 0.72 / L1_LEN] as const;
const L2_LEN = Math.hypot(-0.65, 0.55, 0.35);
const LIGHT_L2 = [-0.65 / L2_LEN, 0.55 / L2_LEN, 0.35 / L2_LEN] as const;
const L3_LEN = Math.hypot(0.0, 0.25, -0.95);
const LIGHT_L3 = [0.0, 0.25 / L3_LEN, -0.95 / L3_LEN] as const;

/**
 * Computes the linear RGB shading factor applied by multiMaterialShader.ts (three-point CAD lights + hemisphere ambient).
 */
export function computeCaptureShadingRgb(
  nx: number,
  ny: number,
  nz: number
): { r: number; g: number; b: number; scalar: number } {
  const nLen = Math.hypot(nx, ny, nz);
  const ux = nLen > 1e-8 ? nx / nLen : 0;
  const uy = nLen > 1e-8 ? ny / nLen : 0;
  const uz = nLen > 1e-8 ? nz / nLen : 1;

  const diff1 = Math.max(0, ux * LIGHT_L1[0] + uy * LIGHT_L1[1] + uz * LIGHT_L1[2]);
  const diff2 = Math.max(0, ux * LIGHT_L2[0] + uy * LIGHT_L2[1] + uz * LIGHT_L2[2]);
  const diff3 = Math.max(0, ux * LIGHT_L3[0] + uy * LIGHT_L3[1] + uz * LIGHT_L3[2]);
  const diffuse = diff1 * 0.62 + diff2 * 0.22 + diff3 * 0.10;

  const hemi = 0.5 + 0.5 * uz;
  const ambR = 0.18 + (0.36 - 0.18) * hemi;
  const ambG = 0.20 + (0.39 - 0.20) * hemi;
  const ambB = 0.24 + (0.44 - 0.24) * hemi;

  const r = ambR + diffuse;
  const g = ambG + diffuse;
  const b = ambB + diffuse;
  const scalar = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return { r, g, b, scalar };
}

function srgbByteToLinear(c255: number): number {
  const s = Math.max(0, Math.min(1, c255 / 255));
  return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
}

export interface ResampleResult {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  scaleFactor: number;
  method: 'exact' | 'area-average' | 'bicubic';
}

export interface RegistrationResult {
  iou: number;
  flagged: boolean;
  intersectionPixels: number;
  unionPixels: number;
  importedForegroundPixels: number;
  idForegroundPixels: number;
  differenceRgba: Uint8ClampedArray;
}

export type ImportedViewStatus =
  | 'ok'
  | 'rejected_aspect'
  | 'low_iou'
  | 'needs_recapture'
  | 'unassigned';

export interface AiAssistImportedView {
  id: string;
  fileName: string;
  originalUrl: string;
  srcWidth: number;
  srcHeight: number;
  assignedView: AiAssistViewName | null;
  status: ImportedViewStatus;
  errorMessage?: string;
  scaleFactor?: number;
  resampledRgba?: Uint8ClampedArray;
  resampledUrl?: string;
  differenceUrl?: string;
  iou?: number;
  acceptedAnyway?: boolean;
  previewMode: 'original' | 'imported' | 'difference';
}

export interface BackProjectViewAssignedCount {
  rowId?: string;
  viewLabel: string;
  count: number;
}

export interface BackProjectViewDiagnostics {
  rowId?: string;
  readPixels: number;
  skippedBackground: number;
  skippedSilhouetteEdge: number;
  skippedColorBlend: number;
  acceptedPixels: number;
  zeroAcceptedReason?: string;
}

export interface AiAssistTriangleProjectionData {
  totalTriangles: number;
  sampleCounts: Uint32Array;
  /** RGB [0..255] per triangle (length = totalTriangles * 3) from single-view 3x3 OKLab median */
  rawColors: Float32Array;
  /** Binary flag (1 = assigned by single winning view, 0 = unassigned) */
  rawAssigned: Uint8Array;
  /** Winning view index into `viewLabels` for direct samples (-1 if unassigned). */
  rawSourceViewIdx?: Int16Array;
  /** Prepared view labels ordered identically to indices stored in `rawSourceViewIdx`. */
  viewLabels?: string[];
  /** Binary flag (always 0 in single-view path, kept for UI/API shape) */
  lowConfidenceMask: Uint8Array;
  /** RGB [0..255] per triangle (identical to rawColors for assigned triangles; no neighbour copy) */
  filledColors: Float32Array;
  /** 0 = unassigned, 1 = assigned by winning view */
  triStatus: Uint8Array;
  assignedCount: number;
  preFillUnassignedCount: number;
  filledCount: number;
  stillUnassignedCount: number;
  shadowRejectedCount: number;
  lowConfidenceCount: number;
  assignedPercent: number;
  preFillUnassignedPercent: number;
  filledPercent: number;
  stillUnassignedPercent: number;
  /** Unassigned triangle area share (% of total mesh area). */
  unassignedAreaPercent: number;
  /** Number of triangles won/assigned to each imported view. */
  perViewAssignedCounts: BackProjectViewAssignedCount[];
  /** Triangles filled per weighted-propagation pass. */
  perPassFilledCounts?: number[];
  /** Number of filled triangles whose winning neighbour had dot(n_t, n_n) < 0.5. */
  filledLowDotCount?: number;
  totalAcceptedPixels: number;
  viewDiagnostics: BackProjectViewDiagnostics[];
  viewDiagnosticsByRowId: Record<string, BackProjectViewDiagnostics>;
}

/**
 * Matches a recolored image filename to a view by its suffix (_left, _right, _front, _back, _top),
 * supporting optional resolution digits (e.g., model_left_1024.png or model_left.png).
 */
export function matchViewFromFilename(filename: string): AiAssistViewName | null {
  const stem = filename.trim().replace(/\.[^.]+$/, '');
  const m = /_(left|right|front|back|top)(?:_\d+)?$/i.exec(stem);
  if (!m) return null;
  const raw = m[1].toLowerCase();
  return (raw.charAt(0).toUpperCase() + raw.slice(1)) as AiAssistViewName;
}

/**
 * Validates aspect ratio within 1% tolerance and resamples uniformly to target resolution:
 * area-average for downscale, Catmull-Rom bicubic for upscale.
 */
export function validateAndResampleImage(
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  targetWidth: number,
  targetHeight: number
):
  | { ok: true; result: ResampleResult }
  | { ok: false; error: string } {
  if (srcWidth <= 0 || srcHeight <= 0 || targetWidth <= 0 || targetHeight <= 0) {
    return {
      ok: false,
      error: 'aspect ratio changed, the image was cropped or letterboxed',
    };
  }

  const srcAspect = srcWidth / srcHeight;
  const targetAspect = targetWidth / targetHeight;
  const aspectDiff = Math.abs(srcAspect - targetAspect) / targetAspect;
  if (aspectDiff > ASPECT_RATIO_TOLERANCE) {
    return {
      ok: false,
      error: 'aspect ratio changed, the image was cropped or letterboxed',
    };
  }

  const scaleFactor = targetWidth / srcWidth;
  if (srcWidth === targetWidth && srcHeight === targetHeight) {
    return {
      ok: true,
      result: {
        rgba: new Uint8ClampedArray(srcRgba),
        width: targetWidth,
        height: targetHeight,
        scaleFactor: 1,
        method: 'exact',
      },
    };
  }

  if (targetWidth < srcWidth || targetHeight < srcHeight) {
    return {
      ok: true,
      result: {
        rgba: resampleAreaAverage(srcRgba, srcWidth, srcHeight, targetWidth, targetHeight),
        width: targetWidth,
        height: targetHeight,
        scaleFactor,
        method: 'area-average',
      },
    };
  }

  return {
    ok: true,
    result: {
      rgba: resampleBicubic(srcRgba, srcWidth, srcHeight, targetWidth, targetHeight),
      width: targetWidth,
      height: targetHeight,
      scaleFactor,
      method: 'bicubic',
    },
  };
}

function resampleAreaAverage(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(dstW * dstH * 4);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  for (let dy = 0; dy < dstH; dy++) {
    const sy0 = dy * scaleY;
    const sy1 = (dy + 1) * scaleY;
    const iy0 = Math.max(0, Math.floor(sy0));
    const iy1 = Math.min(srcH - 1, Math.floor(sy1 - 1e-9));

    for (let dx = 0; dx < dstW; dx++) {
      const sx0 = dx * scaleX;
      const sx1 = (dx + 1) * scaleX;
      const ix0 = Math.max(0, Math.floor(sx0));
      const ix1 = Math.min(srcW - 1, Math.floor(sx1 - 1e-9));

      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      let wSum = 0;

      for (let sy = iy0; sy <= iy1; sy++) {
        const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
        if (wy <= 0) continue;
        const rowOff = sy * srcW;

        for (let sx = ix0; sx <= ix1; sx++) {
          const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
          if (wx <= 0) continue;
          const w = wx * wy;
          const sIdx = (rowOff + sx) * 4;
          r += src[sIdx] * w;
          g += src[sIdx + 1] * w;
          b += src[sIdx + 2] * w;
          a += src[sIdx + 3] * w;
          wSum += w;
        }
      }

      const dIdx = (dy * dstW + dx) * 4;
      const invW = wSum > 0 ? 1 / wSum : 1;
      dst[dIdx] = Math.round(r * invW);
      dst[dIdx + 1] = Math.round(g * invW);
      dst[dIdx + 2] = Math.round(b * invW);
      dst[dIdx + 3] = Math.round(a * invW);
    }
  }

  return dst;
}

function cubicWeight(t: number): number {
  const x = Math.abs(t);
  if (x <= 1) {
    return (1.5 * x - 2.5) * x * x + 1;
  }
  if (x < 2) {
    return ((-0.5 * x + 2.5) * x - 4) * x + 2;
  }
  return 0;
}

function resampleBicubic(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(dstW * dstH * 4);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

  for (let dy = 0; dy < dstH; dy++) {
    const fy = (dy + 0.5) * scaleY - 0.5;
    const iy = Math.floor(fy);
    const ty = fy - iy;
    const wy = [
      cubicWeight(ty + 1),
      cubicWeight(ty),
      cubicWeight(ty - 1),
      cubicWeight(ty - 2),
    ];

    for (let dx = 0; dx < dstW; dx++) {
      const fx = (dx + 0.5) * scaleX - 0.5;
      const ix = Math.floor(fx);
      const tx = fx - ix;
      const wx = [
        cubicWeight(tx + 1),
        cubicWeight(tx),
        cubicWeight(tx - 1),
        cubicWeight(tx - 2),
      ];

      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;

      for (let ky = -1; ky <= 2; ky++) {
        const sy = clamp(iy + ky, 0, srcH - 1);
        const wRow = wy[ky + 1];
        const rowOff = sy * srcW;

        for (let kx = -1; kx <= 2; kx++) {
          const sx = clamp(ix + kx, 0, srcW - 1);
          const w = wRow * wx[kx + 1];
          const sIdx = (rowOff + sx) * 4;
          r += src[sIdx] * w;
          g += src[sIdx + 1] * w;
          b += src[sIdx + 2] * w;
          a += src[sIdx + 3] * w;
        }
      }

      const dIdx = (dy * dstW + dx) * 4;
      dst[dIdx] = clamp(Math.round(r), 0, 255);
      dst[dIdx + 1] = clamp(Math.round(g), 0, 255);
      dst[dIdx + 2] = clamp(Math.round(b), 0, 255);
      dst[dIdx + 3] = clamp(Math.round(a), 0, 255);
    }
  }

  return dst;
}

export interface SilhouetteBoundingBox {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
}

export interface SilhouetteAlignmentResult {
  rgba: Uint8ClampedArray;
  backgroundRgb: PaletteRgb;
  importedBox: SilhouetteBoundingBox | null;
  renderedBox: SilhouetteBoundingBox | null;
  scale: number;
  scaleX?: number;
  scaleY?: number;
  translateX: number;
  translateY: number;
  applied: boolean;
}

export function computeSilhouetteBoundingBoxFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  backgroundRgb?: readonly [number, number, number]
): SilhouetteBoundingBox | null {
  const bg = backgroundRgb ?? detectBackgroundRgb(rgba, width, height);
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const o = (row + x) * 4;
      if (!isBackgroundRgb(rgba[o], rgba[o + 1], rgba[o + 2], bg)) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return null;
  return {
    minX,
    minY,
    maxX,
    maxY,
    width: maxX - minX + 1,
    height: maxY - minY + 1,
  };
}

export function computeSilhouetteBoundingBoxFromIdBuffer(
  idBuffer: Uint32Array,
  width: number,
  height: number
): SilhouetteBoundingBox | null {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (idBuffer[row + x] > 0) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return null;
  return {
    minX,
    minY,
    maxX,
    maxY,
    width: maxX - minX + 1,
    height: maxY - minY + 1,
  };
}

/**
 * Computes the bounding boxes of the imported foreground silhouette and the model ID silhouette,
 * initializes scale/translation from the bounding boxes, then runs a fast coarse-to-fine
 * IoU-maximizing refinement over (dx, dy, scaleX, scaleY) so alignment locks onto the body
 * silhouette rather than extreme outlier spikes.
 * Uses nearest-neighbor sampling to preserve exact palette RGB values.
 */
export function alignImportedImageToSilhouette(
  importedRgba: Uint8ClampedArray,
  width: number,
  height: number,
  idBuffer: Uint32Array
): SilhouetteAlignmentResult {
  const bg = detectBackgroundRgb(importedRgba, width, height);
  const importedBox = computeSilhouetteBoundingBoxFromRgba(importedRgba, width, height, bg);
  const renderedBox = computeSilhouetteBoundingBoxFromIdBuffer(idBuffer, width, height);
  if (
    !importedBox ||
    !renderedBox ||
    importedBox.width <= 0 ||
    importedBox.height <= 0 ||
    renderedBox.width <= 0 ||
    renderedBox.height <= 0 ||
    width <= 0 ||
    height <= 0
  ) {
    return {
      rgba: new Uint8ClampedArray(importedRgba),
      backgroundRgb: bg,
      importedBox,
      renderedBox,
      scale: 1,
      scaleX: 1,
      scaleY: 1,
      translateX: 0,
      translateY: 0,
      applied: false,
    };
  }

  const bboxScaleX = renderedBox.width / importedBox.width;
  const bboxScaleY = renderedBox.height / importedBox.height;
  const uniformScale = Math.sqrt(bboxScaleX * bboxScaleY);
  const srcCx = (importedBox.minX + importedBox.maxX + 1) * 0.5;
  const srcCy = (importedBox.minY + importedBox.maxY + 1) * 0.5;
  const dstCx = (renderedBox.minX + renderedBox.maxX + 1) * 0.5;
  const dstCy = (renderedBox.minY + renderedBox.maxY + 1) * 0.5;

  // Build full-resolution binary foreground masks & foreground area/centroid once
  const pixelCount = width * height;
  const fullImpFg = new Uint8Array(pixelCount);
  const fullIdFg = new Uint8Array(pixelCount);
  let totalFullIdFg = 0;
  let totalFullImpFg = 0;
  let sumIdX = 0;
  let sumIdY = 0;
  let sumImpX = 0;
  let sumImpY = 0;
  let identityInter = 0;
  let identityExtra = 0;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const p = row + x;
      const o = p * 4;
      const imp = isBackgroundRgb(importedRgba[o], importedRgba[o + 1], importedRgba[o + 2], bg) ? 0 : 1;
      const id = idBuffer[p] > 0 ? 1 : 0;
      fullImpFg[p] = imp;
      fullIdFg[p] = id;
      if (id === 1) {
        totalFullIdFg++;
        sumIdX += x + 0.5;
        sumIdY += y + 0.5;
      }
      if (imp === 1) {
        totalFullImpFg++;
        sumImpX += x + 0.5;
        sumImpY += y + 0.5;
        if (id === 1) identityInter++;
        else identityExtra++;
      }
    }
  }

  // Fast exit when already pixel-identical
  const identityUnion = totalFullIdFg + identityExtra;
  const identityIoU = identityUnion > 0 ? identityInter / identityUnion : 0;
  if (
    bboxScaleX === 1 &&
    bboxScaleY === 1 &&
    importedBox.minX === renderedBox.minX &&
    importedBox.minY === renderedBox.minY &&
    identityIoU >= 0.9999
  ) {
    return {
      rgba: new Uint8ClampedArray(importedRgba),
      backgroundRgb: bg,
      importedBox,
      renderedBox,
      scale: 1,
      scaleX: 1,
      scaleY: 1,
      translateX: 0,
      translateY: 0,
      applied: false,
    };
  }

  const evalMaskIoU = (
    impMask: Uint8Array,
    idMask: Uint8Array,
    w: number,
    h: number,
    sCx: number,
    sCy: number,
    dCx: number,
    dCy: number,
    scX: number,
    scY: number,
    offX: number,
    offY: number,
    totalIdFg: number,
    impW: number,
    impH: number
  ): number => {
    if (scX <= 1e-4 || scY <= 1e-4 || totalIdFg === 0) return 0;
    const invScX = 1 / scX;
    const invScY = 1 / scY;
    const halfW = impW * 0.5 * scX + 2;
    const halfH = impH * 0.5 * scY + 2;
    const minY = Math.max(0, Math.floor(dCy + offY - halfH));
    const maxY = Math.min(h - 1, Math.ceil(dCy + offY + halfH));
    const minX = Math.max(0, Math.floor(dCx + offX - halfW));
    const maxX = Math.min(w - 1, Math.ceil(dCx + offX + halfW));

    let inter = 0;
    let extra = 0;
    for (let dy = minY; dy <= maxY; dy++) {
      const sy = Math.floor(sCy + (dy + 0.5 - dCy - offY) * invScY);
      if (sy < 0 || sy >= h) continue;
      const srcRow = sy * w;
      const dstRow = dy * w;
      for (let dx = minX; dx <= maxX; dx++) {
        const sx = Math.floor(sCx + (dx + 0.5 - dCx - offX) * invScX);
        if (sx < 0 || sx >= w) continue;
        if (impMask[srcRow + sx] === 1) {
          if (idMask[dstRow + dx] === 1) inter++;
          else extra++;
        }
      }
    }
    const union = totalIdFg + extra;
    return union > 0 ? inter / union : 0;
  };

  // Downsample to <= 256px grid for fast coarse-to-fine IoU search
  const ds = Math.max(1, Math.floor(Math.min(width, height) / 256));
  const sw = Math.ceil(width / ds);
  const sh = Math.ceil(height / ds);
  let smallImpFg = fullImpFg;
  let smallIdFg = fullIdFg;
  let totalSmallIdFg = totalFullIdFg;

  if (ds > 1) {
    smallImpFg = new Uint8Array(sw * sh);
    smallIdFg = new Uint8Array(sw * sh);
    totalSmallIdFg = 0;
    const halfCell = (ds * ds) * 0.5;
    for (let sy = 0; sy < sh; sy++) {
      const y0 = sy * ds;
      const y1 = Math.min(height, y0 + ds);
      for (let sx = 0; sx < sw; sx++) {
        const x0 = sx * ds;
        const x1 = Math.min(width, x0 + ds);
        let impSum = 0;
        let idSum = 0;
        for (let y = y0; y < y1; y++) {
          const row = y * width;
          for (let x = x0; x < x1; x++) {
            impSum += fullImpFg[row + x];
            idSum += fullIdFg[row + x];
          }
        }
        const idx = sy * sw + sx;
        if (impSum >= halfCell) smallImpFg[idx] = 1;
        if (idSum >= halfCell) {
          smallIdFg[idx] = 1;
          totalSmallIdFg++;
        }
      }
    }
  }

  const sSrcCx = srcCx / ds;
  const sSrcCy = srcCy / ds;
  const sDstCx = dstCx / ds;
  const sDstCy = dstCy / ds;
  const sImpW = importedBox.width / ds;
  const sImpH = importedBox.height / ds;

  const isAspectAllowed = (scX: number, scY: number) => {
    const ratio = scX / Math.max(1e-5, scY);
    return ratio >= 0.93 && ratio <= 1.07;
  };

  // Seed with uniform bbox scale vs independent bbox scale (if aspect drift is reasonable)
  let bestScX = uniformScale;
  let bestScY = uniformScale;
  let bestOffX = 0;
  let bestOffY = 0;
  let bestSmallIoU = evalMaskIoU(
    smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
    bestScX, bestScY, 0, 0, totalSmallIdFg, sImpW, sImpH
  );

  if (isAspectAllowed(bboxScaleX, bboxScaleY)) {
    const indepIoU = evalMaskIoU(
      smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
      bboxScaleX, bboxScaleY, 0, 0, totalSmallIdFg, sImpW, sImpH
    );
    if (indepIoU > bestSmallIoU + 1e-5) {
      bestScX = bboxScaleX;
      bestScY = bboxScaleY;
      bestSmallIoU = indepIoU;
    }
  }

  // Seed C: Foreground area + center-of-mass alignment (immune to protruding hair/weapon outlier spikes)
  if (totalFullIdFg > 0 && totalFullImpFg > 0) {
    const areaScale = Math.sqrt(totalFullIdFg / totalFullImpFg);
    const idMassCx = sumIdX / totalFullIdFg;
    const idMassCy = sumIdY / totalFullIdFg;
    const impMassCx = sumImpX / totalFullImpFg;
    const impMassCy = sumImpY / totalFullImpFg;
    const massOffX = (idMassCx - dstCx - (impMassCx - srcCx) * areaScale) / ds;
    const massOffY = (idMassCy - dstCy - (impMassCy - srcCy) * areaScale) / ds;
    const massIoU = evalMaskIoU(
      smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
      areaScale, areaScale, massOffX, massOffY, totalSmallIdFg, sImpW, sImpH
    );
    if (massIoU > bestSmallIoU + 1e-5) {
      bestScX = areaScale;
      bestScY = areaScale;
      bestOffX = Math.round(massOffX);
      bestOffY = Math.round(massOffY);
      bestSmallIoU = massIoU;
    }
  }

  // Seed D: Identity (1.0x scale, zero shift) so already pixel-aligned Gemini images
  // start refinement from their true untouched position instead of a skewed bbox warp.
  const idSeedOffX = sSrcCx - sDstCx;
  const idSeedOffY = sSrcCy - sDstCy;
  const idSeedIoU = evalMaskIoU(
    smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
    1, 1, idSeedOffX, idSeedOffY, totalSmallIdFg, sImpW, sImpH
  );
  if (idSeedIoU > bestSmallIoU + 1e-5) {
    bestScX = 1;
    bestScY = 1;
    bestOffX = idSeedOffX;
    bestOffY = idSeedOffY;
    bestSmallIoU = idSeedIoU;
  }

  // Stage 1: Coarse translation sweep on downsampled grid (±4 grid px = ±16px at 1024x1024)
  if (sw >= 16 && sh >= 16 && totalSmallIdFg > 0) {
    const baseOx = bestOffX;
    const baseOy = bestOffY;
    for (let oy = -4; oy <= 4; oy += 2) {
      for (let ox = -4; ox <= 4; ox += 2) {
        if (ox === 0 && oy === 0) continue;
        const iou = evalMaskIoU(
          smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
          bestScX, bestScY, baseOx + ox, baseOy + oy, totalSmallIdFg, sImpW, sImpH
        );
        if (iou > bestSmallIoU + 1e-5) {
          bestSmallIoU = iou;
          bestOffX = baseOx + ox;
          bestOffY = baseOy + oy;
        }
      }
    }

    // Stage 2: Two rounds of coordinate refinement over (scale, scaleX, scaleY, offX, offY)
    const scaleSteps = [
      [0.97, 0.985, 1.015, 1.03],
      [0.992, 0.996, 1.004, 1.008],
    ];
    for (let round = 0; round < scaleSteps.length; round++) {
      // Uniform scale adjustments
      for (const mul of scaleSteps[round]) {
        const candX = bestScX * mul;
        const candY = bestScY * mul;
        const iou = evalMaskIoU(
          smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
          candX, candY, bestOffX, bestOffY, totalSmallIdFg, sImpW, sImpH
        );
        if (iou > bestSmallIoU + 1e-5) {
          bestSmallIoU = iou;
          bestScX = candX;
          bestScY = candY;
        }
      }
      // Independent scaleX / scaleY adjustments (bounded aspect ratio)
      for (const mul of scaleSteps[round]) {
        const candX = bestScX * mul;
        if (isAspectAllowed(candX, bestScY)) {
          const iouX = evalMaskIoU(
            smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
            candX, bestScY, bestOffX, bestOffY, totalSmallIdFg, sImpW, sImpH
          );
          if (iouX > bestSmallIoU + 1e-5) {
            bestSmallIoU = iouX;
            bestScX = candX;
          }
        }
        const candY = bestScY * mul;
        if (isAspectAllowed(bestScX, candY)) {
          const iouY = evalMaskIoU(
            smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
            bestScX, candY, bestOffX, bestOffY, totalSmallIdFg, sImpW, sImpH
          );
          if (iouY > bestSmallIoU + 1e-5) {
            bestSmallIoU = iouY;
            bestScY = candY;
          }
        }
      }
      // Local 1-grid-pixel translation polish
      let improved = true;
      let iters = 0;
      while (improved && iters < 4) {
        improved = false;
        iters++;
        const curOx = bestOffX;
        const curOy = bestOffY;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const iou = evalMaskIoU(
              smallImpFg, smallIdFg, sw, sh, sSrcCx, sSrcCy, sDstCx, sDstCy,
              bestScX, bestScY, curOx + dx, curOy + dy, totalSmallIdFg, sImpW, sImpH
            );
            if (iou > bestSmallIoU + 1e-5) {
              bestSmallIoU = iou;
              bestOffX = curOx + dx;
              bestOffY = curOy + dy;
              improved = true;
            }
          }
        }
      }
    }
  }

  // Stage 3: Verify on full resolution against baseline uniform bbox alignment + 1px polish
  let finalScX = bestScX;
  let finalScY = bestScY;
  let finalOffX = bestOffX * ds;
  let finalOffY = bestOffY * ds;

  const baselineFullIoU = evalMaskIoU(
    fullImpFg, fullIdFg, width, height, srcCx, srcCy, dstCx, dstCy,
    uniformScale, uniformScale, 0, 0, totalFullIdFg, importedBox.width, importedBox.height
  );
  let bestFullIoU = evalMaskIoU(
    fullImpFg, fullIdFg, width, height, srcCx, srcCy, dstCx, dstCy,
    finalScX, finalScY, finalOffX, finalOffY, totalFullIdFg, importedBox.width, importedBox.height
  );
  if (baselineFullIoU >= bestFullIoU) {
    finalScX = uniformScale;
    finalScY = uniformScale;
    finalOffX = 0;
    finalOffY = 0;
    bestFullIoU = baselineFullIoU;
  }
  // Identity floor: never degrade an already well-aligned image below its untouched IoU
  const identityOffX = srcCx - dstCx;
  const identityOffY = srcCy - dstCy;
  if (identityIoU >= bestFullIoU) {
    finalScX = 1;
    finalScY = 1;
    finalOffX = identityOffX;
    finalOffY = identityOffY;
    bestFullIoU = identityIoU;
  }

  // Full-resolution 1-pixel polish (step 2 then step 1 when ds > 1)
  if (ds > 1 && totalFullIdFg > 0) {
    for (const step of [2, 1]) {
      const dirs: ReadonlyArray<[number, number]> = [
        [-step, 0],
        [step, 0],
        [0, -step],
        [0, step],
      ];
      let moved = true;
      let guard = 0;
      while (moved && guard < 3) {
        moved = false;
        guard++;
        const curOx = finalOffX;
        const curOy = finalOffY;
        for (const [dx, dy] of dirs) {
          const iou = evalMaskIoU(
            fullImpFg, fullIdFg, width, height, srcCx, srcCy, dstCx, dstCy,
            finalScX, finalScY, curOx + dx, curOy + dy, totalFullIdFg, importedBox.width, importedBox.height
          );
          if (iou > bestFullIoU + 1e-5) {
            bestFullIoU = iou;
            finalOffX = curOx + dx;
            finalOffY = curOy + dy;
            moved = true;
          }
        }
      }
    }
  }

  const finalScale = Math.sqrt(finalScX * finalScY);
  const translateX = dstCx + finalOffX - srcCx * finalScX;
  const translateY = dstCy + finalOffY - srcCy * finalScY;

  if (
    Math.abs(finalScX - 1) < 1e-6 &&
    Math.abs(finalScY - 1) < 1e-6 &&
    Math.abs(translateX) < 1e-6 &&
    Math.abs(translateY) < 1e-6
  ) {
    return {
      rgba: new Uint8ClampedArray(importedRgba),
      backgroundRgb: bg,
      importedBox,
      renderedBox,
      scale: 1,
      scaleX: 1,
      scaleY: 1,
      translateX: 0,
      translateY: 0,
      applied: false,
    };
  }

  if (
    Math.abs(finalScX - 1) < 1e-6 &&
    Math.abs(finalScY - 1) < 1e-6 &&
    Math.abs(translateX) < 1e-6 &&
    Math.abs(translateY) < 1e-6
  ) {
    return {
      rgba: new Uint8ClampedArray(importedRgba),
      backgroundRgb: bg,
      importedBox,
      renderedBox,
      scale: 1,
      scaleX: 1,
      scaleY: 1,
      translateX: 0,
      translateY: 0,
      applied: false,
    };
  }

  const invScaleX = 1 / finalScX;
  const invScaleY = 1 / finalScY;
  const out = new Uint8ClampedArray(width * height * 4);
  for (let dy = 0; dy < height; dy++) {
    const sy = Math.floor(srcCy + (dy + 0.5 - dstCy - finalOffY) * invScaleY);
    const dstRow = dy * width;
    if (sy < 0 || sy >= height) {
      for (let dx = 0; dx < width; dx++) {
        const dOff = (dstRow + dx) * 4;
        out[dOff] = bg[0];
        out[dOff + 1] = bg[1];
        out[dOff + 2] = bg[2];
        out[dOff + 3] = 255;
      }
      continue;
    }
    const srcRow = sy * width;
    for (let dx = 0; dx < width; dx++) {
      const sx = Math.floor(srcCx + (dx + 0.5 - dstCx - finalOffX) * invScaleX);
      const dOff = (dstRow + dx) * 4;
      if (sx < 0 || sx >= width) {
        out[dOff] = bg[0];
        out[dOff + 1] = bg[1];
        out[dOff + 2] = bg[2];
        out[dOff + 3] = 255;
      } else {
        const sOff = (srcRow + sx) * 4;
        out[dOff] = importedRgba[sOff];
        out[dOff + 1] = importedRgba[sOff + 1];
        out[dOff + 2] = importedRgba[sOff + 2];
        out[dOff + 3] = importedRgba[sOff + 3];
      }
    }
  }

  return {
    rgba: out,
    backgroundRgb: bg,
    importedBox,
    renderedBox,
    scale: finalScale,
    scaleX: finalScX,
    scaleY: finalScY,
    translateX,
    translateY,
    applied: true,
  };
}

/**
 * Compares foreground mask of imported image (pixels differing from detected background)
 * against the stored view ID buffer (id > 0) and computes IoU plus a difference diagnostic image.
 */
export function computeRegistrationIoU(
  importedRgba: Uint8ClampedArray,
  idBuffer: Uint32Array,
  backgroundRgb?: readonly [number, number, number]
): RegistrationResult {
  const pixelCount = idBuffer.length;
  const side = Math.round(Math.sqrt(pixelCount));
  const inferredW = side * side === pixelCount ? side : pixelCount;
  const inferredH = side * side === pixelCount ? side : 1;
  const bg = backgroundRgb ?? detectBackgroundRgb(importedRgba, inferredW, inferredH);
  const differenceRgba = new Uint8ClampedArray(pixelCount * 4);
  let intersectionPixels = 0;
  let unionPixels = 0;
  let importedForegroundPixels = 0;
  let idForegroundPixels = 0;

  for (let i = 0; i < pixelCount; i++) {
    const o = i * 4;
    const r = importedRgba[o];
    const g = importedRgba[o + 1];
    const b = importedRgba[o + 2];
    const impFg = !isBackgroundRgb(r, g, b, bg);
    const idFg = idBuffer[i] > 0;

    if (impFg) importedForegroundPixels++;
    if (idFg) idForegroundPixels++;

    if (impFg && idFg) {
      intersectionPixels++;
      unionPixels++;
      differenceRgba[o] = 64;
      differenceRgba[o + 1] = 196;
      differenceRgba[o + 2] = 128;
      differenceRgba[o + 3] = 255;
    } else if (impFg && !idFg) {
      unionPixels++;
      // Extra foreground outside expected ID silhouette -> Red
      differenceRgba[o] = 244;
      differenceRgba[o + 1] = 63;
      differenceRgba[o + 2] = 94;
      differenceRgba[o + 3] = 255;
    } else if (!impFg && idFg) {
      unionPixels++;
      // Missing silhouette interior -> Cyan
      differenceRgba[o] = 56;
      differenceRgba[o + 1] = 189;
      differenceRgba[o + 2] = 248;
      differenceRgba[o + 3] = 255;
    } else {
      differenceRgba[o] = 20;
      differenceRgba[o + 1] = 26;
      differenceRgba[o + 2] = 38;
      differenceRgba[o + 3] = 255;
    }
  }

  const iou = unionPixels > 0 ? intersectionPixels / unionPixels : 0;
  return {
    iou,
    flagged: iou < REGISTRATION_IOU_THRESHOLD,
    intersectionPixels,
    unionPixels,
    importedForegroundPixels,
    idForegroundPixels,
    differenceRgba,
  };
}

export const MIN_VIEW_FACING_DOT = 0.2;
export const MASK_EROSION_RADIUS_PX = 2;
export const DEPTH_OCCLUSION_EPS = 2e-3;
export const DEPTH_OCCLUSION_BASE_MM = 0.15;
export const WEIGHTED_FILL_MAX_PASSES = 60;
export const WEIGHTED_FILL_MIN_DOT = 0.3;
export const WEIGHTED_FILL_LOW_DOT_LOG = 0.5;

function srgbToOklab(r255: number, g255: number, b255: number): [number, number, number] {
  const r = srgbByteToLinear(r255);
  const g = srgbByteToLinear(g255);
  const b = srgbByteToLinear(b255);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
  ];
}

function erodeBinaryMasks(
  idBuffer: Uint32Array,
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  backgroundRgb: readonly [number, number, number],
  maxTriId: number
): { eroded2Px: Uint8Array; eroded1Px: Uint8Array } {
  const len = width * height;
  const fg = new Uint8Array(len);
  const tempHoriz1 = new Uint8Array(len);
  const eroded1Px = new Uint8Array(len);
  const tempHoriz2 = new Uint8Array(len);
  const eroded2Px = new Uint8Array(len);
  if (width < 3 || height < 3) return { eroded2Px, eroded1Px };

  // Require pixel to be inside both the 3D ID mask and the imported non-background foreground
  // so anti-aliased #808080 background halos inside a slightly shifted silhouette are trimmed.
  for (let p = 0; p < len; p++) {
    const id = idBuffer[p];
    if (id === 0 || id > maxTriId) continue;
    const o = p * 4;
    if (!isBackgroundRgb(rgba[o], rgba[o + 1], rgba[o + 2], backgroundRgb)) {
      fg[p] = 1;
    }
  }

  // 1-pixel eroded mask (3x3 box) for thin features (fingers, straps, hair tips)
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 1; x < width - 1; x++) {
      const p = rowOff + x;
      if (fg[p - 1] === 1 && fg[p] === 1 && fg[p + 1] === 1) {
        tempHoriz1[p] = 1;
      }
    }
  }
  for (let y = 1; y < height - 1; y++) {
    const rowOff = y * width;
    for (let x = 1; x < width - 1; x++) {
      const p = rowOff + x;
      if (tempHoriz1[p - width] === 1 && tempHoriz1[p] === 1 && tempHoriz1[p + width] === 1) {
        eroded1Px[p] = 1;
      }
    }
  }

  if (width < 5 || height < 5) return { eroded2Px, eroded1Px };

  // Strict 2-pixel eroded mask (5x5 box) for all main body surfaces
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 2; x < width - 2; x++) {
      const p = rowOff + x;
      if (fg[p - 2] === 1 && fg[p - 1] === 1 && fg[p] === 1 && fg[p + 1] === 1 && fg[p + 2] === 1) {
        tempHoriz2[p] = 1;
      }
    }
  }

  const w2 = width * 2;
  for (let y = 2; y < height - 2; y++) {
    const rowOff = y * width;
    for (let x = 2; x < width - 2; x++) {
      const p = rowOff + x;
      if (
        tempHoriz2[p - w2] === 1 &&
        tempHoriz2[p - width] === 1 &&
        tempHoriz2[p] === 1 &&
        tempHoriz2[p + width] === 1 &&
        tempHoriz2[p + w2] === 1
      ) {
        eroded2Px[p] = 1;
      }
    }
  }
  return { eroded2Px, eroded1Px };
}

export const SAMPLE_AGREEMENT_TOLERANCE = 8;
export const SAMPLE_AGREEMENT_MIN_FRACTION = 0.6;

const winR = new Uint8Array(9);
const winG = new Uint8Array(9);
const winB = new Uint8Array(9);
const winIsCenter = new Uint8Array(9);
const winLabL = new Float64Array(9);
const winLabA = new Float64Array(9);
const winLabB = new Float64Array(9);
const winAgree = new Uint8Array(9);

function sampleOklab3x3MedianRgb(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  px: number,
  py: number,
  backgroundRgb: readonly [number, number, number],
  allowReject: boolean
): { r: number; g: number; b: number; count: number } | null {
  let count = 0;
  let allSame = true;

  for (let dy = -1; dy <= 1; dy++) {
    const sy = py + dy;
    if (sy < 0 || sy >= height) continue;
    const rowOff = sy * width;
    for (let dx = -1; dx <= 1; dx++) {
      const sx = px + dx;
      if (sx < 0 || sx >= width) continue;
      const o = (rowOff + sx) * 4;
      const r = rgba[o];
      const g = rgba[o + 1];
      const b = rgba[o + 2];
      if (isBackgroundRgb(r, g, b, backgroundRgb)) continue;
      winR[count] = r;
      winG[count] = g;
      winB[count] = b;
      winIsCenter[count] = dx === 0 && dy === 0 ? 1 : 0;
      if (count > 0 && (r !== winR[0] || g !== winG[0] || b !== winB[0])) {
        allSame = false;
      }
      count++;
    }
  }

  if (count === 0) return null;
  if (count === 1 || allSame) {
    return { r: winR[0], g: winG[0], b: winB[0], count };
  }

  for (let i = 0; i < count; i++) {
    const [L, a, b] = srgbToOklab(winR[i], winG[i], winB[i]);
    winLabL[i] = L;
    winLabA[i] = a;
    winLabB[i] = b;
  }

  // Count how many pixels in the 3x3 window agree with each pixel (within SAMPLE_AGREEMENT_TOLERANCE)
  // so 1-2 anti-aliased midtone/bridge pixels (e.g. #D5C5AE or brown between White and Black)
  // can never outscore the dominant solid colour mode(s) in the window.
  let maxAgree = 1;
  for (let i = 0; i < count; i++) {
    const ri = winR[i];
    const gi = winG[i];
    const bi = winB[i];
    let ag = 0;
    for (let j = 0; j < count; j++) {
      if (
        Math.max(
          Math.abs(winR[j] - ri),
          Math.abs(winG[j] - gi),
          Math.abs(winB[j] - bi)
        ) <= SAMPLE_AGREEMENT_TOLERANCE
      ) {
        ag++;
      }
    }
    winAgree[i] = ag;
    if (ag > maxAgree) maxAgree = ag;
  }

  let bestIdx = 0;
  let bestDistSum = Infinity;
  let bestIsCenter = -1;
  for (let i = 0; i < count; i++) {
    // Restrict selection to the dominant agreeing mode(s) when multiple pixels agree
    if (maxAgree >= 2 && winAgree[i] < maxAgree) continue;
    let distSum = 0;
    const li = winLabL[i];
    const ai = winLabA[i];
    const bi = winLabB[i];
    for (let j = 0; j < count; j++) {
      if (i === j) continue;
      distSum += Math.hypot(li - winLabL[j], ai - winLabA[j], bi - winLabB[j]);
    }
    const isCtr = winIsCenter[i];
    if (
      isCtr > bestIsCenter ||
      (isCtr === bestIsCenter && distSum < bestDistSum - 1e-12)
    ) {
      bestDistSum = distSum;
      bestIdx = i;
      bestIsCenter = isCtr;
    }
  }

  let medR = winR[bestIdx];
  let medG = winG[bestIdx];
  let medB = winB[bestIdx];

  // If the winning pixel is a thin 1-pixel vertical/horizontal anti-aliased transition column
  // (e.g. 3 Brown + 3 Beige + 3 White where Beige ties at maxAgree <= 4 and sits strictly on
  // the RGB segment between two other agreeing groups A and B in the 3x3 window), snap it to
  // the closer endpoint (A or B) instead of emitting a false 3rd bridge colour along the seam.
  if (maxAgree <= 4 && count >= 6) {
    let bestEndpointIdx = -1;
    let bestEndpointDist = Infinity;
    for (let a = 0; a < count; a++) {
      if (winAgree[a] < 2) continue;
      const ra = winR[a], ga = winG[a], ba = winB[a];
      if (Math.max(Math.abs(ra - medR), Math.abs(ga - medG), Math.abs(ba - medB)) <= SAMPLE_AGREEMENT_TOLERANCE) {
        continue;
      }
      for (let b = a + 1; b < count; b++) {
        if (winAgree[b] < 2) continue;
        const rb = winR[b], gb = winG[b], bb = winB[b];
        if (Math.max(Math.abs(rb - medR), Math.abs(gb - medG), Math.abs(bb - medB)) <= SAMPLE_AGREEMENT_TOLERANCE) {
          continue;
        }
        const dx = rb - ra, dy = gb - ga, dz = bb - ba;
        const lenSq = dx * dx + dy * dy + dz * dz;
        if (lenSq < 1600) continue; // endpoints must be >= 40 RGB units apart
        const t = ((medR - ra) * dx + (medG - ga) * dy + (medB - ba) * dz) / lenSq;
        if (t < 0.08 || t > 0.92) continue;
        const perp = Math.hypot(
          medR - (ra + t * dx),
          medG - (ga + t * dy),
          medB - (ba + t * dz)
        );
        const segLen = Math.sqrt(lenSq);
        if (perp <= 26 && perp <= 0.15 * segLen) {
          const dA = Math.hypot(medR - ra, medG - ga, medB - ba);
          const dB = Math.hypot(medR - rb, medG - gb, medB - bb);
          const pick = dA <= dB ? a : b;
          const pickD = Math.min(dA, dB);
          if (pickD < bestEndpointDist) {
            bestEndpointDist = pickD;
            bestEndpointIdx = pick;
          }
        }
      }
    }
    if (bestEndpointIdx !== -1) {
      bestIdx = bestEndpointIdx;
      medR = winR[bestIdx];
      medG = winG[bestIdx];
      medB = winB[bestIdx];
    }
  }

  if (allowReject && winAgree[bestIdx] / count < SAMPLE_AGREEMENT_MIN_FRACTION) {
    return null;
  }

  return { r: medR, g: medG, b: medB, count };
}

export interface BackProjectViewInput {
  rowId?: string;
  viewName?: AiAssistViewName;
  idBuffer: Uint32Array;
  depthBuffer?: Float32Array;
  cameraMatrix?: Float32Array;
  cameraWorldMatrix?: Float32Array;
  projectionMatrix?: Float32Array;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
}

/**
 * Single-view winner projection:
 * Each triangle computes n and centroid c, scores views by d = dot(n, v) (skipping d <= 0.2),
 * walks views sorted by d descending to find the first view where projected c falls inside
 * the painted image & 2px-eroded model mask and passes the depth/occlusion test, and samples
 * the 3x3 OKLab neighborhood median from that single winning view only.
 * Unassigned triangles stay unassigned (no neighbour copy and no cross-view blend).
 */
export function backProjectAndFillMeshColors(
  mesh: EditableMeshData,
  viewInputs: readonly BackProjectViewInput[],
  _edgeGuardRadiusPx: number = 0,
  manualMarks?: ReadonlyMap<number, number> | null
): AiAssistTriangleProjectionData {
  const totalTriangles = getTriangleCount(mesh);
  const sampleCounts = new Uint32Array(totalTriangles);

  if (totalTriangles === 0) {
    return {
      totalTriangles: 0,
      sampleCounts,
      rawColors: new Float32Array(0),
      rawAssigned: new Uint8Array(0),
      rawSourceViewIdx: new Int16Array(0),
      viewLabels: [],
      lowConfidenceMask: new Uint8Array(0),
      filledColors: new Float32Array(0),
      triStatus: new Uint8Array(0),
      assignedCount: 0,
      preFillUnassignedCount: 0,
      filledCount: 0,
      stillUnassignedCount: 0,
      shadowRejectedCount: 0,
      lowConfidenceCount: 0,
      assignedPercent: 0,
      preFillUnassignedPercent: 0,
      filledPercent: 0,
      stillUnassignedPercent: 0,
      unassignedAreaPercent: 0,
      perViewAssignedCounts: [],
      totalAcceptedPixels: 0,
      viewDiagnostics: [],
      viewDiagnosticsByRowId: {},
    };
  }

  const faceNormals = computePerTriangleNormals(mesh.positions);

  interface PreparedProjectionView {
    inputIdx: number;
    rowId?: string;
    viewLabel: string;
    width: number;
    height: number;
    rgba: Uint8ClampedArray;
    backgroundRgb: PaletteRgb;
    idBuffer: Uint32Array;
    depthBuffer: Float32Array | null;
    cameraMatrix: Float32Array;
    isOrtho: boolean;
    /** Depth01 change per world mm (orthographic only; 0 = unknown, use legacy eps) */
    depthPerMm: number;
    /** World-space size of one image pixel in mm (orthographic only) */
    pixelMm: number;
    /** Normalized -forward direction for orthographic views */
    negForwardX: number;
    negForwardY: number;
    negForwardZ: number;
    /** World camera position for perspective views */
    camPosX: number;
    camPosY: number;
    camPosZ: number;
    erodedModelMask: Uint8Array;
    erodedModelMask1Px: Uint8Array;
    readPixels: number;
    skippedBackground: number;
    skippedSilhouetteEdge: number;
    assignedTriCount: number;
    acceptedPixels: number;
  }

  const preparedViews: PreparedProjectionView[] = [];
  const viewDiagnostics: BackProjectViewDiagnostics[] = [];
  const viewDiagnosticsByRowId: Record<string, BackProjectViewDiagnostics> = {};
  const diagIndexByPreparedIdx: number[] = [];

  for (let vIdx = 0; vIdx < viewInputs.length; vIdx++) {
    const input = viewInputs[vIdx];
    const { idBuffer, rgba, width, height, rowId, viewName } = input;
    const viewLabel = viewName ?? rowId ?? `View ${vIdx + 1}`;
    const pixelCount = width * height;

    if (idBuffer.length !== pixelCount || rgba.length < pixelCount * 4 || width <= 0 || height <= 0) {
      const emptyDiag: BackProjectViewDiagnostics = {
        rowId,
        readPixels: 0,
        skippedBackground: 0,
        skippedSilhouetteEdge: 0,
        skippedColorBlend: 0,
        acceptedPixels: 0,
        zeroAcceptedReason: 'Zero accepted pixels: invalid image or ID buffer dimensions',
      };
      viewDiagnostics.push(emptyDiag);
      if (rowId) viewDiagnosticsByRowId[rowId] = emptyDiag;
      continue;
    }

    let cameraMatrix = input.cameraMatrix;
    let cameraWorldMatrix = input.cameraWorldMatrix;
    let projectionMatrix = input.projectionMatrix;
    if ((!cameraMatrix || !cameraWorldMatrix || !projectionMatrix) && viewName) {
      const fallbackCam = computeAiAssistViewCamera(mesh, viewName);
      if (!projectionMatrix) projectionMatrix = new Float32Array(fallbackCam.projectionMatrix.elements);
      if (!cameraWorldMatrix) cameraWorldMatrix = new Float32Array(fallbackCam.matrixWorld.elements);
      if (!cameraMatrix) {
        const vp = new THREE.Matrix4().multiplyMatrices(
          fallbackCam.projectionMatrix,
          fallbackCam.matrixWorldInverse
        );
        cameraMatrix = new Float32Array(vp.elements);
      }
    }

    if (!cameraMatrix || cameraMatrix.length !== 16 || !cameraWorldMatrix || cameraWorldMatrix.length !== 16) {
      const missingCamDiag: BackProjectViewDiagnostics = {
        rowId,
        readPixels: pixelCount,
        skippedBackground: pixelCount,
        skippedSilhouetteEdge: 0,
        skippedColorBlend: 0,
        acceptedPixels: 0,
        zeroAcceptedReason: 'Zero accepted pixels: missing capture camera matrix',
      };
      viewDiagnostics.push(missingCamDiag);
      if (rowId) viewDiagnosticsByRowId[rowId] = missingCamDiag;
      continue;
    }

    const backgroundRgb = detectBackgroundRgb(rgba, width, height);
    const { eroded2Px: erodedModelMask, eroded1Px: erodedModelMask1Px } = erodeBinaryMasks(
      idBuffer,
      rgba,
      width,
      height,
      backgroundRgb,
      totalTriangles
    );
    let skippedBackground = 0;
    let skippedSilhouetteEdge = 0;
    for (let p = 0; p < pixelCount; p++) {
      const id = idBuffer[p];
      if (id === 0 || id > totalTriangles) {
        skippedBackground++;
        continue;
      }
      const o = p * 4;
      if (isBackgroundRgb(rgba[o], rgba[o + 1], rgba[o + 2], backgroundRgb)) {
        skippedBackground++;
        continue;
      }
      if (erodedModelMask[p] === 0) {
        skippedSilhouetteEdge++;
      }
    }

    const isOrtho = projectionMatrix && projectionMatrix.length === 16
      ? Math.abs(projectionMatrix[15] - 1) < 1e-3 && Math.abs(projectionMatrix[11]) < 1e-3
      : true;

    // Three.js camera looks along -Z in camera local space; column 2 (+Z) is negated forward.
    const fwLen = Math.hypot(cameraWorldMatrix[8], cameraWorldMatrix[9], cameraWorldMatrix[10]) || 1;
    const negForwardX = cameraWorldMatrix[8] / fwLen;
    const negForwardY = cameraWorldMatrix[9] / fwLen;
    const negForwardZ = cameraWorldMatrix[10] / fwLen;

    const diagSlot = viewDiagnostics.length;
    const diag: BackProjectViewDiagnostics = {
      rowId,
      readPixels: pixelCount,
      skippedBackground,
      skippedSilhouetteEdge,
      skippedColorBlend: 0,
      acceptedPixels: 0,
    };
    viewDiagnostics.push(diag);
    if (rowId) viewDiagnosticsByRowId[rowId] = diag;
    diagIndexByPreparedIdx.push(diagSlot);

    preparedViews.push({
      inputIdx: vIdx,
      rowId,
      viewLabel,
      width,
      height,
      rgba,
      backgroundRgb,
      idBuffer,
      depthBuffer:
        input.depthBuffer && input.depthBuffer.length === pixelCount ? input.depthBuffer : null,
      cameraMatrix,
      isOrtho,
      depthPerMm:
        isOrtho && projectionMatrix && projectionMatrix.length === 16
          ? Math.abs(projectionMatrix[10]) * 0.5
          : 0,
      pixelMm:
        isOrtho && projectionMatrix && projectionMatrix.length === 16 && Math.abs(projectionMatrix[0]) > 1e-12
          ? 2 / (Math.abs(projectionMatrix[0]) * width)
          : 0,
      negForwardX,
      negForwardY,
      negForwardZ,
      camPosX: cameraWorldMatrix[12],
      camPosY: cameraWorldMatrix[13],
      camPosZ: cameraWorldMatrix[14],
      erodedModelMask,
      erodedModelMask1Px,
      readPixels: pixelCount,
      skippedBackground,
      skippedSilhouetteEdge,
      assignedTriCount: 0,
      acceptedPixels: 0,
    });
  }

  const rawColors = new Float32Array(totalTriangles * 3);
  const filledColors = new Float32Array(totalTriangles * 3);
  const rawAssigned = new Uint8Array(totalTriangles);
  const rawSourceViewIdx = new Int16Array(totalTriangles).fill(-1);
  const lowConfidenceMask = new Uint8Array(totalTriangles);
  const triStatus = new Uint8Array(totalTriangles);

  let assignedCount = 0;
  let totalAcceptedPixels = 0;
  let totalMeshArea = 0;
  let unassignedArea = 0;

  const numViews = preparedViews.length;
  const candViewIdx = new Int32Array(Math.max(1, numViews));
  const candDot = new Float64Array(Math.max(1, numViews));
  const positions = mesh.positions;
  const triAreas = new Float64Array(totalTriangles);

  for (let t = 0; t < totalTriangles; t++) {
    const o9 = t * 9;
    const ax = positions[o9], ay = positions[o9 + 1], az = positions[o9 + 2];
    const bx = positions[o9 + 3], by = positions[o9 + 4], bz = positions[o9 + 5];
    const cxVert = positions[o9 + 6], cyVert = positions[o9 + 7], czVert = positions[o9 + 8];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vxEdge = cxVert - ax, vyEdge = cyVert - ay, vzEdge = czVert - az;
    const crx = uy * vzEdge - uz * vyEdge;
    const cry = uz * vxEdge - ux * vzEdge;
    const crz = ux * vyEdge - uy * vxEdge;
    const triArea = 0.5 * Math.hypot(crx, cry, crz);
    triAreas[t] = triArea;
    totalMeshArea += triArea;

    if (manualMarks?.has(t)) continue;

    const centX = (ax + bx + cxVert) / 3;
    const centY = (ay + by + cyVert) / 3;
    const centZ = (az + bz + czVert) / 3;
    const nx = faceNormals[t * 3];
    const ny = faceNormals[t * 3 + 1];
    const nz = faceNormals[t * 3 + 2];

    let candCount = 0;
    for (let v = 0; v < numViews; v++) {
      const pv = preparedViews[v];
      let dirX: number;
      let dirY: number;
      let dirZ: number;
      if (pv.isOrtho) {
        dirX = pv.negForwardX;
        dirY = pv.negForwardY;
        dirZ = pv.negForwardZ;
      } else {
        const dx = pv.camPosX - centX;
        const dy = pv.camPosY - centY;
        const dz = pv.camPosZ - centZ;
        const len = Math.hypot(dx, dy, dz);
        if (len <= 1e-8) continue;
        dirX = dx / len;
        dirY = dy / len;
        dirZ = dz / len;
      }
      const d = nx * dirX + ny * dirY + nz * dirZ;
      if (d <= MIN_VIEW_FACING_DOT) continue;
      candViewIdx[candCount] = v;
      candDot[candCount] = d;
      candCount++;
    }

    // Sort candidates by d descending
    for (let i = 1; i < candCount; i++) {
      const keyD = candDot[i];
      const keyV = candViewIdx[i];
      let j = i - 1;
      while (j >= 0 && candDot[j] < keyD) {
        candDot[j + 1] = candDot[j];
        candViewIdx[j + 1] = candViewIdx[j];
        j--;
      }
      candDot[j + 1] = keyD;
      candViewIdx[j + 1] = keyV;
    }

    // Two-tier silhouette mask sampling:
    // - Tier 0: strict 2 px eroded mask (safest, zero silhouette halo on main body surfaces)
    // - Tier 1 (only if Tier 0 missed every view): 1 px eroded mask for thin straps/fingers/hair tips
    //   (still blocks the outermost 1 px anti-aliased silhouette rim, and rejects near-background halos)
    const THIN_FALLBACK_HALO_TOL = 20;
    let assignedTri = false;

    for (let maskTier = 0; maskTier < 2 && !assignedTri; maskTier++) {
      for (let ci = 0; ci < candCount; ci++) {
        const pv = preparedViews[candViewIdx[ci]];
        const m = pv.cameraMatrix;
        const clipX = m[0] * centX + m[4] * centY + m[8] * centZ + m[12];
        const clipY = m[1] * centX + m[5] * centY + m[9] * centZ + m[13];
        const clipZ = m[2] * centX + m[6] * centY + m[10] * centZ + m[14];
        const clipW = m[3] * centX + m[7] * centY + m[11] * centZ + m[15];
        if (clipW <= 1e-6) continue;

        const invW = 1 / clipW;
        const ndcX = clipX * invW;
        const ndcY = clipY * invW;
        const ndcZ = clipZ * invW;
        if (ndcX < -1 || ndcX > 1 || ndcY < -1 || ndcY > 1 || ndcZ < -1 || ndcZ > 1) {
          continue;
        }

        const px = Math.floor((ndcX * 0.5 + 0.5) * pv.width);
        const py = Math.floor((0.5 - 0.5 * ndcY) * pv.height);
        if (px < 0 || px >= pv.width || py < 0 || py >= pv.height) continue;

        const pIdx = py * pv.width + px;
        if (maskTier === 0) {
          if (pv.erodedModelMask[pIdx] === 0) continue;
        } else {
          if (pv.erodedModelMask1Px[pIdx] === 0) continue;
        }

        const rgbaOff = pIdx * 4;
        if (
          isBackgroundRgb(
            pv.rgba[rgbaOff],
            pv.rgba[rgbaOff + 1],
            pv.rgba[rgbaOff + 2],
            pv.backgroundRgb
          )
        ) {
          continue;
        }

        // Depth/occlusion check against stored capture depth buffer.
        // Slope-scaled tolerance in real millimetres: 0.15 mm base + one pixel of depth change
        // at this triangle's viewing angle (never looser than the legacy DEPTH_OCCLUSION_EPS),
        // so thin covered layers (skin under straps/sash, wrist under bracelets) stay hidden.
        const fragDepth = ndcZ * 0.5 + 0.5;
        const hitTriId = pv.idBuffer[pIdx];
        if (hitTriId !== t + 1) {
          if (pv.depthBuffer) {
            let depthEps = DEPTH_OCCLUSION_EPS;
            if (pv.depthPerMm > 0 && pv.pixelMm > 0) {
              const facing = Math.max(0.2, Math.min(1, candDot[ci]));
              const tanTheta = Math.sqrt(Math.max(0, 1 - facing * facing)) / facing;
              const epsMm = DEPTH_OCCLUSION_BASE_MM + pv.pixelMm * (1 + tanTheta);
              depthEps = Math.min(DEPTH_OCCLUSION_EPS, epsMm * pv.depthPerMm);
            }
            if (fragDepth > pv.depthBuffer[pIdx] + depthEps) {
              continue;
            }
          } else if (hitTriId === 0) {
            continue;
          }
        }

        // Angle-gated agreement guard: only reject a split 3x3 boundary window when the next
        // candidate view also has a strong facing angle (never trade a head-on view for a grazing view).
        const allowReject =
          maskTier === 0 &&
          ci < candCount - 1 &&
          candDot[ci + 1] >= Math.max(0.45, candDot[ci] * 0.65);

        // Winning view found: sample 3x3 OKLab neighborhood median from this single view only
        const sample = sampleOklab3x3MedianRgb(
          pv.rgba,
          pv.width,
          pv.height,
          px,
          py,
          pv.backgroundRgb,
          allowReject
        );
        if (!sample) continue;

        // In thin-feature fallback tiers (1 px / raw edge), reject near-background anti-aliased halos
        if (maskTier > 0) {
          const bgDist = Math.max(
            Math.abs(sample.r - pv.backgroundRgb[0]),
            Math.abs(sample.g - pv.backgroundRgb[1]),
            Math.abs(sample.b - pv.backgroundRgb[2])
          );
          if (bgDist <= THIN_FALLBACK_HALO_TOL) continue;
        }

        const o3 = t * 3;
        rawColors[o3] = sample.r;
        rawColors[o3 + 1] = sample.g;
        rawColors[o3 + 2] = sample.b;
        filledColors[o3] = sample.r;
        filledColors[o3 + 1] = sample.g;
        filledColors[o3 + 2] = sample.b;
        rawAssigned[t] = 1;
        rawSourceViewIdx[t] = candViewIdx[ci];
        triStatus[t] = 1;
        sampleCounts[t] = sample.count;
        assignedCount++;
        pv.assignedTriCount++;
        pv.acceptedPixels += sample.count;
        totalAcceptedPixels += sample.count;
        assignedTri = true;
        break;
      }
    }
  }

  // Weighted-propagation fill over unassigned triangles using vertex-to-triangle adjacency
  const topo = analyzeTopology(positions);
  const existingKeysSet = new Set<number>();
  for (let t = 0; t < totalTriangles; t++) {
    if (rawAssigned[t] !== 1 || manualMarks?.has(t)) continue;
    const o3 = t * 3;
    const key =
      ((Math.round(rawColors[o3]) & 255) << 16) |
      ((Math.round(rawColors[o3 + 1]) & 255) << 8) |
      (Math.round(rawColors[o3 + 2]) & 255);
    existingKeysSet.add(key);
  }
  const sortedColorKeys = Array.from(existingKeysSet).sort((a, b) => a - b);
  const keyToColorId = new Map<number, number>();
  for (let c = 0; c < sortedColorKeys.length; c++) {
    keyToColorId.set(sortedColorKeys[c], c);
  }

  const triColorId = new Int32Array(totalTriangles).fill(-1);
  for (let t = 0; t < totalTriangles; t++) {
    if (rawAssigned[t] !== 1 || manualMarks?.has(t)) continue;
    const o3 = t * 3;
    const key =
      ((Math.round(rawColors[o3]) & 255) << 16) |
      ((Math.round(rawColors[o3 + 1]) & 255) << 8) |
      (Math.round(rawColors[o3 + 2]) & 255);
    triColorId[t] = keyToColorId.get(key) ?? -1;
  }

  const nextColorId = new Int32Array(triColorId);
  const firstBlockedPass = new Int32Array(totalTriangles).fill(-1);
  const perPassFilledCounts: number[] = [];
  let filledCount = 0;
  let filledLowDotCount = 0;

  // Per-triangle neighbour scratch (almost always <= 3 edge-neighbours)
  const nbList: number[] = [];
  const nbColor: number[] = [];
  const nbDot: number[] = [];
  const candColorId: number[] = [];
  const candScore: number[] = [];
  const candTotalWeight: number[] = [];
  const candMaxDot: number[] = [];

  if (sortedColorKeys.length > 0) {
    for (let pass = 1; pass <= WEIGHTED_FILL_MAX_PASSES; pass++) {
      nextColorId.set(triColorId);
      let filledThisPass = 0;
      let hasPendingFallback = false;

      for (let t = 0; t < totalTriangles; t++) {
        if (triColorId[t] !== -1 || manualMarks?.has(t)) continue;

        const ntx = faceNormals[t * 3];
        const nty = faceNormals[t * 3 + 1];
        const ntz = faceNormals[t * 3 + 2];

        nbList.length = 0;
        const nBase = t * 3;
        for (let k = 0; k < 3; k++) {
          const nb = topo.triNeighborsFlat[nBase + k];
          if (nb === -1) break;
          nbList.push(nb);
        }
        if (topo.extraNeighbors) {
          const ex = topo.extraNeighbors.get(t);
          if (ex) {
            for (let k = 0; k < ex.length; k++) {
              nbList.push(ex[k]);
            }
          }
        }

        nbColor.length = 0;
        nbDot.length = 0;
        let hasSmoothNb = false;

        for (let k = 0; k < nbList.length; k++) {
          const nb = nbList[k];
          if (nb < 0 || nb >= totalTriangles) continue;
          const colId = triColorId[nb];
          if (colId === -1) continue;
          const nnx = faceNormals[nb * 3];
          const nny = faceNormals[nb * 3 + 1];
          const nnz = faceNormals[nb * 3 + 2];
          const d = ntx * nnx + nty * nny + ntz * nnz;
          nbColor.push(colId);
          nbDot.push(d);
          if (d >= WEIGHTED_FILL_MIN_DOT) {
            hasSmoothNb = true;
          }
        }

        if (nbColor.length === 0) continue;

        let useFallbackAll = false;
        if (!hasSmoothNb) {
          if (firstBlockedPass[t] === -1) {
            firstBlockedPass[t] = pass;
            hasPendingFallback = true;
            continue;
          }
          if (pass - firstBlockedPass[t] < 2) {
            hasPendingFallback = true;
            continue;
          }
          useFallbackAll = true;
        }

        candColorId.length = 0;
        candScore.length = 0;
        candTotalWeight.length = 0;
        candMaxDot.length = 0;

        for (let k = 0; k < nbColor.length; k++) {
          const c = nbColor[k];
          const d = nbDot[k];
          let slot = -1;
          for (let ci = 0; ci < candColorId.length; ci++) {
            if (candColorId[ci] === c) {
              slot = ci;
              break;
            }
          }
          if (slot === -1) {
            slot = candColorId.length;
            candColorId.push(c);
            candScore.push(0);
            candTotalWeight.push(0);
            candMaxDot.push(-Infinity);
          }
          // Total weight accumulates across all coloured neighbours sharing c for tie-breaking
          candTotalWeight[slot] += useFallbackAll ? 1 + d : Math.max(0, d);
          if (d > candMaxDot[slot]) {
            candMaxDot[slot] = d;
          }
          if (useFallbackAll || d >= WEIGHTED_FILL_MIN_DOT) {
            candScore[slot] += d;
          }
        }

        let bestSlot = -1;
        let bestScore = -Infinity;
        let bestWeight = -Infinity;
        let bestFixedId = Infinity;

        for (let ci = 0; ci < candColorId.length; ci++) {
          if (!useFallbackAll && candMaxDot[ci] < WEIGHTED_FILL_MIN_DOT) continue;
          const sc = candScore[ci];
          const wt = candTotalWeight[ci];
          const cid = candColorId[ci];
          if (
            sc > bestScore + 1e-12 ||
            (Math.abs(sc - bestScore) <= 1e-12 &&
              (wt > bestWeight + 1e-12 ||
                (Math.abs(wt - bestWeight) <= 1e-12 && cid < bestFixedId)))
          ) {
            bestScore = sc;
            bestWeight = wt;
            bestFixedId = cid;
            bestSlot = ci;
          }
        }

        if (bestSlot !== -1) {
          nextColorId[t] = bestFixedId;
          filledThisPass++;
          if (candMaxDot[bestSlot] < WEIGHTED_FILL_LOW_DOT_LOG) {
            filledLowDotCount++;
          }
        }
      }

      triColorId.set(nextColorId);
      perPassFilledCounts.push(filledThisPass);
      filledCount += filledThisPass;

      if (filledThisPass === 0 && !hasPendingFallback) {
        break;
      }
    }
  }

  let stillUnassignedCount = 0;
  const finalColorCounts = new Uint32Array(sortedColorKeys.length);

  for (let t = 0; t < totalTriangles; t++) {
    if (rawAssigned[t] === 1) {
      const cid = triColorId[t];
      if (cid >= 0 && cid < finalColorCounts.length) {
        finalColorCounts[cid]++;
      }
      continue;
    }
    if (manualMarks?.has(t)) {
      continue;
    }
    const cid = triColorId[t];
    if (cid >= 0 && cid < sortedColorKeys.length) {
      const key = sortedColorKeys[cid];
      const o3 = t * 3;
      filledColors[o3] = (key >> 16) & 255;
      filledColors[o3 + 1] = (key >> 8) & 255;
      filledColors[o3 + 2] = key & 255;
      triStatus[t] = 2;
      finalColorCounts[cid]++;
    } else {
      stillUnassignedCount++;
      unassignedArea += triAreas[t];
    }
  }

  if (sortedColorKeys.length > 0 || totalTriangles > 0) {
    const passStr =
      perPassFilledCounts.length > 0
        ? perPassFilledCounts.map((cnt, i) => `p${i + 1}=${cnt}`).join(' ')
        : 'none';
    const colorStr = sortedColorKeys
      .map((key, idx) => {
        const hex = `#${key.toString(16).padStart(6, '0').toUpperCase()}`;
        return `${hex}:${finalColorCounts[idx]}`;
      })
      .join(' ');
    console.log(
      `[fill] passes=[${passStr}] totalFilled=${filledCount} remainingUnassigned=${stillUnassignedCount} filledLowDot(<0.5)=${filledLowDotCount} colors=[${colorStr}]`
    );
  }

  const perViewAssignedCounts: BackProjectViewAssignedCount[] = [];
  for (let v = 0; v < preparedViews.length; v++) {
    const pv = preparedViews[v];
    const diag = viewDiagnostics[diagIndexByPreparedIdx[v]];
    if (diag) {
      diag.acceptedPixels = pv.acceptedPixels;
      if (pv.acceptedPixels === 0) {
        diag.zeroAcceptedReason = 'Zero triangles won this view after d > 0.2 & visibility checks';
      }
    }
    perViewAssignedCounts.push({
      rowId: pv.rowId,
      viewLabel: pv.viewLabel,
      count: pv.assignedTriCount,
    });
  }

  const preFillUnassignedCount = Math.max(0, totalTriangles - assignedCount);
  const unassignedAreaPercent = totalMeshArea > 0 ? (unassignedArea / totalMeshArea) * 100 : 0;

  return {
    totalTriangles,
    sampleCounts,
    rawColors,
    rawAssigned,
    rawSourceViewIdx,
    viewLabels: preparedViews.map((pv) => pv.viewLabel),
    lowConfidenceMask,
    filledColors,
    triStatus,
    assignedCount,
    preFillUnassignedCount,
    filledCount,
    stillUnassignedCount,
    shadowRejectedCount: 0,
    lowConfidenceCount: 0,
    assignedPercent: (assignedCount / totalTriangles) * 100,
    preFillUnassignedPercent: (preFillUnassignedCount / totalTriangles) * 100,
    filledPercent: (filledCount / totalTriangles) * 100,
    stillUnassignedPercent: (stillUnassignedCount / totalTriangles) * 100,
    unassignedAreaPercent,
    perViewAssignedCounts,
    perPassFilledCounts,
    filledLowDotCount,
    totalAcceptedPixels,
    viewDiagnostics,
    viewDiagnosticsByRowId,
  };
}

/**
 * Decodes an uploaded File/Blob image in browser, reading its real intrinsic pixel dimensions.
 */
export async function decodeImageFileToRgba(file: Blob): Promise<{
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
}> {
  const bmp = await createImageBitmap(file);
  try {
    const canvas = document.createElement('canvas');
    canvas.width = bmp.width;
    canvas.height = bmp.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Could not create 2D canvas context for image decode.');
    }
    ctx.drawImage(bmp, 0, 0);
    const imgData = ctx.getImageData(0, 0, bmp.width, bmp.height);
    return {
      width: bmp.width,
      height: bmp.height,
      rgba: imgData.data,
    };
  } finally {
    bmp.close();
  }
}

/**
 * Encodes an RGBA pixel buffer to a PNG Object URL for UI preview toggles.
 */
export async function rgbaToPngObjectUrl(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): Promise<string> {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not create 2D canvas context.');
  const img = new ImageData(new Uint8ClampedArray(rgba), width, height);
  ctx.putImageData(img, 0, 0);
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encode failed.'))), 'image/png');
  });
  return URL.createObjectURL(blob);
}

const previewTriColorVertexShader = /* glsl */ `
  attribute vec3 aTriColor;
  attribute float aModelDim;
  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying vec3 vTriColor;
  varying float vModelDim;

  void main() {
    vec4 worldPosition = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPosition.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    vTriColor = aTriColor;
    vModelDim = aModelDim;
    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

// Identical 3-point CAD studio lighting as multiMaterialShader.ts without any tone mapping changes
const previewTriColorFragmentShader = /* glsl */ `
  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying vec3 vTriColor;
  varying float vModelDim;

  void main() {
    if (vModelDim > 1.5) discard;
    vec3 N = normalize(vNormal);
    vec3 V = normalize(cameraPosition - vWorldPos);

    vec3 L1 = normalize(vec3(0.55, -0.45, 0.72));
    vec3 L2 = normalize(vec3(-0.65, 0.55, 0.35));
    vec3 L3 = normalize(vec3(0.0, 0.25, -0.95));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    float diff3 = max(dot(N, L3), 0.0);

    vec3 H1 = normalize(L1 + V);
    float spec = pow(max(dot(N, H1), 0.0), 36.0) * 0.16;

    float hemi = 0.5 + 0.5 * N.z;
    vec3 ambient = mix(vec3(0.18, 0.20, 0.24), vec3(0.36, 0.39, 0.44), hemi);

    vec3 lit = vTriColor * (ambient + diff1 * 0.62 + diff2 * 0.22 + diff3 * 0.10) + vec3(spec);

    gl_FragColor = vec4(lit, 1.0);
    #include <colorspace_fragment>
  }
`;

export interface AiAssistPreviewRenderResult {
  view: AiAssistViewName;
  previewUrl: string;
}

/**
 * Renders offscreen previews from all 5 AI Assist cameras using per-triangle projected/filled colors.
 * Paints unassigned triangles bright magenta (#FF00FF) when showUnassigned is true.
 */
export type AiAssistPreviewMode = 'raw' | 'filled' | 'toolheads';

const PREVIEW_SRGB_LUT: Float32Array = (() => {
  const lut = new Float32Array(256);
  const c = new THREE.Color();
  for (let i = 0; i < 256; i++) {
    c.setRGB(i / 255, 0, 0, THREE.SRGBColorSpace);
    lut[i] = c.r;
  }
  return lut;
})();

export async function renderPerTrianglePreviewViews(
  renderer: THREE.WebGLRenderer,
  mesh: EditableMeshData,
  projectionData: AiAssistTriangleProjectionData,
  mode: AiAssistPreviewMode,
  showUnassigned: boolean,
  hiddenMask?: Uint8Array | null,
  previewSize: number = AI_ASSIST_RESOLUTION,
  triToolheads?: Int8Array | Uint8Array | null,
  toolheadColors?: readonly [string, string, string, string] | null,
  manualMarks?: ReadonlyMap<number, number> | null,
  frozenColors?: Uint8Array | null,
  frozenHasColor?: Uint8Array | null,
  cachedFaceNormals?: Float32Array | null
): Promise<Partial<Record<AiAssistViewName, string>>> {
  const triCount = getTriangleCount(mesh);
  if (triCount === 0) return {};

  const geo = new THREE.BufferGeometry();
  const positions = mesh.positions;
  const faceNormals =
    cachedFaceNormals && cachedFaceNormals.length === triCount * 3
      ? cachedFaceNormals
      : computePerTriangleNormals(positions);
  const normals = new Float32Array(triCount * 9);
  const triColors = new Float32Array(triCount * 9);
  const modelDim = new Float32Array(triCount * 3);

  // Precompute linear RGB scalars outside triangle loop for fast multi-million-triangle uploads
  const tmpColor = new THREE.Color();
  tmpColor.set('#cbd5e1');
  const neutR = tmpColor.r, neutG = tmpColor.g, neutB = tmpColor.b;
  tmpColor.set('#ff00ff');
  const magR = tmpColor.r, magG = tmpColor.g, magB = tmpColor.b;
  const slotLinear: Array<[number, number, number]> | null = toolheadColors
    ? toolheadColors.map((hex) => {
        tmpColor.set(hex || '#ffffff');
        return [tmpColor.r, tmpColor.g, tmpColor.b];
      })
    : null;
  const effectiveSlots =
    mesh.triangleSlot && mesh.triangleSlot.length === triCount
      ? mesh.triangleSlot
      : triToolheads ?? null;
  const manualMask =
    mesh.triangleManual && mesh.triangleManual.length === triCount ? mesh.triangleManual : null;
  const hasMapManual = Boolean(manualMarks && manualMarks.size > 0);
  const useFrozen = Boolean(
    frozenColors &&
      frozenHasColor &&
      frozenColors.length === triCount * 3 &&
      frozenHasColor.length === triCount
  );

  for (let t = 0; t < triCount; t++) {
    const isHidden = Boolean(hiddenMask && hiddenMask[t] === 1);
    const no = t * 3;
    const nx = faceNormals[no];
    const ny = faceNormals[no + 1];
    const nz = faceNormals[no + 2];

    const isManual =
      (hasMapManual && manualMarks!.has(t)) || Boolean(manualMask && manualMask[t] === 1);
    const manualSlot =
      hasMapManual && manualMarks!.has(t)
        ? manualMarks!.get(t)!
        : effectiveSlots && effectiveSlots[t] >= 0 && effectiveSlots[t] <= 3
          ? effectiveSlots[t]
          : mesh.faceToolheads[t] ?? 0;
    const isPreFillUnassigned = projectionData.rawAssigned[t] === 0 && !isManual;
    const isAssignedInMode =
      mode === 'raw'
        ? projectionData.triStatus[t] === 1
        : projectionData.triStatus[t] === 1 || projectionData.triStatus[t] === 2 || isManual;

    let cr = neutR;
    let cg = neutG;
    let cb = neutB;
    if (useFrozen && !(mode === 'raw' && !showUnassigned)) {
      if (frozenHasColor![t] === 1) {
        const fo = t * 3;
        cr = PREVIEW_SRGB_LUT[frozenColors![fo]];
        cg = PREVIEW_SRGB_LUT[frozenColors![fo + 1]];
        cb = PREVIEW_SRGB_LUT[frozenColors![fo + 2]];
      }
    } else if (showUnassigned && isPreFillUnassigned) {
      cr = magR; cg = magG; cb = magB;
    } else if (isAssignedInMode) {
      const slot = isManual
        ? manualSlot
        : effectiveSlots && effectiveSlots[t] >= 0 && effectiveSlots[t] <= 3
          ? effectiveSlots[t]
          : -1;
      const sc = slotLinear && slot >= 0 && slot <= 3 ? slotLinear[slot] : undefined;
      if (sc) {
        cr = sc[0]; cg = sc[1]; cb = sc[2];
      }
    }

    const vo = t * 9;
    normals[vo] = nx; normals[vo + 1] = ny; normals[vo + 2] = nz;
    normals[vo + 3] = nx; normals[vo + 4] = ny; normals[vo + 5] = nz;
    normals[vo + 6] = nx; normals[vo + 7] = ny; normals[vo + 8] = nz;
    triColors[vo] = cr; triColors[vo + 1] = cg; triColors[vo + 2] = cb;
    triColors[vo + 3] = cr; triColors[vo + 4] = cg; triColors[vo + 5] = cb;
    triColors[vo + 6] = cr; triColors[vo + 7] = cg; triColors[vo + 8] = cb;
    const dimVal = isHidden ? 2.0 : 0.0;
    modelDim[no] = dimVal;
    modelDim[no + 1] = dimVal;
    modelDim[no + 2] = dimVal;
  }

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('aTriColor', new THREE.BufferAttribute(triColors, 3));
  geo.setAttribute('aModelDim', new THREE.BufferAttribute(modelDim, 1));

  const mat = new THREE.ShaderMaterial({
    vertexShader: previewTriColorVertexShader,
    fragmentShader: previewTriColorFragmentShader,
    side: THREE.DoubleSide,
  });

  const previewMesh = new THREE.Mesh(geo, mat);
  previewMesh.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#F0F0F0');
  scene.add(previewMesh);

  const rt = new THREE.WebGLRenderTarget(previewSize, previewSize, {
    type: THREE.UnsignedByteType,
    colorSpace: THREE.SRGBColorSpace,
    depthBuffer: true,
    stencilBuffer: false,
    samples: 0,
  });

  const rawBuf = new Uint8Array(previewSize * previewSize * 4);
  const canvas = document.createElement('canvas');
  canvas.width = previewSize;
  canvas.height = previewSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    rt.dispose();
    mat.dispose();
    geo.dispose();
    throw new Error('Could not create 2D canvas context for preview render.');
  }
  const imgData = ctx.createImageData(previewSize, previewSize);

  const prevTarget = renderer.getRenderTarget();
  const prevClearColor = new THREE.Color();
  renderer.getClearColor(prevClearColor);
  const prevClearAlpha = renderer.getClearAlpha();
  const prevAutoClear = renderer.autoClear;

  const urls: Partial<Record<AiAssistViewName, string>> = {};

  try {
    for (const viewName of AI_ASSIST_VIEWS) {
      const cam = computeAiAssistViewCamera(mesh, viewName, hiddenMask);
      renderer.autoClear = true;
      renderer.setRenderTarget(rt);
      renderer.clear(true, true, false);
      renderer.render(scene, cam);
      renderer.readRenderTargetPixels(rt, 0, 0, previewSize, previewSize, rawBuf);

      const dst = imgData.data;
      for (let y = 0; y < previewSize; y++) {
        const srcOff = (previewSize - 1 - y) * previewSize * 4;
        const dstOff = y * previewSize * 4;
        dst.set(rawBuf.subarray(srcOff, srcOff + previewSize * 4), dstOff);
      }
      ctx.putImageData(imgData, 0, 0);
      const blob = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error('Preview PNG encode failed.'))),
          'image/png'
        );
      });
      urls[viewName] = URL.createObjectURL(blob);
    }
  } finally {
    renderer.setRenderTarget(prevTarget);
    renderer.setClearColor(prevClearColor, prevClearAlpha);
    renderer.autoClear = prevAutoClear;
    rt.dispose();
    mat.dispose();
    geo.dispose();
  }

  return urls;
}

export interface FrozenProjectionSnapshot {
  colors: Uint8Array;
  hasColor: Uint8Array;
  triCount: number;
  coloredCount: number;
  uncoloredCount: number;
  hasUncoloredTriangles: boolean;
}

/**
 * Snapshots every triangle's current RGB colour into persistent local-space arrays
 * (`colors` [triCount*3], `hasColor` [triCount]) so subsequent transforms keep colours
 * attached to each triangle without re-projection.
 */
export function freezeProjectionTriangleColors(params: {
  triCount: number;
  projectionData: AiAssistTriangleProjectionData | null;
  mode: AiAssistPreviewMode;
  showUnassigned: boolean;
  forceRawFallback: boolean;
  slots: Int8Array | Uint8Array | null;
  assignSlots?: Uint8Array | Int8Array | null;
  manualMask?: Uint8Array | null;
  manualMarks?: ReadonlyMap<number, number> | null;
  toolheadHexes: readonly [string, string, string, string];
}): FrozenProjectionSnapshot {
  const {
    triCount,
    projectionData: proj,
    mode,
    showUnassigned,
    forceRawFallback,
    slots,
    assignSlots,
    manualMask,
    manualMarks,
    toolheadHexes,
  } = params;

  const colors = new Uint8Array(triCount * 3);
  const hasColor = new Uint8Array(triCount);
  const slotRgb = toolheadHexes.map((hex) => parseHexBytes(hex));

  let coloredCount = 0;
  let uncoloredCount = 0;

  for (let t = 0; t < triCount; t++) {
    const hasManualFlag = Boolean(manualMarks?.has(t) || (manualMask && manualMask.length === triCount && manualMask[t] === 1));
    const slotVal =
      slots && slots.length === triCount
        ? slots[t]
        : assignSlots && assignSlots.length === triCount
          ? assignSlots[t]
          : -1;
    const resolvedManualSlot = manualMarks?.has(t)
      ? manualMarks.get(t)!
      : slotVal >= 0 && slotVal <= 3
        ? slotVal
        : 0;
    const effectiveSlot = hasManualFlag ? resolvedManualSlot : slotVal;

    let r = 0;
    let g = 0;
    let b = 0;
    let triHasColor = false;

    if (!forceRawFallback) {
      if (mode === 'raw' && !showUnassigned) {
        if (hasManualFlag && effectiveSlot >= 0 && effectiveSlot <= 3 && slotRgb[effectiveSlot]) {
          [r, g, b] = slotRgb[effectiveSlot];
          triHasColor = true;
        } else if (proj && proj.rawAssigned[t] === 1) {
          const o = t * 3;
          r = proj.rawColors[o];
          g = proj.rawColors[o + 1];
          b = proj.rawColors[o + 2];
          triHasColor = true;
        }
      } else if (effectiveSlot >= 0 && effectiveSlot <= 3 && slotRgb[effectiveSlot]) {
        [r, g, b] = slotRgb[effectiveSlot];
        triHasColor = true;
      } else if (proj && proj.triStatus[t] > 0) {
        const o = t * 3;
        r = proj.filledColors[o];
        g = proj.filledColors[o + 1];
        b = proj.filledColors[o + 2];
        triHasColor = true;
      }
    }

    if (triHasColor) {
      const o = t * 3;
      colors[o] = r;
      colors[o + 1] = g;
      colors[o + 2] = b;
      hasColor[t] = 1;
      coloredCount++;
    } else {
      hasColor[t] = 0;
      uncoloredCount++;
    }
  }

  const hasUncoloredTriangles = uncoloredCount > 0;
  console.log(
    `[apply] trianglesFrozen=${coloredCount}/${triCount} uncoloredTriangles=${uncoloredCount} anyUncolored=${hasUncoloredTriangles}`
  );

  return {
    colors,
    hasColor,
    triCount,
    coloredCount,
    uncoloredCount,
    hasUncoloredTriangles,
  };
}

/** Returns true if two position buffers match within floating-point tolerance. */
export function meshPositionsMatch(a: Float32Array | null, b: Float32Array | null): boolean {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (Math.abs(a[i] - b[i]) > 1e-6) return false;
  }
  return true;
}
