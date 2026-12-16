import { EditableMeshData, ToolheadId, ToolheadSlot } from '../types/studio';
import { getTriangleCount } from './meshUtils';
import { parseHexBytes, rgbBytesToHex, rgbToLab } from './texturePaintEngine';
import {
  AiAssistTriangleProjectionData,
  assertSlotsInPalette,
  buildSnappedPalette,
  computeDerivedSnapRadius,
  computePaletteMinDist,
  fillSlotsMultiSourceBFS,
  PaletteRgb,
  snapRgbByteTriplet,
  snapToPalette,
} from './aiAssistImportEngine';

export {
  assertSlotsInPalette,
  buildSnappedPalette,
  computeDerivedSnapRadius,
  computePaletteMinDist,
  fillSlotsMultiSourceBFS,
  snapRgbByteTriplet,
  snapToPalette,
};
export type { PaletteRgb };

export const MAX_TOOLHEAD_CLUSTERS = 4;
export const DEFAULT_CLUSTER_THRESHOLD = 10;
export const SEAM_NOISE_MAX_WEIGHT_FRACTION = 0.003;
export const BRIDGE_BLEND_MAX_PERP_DIST = 22;
export const BRIDGE_BLEND_MAX_REL_DIST = 0.15;

interface ClusterCentroidLike {
  meanR: number;
  meanG: number;
  meanB: number;
  pixelCount: number;
}

const maxChanRgbDist = (
  r1: number,
  g1: number,
  b1: number,
  r2: number,
  g2: number,
  b2: number
) => Math.max(Math.abs(r1 - r2), Math.abs(g1 - g2), Math.abs(b1 - b2));

function findMicroNoiseMergePair(
  clusters: readonly ClusterCentroidLike[],
  totalWeight: number,
  maxWeightFraction: number
): [number, number, number] | null {
  if (totalWeight <= 0) return null;
  let bestI = -1;
  let bestJ = -1;
  let bestD = Infinity;
  for (let i = 0; i < clusters.length; i++) {
    if (clusters[i].pixelCount / totalWeight >= maxWeightFraction) continue;
    for (let j = 0; j < clusters.length; j++) {
      if (i === j) continue;
      const d = maxChanRgbDist(
        clusters[i].meanR,
        clusters[i].meanG,
        clusters[i].meanB,
        clusters[j].meanR,
        clusters[j].meanG,
        clusters[j].meanB
      );
      if (d < bestD) {
        bestD = d;
        bestI = i;
        bestJ = j;
      }
    }
  }
  return bestI !== -1 ? [bestI, bestJ, bestD] : null;
}

/**
 * Finds a small (<5%) anti-aliased edge-blend cluster lying along the RGB segment between two
 * larger distinct clusters, returning [smallIdx, closerEndpointIdx, maxChanDist] so it merges
 * before forcing two real colour regions together under the 4-slot cap.
 */
function findBetweenClusterBlendMergePair(
  clusters: readonly ClusterCentroidLike[],
  totalWeight: number,
  maxAreaFraction: number
): [number, number, number] | null {
  if (totalWeight <= 0) return null;
  let bestPair: [number, number, number] | null = null;
  let bestPerp = Infinity;

  for (let i = 0; i < clusters.length; i++) {
    const p = clusters[i];
    if (p.pixelCount / totalWeight >= maxAreaFraction) continue;
    for (let a = 0; a < clusters.length; a++) {
      if (a === i || clusters[a].pixelCount <= p.pixelCount) continue;
      const ca = clusters[a];
      for (let b = a + 1; b < clusters.length; b++) {
        if (b === i || clusters[b].pixelCount <= p.pixelCount) continue;
        const cb = clusters[b];
        const dx = cb.meanR - ca.meanR;
        const dy = cb.meanG - ca.meanG;
        const dz = cb.meanB - ca.meanB;
        const lenSq = dx * dx + dy * dy + dz * dz;
        if (lenSq < 1600) continue; // require endpoints >= 40 Euclidean units apart

        const t =
          ((p.meanR - ca.meanR) * dx + (p.meanG - ca.meanG) * dy + (p.meanB - ca.meanB) * dz) /
          lenSq;
        if (t < 0.15 || t > 0.85) continue;

        const perp = Math.hypot(
          p.meanR - (ca.meanR + t * dx),
          p.meanG - (ca.meanG + t * dy),
          p.meanB - (ca.meanB + t * dz)
        );
        const segLen = Math.sqrt(lenSq);
        if (perp > BRIDGE_BLEND_MAX_PERP_DIST || perp > BRIDGE_BLEND_MAX_REL_DIST * segLen) {
          continue;
        }
        if (perp < bestPerp) {
          const dA = maxChanRgbDist(p.meanR, p.meanG, p.meanB, ca.meanR, ca.meanG, ca.meanB);
          const dB = maxChanRgbDist(p.meanR, p.meanG, p.meanB, cb.meanR, cb.meanG, cb.meanB);
          const targetIdx = dA <= dB ? a : b;
          bestPerp = perp;
          bestPair = [i, targetIdx, Math.min(dA, dB)];
        }
      }
    }
  }
  return bestPair;
}
export const KMEANS_RESTARTS = 1;
export const KMEANS_MAX_ITERS = 1;

export interface ColorReductionProgress {
  restart: number;
  totalRestarts: number;
  iteration: number;
  maxIterations: number;
  percent: number;
}
export const MIN_CLUSTER_AREA_FRACTION = 0.01;
export const BETWEEN_CLUSTER_MAX_AREA_FRACTION = 0.05;
export const SHADOW_PAIR_MAX_AB_DIFF = 8;
export const SHADOW_PAIR_MIN_L_DIFF = 8;
export const SHADOW_PAIR_MAX_L_DIFF = 30;

export interface ReducedColorCluster {
  clusterIndex: number;
  centroidLab: [number, number, number];
  centroidRgb: [number, number, number];
  hex: string;
  area: number;
  areaPercent: number;
  triangleCount: number;
  mergeNote?: string;
}

export interface DiscoveredClusterSnapshot {
  id: number;
  hex: string;
  meanRgb: [number, number, number];
  pixelCount: number;
}

export interface ClusterMergeStep {
  step: number;
  keepId: number;
  dropId: number;
  keepSourceIds: number[];
  dropSourceIds: number[];
  keepHex: string;
  keepMeanRgb: [number, number, number];
  keepPixelCount: number;
  dropHex: string;
  dropMeanRgb: [number, number, number];
  dropPixelCount: number;
  distance: number;
  clusterCountBefore: number;
  triggeredByThreshold: boolean;
  triggeredByMaxSlots: boolean;
  triggerReason: 'threshold' | 'four-slot-limit' | 'both';
  mergedHex: string;
  mergedMeanRgb: [number, number, number];
  mergedPixelCount: number;
}

export interface ColorReductionDiagnostics {
  thresholdUsed: number;
  maxSlots: number;
  discoveredBeforeMerge: DiscoveredClusterSnapshot[];
  merges: ClusterMergeStep[];
  triStep1ClusterId: Int32Array;
}

export interface ColorReductionResult {
  clusters: ReducedColorCluster[];
  /** Fixed integer RGB palette ordered identically to `clusters`. */
  palette: PaletteRgb[];
  /** Smallest max-channel distance between any two palette entries (255 if <2 entries). */
  minDist: number;
  /** Derived snap radius = minDist / 2 (never exceeds minDist / 2). */
  snapRadius: number;
  /** Per-triangle cluster index (0..clusters.length-1), or -1 if still unassigned */
  triCluster: Int16Array;
  totalColoredArea: number;
  totalMeshArea: number;
  inertia: number;
  shadowMergedCount: number;
  /** Read-only diagnostic snapshots of Step 1 discovery and Step 2 merges. */
  diagnostics?: ColorReductionDiagnostics;
}

export interface ClusterToolheadRow {
  clusterIndex: number;
  clusterHex: string;
  centroidLab: [number, number, number];
  area: number;
  areaPercent: number;
  triangleCount: number;
  toolhead: ToolheadId;
  toolheadHex: string;
  deltaE: number;
  pinned: boolean;
  mergeNote?: string;
}

export interface ToolheadAssignmentResult {
  rows: ClusterToolheadRow[];
  clusterToToolhead: ToolheadId[];
  /** Per-triangle assigned toolhead (0..3), or 255 if unassigned */
  triToolheads: Uint8Array;
  toolheadsInUseCount: number;
}

/**
 * Inverse CIE76 Lab (D65) -> sRGB [0..255] clamped.
 */
export function labToRgb(
  L: number,
  a: number,
  b: number
): [number, number, number] {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;

  const invF = (t: number) =>
    t > 0.20689655 ? t * t * t : (t - 16 / 116) / 7.787;

  const x = 0.95047 * invF(fx);
  const y = 1.0 * invF(fy);
  const z = 1.08883 * invF(fz);

  const rl = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
  const gl = x * -0.969266 + y * 1.8760108 + z * 0.041556;
  const bl = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;

  const toSrgbByte = (lin: number) => {
    const c = Math.max(0, Math.min(1, lin));
    const s = c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
    return Math.max(0, Math.min(255, Math.round(s * 255)));
  };

  return [toSrgbByte(rl), toSrgbByte(gl), toSrgbByte(bl)];
}

export function labToHex(L: number, a: number, b: number): string {
  const [r, g, bl] = labToRgb(L, a, b);
  return rgbBytesToHex(r, g, bl);
}

export function hexToLab(hex: string): [number, number, number] {
  const [r, g, b] = parseHexBytes(hex);
  return rgbToLab(r, g, b);
}

export function deltaE76(
  labA: readonly [number, number, number],
  labB: readonly [number, number, number]
): number {
  const dl = labA[0] - labB[0];
  const da = labA[1] - labB[1];
  const db = labA[2] - labB[2];
  return Math.hypot(dl, da, db);
}

/**
 * Computes exact 3D triangle areas (clamped >= 1e-6 so near-degenerate facets keep positive weight).
 */
export function computeTriangleAreas(positions: Float32Array): Float64Array {
  const triCount = Math.floor(positions.length / 9);
  const areas = new Float64Array(triCount);
  for (let t = 0; t < triCount; t++) {
    const o = t * 9;
    const ax = positions[o];
    const ay = positions[o + 1];
    const az = positions[o + 2];
    const ux = positions[o + 3] - ax;
    const uy = positions[o + 4] - ay;
    const uz = positions[o + 5] - az;
    const vx = positions[o + 6] - ax;
    const vy = positions[o + 7] - ay;
    const vz = positions[o + 8] - az;
    const cx = uy * vz - uz * vy;
    const cy = uz * vx - ux * vz;
    const cz = ux * vy - uy * vx;
    const area = 0.5 * Math.hypot(cx, cy, cz);
    areas[t] = area > 1e-6 ? area : 1e-6;
  }
  return areas;
}

/**
 * Discovers colour clusters by max-channel RGB distance (`threshold`), merges only pairs closer
 * than `threshold` (or closest pair while count > `maxSlots`), never drops small clusters,
 * snaps every sampled triangle with `snapToPalette`, and fills unassigned triangles by nearest slot BFS.
 */
export function reduceMeshAlbedoColorsFromBuffers(
  positions: Float32Array,
  filledColors: Float32Array,
  triStatus: Uint8Array,
  onProgress?: (progress: ColorReductionProgress) => void,
  manualMask?: Uint8Array | null,
  sampleCounts?: Uint32Array | null,
  rawAssigned?: Uint8Array | null,
  faceParts?: Uint32Array | null,
  threshold: number = DEFAULT_CLUSTER_THRESHOLD,
  maxSlots: number = MAX_TOOLHEAD_CLUSTERS
): ColorReductionResult {
  const triCount = Math.floor(positions.length / 9);
  const triCluster = new Int16Array(triCount).fill(-1);
  if (triCount === 0) {
    return {
      clusters: [],
      palette: [],
      minDist: 255,
      snapRadius: 127.5,
      triCluster,
      totalColoredArea: 0,
      totalMeshArea: 0,
      inertia: 0,
      shadowMergedCount: 0,
    };
  }

  onProgress?.({
    restart: 1,
    totalRestarts: 1,
    iteration: 0,
    maxIterations: 1,
    percent: 10,
  });

  const areas = computeTriangleAreas(positions);
  const activeIndices: number[] = [];
  const hasManualMask = Boolean(manualMask && manualMask.length === triCount);
  const explicitSeeds =
    rawAssigned && rawAssigned.length === triCount ? rawAssigned : null;
  let hasDirectlySampled = false;
  for (let t = 0; t < triCount; t++) {
    if (hasManualMask && manualMask![t] === 1) continue;
    if (explicitSeeds ? explicitSeeds[t] === 1 : triStatus[t] === 1) {
      hasDirectlySampled = true;
      break;
    }
  }

  let totalColoredArea = 0;
  let totalMeshArea = 0;
  let manualArea = 0;

  for (let t = 0; t < triCount; t++) {
    totalMeshArea += areas[t];
    if (hasManualMask && manualMask![t] === 1) {
      manualArea += areas[t];
      continue;
    }
    const isSeed = hasDirectlySampled
      ? explicitSeeds
        ? explicitSeeds[t] === 1
        : triStatus[t] === 1
      : triStatus[t] !== 0;
    if (isSeed) {
      activeIndices.push(t);
      totalColoredArea += areas[t];
    }
  }
  const nonManualArea = totalMeshArea - manualArea;
  const areaDenominator = nonManualArea > 0 ? nonManualArea : totalColoredArea;

  const activeCount = activeIndices.length;
  if (activeCount === 0 || totalColoredArea <= 0) {
    return {
      clusters: [],
      palette: [],
      minDist: 255,
      snapRadius: 127.5,
      triCluster,
      totalColoredArea: 0,
      totalMeshArea,
      inertia: 0,
      shadowMergedCount: 0,
    };
  }

  // Step 1: Order-independent, histogram-seeded palette discovery (never fixed-k):
  // Accumulate exact weighted RGB sums into fine RGB histogram bins (adaptive to threshold so
  // intra-bin spread is always <= threshold / 2), sort bins by descending weight so dominant
  // colour modes seed clusters first (eliminating triangle-order sensitivity and edge-sample drift),
  // then add a new cluster whenever a bin's exact mean is farther than `threshold` (max-channel dist)
  // from every existing centroid; otherwise update the closest cluster's running mean.
  interface DistClusterState {
    id: number;
    sourceIds: number[];
    sumR: number;
    sumG: number;
    sumB: number;
    pixelCount: number;
    meanR: number;
    meanG: number;
    meanB: number;
  }

  interface HistogramBin {
    key: number;
    sumR: number;
    sumG: number;
    sumB: number;
    weight: number;
    clusterId: number;
  }

  const discovered: DistClusterState[] = [];
  const safeThreshold = Math.max(0, threshold);
  const triStep1ClusterId = new Int32Array(triCount).fill(-1);
  let nextDiscoveredId = 0;

  // Choose bin granularity so max intra-bin channel spread is at most floor(threshold / 2)
  const binShift = safeThreshold >= 6 ? 2 : safeThreshold >= 3 ? 1 : 0;
  const bins: HistogramBin[] = [];
  const triBinIdx = new Int32Array(activeCount);

  if (binShift === 2) {
    // Fast flat LUT for 64x64x64 = 262,144 bins (zero Map hashing overhead on million-tri meshes)
    const binLut = new Int32Array(1 << 18).fill(-1);
    for (let i = 0; i < activeCount; i++) {
      const t = activeIndices[i];
      const o = t * 3;
      const r = Math.max(0, Math.min(255, filledColors[o]));
      const g = Math.max(0, Math.min(255, filledColors[o + 1]));
      const b = Math.max(0, Math.min(255, filledColors[o + 2]));
      const w = sampleCounts && sampleCounts[t] > 0 ? sampleCounts[t] : 1;
      const key = ((Math.round(r) >> 2) << 12) | ((Math.round(g) >> 2) << 6) | (Math.round(b) >> 2);
      let bIdx = binLut[key];
      if (bIdx === -1) {
        bIdx = bins.length;
        binLut[key] = bIdx;
        bins.push({
          key,
          sumR: r * w,
          sumG: g * w,
          sumB: b * w,
          weight: w,
          clusterId: -1,
        });
      } else {
        const bin = bins[bIdx];
        bin.sumR += r * w;
        bin.sumG += g * w;
        bin.sumB += b * w;
        bin.weight += w;
      }
      triBinIdx[i] = bIdx;
    }
  } else {
    const binMap = new Map<number, number>();
    const bits = 8 - binShift;
    for (let i = 0; i < activeCount; i++) {
      const t = activeIndices[i];
      const o = t * 3;
      const r = Math.max(0, Math.min(255, filledColors[o]));
      const g = Math.max(0, Math.min(255, filledColors[o + 1]));
      const b = Math.max(0, Math.min(255, filledColors[o + 2]));
      const w = sampleCounts && sampleCounts[t] > 0 ? sampleCounts[t] : 1;
      const key =
        ((Math.round(r) >> binShift) << (bits * 2)) |
        ((Math.round(g) >> binShift) << bits) |
        (Math.round(b) >> binShift);
      let bIdx = binMap.get(key);
      if (bIdx === undefined) {
        bIdx = bins.length;
        binMap.set(key, bIdx);
        bins.push({
          key,
          sumR: r * w,
          sumG: g * w,
          sumB: b * w,
          weight: w,
          clusterId: -1,
        });
      } else {
        const bin = bins[bIdx];
        bin.sumR += r * w;
        bin.sumG += g * w;
        bin.sumB += b * w;
        bin.weight += w;
      }
      triBinIdx[i] = bIdx;
    }
  }

  onProgress?.({
    restart: 1,
    totalRestarts: 1,
    iteration: 1,
    maxIterations: 1,
    percent: 45,
  });

  // Process histogram bins in descending weight order (deterministic tie-break by key)
  // so major colour peaks anchor clusters before rare anti-aliased edge bins are seen.
  const sortedBinOrder = new Int32Array(bins.length);
  for (let i = 0; i < bins.length; i++) sortedBinOrder[i] = i;
  sortedBinOrder.sort((ia, ib) => {
    const diff = bins[ib].weight - bins[ia].weight;
    return diff !== 0 ? diff : bins[ia].key - bins[ib].key;
  });

  const binProgressStep = Math.max(1, Math.floor(sortedBinOrder.length / 5));
  for (let s = 0; s < sortedBinOrder.length; s++) {
    const bin = bins[sortedBinOrder[s]];
    const r = bin.sumR / bin.weight;
    const g = bin.sumG / bin.weight;
    const b = bin.sumB / bin.weight;
    const w = bin.weight;

    let bestIdx = -1;
    let bestD = Infinity;
    for (let c = 0; c < discovered.length; c++) {
      const cl = discovered[c];
      const d = maxChanRgbDist(r, g, b, cl.meanR, cl.meanG, cl.meanB);
      if (d < bestD) {
        bestD = d;
        bestIdx = c;
      }
    }

    if (bestIdx === -1 || bestD > safeThreshold) {
      const newId = nextDiscoveredId++;
      discovered.push({
        id: newId,
        sourceIds: [newId],
        sumR: bin.sumR,
        sumG: bin.sumG,
        sumB: bin.sumB,
        pixelCount: w,
        meanR: r,
        meanG: g,
        meanB: b,
      });
      bin.clusterId = newId;
    } else {
      const target = discovered[bestIdx];
      target.sumR += bin.sumR;
      target.sumG += bin.sumG;
      target.sumB += bin.sumB;
      target.pixelCount += w;
      target.meanR = target.sumR / target.pixelCount;
      target.meanG = target.sumG / target.pixelCount;
      target.meanB = target.sumB / target.pixelCount;
      bin.clusterId = target.id;
    }

    if ((s + 1) % binProgressStep === 0) {
      onProgress?.({
        restart: 1,
        totalRestarts: 1,
        iteration: 1,
        maxIterations: 1,
        percent: Math.min(80, 45 + Math.round(((s + 1) / sortedBinOrder.length) * 35)),
      });
    }
  }

  for (let i = 0; i < activeCount; i++) {
    triStep1ClusterId[activeIndices[i]] = bins[triBinIdx[i]].clusterId;
  }

  // Sort discovered clusters by pixel count descending BEFORE merging
  discovered.sort((a, b) => b.pixelCount - a.pixelCount);

  const discoveredBeforeMerge: DiscoveredClusterSnapshot[] = discovered.map((cl) => ({
    id: cl.id,
    hex: rgbBytesToHex(cl.meanR, cl.meanG, cl.meanB),
    meanRgb: [cl.meanR, cl.meanG, cl.meanB],
    pixelCount: cl.pixelCount,
  }));
  const merges: ClusterMergeStep[] = [];

  // Step 2: NEVER merge a cluster because it is small!
  // Merge ONLY when two centroids are closer than THRESHOLD (closest pair first),
  // or if cluster count exceeds maxSlots keep merging closest pair until it fits.
  const mergeClosestPair = (idxA: number, idxB: number, distance: number) => {
    const clusterCountBefore = discovered.length;
    const triggeredByThreshold = distance < safeThreshold;
    const triggeredByMaxSlots = clusterCountBefore > maxSlots;
    const triggerReason: ClusterMergeStep['triggerReason'] =
      triggeredByThreshold && triggeredByMaxSlots
        ? 'both'
        : triggeredByThreshold
          ? 'threshold'
          : 'four-slot-limit';
    const keepIdx =
      discovered[idxA].pixelCount >= discovered[idxB].pixelCount ? idxA : idxB;
    const dropIdx = keepIdx === idxA ? idxB : idxA;
    const keep = discovered[keepIdx];
    const drop = discovered[dropIdx];
    const keepSourceIds = [...keep.sourceIds];
    const dropSourceIds = [...drop.sourceIds];
    const keepMeanRgb: [number, number, number] = [keep.meanR, keep.meanG, keep.meanB];
    const keepPixelCount = keep.pixelCount;
    const dropMeanRgb: [number, number, number] = [drop.meanR, drop.meanG, drop.meanB];
    const dropPixelCount = drop.pixelCount;
    keep.sumR += drop.sumR;
    keep.sumG += drop.sumG;
    keep.sumB += drop.sumB;
    keep.pixelCount += drop.pixelCount;
    keep.meanR = keep.sumR / keep.pixelCount;
    keep.meanG = keep.sumG / keep.pixelCount;
    keep.meanB = keep.sumB / keep.pixelCount;
    keep.sourceIds.push(...drop.sourceIds);
    merges.push({
      step: merges.length + 1,
      keepId: keep.id,
      dropId: drop.id,
      keepSourceIds,
      dropSourceIds,
      keepHex: rgbBytesToHex(keepMeanRgb[0], keepMeanRgb[1], keepMeanRgb[2]),
      keepMeanRgb,
      keepPixelCount,
      dropHex: rgbBytesToHex(dropMeanRgb[0], dropMeanRgb[1], dropMeanRgb[2]),
      dropMeanRgb,
      dropPixelCount,
      distance,
      clusterCountBefore,
      triggeredByThreshold,
      triggeredByMaxSlots,
      triggerReason,
      mergedHex: rgbBytesToHex(keep.meanR, keep.meanG, keep.meanB),
      mergedMeanRgb: [keep.meanR, keep.meanG, keep.meanB],
      mergedPixelCount: keep.pixelCount,
    });
    discovered.splice(dropIdx, 1);
  };

  const totalSampleWeight = discovered.reduce((s, cl) => s + cl.pixelCount, 0);

  while (discovered.length > 1) {
    let bestI = -1;
    let bestJ = -1;
    let bestD = Infinity;
    for (let i = 0; i < discovered.length; i++) {
      for (let j = i + 1; j < discovered.length; j++) {
        const d = maxChanRgbDist(
          discovered[i].meanR,
          discovered[i].meanG,
          discovered[i].meanB,
          discovered[j].meanR,
          discovered[j].meanG,
          discovered[j].meanB
        );
        if (d < bestD) {
          bestD = d;
          bestI = i;
          bestJ = j;
        }
      }
    }
    if (bestD < safeThreshold) {
      mergeClosestPair(bestI, bestJ, bestD);
    } else if (discovered.length > maxSlots) {
      // When forced above maxSlots, absorb sub-0.3% seam noise or <5% linear edge-blend
      // clusters (e.g. White+Navy anti-aliased #8D8E96) before merging real colour regions.
      const fallbackPair =
        findMicroNoiseMergePair(discovered, totalSampleWeight, SEAM_NOISE_MAX_WEIGHT_FRACTION) ??
        findBetweenClusterBlendMergePair(
          discovered,
          totalSampleWeight,
          BETWEEN_CLUSTER_MAX_AREA_FRACTION
        );
      if (fallbackPair) {
        mergeClosestPair(fallbackPair[0], fallbackPair[1], fallbackPair[2]);
      } else {
        mergeClosestPair(bestI, bestJ, bestD);
      }
    } else {
      break;
    }
  }

  // Re-sort final clusters by pixel count descending
  discovered.sort((a, b) => b.pixelCount - a.pixelCount);

  onProgress?.({
    restart: 1,
    totalRestarts: 1,
    iteration: 1,
    maxIterations: 1,
    percent: 90,
  });

  // Step 3: Build fixed exact integer RGB palette BEFORE seeding & filling,
  // compute derived minDist and snapRadius = minDist / 2.
  const snappedPalette: PaletteRgb[] = discovered.map((cl) =>
    snapRgbByteTriplet([cl.meanR, cl.meanG, cl.meanB])
  );
  const minDist = computePaletteMinDist(snappedPalette);
  const snapRadius = computeDerivedSnapRadius(snappedPalette);

  const clusters: ReducedColorCluster[] = snappedPalette.map((rgb, idx) => {
    const exactHex = rgbBytesToHex(rgb[0], rgb[1], rgb[2]);
    return {
      clusterIndex: idx,
      centroidLab: hexToLab(exactHex),
      centroidRgb: rgb,
      hex: exactHex,
      area: 0,
      areaPercent: 0,
      triangleCount: 0,
    };
  });

  // Step 4: Quantise every directly-sampled OR weighted-filled triangle via snapToPalette (zero unknowns).
  // Any still-unassigned disconnected triangle is left for Step 5 BFS fallback.
  const seededMask = new Uint8Array(triCount);
  const seedTriCounts = new Uint32Array(clusters.length);
  for (let t = 0; t < triCount; t++) {
    if (hasManualMask && manualMask![t] === 1) continue;
    if (triStatus[t] === 0) continue;
    const o = t * 3;
    const cIdx = snapToPalette(
      [filledColors[o], filledColors[o + 1], filledColors[o + 2]],
      snappedPalette
    );
    triCluster[t] = cIdx;
    seededMask[t] = 1;
    seedTriCounts[cIdx]++;
  }

  // Guarantee every discovered palette entry anchors at least one seed triangle
  for (let c = 0; c < clusters.length; c++) {
    if (seedTriCounts[c] > 0 || activeCount === 0) continue;
    const p = snappedPalette[c];
    let bestTri = activeIndices[0];
    let bestD = Infinity;
    for (let i = 0; i < activeCount; i++) {
      const t = activeIndices[i];
      if (seedTriCounts[triCluster[t]] <= 1) continue;
      const o = t * 3;
      const d = maxChanRgbDist(
        filledColors[o],
        filledColors[o + 1],
        filledColors[o + 2],
        p[0],
        p[1],
        p[2]
      );
      if (d < bestD) {
        bestD = d;
        bestTri = t;
      }
    }
    seedTriCounts[triCluster[bestTri]]--;
    triCluster[bestTri] = c;
    seedTriCounts[c]++;
  }

  // Step 5: Propagate ONLY palette cluster slot indices via multi-source BFS (never blended colors)
  const paletteIndices = clusters.map((_, idx) => idx);
  fillSlotsMultiSourceBFS({
    positions,
    faceParts,
    slots: triCluster,
    seededMask,
    sampleCounts,
    manualMarks: manualMask,
    validPaletteIndices: paletteIndices,
  });

  let finalInertia = 0;
  for (let t = 0; t < triCount; t++) {
    if (hasManualMask && manualMask![t] === 1) continue;
    const cIdx = triCluster[t];
    if (cIdx >= 0 && cIdx < clusters.length) {
      clusters[cIdx].area += areas[t];
      clusters[cIdx].triangleCount++;
      const o = t * 3;
      const rgb = snappedPalette[cIdx];
      const dr = filledColors[o] - rgb[0];
      const dg = filledColors[o + 1] - rgb[1];
      const db = filledColors[o + 2] - rgb[2];
      finalInertia += areas[t] * (dr * dr + dg * dg + db * db);
    }
  }

  for (const cl of clusters) {
    cl.areaPercent = areaDenominator > 0 ? (cl.area / areaDenominator) * 100 : 0;
  }

  return {
    clusters,
    palette: snappedPalette,
    minDist,
    snapRadius,
    triCluster,
    totalColoredArea,
    totalMeshArea,
    inertia: finalInertia,
    shadowMergedCount: 0,
    diagnostics: {
      thresholdUsed: safeThreshold,
      maxSlots,
      discoveredBeforeMerge,
      merges,
      triStep1ClusterId,
    },
  };
}

/**
 * Convenience wrapper operating on an EditableMeshData + AiAssistTriangleProjectionData.
 */
export function reduceMeshAlbedoColors(
  mesh: EditableMeshData,
  projectionData: AiAssistTriangleProjectionData,
  onProgress?: (progress: ColorReductionProgress) => void,
  threshold: number = DEFAULT_CLUSTER_THRESHOLD
): ColorReductionResult {
  return reduceMeshAlbedoColorsFromBuffers(
    mesh.positions,
    projectionData.filledColors,
    projectionData.triStatus,
    onProgress,
    mesh.triangleManual ?? null,
    projectionData.sampleCounts,
    projectionData.rawAssigned,
    mesh.faceParts ?? null,
    threshold
  );
}

/**
 * Seeds T0..T3 slots directly from reduced cluster centroids on initial reduction.
 */
export function seedToolheadHexesFromClusters(
  clusters: readonly ReducedColorCluster[],
  fallbackHexes: readonly [string, string, string, string] = [
    '#FFFFFF',
    '#06B6D4',
    '#F97316',
    '#1E293B',
  ]
): [string, string, string, string] {
  const out: [string, string, string, string] = [...fallbackHexes];
  for (let i = 0; i < Math.min(4, clusters.length); i++) {
    out[i] = clusters[i].hex;
  }
  return out;
}

/**
 * Preserves pinned row toolhead locks across re-clustering by matching previous pinned centroids
 * to the closest unmatched new clusters.
 */
export function carryPinsAcrossRecluster(
  prevRows: readonly ClusterToolheadRow[],
  newClusters: readonly ReducedColorCluster[]
): Record<number, ToolheadId> {
  const pinnedEntries = prevRows.filter((r) => r.pinned);
  if (pinnedEntries.length === 0 || newClusters.length === 0) return {};

  const nextPins: Record<number, ToolheadId> = {};
  const usedNewCluster = new Set<number>();
  const usedToolheads = new Set<ToolheadId>();

  for (const prev of pinnedEntries) {
    if (usedToolheads.has(prev.toolhead)) continue;
    let bestNewIdx = -1;
    let bestDe = Infinity;
    for (let i = 0; i < newClusters.length; i++) {
      if (usedNewCluster.has(i)) continue;
      const de = deltaE76(prev.centroidLab, newClusters[i].centroidLab);
      if (de < bestDe) {
        bestDe = de;
        bestNewIdx = i;
      }
    }
    if (bestNewIdx !== -1) {
      usedNewCluster.add(bestNewIdx);
      usedToolheads.add(prev.toolhead);
      nextPins[bestNewIdx] = prev.toolhead;
    }
  }

  return nextPins;
}

/**
 * Maps each cluster (<= 4) injectively 1:1 to T0..T3 minimizing area-weighted delta-E,
 * while respecting pinned rows.
 */
export function assignClustersToToolheads(
  reduction: ColorReductionResult,
  toolheadHexes: readonly [string, string, string, string],
  pinnedMap: Record<number, ToolheadId> = {}
): ToolheadAssignmentResult {
  const { clusters, triCluster } = reduction;
  const k = clusters.length;
  const triCount = triCluster.length;
  const triToolheads = new Uint8Array(triCount).fill(255);

  if (k === 0) {
    return {
      rows: [],
      clusterToToolhead: [],
      triToolheads,
      toolheadsInUseCount: 0,
    };
  }

  const thLabs = toolheadHexes.map((h) => hexToLab(h));
  const assignedTh: Array<ToolheadId | null> = new Array(k).fill(null);
  const usedTh = new Set<ToolheadId>();

  // 1. Honor pinned rows first
  for (let i = 0; i < k; i++) {
    const pinnedTh = pinnedMap[i];
    if (pinnedTh !== undefined && !usedTh.has(pinnedTh)) {
      assignedTh[i] = pinnedTh;
      usedTh.add(pinnedTh);
    }
  }

  // 2. Optimal injective assignment of remaining clusters to remaining toolheads minimizing area * deltaE
  const unpinnedClusterIndices: number[] = [];
  for (let i = 0; i < k; i++) {
    if (assignedTh[i] === null) unpinnedClusterIndices.push(i);
  }
  const availableTh: ToolheadId[] = ([0, 1, 2, 3] as ToolheadId[]).filter(
    (th) => !usedTh.has(th)
  );

  if (unpinnedClusterIndices.length > 0) {
    let bestCost = Infinity;
    let bestPerm: ToolheadId[] = [];
    const chosen: ToolheadId[] = [];
    const thTaken = new Set<ToolheadId>();

    const search = (depth: number, costSoFar: number) => {
      if (costSoFar >= bestCost) return;
      if (depth === unpinnedClusterIndices.length) {
        bestCost = costSoFar;
        bestPerm = [...chosen];
        return;
      }
      const cIdx = unpinnedClusterIndices[depth];
      const cl = clusters[cIdx];
      for (const th of availableTh) {
        if (thTaken.has(th)) continue;
        thTaken.add(th);
        chosen.push(th);
        const stepCost = cl.area * deltaE76(cl.centroidLab, thLabs[th]);
        search(depth + 1, costSoFar + stepCost);
        chosen.pop();
        thTaken.delete(th);
      }
    };

    search(0, 0);
    unpinnedClusterIndices.forEach((cIdx, pos) => {
      assignedTh[cIdx] = bestPerm[pos];
    });
  }

  const clusterToToolhead = assignedTh.map((th) => (th ?? 0) as ToolheadId);
  for (let t = 0; t < triCount; t++) {
    const cIdx = triCluster[t];
    if (cIdx >= 0 && cIdx < k) {
      triToolheads[t] = clusterToToolhead[cIdx];
    }
  }

  const rows: ClusterToolheadRow[] = clusters.map((cl, i) => {
    const th = clusterToToolhead[i];
    return {
      clusterIndex: i,
      clusterHex: cl.hex,
      centroidLab: cl.centroidLab,
      area: cl.area,
      areaPercent: cl.areaPercent,
      triangleCount: cl.triangleCount,
      toolhead: th,
      toolheadHex: toolheadHexes[th],
      deltaE: deltaE76(cl.centroidLab, thLabs[th]),
      pinned: pinnedMap[i] !== undefined,
      mergeNote: cl.mergeNote,
    };
  });

  return {
    rows,
    clusterToToolhead,
    triToolheads,
    toolheadsInUseCount: k,
  };
}

/** Builds only the per-triangle toolhead buffer from cluster indices + slot mapping. */
export function buildTriToolheadsFromMapping(
  triCluster: Int16Array,
  clusterCount: number,
  clusterToToolhead: readonly ToolheadId[]
): Uint8Array {
  const triCount = triCluster.length;
  const triToolheads = new Uint8Array(triCount).fill(255);
  for (let t = 0; t < triCount; t++) {
    const cIdx = triCluster[t];
    if (cIdx >= 0 && cIdx < clusterCount) {
      triToolheads[t] = clusterToToolhead[cIdx] ?? 0;
    }
  }
  return triToolheads;
}

/**
 * Rebuilds ClusterToolheadRow metrics & per-triangle toolhead buffer from an explicit mapping
 * (e.g. after a user dropdown swap or toolhead colour edit).
 */
export function buildAssignmentResultFromMapping(
  reduction: ColorReductionResult,
  clusterToToolhead: readonly ToolheadId[],
  toolheadHexes: readonly [string, string, string, string],
  pinnedMap: Record<number, ToolheadId>,
  cachedTriToolheads?: Uint8Array | null
): ToolheadAssignmentResult {
  const { clusters, triCluster } = reduction;
  const k = clusters.length;
  const triCount = triCluster.length;
  const thLabs = toolheadHexes.map((h) => hexToLab(h));
  const triToolheads =
    cachedTriToolheads && cachedTriToolheads.length === triCount
      ? cachedTriToolheads
      : buildTriToolheadsFromMapping(triCluster, k, clusterToToolhead);

  const rows: ClusterToolheadRow[] = clusters.map((cl, i) => {
    const th = (clusterToToolhead[i] ?? 0) as ToolheadId;
    return {
      clusterIndex: i,
      clusterHex: cl.hex,
      centroidLab: cl.centroidLab,
      area: cl.area,
      areaPercent: cl.areaPercent,
      triangleCount: cl.triangleCount,
      toolhead: th,
      toolheadHex: toolheadHexes[th],
      deltaE: deltaE76(cl.centroidLab, thLabs[th]),
      pinned: pinnedMap[i] !== undefined,
      mergeNote: cl.mergeNote,
    };
  });

  return {
    rows,
    clusterToToolhead: [...clusterToToolhead],
    triToolheads,
    toolheadsInUseCount: new Set(clusterToToolhead.slice(0, k)).size,
  };
}

/**
 * Assigns `clusterIdx` to `targetToolhead` without merging or swapping:
 * - Leaves all cluster rows, area percentages, and other clusters untouched.
 * - Multiple clusters may reference the same slot; both render in that slot's colour.
 * - Never modifies any slot's own colour.
 */
export function assignClusterToToolheadSlot(
  currentMapping: readonly ToolheadId[],
  clusterIdx: number,
  targetToolhead: ToolheadId,
  pinnedMap: Record<number, ToolheadId>
): {
  nextMapping: ToolheadId[];
  nextPinnedMap: Record<number, ToolheadId>;
} {
  const nextMapping = [...currentMapping];
  const nextPinnedMap = { ...pinnedMap };
  if (clusterIdx < 0 || clusterIdx >= nextMapping.length) {
    return { nextMapping, nextPinnedMap };
  }
  nextMapping[clusterIdx] = targetToolhead;
  if (nextPinnedMap[clusterIdx] !== undefined) {
    nextPinnedMap[clusterIdx] = targetToolhead;
  }
  return { nextMapping, nextPinnedMap };
}

/**
 * Updates the shared printer T0..T3 toolhead slots from reduced clusters while leaving
 * `filament` (material type) unchanged:
 * - On first run: seeds T0..T(k-1) from exact cluster centroids (`Custom T0`..`Custom T3`) so delta-E = 0.
 * - On subsequent re-cluster: resets only unpinned slots to their new centroids, keeping pinned slots locked.
 */
export function reconcileToolheadsWithReduction(
  prevSlots: readonly ToolheadSlot[],
  reduction: ColorReductionResult,
  pinnedMap: Record<number, ToolheadId>,
  isFirstRun: boolean,
  prevClusterToToolhead?: readonly ToolheadId[]
): {
  nextSlots: ToolheadSlot[];
  clusterToToolhead: ToolheadId[];
} {
  const nextSlots = prevSlots.map((s) => ({ ...s }));
  const { clusters } = reduction;
  if (clusters.length === 0) {
    return { nextSlots, clusterToToolhead: [] };
  }

  if (isFirstRun) {
    const clusterToToolhead = clusters.map((_, i) => i as ToolheadId);
    for (let i = 0; i < clusters.length && i < nextSlots.length; i++) {
      nextSlots[i] = {
        ...nextSlots[i],
        color: clusters[i].hex,
        name: `Custom T${i}`,
      };
    }
    return { nextSlots, clusterToToolhead };
  }

  const clusterToToolhead = new Array<ToolheadId>(clusters.length);
  const used = new Set<ToolheadId>();
  const isAssigned = new Array<boolean>(clusters.length).fill(false);

  // Reserve pinned clusters on their pinned toolheads without altering those slots.
  for (let cIdx = 0; cIdx < clusters.length; cIdx++) {
    const pinnedTh = pinnedMap[cIdx];
    if (pinnedTh !== undefined && !used.has(pinnedTh)) {
      clusterToToolhead[cIdx] = pinnedTh;
      used.add(pinnedTh);
      isAssigned[cIdx] = true;
    }
  }

  // Assign unpinned clusters to free slots (preferring previous slot or cluster index) and reset them.
  for (let cIdx = 0; cIdx < clusters.length; cIdx++) {
    if (isAssigned[cIdx]) continue;
    let th: ToolheadId | undefined;
    const prevTh = prevClusterToToolhead?.[cIdx];
    if (prevTh !== undefined && !used.has(prevTh)) {
      th = prevTh;
    } else if (cIdx < 4 && !used.has(cIdx as ToolheadId)) {
      th = cIdx as ToolheadId;
    } else {
      for (const candidate of [0, 1, 2, 3] as const) {
        if (!used.has(candidate)) {
          th = candidate;
          break;
        }
      }
    }
    if (th === undefined) th = 0;
    clusterToToolhead[cIdx] = th;
    used.add(th);
    if (th < nextSlots.length) {
      nextSlots[th] = {
        ...nextSlots[th],
        color: clusters[cIdx].hex,
        name: `Custom T${th}`,
      };
    }
  }

  return { nextSlots, clusterToToolhead };
}
