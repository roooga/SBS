import { ColorReductionResult } from './aiAssistColorReduce';
import { AiAssistTriangleProjectionData } from './aiAssistImportEngine';
import { rgbBytesToHex } from './texturePaintEngine';

export interface AiAssistDiagnosticRoi {
  triIds: Uint32Array;
  sourceClusterHex: string;
  sourceClusterIndex: number;
  sourceViews: string[];
  capturedAtIso: string;
}

export interface AiAssistDiagnosticRunCapture {
  assignedViews: string[];
  threshold: number;
  preReductionFilledColors: Float32Array;
  capturedAtIso: string;
}

function isRedGarmentSample(r: number, g: number, b: number): boolean {
  return r >= 100 && r > g * 1.6 && r > b * 1.6;
}

function fmtRgbFloat(rgb: readonly [number, number, number]): string {
  return `[${rgb[0].toFixed(2)}, ${rgb[1].toFixed(2)}, ${rgb[2].toFixed(2)}]`;
}

/**
 * Formats a read-only plain-text diagnostic export for a captured vest/trouser ROI
 * from a real Re-cluster run (direct samples only; Fill triangles excluded from rows/histogram).
 */
export function buildAiAssistSampleDiagnosticReport(params: {
  runLabel: string;
  roi: AiAssistDiagnosticRoi;
  runCapture: AiAssistDiagnosticRunCapture;
  projectionData: AiAssistTriangleProjectionData;
  reduction: ColorReductionResult;
}): string {
  const { runLabel, roi, runCapture, projectionData, reduction } = params;
  const { rawAssigned, sampleCounts, rawSourceViewIdx, viewLabels, triStatus } = projectionData;
  const inputColors =
    runCapture.preReductionFilledColors.length === projectionData.totalTriangles * 3
      ? runCapture.preReductionFilledColors
      : projectionData.rawColors;
  const diag = reduction.diagnostics;
  const triStep1 = diag?.triStep1ClusterId;

  let directCount = 0;
  let noDirectCount = 0;
  let fillCountInRoi = 0;
  let redDirectCount = 0;
  const countByView = new Map<string, number>();
  const colorHist = new Map<number, { r: number; g: number; b: number; count: number }>();
  const roiStep1ClusterCounts = new Map<number, number>();
  const redStep1ClusterCounts = new Map<number, number>();
  const sampleRows: string[] = [];

  for (let i = 0; i < roi.triIds.length; i++) {
    const t = roi.triIds[i];
    if (t >= rawAssigned.length) continue;

    if (rawAssigned[t] !== 1) {
      noDirectCount++;
      if (triStatus[t] === 2) fillCountInRoi++;
      continue;
    }

    directCount++;
    const o = t * 3;
    const r = Math.max(0, Math.min(255, Math.round(inputColors[o])));
    const g = Math.max(0, Math.min(255, Math.round(inputColors[o + 1])));
    const b = Math.max(0, Math.min(255, Math.round(inputColors[o + 2])));
    const hex = rgbBytesToHex(r, g, b);
    const weight = sampleCounts[t] > 0 ? sampleCounts[t] : 1;

    const vIdx = rawSourceViewIdx && t < rawSourceViewIdx.length ? rawSourceViewIdx[t] : -1;
    const sourceView =
      vIdx >= 0 && viewLabels && vIdx < viewLabels.length ? viewLabels[vIdx] : 'unknown';

    countByView.set(sourceView, (countByView.get(sourceView) ?? 0) + 1);

    const key = (r << 16) | (g << 8) | b;
    const prev = colorHist.get(key);
    if (prev) {
      prev.count++;
    } else {
      colorHist.set(key, { r, g, b, count: 1 });
    }

    const s1Id = triStep1 && t < triStep1.length ? triStep1[t] : -1;
    if (s1Id >= 0) {
      roiStep1ClusterCounts.set(s1Id, (roiStep1ClusterCounts.get(s1Id) ?? 0) + 1);
    }
    if (isRedGarmentSample(r, g, b)) {
      redDirectCount++;
      if (s1Id >= 0) {
        redStep1ClusterCounts.set(s1Id, (redStep1ClusterCounts.get(s1Id) ?? 0) + 1);
      }
    }

    sampleRows.push(`${t}\t${sourceView}\t${r},${g},${b}\t${hex}\t${weight}`);
  }

  const top20Colors = Array.from(colorHist.values())
    .sort((a, b) => b.count - a.count)
    .slice(0, 20);

  const lines: string[] = [];
  lines.push(`AI ASSIST PAINT — DIAGNOSTIC SAMPLE EXPORT (${runLabel})`);
  lines.push('================================================================');
  lines.push(`Generated At: ${new Date().toISOString()}`);
  lines.push(`Run Captured At: ${runCapture.capturedAtIso}`);
  lines.push(`Threshold Used: ${runCapture.threshold}`);
  lines.push(
    `Assigned Views (${runCapture.assignedViews.length}): ${
      runCapture.assignedViews.length > 0 ? runCapture.assignedViews.join(', ') : '(none)'
    }`
  );
  lines.push('');
  lines.push('Code Verification Notes:');
  lines.push(
    '- Direct-sample vs Fill flag: rawAssigned[t] === 1 marks directly sampled triangles (triStatus[t] === 1); Fill triangles have rawAssigned[t] === 0 (triStatus[t] === 2) and are excluded from rows and histogram.'
  );
  lines.push(
    '- Input RGB buffer: pre-reduction filledColors snapshot captured before App.tsx snaps projectionData.filledColors to slot palette bytes.'
  );
  lines.push(
    '- ROI highlight mapping: Viewport3D highlights triangles where triCluster[t] === highlightedCluster.'
  );
  lines.push('');
  lines.push('Region of Interest (ROI):');
  lines.push(`- Captured from 5-view cluster hex: ${roi.sourceClusterHex} (index ${roi.sourceClusterIndex})`);
  lines.push(`- ROI views when captured: ${roi.sourceViews.join(', ') || '(none)'}`);
  lines.push(`- Total triangles in ROI: ${roi.triIds.length}`);
  lines.push('');
  lines.push('ROI Summary (Direct Samples Only):');
  lines.push(`- Direct sampled triangles (rawAssigned[t] === 1): ${directCount}`);
  lines.push(`- Triangles with NO direct sample (rawAssigned[t] !== 1): ${noDirectCount} (of which Fill triStatus===2: ${fillCountInRoi})`);
  lines.push(`- Direct red-hue samples in ROI (R>=100, R>1.6*G, R>1.6*B): ${redDirectCount}`);
  lines.push('- Direct count by source view:');
  if (countByView.size === 0) {
    lines.push('    (none)');
  } else {
    for (const [view, cnt] of Array.from(countByView.entries()).sort((a, b) => b[1] - a[1])) {
      lines.push(`    ${view}: ${cnt}`);
    }
  }

  lines.push('');
  lines.push('Top 20 Most Frequent Direct RGB Colours in ROI:');
  if (top20Colors.length === 0) {
    lines.push('  (no direct samples in ROI)');
  } else {
    top20Colors.forEach((entry, idx) => {
      const hex = rgbBytesToHex(entry.r, entry.g, entry.b);
      const pct = directCount > 0 ? ((entry.count / directCount) * 100).toFixed(2) : '0.00';
      lines.push(
        `  ${String(idx + 1).padStart(2, ' ')}. ${hex}  RGB(${entry.r}, ${entry.g}, ${entry.b})  count=${entry.count} (${pct}%)`
      );
    });
  }

  lines.push('');
  lines.push('Step 1 Discovered Clusters (Immediately After Discovery, Before Pairwise Merging):');
  if (!diag || diag.discoveredBeforeMerge.length === 0) {
    lines.push('  (none)');
  } else {
    for (const cl of diag.discoveredBeforeMerge) {
      const roiHits = roiStep1ClusterCounts.get(cl.id) ?? 0;
      const redHits = redStep1ClusterCounts.get(cl.id) ?? 0;
      lines.push(
        `  id=${cl.id}  ${cl.hex}  meanRgb=${fmtRgbFloat(cl.meanRgb)}  weight(pixelCount)=${cl.pixelCount}  roiDirectTris=${roiHits}  redRoiTris=${redHits}`
      );
    }
  }

  lines.push('');
  lines.push('Step 2 Pairwise Merges:');
  if (!diag || diag.merges.length === 0) {
    lines.push('  (no merges occurred)');
  } else {
    for (const m of diag.merges) {
      const touchesRoi =
        m.keepSourceIds.some((id) => (roiStep1ClusterCounts.get(id) ?? 0) > 0) ||
        m.dropSourceIds.some((id) => (roiStep1ClusterCounts.get(id) ?? 0) > 0);
      const touchesRedRoi =
        m.keepSourceIds.some((id) => (redStep1ClusterCounts.get(id) ?? 0) > 0) ||
        m.dropSourceIds.some((id) => (redStep1ClusterCounts.get(id) ?? 0) > 0);
      const tag = touchesRedRoi ? '[RED-ROI]' : touchesRoi ? '[ROI]' : '[OTHER]';
      lines.push(
        `  Step ${m.step} ${tag} (clustersBefore=${m.clusterCountBefore}): ` +
          `keep(id=${m.keepId}, ${m.keepHex}, ${fmtRgbFloat(m.keepMeanRgb)}, w=${m.keepPixelCount}) + ` +
          `drop(id=${m.dropId}, ${m.dropHex}, ${fmtRgbFloat(m.dropMeanRgb)}, w=${m.dropPixelCount}) ` +
          `-> ${m.mergedHex} (${fmtRgbFloat(m.mergedMeanRgb)}, w=${m.mergedPixelCount}) | ` +
          `dist=${m.distance.toFixed(3)} | trigger=${m.triggerReason} ` +
          `(threshold<${diag.thresholdUsed}: ${m.triggeredByThreshold}, >${diag.maxSlots}slots: ${m.triggeredByMaxSlots})`
      );
    }
  }

  if (redDirectCount === 0) {
    lines.push('');
    lines.push('Red Garment Sample Check: No direct red samples found in ROI input.');
  } else if (diag) {
    const redClusterIds = Array.from(redStep1ClusterCounts.keys());
    const redMerges = diag.merges.filter(
      (m) =>
        m.keepSourceIds.some((id) => redStep1ClusterCounts.has(id)) ||
        m.dropSourceIds.some((id) => redStep1ClusterCounts.has(id))
    );
    lines.push('');
    lines.push(
      `Red Garment Cluster Merge Summary (Step-1 cluster IDs with direct red ROI samples: [${redClusterIds.join(', ')}]):`
    );
    if (redMerges.length === 0) {
      lines.push('  No Step 2 merge involved a cluster containing direct red ROI samples.');
    } else {
      for (const m of redMerges) {
        lines.push(
          `  Merge #${m.step}: ${m.keepHex} ${fmtRgbFloat(m.keepMeanRgb)} (w=${m.keepPixelCount}) + ` +
            `${m.dropHex} ${fmtRgbFloat(m.dropMeanRgb)} (w=${m.dropPixelCount}) -> ` +
            `${m.mergedHex} | distance=${m.distance.toFixed(3)} | triggeredBy=${m.triggerReason}`
        );
      }
    }
  }

  lines.push('');
  lines.push(
    `Final Palette (${reduction.clusters.length} clusters, minDist=${reduction.minDist}, snapRadius=${reduction.snapRadius.toFixed(1)}):`
  );
  for (const cl of reduction.clusters) {
    lines.push(
      `  cluster[${cl.clusterIndex}]  ${cl.hex}  rgb=[${cl.centroidRgb.join(', ')}]  tris=${cl.triangleCount}  area=${cl.areaPercent.toFixed(2)}%`
    );
  }

  lines.push('');
  lines.push(`Directly Sampled ROI Triangles (${sampleRows.length} rows):`);
  lines.push('triangleId\tsourceView\trgb\thex\tsampleWeight');
  for (const row of sampleRows) {
    lines.push(row);
  }

  return lines.join('\n') + '\n';
}

export function downloadTextFile(filename: string, content: string): void {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
