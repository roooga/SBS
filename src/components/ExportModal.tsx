import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileArchive,
  Layers,
  PackageCheck,
  Sliders,
  X,
} from 'lucide-react';
import { SNAPMAKER_U1 } from '../constants/snapmakerU1';
import { centerAndDropToPlate, repairMeshData, scaleMeshUniform } from '../core/meshUtils';
import {
  exportAsciiSTL,
  exportBinarySTL,
  exportPerToolheadSTLs,
} from '../core/stlIO';
import { export3MF } from '../core/threemfIO';
import {
  adaptPrintSettingsForSnapmakerU1,
  Imported3MFPrintSettings,
} from '../core/u1ProfileAdapter';
import { EditableMeshData, MeshStats, ToolheadSlot } from '../types/studio';

interface ExportModalProps {
  isOpen: boolean;
  meshData: EditableMeshData;
  stats: MeshStats;
  toolheads: ToolheadSlot[];
  importedPrintSettings?: Imported3MFPrintSettings | null;
  onClose: () => void;
  onStatusToast: (msg: string) => void;
  onFitToPlate: () => void;
}

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

export const ExportModal: React.FC<ExportModalProps> = ({
  isOpen,
  meshData,
  stats,
  toolheads,
  importedPrintSettings,
  onClose,
  onStatusToast,
  onFitToPlate,
}) => {
  const [exportName, setExportName] = useState(() =>
    meshData.name.toLowerCase().replace(/[^a-z0-9_-]+/g, '_') || 'snapmaker_u1_model'
  );

  useEffect(() => {
    if (isOpen) {
      setExportName(
        meshData.name.toLowerCase().replace(/[^a-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '') ||
          'snapmaker_u1_model'
      );
      setExportError(null);
      setExportStatus(null);
    }
  }, [isOpen, meshData.name]);
  const [autoRepairOnExport, setAutoRepairOnExport] = useState(true);
  const [centerOnBed, setCenterOnBed] = useState(true);
  const [embedU1Profile, setEmbedU1Profile] = useState(true);
  const [transferPrintSettings, setTransferPrintSettings] = useState(true);
  const [autoFitOversized, setAutoFitOversized] = useState(true);
  const [stlFormat, setStlFormat] = useState<'binary' | 'ascii'>('binary');
  const [separateStlPerColor, setSeparateStlPerColor] = useState(false);
  const [busy, setBusy] = useState(false);
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  const u1Adaptation = useMemo(
    () => adaptPrintSettingsForSnapmakerU1(importedPrintSettings, toolheads),
    [importedPrintSettings, toolheads]
  );
  const hasImportedPrintSettings = Boolean(
    importedPrintSettings &&
      ((importedPrintSettings.rawProjectSettings &&
        Object.keys(importedPrintSettings.rawProjectSettings).length > 0) ||
        (importedPrintSettings.objectOverrides &&
          Object.keys(importedPrintSettings.objectOverrides).length > 0))
  );

  if (!isOpen) return null;

  const totalTris = Math.max(1, stats.triangleCount);
  const safeBase = exportName.trim().replace(/[^a-zA-Z0-9_-]/g, '_') || 'model';
  const maxDim = Math.max(stats.dimensions[0], stats.dimensions[1], stats.dimensions[2]);
  const willAutoFit = !stats.fitsBuildVolume && autoFitOversized && maxDim > 0;
  const exportScaleFactor = willAutoFit ? 250 / maxDim : 1;
  const exportDimensions: [number, number, number] = [
    stats.dimensions[0] * exportScaleFactor,
    stats.dimensions[1] * exportScaleFactor,
    stats.dimensions[2] * exportScaleFactor,
  ];
  const exportFitsPlate = stats.fitsBuildVolume || willAutoFit;

  const getPreparedMesh = (): EditableMeshData => {
    let prepared = autoRepairOnExport ? repairMeshData(meshData).repaired : meshData;
    if (willAutoFit) {
      prepared = scaleMeshUniform(centerAndDropToPlate(prepared), exportScaleFactor);
    }
    return prepared;
  };

  const yieldToUi = () => new Promise<void>((resolve) => setTimeout(resolve, 30));

  const handleExport3MF = async () => {
    setBusy(true);
    setExportError(null);
    setExportStatus(
      autoRepairOnExport
        ? `Repairing & preparing ${totalTris.toLocaleString()} triangles...`
        : `Packing ${totalTris.toLocaleString()} triangles into .3MF...`
    );
    await yieldToUi();
    try {
      const prepared = getPreparedMesh();
      setExportStatus(`Compressing ${safeBase}.3mf...`);
      await yieldToUi();
      const blob = await export3MF(prepared, toolheads, {
        centerOnBuildPlate: centerOnBed,
        includeProjectSettings: embedU1Profile,
        importedPrintSettings,
        transferPrintSettings,
      });
      triggerDownload(blob, `${safeBase}.3mf`);
      const sizeMb = (blob.size / (1024 * 1024)).toFixed(1);
      const okMsg = `Exported ${safeBase}.3mf (${sizeMb} MB — Snapmaker U1 4-Toolhead Ready)`;
      setExportStatus(okMsg);
      onStatusToast(okMsg);
    } catch (err) {
      const msg = (err as Error)?.message || String(err);
      console.error('[ExportModal] 3MF export failed:', err);
      setExportStatus(null);
      setExportError(`3MF export failed: ${msg}`);
      onStatusToast(`3MF export failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleExportSTL = async () => {
    setBusy(true);
    setExportError(null);
    setExportStatus(`Preparing ${safeBase}.stl...`);
    await yieldToUi();
    try {
      const prepared = getPreparedMesh();
      if (separateStlPerColor) {
        const parts = exportPerToolheadSTLs(prepared, toolheads, safeBase);
        parts.forEach((part, idx) => {
          setTimeout(() => {
            triggerDownload(
              new Blob([part.buffer], { type: 'application/octet-stream' }),
              part.filename
            );
          }, idx * 180);
        });
        const okMsg = `Exported ${parts.length} aligned STL files (${parts.map((p) => p.filename).join(', ')})`;
        setExportStatus(okMsg);
        onStatusToast(okMsg);
      } else if (stlFormat === 'binary') {
        const buf = exportBinarySTL(prepared);
        triggerDownload(
          new Blob([buf], { type: 'application/octet-stream' }),
          `${safeBase}.stl`
        );
        const okMsg = `Exported unified Binary STL: ${safeBase}.stl`;
        setExportStatus(okMsg);
        onStatusToast(okMsg);
      } else {
        const ascii = exportAsciiSTL(prepared);
        triggerDownload(new Blob([ascii], { type: 'text/plain' }), `${safeBase}.stl`);
        const okMsg = `Exported unified ASCII STL: ${safeBase}.stl`;
        setExportStatus(okMsg);
        onStatusToast(okMsg);
      }
    } catch (err) {
      const msg = (err as Error)?.message || String(err);
      console.error('[ExportModal] STL export failed:', err);
      setExportStatus(null);
      setExportError(`STL export failed: ${msg}`);
      onStatusToast(`STL export failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title-group">
            <PackageCheck className="w-5 h-5 text-cyan-400" />
            <div>
              <h2>Export for Snapmaker U1</h2>
              <p>Slicer-ready multi-toolhead .3mf &amp; .stl export</p>
            </div>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="modal-body">
          {/* Model Filename */}
          <div className="field-row">
            <label htmlFor="export-filename">Export Base Name</label>
            <input
              id="export-filename"
              type="text"
              className="cad-input"
              value={exportName}
              onChange={(e) => setExportName(e.target.value)}
            />
          </div>

          {/* Geometry & Printability Summary */}
          <div className="export-summary-grid">
            <div className="summary-stat">
              <span className="stat-label">Triangles</span>
              <span className="stat-value mono">{stats.triangleCount.toLocaleString()}</span>
            </div>
            <div className="summary-stat">
              <span className="stat-label">
                {willAutoFit ? 'Export Size (Auto-Fit)' : 'Dimensions (X × Y × Z)'}
              </span>
              <span className="stat-value mono">
                {exportDimensions[0].toFixed(1)} × {exportDimensions[1].toFixed(1)} ×{' '}
                {exportDimensions[2].toFixed(1)} mm
              </span>
            </div>
            <div className="summary-stat">
              <span className="stat-label">Build Volume ({SNAPMAKER_U1.buildVolume.x}³)</span>
              <span
                className={`stat-value flex items-center gap-1 ${
                  exportFitsPlate ? 'text-emerald-400' : 'text-amber-400'
                }`}
              >
                {exportFitsPlate ? (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5" />{' '}
                    {willAutoFit ? `Fits Plate (${(exportScaleFactor * 100).toFixed(0)}%)` : 'Fits Plate'}
                  </>
                ) : (
                  <>
                    <AlertTriangle className="w-3.5 h-3.5" /> Exceeds 270mm
                  </>
                )}
              </span>
            </div>
            <div className="summary-stat">
              <span className="stat-label">Topology</span>
              <span className="stat-value mono">
                {stats.nonManifoldEdges === 0 && stats.invertedNormals === 0
                  ? 'Watertight Manifold'
                  : `${stats.nonManifoldEdges} boundary / ${stats.invertedNormals} flipped`}
              </span>
            </div>
          </div>

          {!stats.fitsBuildVolume && (
            <div className="export-oversize-banner">
              <div className="flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-amber-400" />
                <span>
                  Model exceeds the 270×270×270 mm Snapmaker U1 plate (
                  {stats.dimensions[0].toFixed(1)} × {stats.dimensions[1].toFixed(1)} ×{' '}
                  {stats.dimensions[2].toFixed(1)} mm).
                </span>
              </div>
              <button type="button" className="warn-pill-btn" onClick={onFitToPlate}>
                Scale to Fit 270mm Plate
              </button>
            </div>
          )}

          {/* Color Zone Summary */}
          <div className="section-box">
            <div className="section-box-header">
              <Layers className="w-4 h-4 text-cyan-400" />
              <span>Snapmaker U1 Color Zones (No Purge Tower Bloat)</span>
            </div>
            <div className="zone-list">
              {toolheads.map((slot) => {
                const count = stats.toolheadTriangles[slot.id];
                const pct = ((count / totalTris) * 100).toFixed(1);
                return (
                  <div key={slot.id} className="zone-row">
                    <span
                      className="zone-swatch"
                      style={{ backgroundColor: slot.color }}
                    />
                    <span className="zone-code mono">{slot.code}</span>
                    <span className="zone-name">
                      {slot.name} ({slot.filament})
                    </span>
                    <span className="zone-ext mono">Extruder {slot.extruderNumber}</span>
                    <span className="zone-count mono">
                      {count.toLocaleString()} tris ({pct}%)
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Pre-export options */}
          <div className="checkbox-stack">
            <label className="cad-checkbox">
              <input
                type="checkbox"
                checked={autoRepairOnExport}
                onChange={(e) => setAutoRepairOnExport(e.target.checked)}
              />
              <span>Auto-repair degenerate faces &amp; normal winding before export</span>
            </label>
            <label className="cad-checkbox">
              <input
                type="checkbox"
                checked={centerOnBed}
                onChange={(e) => setCenterOnBed(e.target.checked)}
              />
              <span>Center model on Snapmaker U1 bed (135, 135, 0 mm) in .3mf</span>
            </label>
            <label className="cad-checkbox">
              <input
                type="checkbox"
                checked={embedU1Profile}
                onChange={(e) => setEmbedU1Profile(e.target.checked)}
              />
              <span>Embed Snapmaker U1 (0.4 mm nozzle &amp; 270 mm bed) profile in .3mf</span>
            </label>
            {hasImportedPrintSettings && embedU1Profile && (
              <label className="cad-checkbox">
                <input
                  type="checkbox"
                  checked={transferPrintSettings}
                  onChange={(e) => setTransferPrintSettings(e.target.checked)}
                />
                <span>
                  Transfer &amp; auto-adapt original .3mf print settings for Snapmaker U1
                </span>
              </label>
            )}
            {!stats.fitsBuildVolume && (
              <label className="cad-checkbox">
                <input
                  type="checkbox"
                  checked={autoFitOversized}
                  onChange={(e) => setAutoFitOversized(e.target.checked)}
                />
                <span>
                  Auto-scale oversized export to fit Snapmaker U1 plate (250 mm max,{' '}
                  {(exportScaleFactor * 100).toFixed(1)}%)
                </span>
              </label>
            )}
          </div>

          {hasImportedPrintSettings && embedU1Profile && transferPrintSettings && (
            <div className="section-box">
              <div className="section-box-header">
                <Sliders className="w-4 h-4 text-cyan-400" />
                <span>
                  Original Print Settings Review
                  {u1Adaptation.sourcePrinter ? ` (${u1Adaptation.sourcePrinter})` : ''}
                </span>
              </div>
              {u1Adaptation.preservedSummary.length > 0 && (
                <div className="text-xs text-slate-300 mb-1.5">
                  <strong>Transferred:</strong> {u1Adaptation.preservedSummary.join(' · ')}
                </div>
              )}
              {u1Adaptation.adaptations.length > 0 ? (
                <ul className="text-xs text-amber-300/90 space-y-0.5 list-disc pl-4">
                  {u1Adaptation.adaptations.map((note, idx) => (
                    <li key={idx}>{note}</li>
                  ))}
                </ul>
              ) : (
                <div className="text-xs text-emerald-400">
                  All imported settings are already Snapmaker U1 compatible.
                </div>
              )}
            </div>
          )}

          {exportError && (
            <div className="mb-3 rounded border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 text-red-400" />
              <span>{exportError}</span>
            </div>
          )}
          {!exportError && exportStatus && (
            <div className="mb-3 rounded border border-cyan-500/30 bg-cyan-500/10 px-3 py-2 text-xs text-cyan-200 flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 shrink-0 text-cyan-400" />
              <span>{exportStatus}</span>
            </div>
          )}

          {/* Primary 3MF vs STL Export Cards */}
          <div className="export-actions-grid">
            <div className="export-card export-card-primary">
              <div className="export-card-head">
                <FileArchive className="w-5 h-5 text-cyan-400" />
                <div>
                  <h3>Multi-Color .3MF (Recommended)</h3>
                  <p>
                    Embeds 3MF <code>&lt;basematerials&gt;</code> + OrcaSlicer{' '}
                    <code>paint_color</code> &amp; <code>mmu_segmentation</code> mapped to
                    Toolheads 1–4.
                  </p>
                </div>
              </div>
              <button
                type="button"
                className="btn-primary w-full"
                disabled={busy || stats.triangleCount === 0}
                onClick={handleExport3MF}
              >
                <Download className="w-4 h-4" />
                {busy ? 'Exporting .3MF...' : `Download ${safeBase}.3mf`}
              </button>
            </div>

            <div className="export-card">
              <div className="export-card-head">
                <Download className="w-5 h-5 text-slate-300" />
                <div>
                  <h3>.STL Export</h3>
                  <p>Unified watertight mesh or split per-toolhead files sharing origin.</p>
                </div>
              </div>

              <div className="stl-controls">
                <div className="segmented-row">
                  <button
                    type="button"
                    className={`seg-btn ${stlFormat === 'binary' ? 'active' : ''}`}
                    onClick={() => setStlFormat('binary')}
                  >
                    Binary STL
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${stlFormat === 'ascii' ? 'active' : ''}`}
                    onClick={() => setStlFormat('ascii')}
                  >
                    ASCII STL
                  </button>
                </div>

                <label className="cad-checkbox">
                  <input
                    type="checkbox"
                    checked={separateStlPerColor}
                    onChange={(e) => setSeparateStlPerColor(e.target.checked)}
                  />
                  <span>
                    Export separate STL per color (for manual multi-part alignment)
                  </span>
                </label>

                {separateStlPerColor && (
                  <div className="split-preview mono">
                    Outputs:{' '}
                    {toolheads
                      .filter((t) => stats.toolheadTriangles[t.id] > 0)
                      .map((t) => `${safeBase}_${t.code}.stl`)
                      .join(', ') || 'none'}
                  </div>
                )}
              </div>

              <button
                type="button"
                className="btn-secondary w-full"
                disabled={busy || stats.triangleCount === 0}
                onClick={handleExportSTL}
              >
                <Download className="w-4 h-4" />
                {separateStlPerColor
                  ? 'Download Aligned Per-Color STLs'
                  : `Download ${safeBase}.stl`}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
