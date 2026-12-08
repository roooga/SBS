import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Brush,
  CheckCircle2,
  Compass,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  Grid3x3,
  ImagePlus,
  Layers,
  MousePointerClick,
  Move3d,
  PaintBucket,
  Pencil,
  Redo2,
  Shuffle,
  Sparkles,
  Trash2,
  Undo2,
  Upload,
  Wrench,
  AlertTriangle,
} from 'lucide-react';
import { ColorPickerPopover } from './components/ColorPickerPopover';
import { ExportModal } from './components/ExportModal';
import { Viewport3D } from './components/Viewport3D';
import {
  DEFAULT_TOOLHEADS,
  FILAMENT_PRESET_PALETTES,
  SNAPMAKER_U1,
} from './constants/snapmakerU1';
import { manifoldCleanup } from './core/manifoldKernel';
import {
  buildModelSelectionMask,
  centerAndDropToPlate,
  cloneMeshData,
  computeMeshStats,
  extractPlateModels,
  moveMeshToPlatePoint,
  repairMeshData,
  rotateMeshAxis,
  scaleMeshAxes,
  scaleMeshUniform,
} from './core/meshUtils';
import { parseOBJ } from './core/objIO';
import { applyAxisRangePaint, generateDefaultRangeBands } from './core/paintEngine';
import {
  applyPrintableTexturePaint,
  buildCustomTextureTileFromImage,
  getPatternUsedTones,
  quantizeRgbaToSelectedColors,
  rematchPaletteColors,
  renderCustomTexturePreviewDataUrl,
  renderTexturePreviewDataUrl,
  resolveEffectiveTextureToolheadMap,
  subdivideMeshMidpoint,
  TEXTURE_LIBRARY,
} from './core/texturePaintEngine';
import { createGeometricBadgeSample } from './core/sampleModels';
import { parseSTL } from './core/stlIO';
import { parse3MF, Parsed3MFPlate } from './core/threemfIO';
import { Imported3MFPrintSettings } from './core/u1ProfileAdapter';
import {
  ActiveTool,
  CustomTextureTile,
  EditableMeshData,
  FilamentType,
  RangeAxis,
  RangeBand,
  RangeDimensionOverlay,
  SmartFillMode,
  TextureProjectionMode,
  ToolheadId,
  ToolheadSlot,
} from './types/studio';

interface HistoryEntry {
  mesh: EditableMeshData;
  label: string;
}

const MAX_HISTORY = 35;

export function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Sample & Mesh State (Preload 4-Color Articulated Geometric Badge)
  const withOriginalColors = useCallback((m: EditableMeshData): EditableMeshData => {
    if (m.originalToolheads && m.originalToolheads.length === m.faceToolheads.length) {
      return m;
    }
    return {
      ...m,
      originalToolheads: new Uint8Array(m.faceToolheads),
    };
  }, []);

  const [meshData, setMeshData] = useState<EditableMeshData>(() => {
    const m = createGeometricBadgeSample();
    return { ...m, originalToolheads: new Uint8Array(m.faceToolheads) };
  });
  const [toolheads, setToolheads] = useState<ToolheadSlot[]>(() =>
    DEFAULT_TOOLHEADS.map((t) => ({ ...t }))
  );
  const [activeToolhead, setActiveToolhead] = useState<ToolheadId>(1);
  const [activeTool, setActiveTool] = useState<ActiveTool>('brush');

  // Undo / Redo Stacks
  const [undoStack, setUndoStack] = useState<HistoryEntry[]>([]);
  const [redoStack, setRedoStack] = useState<HistoryEntry[]>([]);

  // Brush & Paint Settings
  const [brushRadius, setBrushRadius] = useState(8);
  const [brushAngleFalloff, setBrushAngleFalloff] = useState(65);
  const [precisionEditMode, setPrecisionEditMode] = useState<'color' | 'erase'>('color');
  const [precisionBrushRadius, setPrecisionBrushRadius] = useState(0);
  const [fillMode, setFillMode] = useState<SmartFillMode>('part');
  const [fillAngleThreshold, setFillAngleThreshold] = useState(35);
  const [fillMatchColor, setFillMatchColor] = useState(false);

  // Range Paint Bands (X, Y, Z)
  const [rangeAxis, setRangeAxis] = useState<RangeAxis>('z');
  const [rangeBands, setRangeBands] = useState<RangeBand[]>(() =>
    generateDefaultRangeBands(0, 21, 4)
  );
  const [pickRangeTarget, setPickRangeTarget] = useState<{
    bandIndex: number;
    field: 'min' | 'max';
  } | null>(null);
  const [rangeDimensions, setRangeDimensions] = useState<RangeDimensionOverlay[]>([]);

  // Texture Paint State
  const [texturePatternId, setTexturePatternId] = useState<string>('croc-scutes');
  const [textureScaleMm, setTextureScaleMm] = useState<number>(20);
  const [textureRotationDeg, setTextureRotationDeg] = useState<number>(0);
  const [textureSeed, setTextureSeed] = useState<number>(1337);
  const [textureProjectionMode, setTextureProjectionMode] =
    useState<TextureProjectionMode>('triplanar-smooth');
  const [texturePrintClean, setTexturePrintClean] = useState<boolean>(true);
  const [textureSolidBedBase, setTextureSolidBedBase] = useState<boolean>(true);
  const [texturePreservePainted, setTexturePreservePainted] = useState<boolean>(false);
  const [textureToolheadMap, setTextureToolheadMap] = useState<
    [ToolheadId, ToolheadId, ToolheadId, ToolheadId]
  >([0, 1, 2, 3]);
  const [textureEnabledTones, setTextureEnabledTones] = useState<
    [boolean, boolean, boolean, boolean]
  >([true, true, true, true]);
  const [customTexture, setCustomTexture] = useState<CustomTextureTile | null>(null);
  const [imageMatchPaletteId, setImageMatchPaletteId] = useState<string>('studio');
  const textureFileInputRef = useRef<HTMLInputElement | null>(null);
  const [booleanBusy, setBooleanBusy] = useState(false);

  // Viewport Visual Toggles
  const [showBuildPlate, setShowBuildPlate] = useState(true);
  const [showBuildVolume, setShowBuildVolume] = useState(true);
  const [showWireframe, setShowWireframe] = useState(false);
  const [showOverhangs, setShowOverhangs] = useState(false);
  const [showZContours, setShowZContours] = useState(false);

  // Transform & Scale Inputs
  const [transformRotAngle, setTransformRotAngle] = useState<number>(45);
  const [transformUniformScale, setTransformUniformScale] = useState<boolean>(true);
  const [scaleDraftMm, setScaleDraftMm] = useState<{ x: string; y: string; z: string }>({
    x: '0',
    y: '0',
    z: '0',
  });
  const [scaleDraftPct, setScaleDraftPct] = useState<{ x: string; y: string; z: string }>({
    x: '100',
    y: '100',
    z: '100',
  });
  const [posDraft, setPosDraft] = useState<{ x: string; y: string; z: string }>({
    x: '0',
    y: '0',
    z: '0',
  });
  const [pickPlatePointMode, setPickPlatePointMode] = useState<boolean>(false);

  // Status & Modals
  const [exportOpen, setExportOpen] = useState(false);
  const [colorPickerState, setColorPickerState] = useState<{
    slotId: ToolheadId;
    rect: { top: number; left: number; bottom: number; right: number };
  } | null>(null);
  const [hoverInfo, setHoverInfo] = useState<string | null>(null);
  const [cameraFitKey, setCameraFitKey] = useState(0);
  const [selectedModelIds, setSelectedModelIds] = useState<number[]>([]);
  const [hiddenModelIds, setHiddenModelIds] = useState<number[]>([]);
  const [editingModelId, setEditingModelId] = useState<number | null>(null);
  const [editingModelName, setEditingModelName] = useState('');
  const [pickModelMode, setPickModelMode] = useState(false);
  const [importedPlates, setImportedPlates] = useState<Parsed3MFPlate[]>([]);
  const [activePlateIndex, setActivePlateIndex] = useState(0);
  const [importedPrintSettings, setImportedPrintSettings] =
    useState<Imported3MFPrintSettings | null>(null);
  const [importingName, setImportingName] = useState<string | null>(null);
  const [toast, setToast] = useState<string>('Ready — Snapmaker U1 4-Toolhead Workspace');

  const stats = useMemo(
    () => computeMeshStats(meshData, SNAPMAKER_U1.overhangThresholdDeg),
    [meshData]
  );

  const extractedModels = useMemo(() => extractPlateModels(meshData), [meshData]);
  const plateModels = extractedModels.models;
  const effectiveSelectedModelIds = useMemo(() => {
    if (plateModels.length <= 1 || selectedModelIds.length === 0) return [] as number[];
    const validIds = new Set(plateModels.map((m) => m.id));
    const filtered = selectedModelIds.filter((id) => validIds.has(id));
    if (filtered.length === 0 || filtered.length >= plateModels.length) return [] as number[];
    return filtered;
  }, [plateModels, selectedModelIds]);
  const selectedModelIdSet = useMemo(
    () => new Set(effectiveSelectedModelIds),
    [effectiveSelectedModelIds]
  );
  const selectedModelsInfo = useMemo(
    () => plateModels.filter((m) => selectedModelIdSet.has(m.id)),
    [plateModels, selectedModelIdSet]
  );
  const selectedModelMask = useMemo(
    () =>
      buildModelSelectionMask(
        meshData,
        effectiveSelectedModelIds.length > 0 ? effectiveSelectedModelIds : null,
        extractedModels
      ),
    [meshData, effectiveSelectedModelIds, extractedModels]
  );
  const hiddenModelIdSet = useMemo(() => new Set(hiddenModelIds), [hiddenModelIds]);
  const hiddenModelMask = useMemo(() => {
    if (plateModels.length <= 1 || hiddenModelIds.length === 0) return null;
    const validHidden = hiddenModelIds.filter((id) =>
      plateModels.some((m) => m.id === id)
    );
    if (validHidden.length === 0) return null;
    return buildModelSelectionMask(meshData, validHidden, extractedModels);
  }, [meshData, plateModels, hiddenModelIds, extractedModels]);
  const { activeBoundsMin, activeBoundsMax } = useMemo(() => {
    if (selectedModelsInfo.length === 0) {
      return { activeBoundsMin: stats.boundsMin, activeBoundsMax: stats.boundsMax };
    }
    const min: [number, number, number] = [Infinity, Infinity, Infinity];
    const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (const m of selectedModelsInfo) {
      for (let a = 0; a < 3; a++) {
        if (m.boundsMin[a] < min[a]) min[a] = m.boundsMin[a];
        if (m.boundsMax[a] > max[a]) max[a] = m.boundsMax[a];
      }
    }
    return { activeBoundsMin: min, activeBoundsMax: max };
  }, [selectedModelsInfo, stats]);
  const selectedModelsLabel = useMemo(() => {
    if (selectedModelsInfo.length === 0) return null;
    if (selectedModelsInfo.length === 1) return selectedModelsInfo[0].name;
    if (selectedModelsInfo.length <= 3) {
      return selectedModelsInfo.map((m) => m.name).join(' + ');
    }
    return `${selectedModelsInfo.length} models`;
  }, [selectedModelsInfo]);
  const selectedModelsTris = useMemo(
    () => selectedModelsInfo.reduce((sum, m) => sum + m.triangleCount, 0),
    [selectedModelsInfo]
  );

  const activeDims = useMemo<[number, number, number]>(
    () => [
      Math.max(0, activeBoundsMax[0] - activeBoundsMin[0]),
      Math.max(0, activeBoundsMax[1] - activeBoundsMin[1]),
      Math.max(0, activeBoundsMax[2] - activeBoundsMin[2]),
    ],
    [activeBoundsMin, activeBoundsMax]
  );
  const activeCenter = useMemo<[number, number, number]>(
    () => [
      (activeBoundsMin[0] + activeBoundsMax[0]) / 2,
      (activeBoundsMin[1] + activeBoundsMax[1]) / 2,
      activeBoundsMin[2],
    ],
    [activeBoundsMin, activeBoundsMax]
  );

  useEffect(() => {
    setScaleDraftMm({
      x: activeDims[0].toFixed(1),
      y: activeDims[1].toFixed(1),
      z: activeDims[2].toFixed(1),
    });
    setScaleDraftPct({ x: '100', y: '100', z: '100' });
    setPosDraft({
      x: activeCenter[0].toFixed(1),
      y: activeCenter[1].toFixed(1),
      z: activeCenter[2].toFixed(1),
    });
  }, [activeDims, activeCenter]);

  useEffect(() => {
    if (plateModels.length <= 1) {
      if (selectedModelIds.length > 0) setSelectedModelIds([]);
      if (hiddenModelIds.length > 0) setHiddenModelIds([]);
      if (editingModelId !== null) setEditingModelId(null);
      if (pickModelMode) setPickModelMode(false);
    } else {
      const validIds = new Set(plateModels.map((m) => m.id));
      if (selectedModelIds.length > 0) {
        const next = selectedModelIds.filter((id) => validIds.has(id));
        if (next.length !== selectedModelIds.length || next.length >= plateModels.length) {
          setSelectedModelIds(next.length >= plateModels.length ? [] : next);
        }
      }
      if (hiddenModelIds.length > 0) {
        const nextHidden = hiddenModelIds.filter((id) => validIds.has(id));
        if (nextHidden.length !== hiddenModelIds.length) {
          setHiddenModelIds(nextHidden);
        }
      }
    }
  }, [plateModels, selectedModelIds, hiddenModelIds, editingModelId, pickModelMode]);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  const commitState = useCallback(
    (nextMesh: EditableMeshData, label: string) => {
      setUndoStack((prev) => {
        const next = [
          ...prev.slice(-(MAX_HISTORY - 1)),
          {
            mesh: cloneMeshData(meshData),
            label,
          },
        ];
        // Keep undo memory bounded under ~200 MB for large multi-plate 3MF models
        let totalBytes = 0;
        for (let i = next.length - 1; i >= 0; i--) {
          totalBytes += next[i].mesh.positions.byteLength + next[i].mesh.faceToolheads.byteLength;
          if (totalBytes > 200 * 1024 * 1024 && i > 0) {
            return next.slice(i);
          }
        }
        return next;
      });
      setRedoStack([]);
      setMeshData(nextMesh);
      showToast(label);
    },
    [meshData, showToast]
  );

  const handleToggleHideModel = useCallback(
    (modelId: number) => {
      setHiddenModelIds((prev) =>
        prev.includes(modelId) ? prev.filter((id) => id !== modelId) : [...prev, modelId]
      );
    },
    []
  );

  const handleCommitRenameModel = useCallback(
    (modelId: number, nextName: string) => {
      setEditingModelId(null);
      const clean = nextName.trim();
      const existing = plateModels.find((m) => m.id === modelId)?.name;
      if (!clean || clean === existing) return;
      const renamed: EditableMeshData = {
        ...meshData,
        facePartNames: {
          ...(meshData.facePartNames ?? {}),
          [modelId]: clean,
        },
      };
      commitState(renamed, `Renamed model to "${clean}"`);
    },
    [meshData, plateModels, commitState]
  );

  const handleUndo = useCallback(() => {
    setUndoStack((prev) => {
      if (prev.length === 0) return prev;
      const last = prev[prev.length - 1];
      setRedoStack((r) => [
        ...r,
        {
          mesh: cloneMeshData(meshData),
          label: last.label,
        },
      ]);
      setMeshData(last.mesh);
      showToast(`Undo: ${last.label}`);
      return prev.slice(0, -1);
    });
  }, [meshData, showToast]);

  const handleRedo = useCallback(() => {
    setRedoStack((prev) => {
      if (prev.length === 0) return prev;
      const next = prev[prev.length - 1];
      setUndoStack((u) => [
        ...u,
        {
          mesh: cloneMeshData(meshData),
          label: next.label,
        },
      ]);
      setMeshData(next.mesh);
      showToast(`Redo: ${next.label}`);
      return prev.slice(0, -1);
    });
  }, [meshData, showToast]);

  // Global keyboard shortcuts (Ctrl+Z / Ctrl+Y / 1-4 toolhead hotkeys)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isTextInput =
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        (target instanceof HTMLInputElement &&
          target.type !== 'range' &&
          target.type !== 'checkbox' &&
          target.type !== 'radio');
      if (isTextInput) {
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
      } else if (e.key === 'Escape') {
        setPickModelMode(false);
        setPickRangeTarget(null);
        setPickPlatePointMode(false);
      } else if (e.key === '1') setActiveToolhead(0);
      else if (e.key === '2') setActiveToolhead(1);
      else if (e.key === '3') setActiveToolhead(2);
      else if (e.key === '4') setActiveToolhead(3);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo]);

  const rangeAxisIdx = rangeAxis === 'x' ? 0 : rangeAxis === 'y' ? 1 : 2;

  // Switch Tool cleanly
  const selectTool = (tool: ActiveTool) => {
    setActiveTool(tool);
    if (tool !== 'transform') setPickPlatePointMode(false);
  };

  // Import .stl / .obj / .3mf
  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file || importingName) return;

    const ext = file.name.split('.').pop()?.toLowerCase();
    const baseName = file.name.replace(/\.[^.]+$/, '');
    setImportingName(file.name);
    showToast(`Importing ${file.name}...`);
    await new Promise((resolve) => setTimeout(resolve, 20));
    try {
      const buf = await file.arrayBuffer();
      let imported: EditableMeshData;
      let nextPlates: Parsed3MFPlate[] = [];
      let nextPrintSettings: Imported3MFPrintSettings | null = null;
      if (ext === 'stl') {
        imported = parseSTL(buf, baseName);
      } else if (ext === 'obj') {
        const text = new TextDecoder().decode(buf);
        imported = parseOBJ(text, baseName);
      } else if (ext === '3mf') {
        const res = await parse3MF(buf, baseName);
        imported = res.mesh;
        nextPlates = res.plates;
        nextPrintSettings = res.extractedPrintSettings ?? null;
        if (res.extractedColors.length > 0 || res.extractedFilaments.length > 0) {
          setToolheads((prev) =>
            prev.map((slot, idx) => {
              const extFil = res.extractedFilaments[idx];
              const nextFilament: FilamentType =
                extFil === 'PLA' || extFil === 'PETG' || extFil === 'TPU' || extFil === 'ABS'
                  ? extFil
                  : slot.filament;
              return {
                ...slot,
                color: res.extractedColors[idx] ?? slot.color,
                filament: nextFilament,
              };
            })
          );
        }
      } else {
        showToast(`Unsupported format: .${ext}`);
        return;
      }

      if (imported.positions.length < 9) {
        throw new Error('File contains 0 triangles.');
      }

      setImportedPlates(nextPlates);
      setActivePlateIndex(0);
      setImportedPrintSettings(nextPrintSettings);
      setSelectedModelIds([]);
      setPickModelMode(false);
      setPickRangeTarget(null);
      setRangeDimensions([]);
      const st = computeMeshStats(imported);
      const detected = extractPlateModels(imported);
      const multiModelNote =
        detected.models.length > 1 ? ` • ${detected.models.length} models on plate` : '';
      setRangeBands(
        generateDefaultRangeBands(st.boundsMin[rangeAxisIdx], st.boundsMax[rangeAxisIdx], 4)
      );
      const plateNote =
        nextPlates.length > 1 ? ` • ${nextPlates.length} plates detected` : '';
      commitState(
        withOriginalColors(imported),
        `Imported ${file.name} (${st.triangleCount.toLocaleString()} tris${plateNote}${multiModelNote})`
      );
      setTimeout(() => setCameraFitKey((k) => k + 1), 30);
    } catch (err) {
      showToast(`Import failed: ${(err as Error).message}`);
    } finally {
      setImportingName(null);
    }
  };

  const handleSelectPlate = (nextIdx: number) => {
    if (nextIdx === activePlateIndex || !importedPlates[nextIdx]) return;
    // Save edits made to the currently active plate before switching
    const updatedPlates = importedPlates.map((pl, idx) =>
      idx === activePlateIndex
        ? { ...pl, mesh: cloneMeshData(meshData), triangleCount: stats.triangleCount }
        : pl
    );
    const targetPlate = updatedPlates[nextIdx];
    setImportedPlates(updatedPlates);
    setActivePlateIndex(nextIdx);
    setSelectedModelIds([]);
    setPickModelMode(false);
    setPickRangeTarget(null);
    setRangeDimensions([]);
    const st = computeMeshStats(targetPlate.mesh);
    setRangeBands(
      generateDefaultRangeBands(st.boundsMin[rangeAxisIdx], st.boundsMax[rangeAxisIdx], 4)
    );
    commitState(
      withOriginalColors(cloneMeshData(targetPlate.mesh)),
      `Previewing ${targetPlate.name} (${st.triangleCount.toLocaleString()} tris)`
    );
    setTimeout(() => setCameraFitKey((k) => k + 1), 30);
  };

  // Plate Model Selection (single or multi-model selection to paint together)
  const applyModelSelection = useCallback(
    (nextIds: number[], keepPickMode: boolean = false) => {
      const validIds = new Set(plateModels.map((m) => m.id));
      const deduped = Array.from(new Set(nextIds)).filter((id) => validIds.has(id));
      const normalized =
        deduped.length === 0 || deduped.length >= plateModels.length ? [] : deduped;

      setSelectedModelIds(normalized);
      setPickRangeTarget(null);
      setRangeDimensions([]);
      if (!keepPickMode) {
        setPickModelMode(false);
      }

      if (normalized.length === 0) {
        setRangeBands(
          generateDefaultRangeBands(
            stats.boundsMin[rangeAxisIdx],
            stats.boundsMax[rangeAxisIdx],
            4
          )
        );
        showToast('Painting all models on plate');
        return;
      }

      const normSet = new Set(normalized);
      const matched = plateModels.filter((m) => normSet.has(m.id));
      const bMin: [number, number, number] = [Infinity, Infinity, Infinity];
      const bMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
      let triSum = 0;
      for (const m of matched) {
        triSum += m.triangleCount;
        for (let a = 0; a < 3; a++) {
          if (m.boundsMin[a] < bMin[a]) bMin[a] = m.boundsMin[a];
          if (m.boundsMax[a] > bMax[a]) bMax[a] = m.boundsMax[a];
        }
      }
      setRangeBands(
        generateDefaultRangeBands(bMin[rangeAxisIdx], bMax[rangeAxisIdx], 4)
      );

      if (matched.length === 1) {
        showToast(
          `Selected "${matched[0].name}" (${triSum.toLocaleString()} tris) — painting affects only this model`
        );
      } else {
        const names = matched.map((m) => m.name).join(' + ');
        showToast(
          `Selected ${matched.length} models to paint together: ${names} (${triSum.toLocaleString()} tris)`
        );
      }
    },
    [plateModels, stats, rangeAxisIdx, showToast]
  );

  const handleToggleModel = useCallback(
    (modelId: number, keepPickMode: boolean = false) => {
      const exists = effectiveSelectedModelIds.includes(modelId);
      const nextIds = exists
        ? effectiveSelectedModelIds.filter((id) => id !== modelId)
        : [...effectiveSelectedModelIds, modelId];
      applyModelSelection(nextIds, keepPickMode);
    },
    [effectiveSelectedModelIds, applyModelSelection]
  );

  const handlePickModelAtTriangle = useCallback(
    (triIndex: number) => {
      if (triIndex < 0 || triIndex >= extractedModels.triModelIds.length) return;
      const modelId = extractedModels.triModelIds[triIndex];
      if (modelId > 0) {
        handleToggleModel(modelId, true);
      }
    },
    [extractedModels, handleToggleModel]
  );

  const activePickRangePoint = useMemo(() => {
    if (activeTool !== 'height' || !pickRangeTarget || pickModelMode) return null;
    const band = rangeBands[pickRangeTarget.bandIndex];
    if (!band) return null;
    const dim = rangeDimensions.find((d) => d.bandId === band.id);
    const partnerPoint = pickRangeTarget.field === 'min' ? dim?.p2 : dim?.p1;
    return {
      axis: rangeAxis,
      bandId: band.id,
      field: pickRangeTarget.field,
      partnerPoint,
    };
  }, [activeTool, pickRangeTarget, pickModelMode, rangeBands, rangeDimensions, rangeAxis]);

  const handlePickRangePointComplete = useCallback(
    (coord: number, point: [number, number, number]) => {
      if (!pickRangeTarget) return;
      const targetIdx = pickRangeTarget.bandIndex;
      const targetBand = rangeBands[targetIdx];
      if (!targetBand) {
        setPickRangeTarget(null);
        return;
      }

      const rounded = Number(coord.toFixed(2));
      const field = pickRangeTarget.field;
      const axisLabel = rangeAxis.toUpperCase();
      const nextMin = field === 'min' ? rounded : targetBand.min;
      const nextMax = field === 'max' ? rounded : targetBand.max;

      setRangeBands((prev) =>
        prev.map((b, i) =>
          i === targetIdx ? { ...b, [field]: rounded } : b
        )
      );

      setRangeDimensions((prev) => {
        const existing = prev.find((d) => d.bandId === targetBand.id);
        const nextP1 = field === 'min' ? point : existing?.p1;
        const nextP2 = field === 'max' ? point : existing?.p2;
        const updated: RangeDimensionOverlay = {
          id: `dim-${targetBand.id}`,
          bandId: targetBand.id,
          axis: rangeAxis,
          p1: nextP1,
          p2: nextP2,
          min: Math.min(nextMin, nextMax),
          max: Math.max(nextMin, nextMax),
          toolhead: targetBand.toolhead,
        };
        return existing
          ? prev.map((d) => (d.bandId === targetBand.id ? updated : d))
          : [...prev, updated];
      });

      setPickRangeTarget(null);
      showToast(
        `Band #${targetIdx + 1} ${field === 'min' ? 'Start' : 'End'} (${axisLabel}) = ${rounded} mm`
      );
    },
    [pickRangeTarget, rangeBands, rangeAxis, showToast]
  );

  // Range Paint (X, Y, Z)
  const handleSelectRangeAxis = (nextAxis: RangeAxis) => {
    setRangeAxis(nextAxis);
    setPickRangeTarget(null);
    setRangeDimensions([]);
    const idx = nextAxis === 'x' ? 0 : nextAxis === 'y' ? 1 : 2;
    setRangeBands(generateDefaultRangeBands(activeBoundsMin[idx], activeBoundsMax[idx], 4));
  };

  const handleApplyRangePaint = () => {
    const working = cloneMeshData(meshData);
    const changed = applyAxisRangePaint(working, rangeBands, rangeAxis, selectedModelMask);
    const axisLabel = rangeAxis.toUpperCase();
    const scopeSuffix = selectedModelsLabel ? ` on ${selectedModelsLabel}` : '';
    // Remove all drawn dimensions on the model once user applies Range Paint
    setRangeDimensions([]);
    setPickRangeTarget(null);
    if (changed) {
      commitState(
        working,
        `Applied ${rangeBands.length}-Zone ${axisLabel}-Range Paint${scopeSuffix}`
      );
    } else {
      showToast(`${axisLabel} ranges already match current colors${scopeSuffix}`);
    }
  };

  // Texture Paint (Whole Body Pattern / Random / Custom Image)
  const activeBuiltinUsedTones = useMemo(
    () => getPatternUsedTones(texturePatternId, textureSeed),
    [texturePatternId, textureSeed]
  );

  const effectiveBuiltinToolheadMap = useMemo(() => {
    const hex: [string, string, string, string] = [
      toolheads[0]?.color ?? '#ffffff',
      toolheads[1]?.color ?? '#06b6d4',
      toolheads[2]?.color ?? '#f97316',
      toolheads[3]?.color ?? '#1e293b',
    ];
    return resolveEffectiveTextureToolheadMap(
      texturePatternId,
      textureSeed,
      textureToolheadMap,
      textureEnabledTones,
      hex
    );
  }, [texturePatternId, textureSeed, textureToolheadMap, textureEnabledTones, toolheads]);

  const texturePreviews = useMemo(() => {
    const hex: [string, string, string, string] = [
      toolheads[0]?.color ?? '#ffffff',
      toolheads[1]?.color ?? '#06b6d4',
      toolheads[2]?.color ?? '#f97316',
      toolheads[3]?.color ?? '#1e293b',
    ];
    const map: Record<string, string> = {};
    for (let i = 0; i < TEXTURE_LIBRARY.length; i++) {
      const p = TEXTURE_LIBRARY[i];
      const effMap = resolveEffectiveTextureToolheadMap(
        p.id,
        textureSeed,
        textureToolheadMap,
        textureEnabledTones,
        hex
      );
      map[p.id] = renderTexturePreviewDataUrl(p.id, hex, effMap, textureSeed);
    }
    return map;
  }, [toolheads, textureToolheadMap, textureEnabledTones, textureSeed]);

  const ensureValidEnabledTonesForPattern = useCallback(
    (patternId: string, seed: number, current: readonly [boolean, boolean, boolean, boolean]) => {
      const used = getPatternUsedTones(patternId, seed);
      if (used.some((t) => current[t] !== false)) {
        return current;
      }
      const reset: [boolean, boolean, boolean, boolean] = [true, true, true, true];
      setTextureEnabledTones(reset);
      return reset;
    },
    []
  );

  const runTexturePaint = (opts: {
    patternId: string;
    scaleMm: number;
    rotationDeg: number;
    seed: number;
    toolheadMapping: [ToolheadId, ToolheadId, ToolheadId, ToolheadId];
    projectionMode?: TextureProjectionMode;
    printClean?: boolean;
    solidBedBase?: boolean;
    customTile?: CustomTextureTile | null;
    label: string;
  }) => {
    const res = applyPrintableTexturePaint(meshData, {
      ...opts,
      projectionMode: opts.projectionMode ?? textureProjectionMode,
      printClean: opts.printClean ?? texturePrintClean,
      minFeatureMm: 1.2,
      solidBedBase: opts.solidBedBase ?? textureSolidBedBase,
      allowedMask: selectedModelMask,
      preservePaintedAreas: texturePreservePainted,
    });
    if (res.changed) {
      const notes: string[] = [];
      if (texturePreservePainted) {
        notes.push('painted areas kept untouched');
      }
      if (selectedModelsLabel) {
        notes.push(
          selectedModelsInfo.length > 1
            ? `${selectedModelsInfo.length} models`
            : `model: ${selectedModelsLabel}`
        );
      }
      if (res.refinedTriangles > 0) notes.push(`+${res.refinedTriangles.toLocaleString()} refined tris`);
      if (res.cleanedSpecks > 0) notes.push(`${res.cleanedSpecks.toLocaleString()} micro-specks cleaned`);
      const suffix = notes.length > 0 ? ` (${notes.join(', ')})` : '';
      commitState(res.mesh, `${opts.label}${suffix}`);
    } else if (texturePreservePainted) {
      showToast('All faces on the active model are already painted — uncheck to overwrite');
    } else {
      showToast('Texture pattern already matches current colors');
    }
  };

  const handleToggleBuiltinTone = (toneIdx: number) => {
    const nextEnabled = textureEnabledTones.map((v, i) =>
      i === toneIdx ? !v : v
    ) as [boolean, boolean, boolean, boolean];
    const activeCount = activeBuiltinUsedTones.filter((t) => nextEnabled[t] !== false).length;
    if (activeCount === 0) {
      showToast('Keep at least 1 texture color selected');
      return;
    }
    setTextureEnabledTones(nextEnabled);
    const hex: [string, string, string, string] = [
      toolheads[0]?.color ?? '#ffffff',
      toolheads[1]?.color ?? '#06b6d4',
      toolheads[2]?.color ?? '#f97316',
      toolheads[3]?.color ?? '#1e293b',
    ];
    const nextMap = resolveEffectiveTextureToolheadMap(
      texturePatternId,
      textureSeed,
      textureToolheadMap,
      nextEnabled,
      hex
    );
    const def = TEXTURE_LIBRARY.find((t) => t.id === texturePatternId);
    const name = def?.name ?? texturePatternId;
    runTexturePaint({
      patternId: texturePatternId,
      scaleMm: textureScaleMm,
      rotationDeg: textureRotationDeg,
      seed: textureSeed,
      toolheadMapping: nextMap,
      customTile: null,
      label: `Applied ${activeCount} selected ${activeCount === 1 ? 'color' : 'colors'}: ${name}`,
    });
  };

  const handleSwapBuiltinColors = () => {
    setTextureToolheadMap((prev) => {
      const next = [...prev] as [ToolheadId, ToolheadId, ToolheadId, ToolheadId];
      if (activeBuiltinUsedTones.length >= 2) {
        const first = next[activeBuiltinUsedTones[0]];
        for (let i = 0; i < activeBuiltinUsedTones.length - 1; i++) {
          next[activeBuiltinUsedTones[i]] = next[activeBuiltinUsedTones[i + 1]];
        }
        next[activeBuiltinUsedTones[activeBuiltinUsedTones.length - 1]] = first;
      }
      return next;
    });
  };

  const handleApplyTexturePaint = () => {
    const def = TEXTURE_LIBRARY.find((t) => t.id === texturePatternId);
    const name = customTexture ? customTexture.name : def?.name ?? texturePatternId;
    runTexturePaint({
      patternId: texturePatternId,
      scaleMm: textureScaleMm,
      rotationDeg: textureRotationDeg,
      seed: textureSeed,
      toolheadMapping: customTexture ? textureToolheadMap : effectiveBuiltinToolheadMap,
      customTile: customTexture,
      label: `Texture Paint: ${name}`,
    });
  };

  const handleRandomTexturePaint = () => {
    const pick = TEXTURE_LIBRARY[Math.floor(Math.random() * TEXTURE_LIBRARY.length)];
    const nextSeed = Math.floor(Math.random() * 90000) + 100;
    const nextRot = Math.round(Math.random() * 36) * 10;
    const nextScale = pick.defaultScaleMm;
    const nextEnabled = ensureValidEnabledTonesForPattern(
      pick.id,
      nextSeed,
      textureEnabledTones
    );
    const hex: [string, string, string, string] = [
      toolheads[0]?.color ?? '#ffffff',
      toolheads[1]?.color ?? '#06b6d4',
      toolheads[2]?.color ?? '#f97316',
      toolheads[3]?.color ?? '#1e293b',
    ];
    const effMap = resolveEffectiveTextureToolheadMap(
      pick.id,
      nextSeed,
      textureToolheadMap,
      nextEnabled,
      hex
    );
    setCustomTexture(null);
    setTexturePatternId(pick.id);
    setTextureSeed(nextSeed);
    setTextureRotationDeg(nextRot);
    setTextureScaleMm(nextScale);
    runTexturePaint({
      patternId: pick.id,
      scaleMm: nextScale,
      rotationDeg: nextRot,
      seed: nextSeed,
      toolheadMapping: effMap,
      customTile: null,
      label: `Random Texture: ${pick.name}`,
    });
  };

  const resolvePaletteForMatch = useCallback((paletteId: string) => {
    if (paletteId === 'exact') return null;
    return FILAMENT_PRESET_PALETTES.find((p) => p.id === paletteId) ?? FILAMENT_PRESET_PALETTES[0];
  }, []);

  const applyExtractedPaletteToToolheads = useCallback(
    (matchedHexes: readonly string[], paletteId: string) => {
      const palette = resolvePaletteForMatch(paletteId);
      const swatchNameByHex = new Map<string, string>();
      if (palette) {
        for (const sw of palette.swatches) {
          swatchNameByHex.set(sw.hex.toUpperCase(), sw.name);
        }
      }
      setToolheads((prev) =>
        prev.map((slot, idx) => {
          if (idx >= matchedHexes.length) return slot;
          const hex = matchedHexes[idx];
          const matchedName = swatchNameByHex.get(hex.toUpperCase());
          return {
            ...slot,
            color: hex,
            name: matchedName ?? `Matched ${hex.toUpperCase()}`,
          };
        })
      );
      setTextureToolheadMap([0, 1, 2, 3]);
    },
    [resolvePaletteForMatch]
  );

  const handleChangeImageMatchPalette = (nextPaletteId: string) => {
    setImageMatchPaletteId(nextPaletteId);
    if (!customTexture?.extractedColors) return;
    const palette = resolvePaletteForMatch(nextPaletteId);
    const paletteHexes = palette ? palette.swatches.map((s) => s.hex) : null;
    const nextMatched = rematchPaletteColors(customTexture.extractedColors, paletteHexes);
    const nextPreview = renderCustomTexturePreviewDataUrl(
      customTexture.levels,
      customTexture.width,
      customTexture.height,
      nextMatched
    );
    setCustomTexture((prev) =>
      prev
        ? {
            ...prev,
            matchedPaletteColors: nextMatched,
            matchedPaletteId: nextPaletteId,
            previewDataUrl: nextPreview,
          }
        : null
    );
    applyExtractedPaletteToToolheads(nextMatched, nextPaletteId);
    const count = nextMatched.length;
    const rangeLabel = count > 1 ? `T0–T${count - 1}` : 'T0';
    showToast(
      palette
        ? `Updated ${rangeLabel} (${count} ${count === 1 ? 'color' : 'colors'}) from ${palette.name}`
        : `Updated ${rangeLabel} to exact image colors`
    );
  };

  const handleToggleExtractedColor = (colorIdx: number) => {
    if (!customTexture?.baseExtractedColors || !customTexture.rawRgba) return;
    const baseColors = customTexture.baseExtractedColors;
    const prevEnabled = customTexture.enabledColors ?? baseColors.map(() => true);
    const nextEnabled = prevEnabled.map((v, i) => (i === colorIdx ? !v : v));
    const selectedExtracted = baseColors.filter((_, i) => nextEnabled[i]);
    if (selectedExtracted.length === 0) {
      showToast('Keep at least 1 texture color selected');
      return;
    }

    const palette = resolvePaletteForMatch(imageMatchPaletteId);
    const paletteHexes = palette ? palette.swatches.map((s) => s.hex) : null;
    const quant = quantizeRgbaToSelectedColors(
      customTexture.rawRgba,
      customTexture.width,
      customTexture.height,
      selectedExtracted,
      paletteHexes
    );
    const nextPreview = renderCustomTexturePreviewDataUrl(
      quant.levels,
      customTexture.width,
      customTexture.height,
      quant.matchedPaletteColors
    );
    const nextTile: CustomTextureTile = {
      ...customTexture,
      levels: quant.levels,
      colorCount: quant.colorCount,
      extractedColors: quant.extractedColors,
      matchedPaletteColors: quant.matchedPaletteColors,
      enabledColors: nextEnabled,
      previewDataUrl: nextPreview,
    };
    setCustomTexture(nextTile);
    const mapping: [ToolheadId, ToolheadId, ToolheadId, ToolheadId] = [0, 1, 2, 3];
    applyExtractedPaletteToToolheads(quant.matchedPaletteColors, imageMatchPaletteId);
    runTexturePaint({
      patternId: texturePatternId,
      scaleMm: textureScaleMm,
      rotationDeg: textureRotationDeg,
      seed: textureSeed,
      toolheadMapping: mapping,
      customTile: nextTile,
      label: `Applied ${quant.colorCount} selected ${quant.colorCount === 1 ? 'color' : 'colors'}: ${customTexture.name}`,
    });
  };

  const handleUploadCustomTexture = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        const cleanName = file.name.replace(/\.[^.]+$/, '');
        const palette = resolvePaletteForMatch(imageMatchPaletteId);
        const paletteHexes = palette ? palette.swatches.map((s) => s.hex) : null;
        const tile = buildCustomTextureTileFromImage(
          img,
          cleanName,
          128,
          paletteHexes,
          imageMatchPaletteId
        );
        setCustomTexture(tile);
        const mapping: [ToolheadId, ToolheadId, ToolheadId, ToolheadId] = [0, 1, 2, 3];
        if (tile.matchedPaletteColors) {
          applyExtractedPaletteToToolheads(tile.matchedPaletteColors, imageMatchPaletteId);
        }
        const cnt = tile.colorCount ?? tile.matchedPaletteColors?.length ?? 2;
        const paletteNote = palette ? ` • ${palette.name}` : ' • Exact colors';
        runTexturePaint({
          patternId: texturePatternId,
          scaleMm: textureScaleMm,
          rotationDeg: textureRotationDeg,
          seed: textureSeed,
          toolheadMapping: mapping,
          customTile: tile,
          label: `Custom Texture (${cnt} ${cnt === 1 ? 'color' : 'colors'}): ${tile.name}${paletteNote}`,
        });
      } catch (err) {
        showToast(`Failed to load texture image: ${(err as Error).message}`);
      } finally {
        URL.revokeObjectURL(url);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      showToast('Unsupported texture image format');
    };
    img.src = url;
  };

  const handleSubdivideForTexture = () => {
    if (stats.triangleCount > 250_000) {
      showToast('Model already has high triangle density for crisp textures');
      return;
    }
    const sub = subdivideMeshMidpoint(meshData);
    commitState(
      sub,
      `Subdivided 4× for Crisp Texture (${Math.floor(sub.positions.length / 9).toLocaleString()} tris)`
    );
  };

  // Mesh Repair & Printability
  const handleRepairMesh = async () => {
    const res = repairMeshData(meshData);
    const anyChanged =
      res.removedDegenerate > 0 ||
      res.removedDuplicates > 0 ||
      res.removedTinyShells > 0 ||
      res.flippedTriangles > 0 ||
      res.filledHoleTriangles > 0 ||
      res.splitNonManifoldPinches > 0;

    if (!anyChanged) {
      if (stats.nonManifoldEdges === 0 && stats.invertedNormals === 0) {
        showToast('Mesh normals, faces & holes are already clean');
        return;
      }
      // Fallback to Manifold WASM watertight rebuild if residual topology issues couldn't be fixed in JS
      setBooleanBusy(true);
      try {
        const cleaned = await manifoldCleanup(res.repaired);
        commitState(cleaned, 'Repaired mesh via Manifold watertight cleanup');
      } catch (err) {
        showToast(`Auto-repair could not fix all edges: ${(err as Error).message}`);
      } finally {
        setBooleanBusy(false);
      }
      return;
    }

    const parts: string[] = [];
    if (res.removedDegenerate > 0) parts.push(`${res.removedDegenerate} degen`);
    if (res.removedDuplicates > 0) parts.push(`${res.removedDuplicates} dup`);
    if (res.removedTinyShells > 0) parts.push(`${res.removedTinyShells} tiny shells`);
    if (res.splitNonManifoldPinches > 0) parts.push(`${res.splitNonManifoldPinches} pinches`);
    if (res.flippedTriangles > 0) parts.push(`${res.flippedTriangles} normals`);
    if (res.filledHoleTriangles > 0) parts.push(`${res.filledHoleTriangles} hole tris capped`);
    commitState(res.repaired, `Repaired mesh (${parts.join(', ')})`);
  };

  const handleRotateAxis = (axis: 'x' | 'y' | 'z', degrees: number) => {
    if (!Number.isFinite(degrees) || Math.abs(degrees) < 1e-4) return;
    const rotated = rotateMeshAxis(
      meshData,
      axis,
      degrees,
      axis !== 'z',
      selectedModelMask
    );
    const signStr = degrees > 0 ? `+${degrees}` : `${degrees}`;
    const scopeSuffix = selectedModelsLabel ? ` (${selectedModelsLabel})` : '';
    commitState(rotated, `Rotated ${signStr}° around ${axis.toUpperCase()}${scopeSuffix}`);
  };

  const handleChangeScaleMmInput = (axis: 'x' | 'y' | 'z', rawVal: string) => {
    const parsed = parseFloat(rawVal);
    const axisIdx = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
    if (transformUniformScale && Number.isFinite(parsed) && parsed > 0 && activeDims[axisIdx] > 0.01) {
      const ratio = parsed / activeDims[axisIdx];
      setScaleDraftMm({
        x: axis === 'x' ? rawVal : (activeDims[0] * ratio).toFixed(1),
        y: axis === 'y' ? rawVal : (activeDims[1] * ratio).toFixed(1),
        z: axis === 'z' ? rawVal : (activeDims[2] * ratio).toFixed(1),
      });
    } else {
      setScaleDraftMm((prev) => ({ ...prev, [axis]: rawVal }));
    }
  };

  const handleApplyScaleDimensionsMm = () => {
    const tx = parseFloat(scaleDraftMm.x);
    const ty = parseFloat(scaleDraftMm.y);
    const tz = parseFloat(scaleDraftMm.z);
    if (
      !Number.isFinite(tx) || tx <= 0.1 ||
      !Number.isFinite(ty) || ty <= 0.1 ||
      !Number.isFinite(tz) || tz <= 0.1 ||
      activeDims[0] <= 0.01 ||
      activeDims[1] <= 0.01 ||
      activeDims[2] <= 0.01
    ) {
      return;
    }
    const sx = tx / activeDims[0];
    const sy = transformUniformScale ? sx : ty / activeDims[1];
    const sz = transformUniformScale ? sx : tz / activeDims[2];
    const scaled = scaleMeshAxes(meshData, sx, sy, sz, selectedModelMask);
    const scopeSuffix = selectedModelsLabel ? ` (${selectedModelsLabel})` : '';
    commitState(
      scaled,
      `Scaled to ${tx.toFixed(1)} × ${ty.toFixed(1)} × ${tz.toFixed(1)} mm${scopeSuffix}`
    );
  };

  const handleApplyScalePercentFields = () => {
    const px = parseFloat(scaleDraftPct.x);
    const py = transformUniformScale ? px : parseFloat(scaleDraftPct.y);
    const pz = transformUniformScale ? px : parseFloat(scaleDraftPct.z);
    if (!Number.isFinite(px) || px <= 0.1 || !Number.isFinite(py) || py <= 0.1 || !Number.isFinite(pz) || pz <= 0.1) {
      return;
    }
    const scaled = scaleMeshAxes(meshData, px / 100, py / 100, pz / 100, selectedModelMask);
    const label = transformUniformScale
      ? `Scaled ${px}%`
      : `Scaled X:${px}% Y:${py}% Z:${pz}%`;
    commitState(scaled, label);
  };

  const handleApplyPositionMove = () => {
    const px = parseFloat(posDraft.x);
    const py = parseFloat(posDraft.y);
    const pz = parseFloat(posDraft.z);
    if (!Number.isFinite(px) || !Number.isFinite(py)) return;
    const minZTarget = Number.isFinite(pz) ? pz : null;
    const moved = moveMeshToPlatePoint(
      meshData,
      px,
      py,
      minZTarget,
      selectedModelMask
    );
    commitState(
      moved,
      `Moved to X:${px.toFixed(1)} Y:${py.toFixed(1)}${minZTarget !== null ? ` Z:${minZTarget.toFixed(1)}` : ''} mm`
    );
  };

  const handleMoveModelToPlatePoint = useCallback(
    (x: number, y: number) => {
      const moved = moveMeshToPlatePoint(meshData, x, y, null, selectedModelMask);
      setPickPlatePointMode(false);
      commitState(
        moved,
        `Placed on plate at X:${x.toFixed(1)} Y:${y.toFixed(1)} mm`
      );
    },
    [meshData, selectedModelMask, commitState]
  );

  const handleSnapPlatePreset = (preset: 'center' | 'fl' | 'fr' | 'bl' | 'br' | 'drop-z') => {
    if (preset === 'drop-z') {
      const dropped = moveMeshToPlatePoint(
        meshData,
        activeCenter[0],
        activeCenter[1],
        0,
        selectedModelMask
      );
      commitState(dropped, 'Dropped model base to Z = 0');
      return;
    }
    if (preset === 'center') {
      const centered = moveMeshToPlatePoint(meshData, 0, 0, 0, selectedModelMask);
      commitState(centered, 'Centered on Snapmaker U1 bed (0, 0) & dropped to Z = 0');
      return;
    }
    const halfBed = SNAPMAKER_U1.buildVolume.x / 2; // 135
    const margin = 8;
    const tx = Math.max(0, halfBed - activeDims[0] / 2 - margin);
    const ty = Math.max(0, halfBed - activeDims[1] / 2 - margin);
    const coords: Record<'fl' | 'fr' | 'bl' | 'br', [number, number, string]> = {
      fl: [-tx, -ty, 'Front-Left'],
      fr: [tx, -ty, 'Front-Right'],
      bl: [-tx, ty, 'Back-Left'],
      br: [tx, ty, 'Back-Right'],
    };
    const [nx, ny, name] = coords[preset];
    const moved = moveMeshToPlatePoint(meshData, nx, ny, 0, selectedModelMask);
    commitState(moved, `Moved model to ${name} (${nx.toFixed(0)}, ${ny.toFixed(0)} mm)`);
  };

  const handleScalePercent = (pct: number) => {
    const factor = pct / 100;
    const scaled = scaleMeshUniform(meshData, factor, selectedModelMask);
    commitState(scaled, `Scaled model by ${pct}%`);
  };

  const handleScaleFactor = (factor: number, label: string) => {
    const scaled = selectedModelMask
      ? scaleMeshUniform(meshData, factor, selectedModelMask)
      : centerAndDropToPlate(scaleMeshUniform(meshData, factor));
    commitState(scaled, label);
    setTimeout(() => setCameraFitKey((k) => k + 1), 30);
  };

  const handleFitToBuildPlate = (targetMaxMm: number = 250) => {
    const maxDim = Math.max(activeDims[0], activeDims[1], activeDims[2]);
    if (maxDim <= 0.01) return;
    const factor = targetMaxMm / maxDim;
    const fitted = selectedModelMask
      ? scaleMeshUniform(meshData, factor, selectedModelMask)
      : centerAndDropToPlate(scaleMeshUniform(meshData, factor));
    const st = computeMeshStats(fitted);
    commitState(
      fitted,
      `Fitted to Snapmaker U1 plate (${st.dimensions[0].toFixed(1)} × ${st.dimensions[1].toFixed(1)} × ${st.dimensions[2].toFixed(1)} mm)`
    );
    setTimeout(() => setCameraFitKey((k) => k + 1), 30);
  };

  const updateSlot = (id: ToolheadId, patch: Partial<ToolheadSlot>) => {
    setToolheads((prev) => prev.map((s) => (s.id === id ? { ...s, ...patch } : s)));
  };

  const totalTris = Math.max(1, stats.triangleCount);

  return (
    <div className="studio-shell">
      {/* Hidden File Input */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".stl,.obj,.3mf"
        className="hidden"
        onChange={handleImportFile}
      />

      {/* TOP HEADER BAR */}
      <header className="studio-topbar">
        <div className="brand-block">
          <div className="brand-logo">U1</div>
          <div>
            <div className="brand-title">Snapmaker Buddy Shader (SBS) v 1.0.0</div>
            <div className="brand-sub">
              270×270×270 mm • 4-Toolhead Multi-Material Editor
            </div>
          </div>
        </div>

        {/* History & Viewport Toggles */}
        <div className="topbar-group">
          <button
            type="button"
            className="top-btn"
            onClick={() => fileInputRef.current?.click()}
            title="Import .stl, .obj, or .3mf"
          >
            <Upload className="w-3.5 h-3.5" /> Import
          </button>

          <div className="v-sep" />

          <button
            type="button"
            className="top-icon-btn"
            disabled={undoStack.length === 0}
            onClick={handleUndo}
            title="Undo (Ctrl+Z)"
          >
            <Undo2 className="w-4 h-4" />
          </button>
          <button
            type="button"
            className="top-icon-btn"
            disabled={redoStack.length === 0}
            onClick={handleRedo}
            title="Redo (Ctrl+Y)"
          >
            <Redo2 className="w-4 h-4" />
          </button>

          <div className="v-sep" />

          <button
            type="button"
            className={`top-toggle ${showBuildPlate ? 'active' : ''}`}
            onClick={() => setShowBuildPlate((v) => !v)}
            title="Toggle 270×270mm Snapmaker U1 Build Plate"
          >
            <Grid3x3 className="w-3.5 h-3.5" /> Plate
          </button>
          <button
            type="button"
            className={`top-toggle ${showBuildVolume ? 'active' : ''}`}
            onClick={() => setShowBuildVolume((v) => !v)}
            title="Toggle 270³ Build Volume Cage"
          >
            <Box className="w-3.5 h-3.5" /> 270³
          </button>
          <button
            type="button"
            className={`top-toggle ${showWireframe ? 'active' : ''}`}
            onClick={() => setShowWireframe((v) => !v)}
            title="Toggle Mesh Wireframe"
          >
            <Eye className="w-3.5 h-3.5" /> Wire
          </button>
          <button
            type="button"
            className={`top-toggle ${showOverhangs ? 'active warn' : ''}`}
            onClick={() => setShowOverhangs((v) => !v)}
            title="Highlight overhangs steeper than 45°"
          >
            <AlertTriangle className="w-3.5 h-3.5" /> Overhang &gt;45°
          </button>
          <button
            type="button"
            className={`top-toggle ${showZContours ? 'active' : ''}`}
            onClick={() => setShowZContours((v) => !v)}
            title="Toggle 1mm Z-layer contour preview"
          >
            <Layers className="w-3.5 h-3.5" /> Z-Lines
          </button>
        </div>

      </header>

      {/* MAIN WORKSPACE: LEFT TOOLBAR + CENTER 3D VIEWPORT + RIGHT SIDEBAR */}
      <div className="studio-main">
        {/* LEFT TOOLBAR */}
        <aside className="left-toolbar">
          <div className="tool-section-label nav">NAV</div>
          <button
            type="button"
            className={`tool-btn ${activeTool === 'orbit' ? 'active' : ''}`}
            onClick={() => selectTool('orbit')}
            title="Orbit Camera"
          >
            <Compass className="w-4 h-4" />
            <span>Orbit</span>
          </button>

          <div className="tool-section-label paint">PAINT</div>
          <button
            type="button"
            className={`tool-btn ${activeTool === 'brush' ? 'active' : ''}`}
            onClick={() => selectTool('brush')}
            title="Sphere / Circle Surface Brush"
          >
            <Brush className="w-4 h-4" />
            <span>Brush</span>
          </button>
          <button
            type="button"
            className={`tool-btn ${activeTool === 'fill' ? 'active' : ''}`}
            onClick={() => selectTool('fill')}
            title="Smart Fill (Angle Flood-Fill)"
          >
            <PaintBucket className="w-4 h-4" />
            <span>Smart Fill</span>
          </button>
          <button
            type="button"
            className={`tool-btn ${activeTool === 'height' ? 'active' : ''}`}
            onClick={() => selectTool('height')}
            title="Range Paint — Paint Color Bands Along X, Y, or Z Axis"
          >
            <Layers className="w-4 h-4" />
            <span>Range Paint</span>
          </button>
          <button
            type="button"
            className={`tool-btn ${activeTool === 'triangle' ? 'active' : ''}`}
            onClick={() => selectTool('triangle')}
            title="Precision Edit — Color or Erase by Triangle / Enlarged Region"
          >
            <MousePointerClick className="w-4 h-4" />
            <span>Precision Edit</span>
          </button>
          <button
            type="button"
            className={`tool-btn ${activeTool === 'texture' ? 'active' : ''}`}
            onClick={() => selectTool('texture')}
            title="Texture Paint — Whole-Body Procedural & Library Patterns"
          >
            <Sparkles className="w-4 h-4" />
            <span>Texture Paint</span>
          </button>

          <div className="tool-section-label prep">PREP</div>
          <button
            type="button"
            className={`tool-btn ${activeTool === 'transform' ? 'active' : ''}`}
            onClick={() => selectTool('transform')}
            title="Transform & Scale — Rotate X/Y/Z, Scale & Move anywhere on Plate"
          >
            <Move3d className="w-4 h-4" />
            <span>Transform</span>
          </button>
        </aside>

        {/* CENTER 3D VIEWPORT */}
        <main className="viewport-stage">
          <Viewport3D
            meshData={meshData}
            secondaryMesh={null}
            secondaryOffset={[0, 0, 0]}
            toolheads={toolheads}
            activeToolhead={activeToolhead}
            activeTool={activeTool}
            brushRadius={brushRadius}
            brushAngleFalloff={brushAngleFalloff}
            precisionEditMode={precisionEditMode}
            precisionBrushRadius={precisionBrushRadius}
            fillMode={fillMode}
            fillAngleThreshold={fillAngleThreshold}
            fillMatchColor={fillMatchColor}
            showBuildPlate={showBuildPlate}
            showBuildVolume={showBuildVolume}
            showWireframe={showWireframe}
            showOverhangs={showOverhangs}
            showZContours={showZContours}
            cameraFitKey={cameraFitKey}
            selectedModelMask={selectedModelMask}
            hiddenModelMask={hiddenModelMask}
            pickModelMode={pickModelMode}
            onPickModelAtTriangle={handlePickModelAtTriangle}
            pickRangePoint={activePickRangePoint}
            rangeDimensions={activeTool === 'height' ? rangeDimensions : []}
            onPickRangePointComplete={handlePickRangePointComplete}
            onCommitMesh={(next, label) => commitState(next, label)}
            pickPlatePointMode={activeTool === 'transform' && pickPlatePointMode}
            onMoveModelToPlatePoint={handleMoveModelToPlatePoint}
            onHoverInfo={setHoverInfo}
          />

          {/* Top-left Viewport Status Toast & Coordinates */}
          <div className="viewport-status-bar">
            <span className="status-pill">{toast}</span>
            {hoverInfo && <span className="coord-pill mono">{hoverInfo}</span>}
            {!stats.fitsBuildVolume && (
              <span className="warn-pill">
                <AlertTriangle className="w-3.5 h-3.5" />
                Exceeds 270³ plate ({stats.dimensions[0].toFixed(0)}×{stats.dimensions[1].toFixed(0)}×{stats.dimensions[2].toFixed(0)} mm)
                <button
                  type="button"
                  className="warn-pill-btn"
                  onClick={() => handleFitToBuildPlate(250)}
                >
                  Fit to Plate
                </button>
              </span>
            )}
          </div>

          {importingName && (
            <div className="viewport-banner">
              Importing {importingName} — parsing geometry &amp; building BVH...
            </div>
          )}

          {pickModelMode && plateModels.length > 1 && (
            <div className="viewport-banner viewport-banner-model">
              Click models on the plate to select one or more together (
              {effectiveSelectedModelIds.length > 0
                ? `${effectiveSelectedModelIds.length} of ${plateModels.length} selected`
                : 'All active'}
              )
              <button
                type="button"
                className="warn-pill-btn ml-2"
                onClick={() => setPickModelMode(false)}
              >
                Done
              </button>
            </div>
          )}

          {!pickModelMode && selectedModelsInfo.length > 0 && plateModels.length > 1 && (
            <div className="viewport-banner viewport-banner-model">
              {selectedModelsInfo.length === 1 ? (
                <>
                  Painting isolated to <strong>{selectedModelsInfo[0].name}</strong> (
                  {selectedModelsTris.toLocaleString()} tris)
                </>
              ) : (
                <>
                  Painting <strong>{selectedModelsInfo.length} models</strong> together:{' '}
                  {selectedModelsLabel} ({selectedModelsTris.toLocaleString()} tris)
                </>
              )}
              <button
                type="button"
                className="warn-pill-btn ml-2"
                onClick={() => applyModelSelection([])}
              >
                Paint All Models
              </button>
            </div>
          )}

          {activePickRangePoint !== null && pickRangeTarget !== null && (
            <div className="viewport-banner viewport-banner-model">
              Pick <strong>{activePickRangePoint.axis.toUpperCase()}</strong>{' '}
              {pickRangeTarget.field === 'min' ? 'Start' : 'End'} point for Band #
              {pickRangeTarget.bandIndex + 1} on the 3D model
              <button
                type="button"
                className="warn-pill-btn ml-2"
                onClick={() => setPickRangeTarget(null)}
              >
                Cancel
              </button>
            </div>
          )}

          {activeTool === 'transform' && (
            <div className="viewport-banner viewport-banner-model">
              {pickPlatePointMode ? (
                <>
                  Click any point on the 270×270 mm plate to move model center there
                  <button
                    type="button"
                    className="warn-pill-btn ml-2"
                    onClick={() => setPickPlatePointMode(false)}
                  >
                    Cancel
                  </button>
                </>
              ) : (
                'Transform Mode: Drag LMB on model to move on XY plate • Use Rotate / Scale / Position controls on the right'
              )}
            </div>
          )}

          {/* Multi-Model Plate Selector (shown when 2+ separate models are on the build plate) */}
          {plateModels.length > 1 && (
            <div
              className={`model-selector-bar ${importedPlates.length > 1 ? 'above-plates' : ''}`}
              aria-label="Models on Plate Selector"
            >
              <span className="plate-switcher-title">
                Models ({plateModels.length})
              </span>
              <div className="plate-switcher-list">
                <button
                  type="button"
                  className={`model-chip-btn ${effectiveSelectedModelIds.length === 0 ? 'active' : ''}`}
                  onClick={() => applyModelSelection([])}
                >
                  All Models
                </button>
                {plateModels.map((mdl) => {
                  const isSel = selectedModelIdSet.has(mdl.id);
                  const isHidden = hiddenModelIdSet.has(mdl.id);
                  const isEditing = editingModelId === mdl.id;
                  const swatch = toolheads[mdl.dominantToolhead]?.color ?? '#94a3b8';
                  const triLabel =
                    mdl.triangleCount >= 1000
                      ? `${(mdl.triangleCount / 1000).toFixed(mdl.triangleCount >= 10000 ? 0 : 1)}k`
                      : String(mdl.triangleCount);
                  return (
                    <div
                      key={mdl.id}
                      className={`model-chip-wrap ${isSel ? 'active' : ''} ${isHidden ? 'is-hidden' : ''}`}
                    >
                      <button
                        type="button"
                        className={`model-chip-btn ${isSel ? 'active' : ''}`}
                        title={`Click to select/isolate "${mdl.name}" (${mdl.triangleCount.toLocaleString()} tris • ${mdl.dimensions[0].toFixed(0)}×${mdl.dimensions[1].toFixed(0)}×${mdl.dimensions[2].toFixed(0)} mm) • Double-click name to rename`}
                        onClick={() => handleToggleModel(mdl.id, false)}
                        onDoubleClick={(e) => {
                          e.stopPropagation();
                          setEditingModelId(mdl.id);
                          setEditingModelName(mdl.name);
                        }}
                      >
                        <span
                          className={`model-chip-check ${isSel ? 'checked' : ''}`}
                          aria-hidden="true"
                        >
                          {isSel ? '✓' : ''}
                        </span>
                        <span
                          className="model-chip-dot"
                          style={{ backgroundColor: swatch }}
                        />
                        {isEditing ? (
                          <input
                            type="text"
                            autoFocus
                            className="model-chip-rename-input"
                            value={editingModelName}
                            maxLength={28}
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) => setEditingModelName(e.target.value)}
                            onBlur={() => handleCommitRenameModel(mdl.id, editingModelName)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') {
                                e.preventDefault();
                                handleCommitRenameModel(mdl.id, editingModelName);
                              } else if (e.key === 'Escape') {
                                e.preventDefault();
                                setEditingModelId(null);
                              }
                            }}
                          />
                        ) : (
                          <span className="model-chip-name">{mdl.name}</span>
                        )}
                        <span className="model-chip-tris mono">{triLabel}</span>
                      </button>
                      <button
                        type="button"
                        className="model-chip-icon-btn"
                        title={`Rename "${mdl.name}"`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setEditingModelId(mdl.id);
                          setEditingModelName(mdl.name);
                        }}
                      >
                        <Pencil className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        className={`model-chip-icon-btn ${isHidden ? 'muted' : ''}`}
                        title={isHidden ? `Show "${mdl.name}"` : `Hide "${mdl.name}"`}
                        onClick={(e) => {
                          e.stopPropagation();
                          handleToggleHideModel(mdl.id);
                        }}
                      >
                        {isHidden ? <EyeOff className="w-3 h-3" /> : <Eye className="w-3 h-3" />}
                      </button>
                    </div>
                  );
                })}
              </div>
              <button
                type="button"
                className={`model-pick-btn ${pickModelMode ? 'active' : ''}`}
                title="Click models directly in the 3D viewport to select or deselect them together"
                onClick={() => setPickModelMode((v) => !v)}
              >
                <MousePointerClick className="w-3.5 h-3.5" />
                {pickModelMode ? 'Done Picking' : 'Pick in 3D'}
              </button>
            </div>
          )}

          {/* Multi-Plate Preview Switcher (shown when imported 3MF contains 2+ plates) */}
          {importedPlates.length > 1 && (
            <div className="plate-switcher-bar" aria-label="3MF Plates Preview">
              <span className="plate-switcher-title">
                Plates ({importedPlates.length})
              </span>
              <div className="plate-switcher-list">
                {importedPlates.map((plate, idx) => (
                  <button
                    key={`${plate.id}-${idx}`}
                    type="button"
                    className={`plate-card-btn ${idx === activePlateIndex ? 'active' : ''}`}
                    onClick={() => handleSelectPlate(idx)}
                  >
                    {plate.thumbnailDataUrl && (
                      <img
                        src={plate.thumbnailDataUrl}
                        alt={plate.name}
                        className="plate-thumb"
                      />
                    )}
                    <div className="plate-card-meta">
                      <span className="plate-card-name">{plate.name}</span>
                      <span className="plate-card-tris mono">
                        {plate.triangleCount.toLocaleString()} tris
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}
        </main>

        {/* RIGHT SIDEBAR: TOOLHEADS, TOOL SETTINGS, TRANSFORM, REPAIR */}
        <aside className="right-sidebar">
          {/* 1. SNAPMAKER U1 4-TOOLHEAD PALETTE */}
          <section className="panel-card">
            <div className="panel-head">
              <h3>Snapmaker U1 Toolheads (T0–T3)</h3>
              <span className="badge-cyan">Direct Extruders 1–4</span>
            </div>
            <p className="panel-hint">
              4 independent toolheads — no purge tower bloat. Keys <code>1–4</code> switch slots.
            </p>

            <div className="toolhead-list">
              {toolheads.map((slot) => {
                const isSelected = activeToolhead === slot.id;
                const pct = ((stats.toolheadTriangles[slot.id] / totalTris) * 100).toFixed(0);
                return (
                  <div
                    key={slot.id}
                    className={`toolhead-row ${isSelected ? 'selected' : ''}`}
                    onClick={() => setActiveToolhead(slot.id)}
                  >
                    <div className="toolhead-top">
                      <button
                        type="button"
                        className="swatch-picker"
                        style={{ backgroundColor: slot.color }}
                        onClick={(e) => {
                          e.stopPropagation();
                          const r = e.currentTarget.getBoundingClientRect();
                          setColorPickerState((prev) =>
                            prev?.slotId === slot.id
                              ? null
                              : {
                                  slotId: slot.id,
                                  rect: { top: r.top, left: r.left, bottom: r.bottom, right: r.right },
                                }
                          );
                        }}
                        title={`Change ${slot.code} color (${slot.color})`}
                        aria-label={`Change ${slot.code} color`}
                      />
                      <span className="slot-code mono">{slot.code}</span>
                      <input
                        type="text"
                        className="slot-name-input"
                        value={slot.name}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => updateSlot(slot.id, { name: e.target.value })}
                      />
                      <select
                        className="slot-filament-select"
                        value={slot.filament}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) =>
                          updateSlot(slot.id, {
                            filament: e.target.value as FilamentType,
                          })
                        }
                      >
                        <option value="PLA">PLA</option>
                        <option value="PETG">PETG</option>
                        <option value="TPU">TPU</option>
                        <option value="ABS">ABS</option>
                      </select>
                    </div>
                    <div className="slot-bar-row">
                      <div className="slot-bar-track">
                        <div
                          className="slot-bar-fill"
                          style={{
                            width: `${pct}%`,
                            backgroundColor: slot.color,
                          }}
                        />
                      </div>
                      <span className="slot-pct mono">{pct}%</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* 2. CONTEXTUAL TOOL SETTINGS */}
          <section className="panel-card">
            <div className="panel-head">
              <h3>Tool Settings</h3>
              <span className="mono text-xs text-cyan-400 uppercase">
                {activeTool === 'height'
                  ? 'RANGE PAINT'
                  : activeTool === 'triangle'
                    ? 'PRECISION'
                    : activeTool === 'texture'
                      ? 'TEXTURE PAINT'
                      : activeTool === 'transform'
                        ? 'TRANSFORM & SCALE'
                        : activeTool}
              </span>
            </div>

            {activeTool === 'brush' && (
              <div className="settings-stack">
                <div className="setting-item">
                  <div className="setting-label">
                    <span>Brush Radius</span>
                    <span className="mono">{brushRadius.toFixed(1)} mm</span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={35}
                    step={0.5}
                    value={brushRadius}
                    onChange={(e) => setBrushRadius(Number(e.target.value))}
                  />
                </div>
                <div className="setting-item">
                  <div className="setting-label">
                    <span>Surface Angle Falloff</span>
                    <span className="mono">{brushAngleFalloff}°</span>
                  </div>
                  <input
                    type="range"
                    min={15}
                    max={180}
                    step={5}
                    value={brushAngleFalloff}
                    onChange={(e) => setBrushAngleFalloff(Number(e.target.value))}
                  />
                </div>
              </div>
            )}

            {activeTool === 'fill' && (
              <div className="settings-stack">
                <div className="setting-item">
                  <div className="setting-label">
                    <span>Fill Recognition</span>
                    <span className="mono">{stats.partCount} {stats.partCount === 1 ? 'part' : 'parts'}</span>
                  </div>
                  <div className="segmented-row">
                    <button
                      type="button"
                      className={`seg-btn ${fillMode === 'part' ? 'active' : ''}`}
                      onClick={() => setFillMode('part')}
                    >
                      Whole Shell
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${fillMode === 'angle' ? 'active' : ''}`}
                      onClick={() => setFillMode('angle')}
                    >
                      By Angle
                    </button>
                  </div>
                </div>
                {fillMode === 'angle' && (
                  <div className="setting-item">
                    <div className="setting-label">
                      <span>Edge Angle Threshold</span>
                      <span className="mono">{fillAngleThreshold}°</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={90}
                      step={1}
                      value={fillAngleThreshold}
                      onChange={(e) => setFillAngleThreshold(Number(e.target.value))}
                    />
                    <div className="preset-row mt-1">
                      {[5, 15, 35, 60].map((deg) => (
                        <button
                          key={deg}
                          type="button"
                          className={`mini-btn ${fillAngleThreshold === deg ? 'accent' : ''}`}
                          onClick={() => setFillAngleThreshold(deg)}
                        >
                          {deg}°
                        </button>
                      ))}
                    </div>
                    <p className="panel-hint">
                      Click any face to fill by angle, or hold &amp; drag left click to select an
                      area and paint on release.
                    </p>
                  </div>
                )}
                {fillMode === 'part' && (
                  <p className="panel-hint">
                    {stats.partCount > 1
                      ? `Detects ${stats.partCount} parts/shells — hover and click any part to fill it whole.`
                      : 'Fills the entire connected mesh shell as one piece.'}
                  </p>
                )}
                <label className="cad-checkbox">
                  <input
                    type="checkbox"
                    checked={fillMatchColor}
                    onChange={(e) => setFillMatchColor(e.target.checked)}
                  />
                  <span>Stop at existing toolhead boundary</span>
                </label>
              </div>
            )}

            {activeTool === 'height' && (
              <div className="settings-stack">
                <div className="setting-item">
                  <div className="setting-label">
                    <span>Axis Direction</span>
                    <span className="mono">
                      {rangeAxis.toUpperCase()}: {activeBoundsMin[rangeAxisIdx].toFixed(1)}..
                      {activeBoundsMax[rangeAxisIdx].toFixed(1)} mm
                    </span>
                  </div>
                  <div className="segmented-row">
                    {([
                      { id: 'x', label: 'X Range' },
                      { id: 'y', label: 'Y Range' },
                      { id: 'z', label: 'Z Height' },
                    ] as Array<{ id: RangeAxis; label: string }>).map((ax) => (
                      <button
                        key={ax.id}
                        type="button"
                        className={`seg-btn ${rangeAxis === ax.id ? 'active' : ''}`}
                        onClick={() => handleSelectRangeAxis(ax.id)}
                      >
                        {ax.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    className="mini-btn"
                    onClick={() => {
                      setPickRangeTarget(null);
                      setRangeDimensions([]);
                      setRangeBands(
                        generateDefaultRangeBands(
                          activeBoundsMin[rangeAxisIdx],
                          activeBoundsMax[rangeAxisIdx],
                          4
                        )
                      );
                    }}
                  >
                    Auto 4 Bands
                  </button>
                  <button
                    type="button"
                    className="mini-btn"
                    onClick={() => {
                      setPickRangeTarget(null);
                      setRangeBands((prev) => [
                        ...prev,
                        {
                          id: `band-${Date.now()}`,
                          min: Number(activeBoundsMin[rangeAxisIdx].toFixed(1)),
                          max: Number(activeBoundsMax[rangeAxisIdx].toFixed(1)),
                          toolhead: activeToolhead,
                        },
                      ]);
                    }}
                  >
                    + Add Band
                  </button>
                </div>

                <div className="band-list">
                  {rangeBands.map((band, idx) => {
                    const isPickingMin =
                      pickRangeTarget?.bandIndex === idx && pickRangeTarget.field === 'min';
                    const isPickingMax =
                      pickRangeTarget?.bandIndex === idx && pickRangeTarget.field === 'max';
                    return (
                      <div key={band.id} className="band-row">
                        <div className={`band-field ${isPickingMin ? 'picking' : ''}`}>
                          <input
                            type="number"
                            step={0.5}
                            className="band-num-inline"
                            value={band.min}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              setRangeBands((prev) =>
                                prev.map((b, i) => (i === idx ? { ...b, min: v } : b))
                              );
                              setRangeDimensions((prev) =>
                                prev.map((d) =>
                                  d.bandId === band.id
                                    ? {
                                        ...d,
                                        min: Math.min(v, band.max),
                                        max: Math.max(v, band.max),
                                      }
                                    : d
                                )
                              );
                            }}
                          />
                          <button
                            type="button"
                            className={`band-pick-mini ${isPickingMin ? 'active' : ''}`}
                            title="Pick Start point from model"
                            aria-label="Pick Start point from model"
                            onClick={() =>
                              setPickRangeTarget((prev) =>
                                prev?.bandIndex === idx && prev.field === 'min'
                                  ? null
                                  : { bandIndex: idx, field: 'min' }
                              )
                            }
                          >
                            <Crosshair className="w-3 h-3" />
                          </button>
                        </div>
                        <span className="text-slate-500">–</span>
                        <div className={`band-field ${isPickingMax ? 'picking' : ''}`}>
                          <input
                            type="number"
                            step={0.5}
                            className="band-num-inline"
                            value={band.max}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              setRangeBands((prev) =>
                                prev.map((b, i) => (i === idx ? { ...b, max: v } : b))
                              );
                              setRangeDimensions((prev) =>
                                prev.map((d) =>
                                  d.bandId === band.id
                                    ? {
                                        ...d,
                                        min: Math.min(band.min, v),
                                        max: Math.max(band.min, v),
                                      }
                                    : d
                                )
                              );
                            }}
                          />
                          <button
                            type="button"
                            className={`band-pick-mini ${isPickingMax ? 'active' : ''}`}
                            title="Pick End point from model"
                            aria-label="Pick End point from model"
                            onClick={() =>
                              setPickRangeTarget((prev) =>
                                prev?.bandIndex === idx && prev.field === 'max'
                                  ? null
                                  : { bandIndex: idx, field: 'max' }
                              )
                            }
                          >
                            <Crosshair className="w-3 h-3" />
                          </button>
                        </div>
                        <select
                          className="band-th"
                          value={band.toolhead}
                          onChange={(e) => {
                            const th = Number(e.target.value) as ToolheadId;
                            setRangeBands((prev) =>
                              prev.map((b, i) => (i === idx ? { ...b, toolhead: th } : b))
                            );
                            setRangeDimensions((prev) =>
                              prev.map((d) =>
                                d.bandId === band.id ? { ...d, toolhead: th } : d
                              )
                            );
                          }}
                        >
                          <option value={0}>T0</option>
                          <option value={1}>T1</option>
                          <option value={2}>T2</option>
                          <option value={3}>T3</option>
                        </select>
                        <button
                          type="button"
                          className="icon-btn"
                          onClick={() => {
                            setPickRangeTarget(null);
                            setRangeDimensions((prev) =>
                              prev.filter((d) => d.bandId !== band.id)
                            );
                            setRangeBands((prev) => prev.filter((_, i) => i !== idx));
                          }}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    );
                  })}
                </div>

                <button
                  type="button"
                  className="btn-primary w-full"
                  onClick={handleApplyRangePaint}
                >
                  Apply {rangeAxis.toUpperCase()} Range Paint
                </button>
              </div>
            )}

            {activeTool === 'triangle' && (
              <div className="settings-stack">
                <div className="setting-item">
                  <div className="setting-label">
                    <span>Precision Edit Mode</span>
                    <span className="mono">
                      {precisionEditMode === 'erase' ? 'Restore Original' : toolheads[activeToolhead]?.code}
                    </span>
                  </div>
                  <div className="segmented-row">
                    <button
                      type="button"
                      className={`seg-btn ${precisionEditMode === 'color' ? 'active' : ''}`}
                      onClick={() => setPrecisionEditMode('color')}
                    >
                      Color
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${precisionEditMode === 'erase' ? 'active' : ''}`}
                      onClick={() => setPrecisionEditMode('erase')}
                    >
                      Erase
                    </button>
                  </div>
                </div>
                <div className="setting-item">
                  <div className="setting-label">
                    <span>Edit Space</span>
                    <span className="mono">
                      {precisionBrushRadius <= 0.01 ? 'Single Tri' : `${precisionBrushRadius.toFixed(1)} mm`}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={18}
                    step={0.5}
                    value={precisionBrushRadius}
                    onChange={(e) => setPrecisionBrushRadius(Number(e.target.value))}
                  />
                  <div className="preset-row mt-1">
                    {[
                      { label: '1 Tri', val: 0 },
                      { label: '2 mm', val: 2 },
                      { label: '5 mm', val: 5 },
                      { label: '10 mm', val: 10 },
                      { label: '16 mm', val: 16 },
                    ].map((preset) => (
                      <button
                        key={preset.label}
                        type="button"
                        className={`mini-btn ${precisionBrushRadius === preset.val ? 'accent' : ''}`}
                        onClick={() => setPrecisionBrushRadius(preset.val)}
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                </div>
                <p className="panel-hint">
                  {precisionEditMode === 'erase'
                    ? 'Click or drag to erase triangles back to their original color. Drag the bar to enlarge the erase area.'
                    : 'Click or drag to paint exact triangles, or enlarge the Edit Space bar to paint a wider area.'}
                </p>
              </div>
            )}
            {activeTool === 'texture' && (
              <div className="settings-stack">
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    className="mini-btn accent flex-1 flex items-center justify-center gap-1"
                    onClick={handleRandomTexturePaint}
                    title="Pick a random texture pattern, seed & rotation and paint the whole model"
                  >
                    <Shuffle className="w-3.5 h-3.5" />
                    Random Texture
                  </button>
                  <button
                    type="button"
                    className="mini-btn flex items-center justify-center gap-1"
                    onClick={() => textureFileInputRef.current?.click()}
                    title="Import any PNG/JPG/WebP/SVG texture image from disk or the web"
                  >
                    <ImagePlus className="w-3.5 h-3.5" />
                    Upload Image
                  </button>
                  <input
                    ref={textureFileInputRef}
                    type="file"
                    accept="image/*"
                    style={{ display: 'none' }}
                    onChange={handleUploadCustomTexture}
                  />
                </div>

                <div className="setting-item">
                  <div className="setting-label">
                    <span>Image Palette Match</span>
                    <span className="mono text-[10px] text-cyan-300">
                      {customTexture
                        ? `${customTexture.colorCount ?? customTexture.matchedPaletteColors?.length ?? 4} active`
                        : 'Auto-detect'}
                    </span>
                  </div>
                  <select
                    className="cad-select text-xs w-full"
                    value={imageMatchPaletteId}
                    title="Choose which filament palette uploaded image colors are matched to"
                    onChange={(e) => handleChangeImageMatchPalette(e.target.value)}
                  >
                    {FILAMENT_PRESET_PALETTES.map((pal) => (
                      <option key={pal.id} value={pal.id}>
                        {pal.name}
                      </option>
                    ))}
                    <option value="exact">Exact Image Colors</option>
                  </select>
                </div>

                {customTexture && (
                  <div className="custom-tex-card">
                    <div className="custom-tex-header">
                      <span className="custom-tex-title" title={`Custom: ${customTexture.name}`}>
                        Custom: {customTexture.name}
                      </span>
                      <button
                        type="button"
                        className="mini-btn"
                        onClick={() => setCustomTexture(null)}
                      >
                        Clear
                      </button>
                    </div>
                    {customTexture.previewDataUrl && (
                      <div className="custom-tex-preview-wrap">
                        <img
                          src={customTexture.previewDataUrl}
                          alt={customTexture.name}
                          className="custom-tex-preview-img"
                        />
                      </div>
                    )}
                    {customTexture.baseExtractedColors && customTexture.baseExtractedColors.length > 0 && (
                      <div className="custom-tex-colors-section">
                        <span className="custom-tex-colors-title">
                          Extracted Colors (check which colors to apply):
                        </span>
                        <div className="custom-tex-colors-grid">
                          {customTexture.baseExtractedColors.map((rawHex, i) => {
                            const enabledList =
                              customTexture.enabledColors ??
                              customTexture.baseExtractedColors!.map(() => true);
                            const isChecked = enabledList[i] !== false;
                            const activeCount = enabledList.filter(Boolean).length;
                            const activeSlotIdx = enabledList
                              .slice(0, i)
                              .filter(Boolean).length;
                            const matchedHex = isChecked
                              ? customTexture.matchedPaletteColors?.[activeSlotIdx] ?? rawHex
                              : rawHex;
                            return (
                              <label
                                key={i}
                                className={`custom-tex-color-item ${isChecked ? 'checked' : 'excluded'}`}
                                title={`Extracted ${rawHex}${isChecked ? ` → Toolhead T${activeSlotIdx} (${matchedHex})` : ' (excluded)'}`}
                              >
                                <input
                                  type="checkbox"
                                  checked={isChecked}
                                  disabled={isChecked && activeCount <= 1}
                                  onChange={() => handleToggleExtractedColor(i)}
                                />
                                <span
                                  className="custom-tex-swatch"
                                  style={{ backgroundColor: matchedHex }}
                                />
                                <span className="custom-tex-slot mono">
                                  {isChecked ? `T${activeSlotIdx}` : 'Skip'}
                                </span>
                                <span className="custom-tex-hex mono">
                                  {rawHex}
                                </span>
                              </label>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                <div className="texture-grid">
                  {TEXTURE_LIBRARY.map((pat) => {
                    const isSelected = !customTexture && texturePatternId === pat.id;
                    return (
                      <button
                        key={pat.id}
                        type="button"
                        className={`texture-card ${isSelected ? 'active' : ''}`}
                        title={pat.description}
                        onClick={() => {
                          setCustomTexture(null);
                          setTexturePatternId(pat.id);
                          setTextureScaleMm(pat.defaultScaleMm);
                          const nextEnabled = ensureValidEnabledTonesForPattern(
                            pat.id,
                            textureSeed,
                            textureEnabledTones
                          );
                          const hex: [string, string, string, string] = [
                            toolheads[0]?.color ?? '#ffffff',
                            toolheads[1]?.color ?? '#06b6d4',
                            toolheads[2]?.color ?? '#f97316',
                            toolheads[3]?.color ?? '#1e293b',
                          ];
                          const effMap = resolveEffectiveTextureToolheadMap(
                            pat.id,
                            textureSeed,
                            textureToolheadMap,
                            nextEnabled,
                            hex
                          );
                          runTexturePaint({
                            patternId: pat.id,
                            scaleMm: pat.defaultScaleMm,
                            rotationDeg: textureRotationDeg,
                            seed: textureSeed,
                            toolheadMapping: effMap,
                            customTile: null,
                            label: `Texture Paint: ${pat.name}`,
                          });
                        }}
                      >
                        {texturePreviews[pat.id] && (
                          <img
                            src={texturePreviews[pat.id]}
                            alt={pat.name}
                            className="texture-thumb"
                          />
                        )}
                        <span className="texture-name">{pat.name}</span>
                      </button>
                    );
                  })}
                </div>

                {!customTexture && (
                  <div className="custom-tex-card">
                    <div className="custom-tex-header">
                      <span className="custom-tex-colors-title">
                        Pattern Colors (check which colors to apply):
                      </span>
                      <button
                        type="button"
                        className="mini-btn"
                        onClick={handleSwapBuiltinColors}
                      >
                        Swap Colors
                      </button>
                    </div>
                    <div className="custom-tex-colors-grid">
                      {activeBuiltinUsedTones.map((toneIdx) => {
                        const isChecked = textureEnabledTones[toneIdx] !== false;
                        const activeCount = activeBuiltinUsedTones.filter(
                          (t) => textureEnabledTones[t] !== false
                        ).length;
                        const mappedTh = textureToolheadMap[toneIdx] ?? 0;
                        const fallbackTh = effectiveBuiltinToolheadMap[toneIdx] ?? mappedTh;
                        const swatchHex = toolheads[mappedTh]?.color ?? '#ffffff';
                        const filamentName = toolheads[mappedTh]?.name ?? `T${mappedTh}`;
                        return (
                          <div
                            key={toneIdx}
                            className={`custom-tex-color-item builtin-tex-color-row ${isChecked ? 'checked' : 'excluded'}`}
                            title={
                              isChecked
                                ? `Tone ${toneIdx + 1}: T${mappedTh} (${filamentName})`
                                : `Tone ${toneIdx + 1} excluded (remapped → T${fallbackTh})`
                            }
                          >
                            <label className="builtin-tex-check-label">
                              <input
                                type="checkbox"
                                checked={isChecked}
                                disabled={isChecked && activeCount <= 1}
                                onChange={() => handleToggleBuiltinTone(toneIdx)}
                              />
                              <span
                                className="custom-tex-swatch"
                                style={{ backgroundColor: swatchHex }}
                              />
                              <span className="custom-tex-hex mono">
                                {isChecked ? swatchHex.toUpperCase() : `Skip→T${fallbackTh}`}
                              </span>
                            </label>
                            <button
                              type="button"
                              className="builtin-tex-slot-btn mono"
                              title={`Click to cycle toolhead for Tone ${toneIdx + 1}`}
                              onClick={() => {
                                setTextureToolheadMap((prev) => {
                                  const next = [...prev] as [ToolheadId, ToolheadId, ToolheadId, ToolheadId];
                                  next[toneIdx] = ((next[toneIdx] + 1) % 4) as ToolheadId;
                                  return next;
                                });
                              }}
                            >
                              T{mappedTh}
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="setting-item">
                  <div className="setting-label">
                    <span>Pattern Scale</span>
                    <span className="mono">{textureScaleMm.toFixed(0)} mm</span>
                  </div>
                  <input
                    type="range"
                    min={4}
                    max={60}
                    step={1}
                    value={textureScaleMm}
                    onChange={(e) => setTextureScaleMm(Number(e.target.value))}
                  />
                </div>

                <div className="setting-item">
                  <div className="setting-label">
                    <span>Pattern Rotation</span>
                    <span className="mono">{textureRotationDeg}°</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={350}
                    step={10}
                    value={textureRotationDeg}
                    onChange={(e) => setTextureRotationDeg(Number(e.target.value))}
                  />
                </div>

                {customTexture && (
                  <div className="setting-item">
                    <div className="setting-label">
                      <span>Pattern Toolhead Mapping</span>
                      <button
                        type="button"
                        className="mini-btn"
                        onClick={() => {
                          const activeCnt =
                            customTexture.colorCount ??
                            customTexture.matchedPaletteColors?.length ??
                            4;
                          setTextureToolheadMap((prev) => {
                            if (activeCnt === 2) {
                              return [prev[1], prev[0], prev[2], prev[3]];
                            }
                            const next = [...prev] as [ToolheadId, ToolheadId, ToolheadId, ToolheadId];
                            const first = next[0];
                            for (let i = 0; i < activeCnt - 1; i++) next[i] = next[i + 1];
                            next[activeCnt - 1] = first;
                            return next;
                          });
                        }}
                      >
                        Swap Colors
                      </button>
                    </div>
                    <div className="tone-map-row">
                      {textureToolheadMap
                        .slice(
                          0,
                          customTexture.colorCount ??
                            customTexture.matchedPaletteColors?.length ??
                            4
                        )
                        .map((thId, toneIdx) => (
                          <button
                            key={toneIdx}
                            type="button"
                            className="tone-chip-btn"
                            title={`Click to cycle toolhead for pattern Tone ${toneIdx + 1}`}
                            onClick={() => {
                              setTextureToolheadMap((prev) => {
                                const next = [...prev] as [ToolheadId, ToolheadId, ToolheadId, ToolheadId];
                                next[toneIdx] = ((next[toneIdx] + 1) % 4) as ToolheadId;
                                return next;
                              });
                            }}
                          >
                            <span
                              className="tone-swatch-dot"
                              style={{ background: toolheads[thId]?.color ?? '#ffffff' }}
                            />
                            <span>T{thId}</span>
                          </button>
                        ))}
                    </div>
                  </div>
                )}

                <div className="setting-item">
                  <div className="setting-label">
                    <span>Surface Mapping</span>
                    <span className="mono text-[10px] text-cyan-300">
                      {textureProjectionMode === 'wrap360'
                        ? '360° Seamless'
                        : textureProjectionMode === 'planar'
                          ? 'Flat Front'
                          : 'Macro Tri-Planar'}
                    </span>
                  </div>
                  <div className="segmented-row">
                    {([
                      { id: 'triplanar-smooth', label: 'Smooth 3D' },
                      { id: 'wrap360', label: 'Wrap 360°' },
                      { id: 'planar', label: 'Front / Side' },
                    ] as Array<{ id: TextureProjectionMode; label: string }>).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        className={`seg-btn ${textureProjectionMode === m.id ? 'active' : ''}`}
                        onClick={() => setTextureProjectionMode(m.id)}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={texturePrintClean}
                    onChange={(e) => setTexturePrintClean(e.target.checked)}
                  />
                  <span>3D Print Clean (≥1.2 mm islands, no micro-specks)</span>
                </label>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={textureSolidBedBase}
                    onChange={(e) => setTextureSolidBedBase(e.target.checked)}
                  />
                  <span>Solid Bed Base (T0 first-layer adhesion)</span>
                </label>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={texturePreservePainted}
                    onChange={(e) => setTexturePreservePainted(e.target.checked)}
                  />
                  <span>Stop at toolhead boundary (keep painted areas untouched)</span>
                </label>

                {stats.triangleCount < 15_000 && (
                  <button
                    type="button"
                    className="mini-btn w-full"
                    onClick={handleSubdivideForTexture}
                    title="Coarse geometry detected — subdivide 4× so fine texture scales & fabrics look crisp"
                  >
                    Subdivide 4× for Crisp Detail ({stats.triangleCount.toLocaleString()} → {(stats.triangleCount * 4).toLocaleString()} tris)
                  </button>
                )}

                <button
                  type="button"
                  className="btn-primary w-full"
                  onClick={handleApplyTexturePaint}
                >
                  {texturePreservePainted
                    ? 'Apply Texture to Unpainted Areas'
                    : 'Apply Texture to Whole Model'}
                </button>
              </div>
            )}
            {activeTool === 'orbit' && (
              <p className="panel-hint">
                Orbit mode active. Pick a brush or Smart Fill tool on the left toolbar to edit.
              </p>
            )}

            {activeTool === 'transform' && (
              <div className="settings-stack">
                {selectedModelsLabel && (
                  <div className="text-[11px] font-semibold text-cyan-300 px-2 py-1 rounded bg-cyan-950/35 border border-cyan-500/30">
                    Targeting: {selectedModelsLabel}
                  </div>
                )}

                <div className="dim-readout mono">
                  <span>
                    Size: {activeDims[0].toFixed(1)}×{activeDims[1].toFixed(1)}×{activeDims[2].toFixed(1)}
                  </span>
                  <span>
                    Pos: ({activeCenter[0].toFixed(0)}, {activeCenter[1].toFixed(0)})
                  </span>
                </div>

                {/* ROTATION (ALL DIRECTIONS X / Y / Z) */}
                <div className="transform-subbox">
                  <div className="setting-label">
                    <span>Rotate (All Axes)</span>
                    <span className="mono text-[10px] text-slate-400">Degrees</span>
                  </div>
                  {(['x', 'y', 'z'] as const).map((ax) => (
                    <div key={ax} className="rot-axis-row">
                      <span className="rot-axis-badge mono">{ax.toUpperCase()}</span>
                      {[-90, -45, 45, 90].map((deg) => (
                        <button
                          key={deg}
                          type="button"
                          className="mini-btn rot-step-btn"
                          onClick={() => handleRotateAxis(ax, deg)}
                        >
                          {deg > 0 ? `+${deg}°` : `${deg}°`}
                        </button>
                      ))}
                    </div>
                  ))}
                  <div className="rot-custom-row">
                    <input
                      type="number"
                      step={5}
                      className="cad-input mono text-xs"
                      value={transformRotAngle}
                      onChange={(e) => setTransformRotAngle(Number(e.target.value))}
                      title="Custom rotation angle in degrees"
                    />
                    {(['x', 'y', 'z'] as const).map((ax) => (
                      <button
                        key={`custom-${ax}`}
                        type="button"
                        className="mini-btn"
                        onClick={() => handleRotateAxis(ax, transformRotAngle)}
                      >
                        Rot {ax.toUpperCase()}
                      </button>
                    ))}
                  </div>
                </div>

                {/* FULL SCALING CONTROL (UNIFORM & PER-AXIS) */}
                <div className="transform-subbox">
                  <div className="setting-label">
                    <span>Scale Control</span>
                    <label className="inline-flex items-center gap-1 cursor-pointer text-[11px] text-cyan-300">
                      <input
                        type="checkbox"
                        checked={transformUniformScale}
                        onChange={(e) => setTransformUniformScale(e.target.checked)}
                      />
                      Uniform
                    </label>
                  </div>

                  <div className="transform-btn-row">
                    <button type="button" className="mini-btn" onClick={() => handleScalePercent(50)}>
                      50%
                    </button>
                    <button type="button" className="mini-btn" onClick={() => handleScalePercent(75)}>
                      75%
                    </button>
                    <button type="button" className="mini-btn" onClick={() => handleScalePercent(125)}>
                      125%
                    </button>
                    <button type="button" className="mini-btn" onClick={() => handleScalePercent(200)}>
                      200%
                    </button>
                  </div>

                  <div className="xyz-input-grid">
                    <label className="xyz-cell">
                      <span>X mm</span>
                      <input
                        type="number"
                        step={1}
                        className="cad-input mono"
                        value={scaleDraftMm.x}
                        onChange={(e) => handleChangeScaleMmInput('x', e.target.value)}
                      />
                    </label>
                    <label className="xyz-cell">
                      <span>Y mm</span>
                      <input
                        type="number"
                        step={1}
                        className="cad-input mono"
                        value={scaleDraftMm.y}
                        onChange={(e) => handleChangeScaleMmInput('y', e.target.value)}
                      />
                    </label>
                    <label className="xyz-cell">
                      <span>Z mm</span>
                      <input
                        type="number"
                        step={1}
                        className="cad-input mono"
                        value={scaleDraftMm.z}
                        onChange={(e) => handleChangeScaleMmInput('z', e.target.value)}
                      />
                    </label>
                    <button
                      type="button"
                      className="mini-btn accent self-end"
                      onClick={handleApplyScaleDimensionsMm}
                    >
                      Set mm
                    </button>
                  </div>

                  <div className={transformUniformScale ? 'target-width-row' : 'xyz-input-grid'}>
                    {transformUniformScale ? (
                      <input
                        type="number"
                        step={5}
                        className="cad-input mono"
                        placeholder="Scale %"
                        value={scaleDraftPct.x}
                        onChange={(e) =>
                          setScaleDraftPct({
                            x: e.target.value,
                            y: e.target.value,
                            z: e.target.value,
                          })
                        }
                      />
                    ) : (
                      <>
                        <label className="xyz-cell">
                          <span>X %</span>
                          <input
                            type="number"
                            step={5}
                            className="cad-input mono"
                            value={scaleDraftPct.x}
                            onChange={(e) =>
                              setScaleDraftPct((p) => ({ ...p, x: e.target.value }))
                            }
                          />
                        </label>
                        <label className="xyz-cell">
                          <span>Y %</span>
                          <input
                            type="number"
                            step={5}
                            className="cad-input mono"
                            value={scaleDraftPct.y}
                            onChange={(e) =>
                              setScaleDraftPct((p) => ({ ...p, y: e.target.value }))
                            }
                          />
                        </label>
                        <label className="xyz-cell">
                          <span>Z %</span>
                          <input
                            type="number"
                            step={5}
                            className="cad-input mono"
                            value={scaleDraftPct.z}
                            onChange={(e) =>
                              setScaleDraftPct((p) => ({ ...p, z: e.target.value }))
                            }
                          />
                        </label>
                      </>
                    )}
                    <button
                      type="button"
                      className="mini-btn accent self-end"
                      onClick={handleApplyScalePercentFields}
                    >
                      Apply %
                    </button>
                  </div>

                  <div className="transform-btn-row">
                    <button
                      type="button"
                      className="mini-btn"
                      onClick={() => handleScaleFactor(0.1, 'Scaled ÷10 (cm → mm)')}
                      title="Convert centimeters to millimeters (÷10)"
                    >
                      ÷10 cm
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      onClick={() => handleScaleFactor(1 / 25.4, 'Scaled ÷25.4 (in → mm)')}
                      title="Convert inches to millimeters (÷25.4)"
                    >
                      ÷25.4 in
                    </button>
                    <button
                      type="button"
                      className={`mini-btn col-span-2 ${!stats.fitsBuildVolume ? 'warn' : 'accent'}`}
                      style={{ gridColumn: 'span 2' }}
                      onClick={() => handleFitToBuildPlate(250)}
                    >
                      Fit 270mm Plate
                    </button>
                  </div>
                </div>

                {/* MOVE TO ANY POINT ON BUILD PLATE */}
                <div className="transform-subbox">
                  <div className="setting-label">
                    <span>Move on Plate (mm)</span>
                    <span className="mono text-[10px] text-slate-400">±135 bed</span>
                  </div>

                  <button
                    type="button"
                    className={`mini-btn w-full inline-flex items-center justify-center gap-1.5 ${pickPlatePointMode ? 'accent' : ''}`}
                    onClick={() => setPickPlatePointMode((v) => !v)}
                    title="Click any point on the 270×270mm build plate in 3D to move the model there"
                  >
                    <MousePointerClick className="w-3.5 h-3.5" />
                    {pickPlatePointMode ? 'Click on Plate in 3D...' : 'Click Plate to Place'}
                  </button>

                  <div className="xyz-input-grid">
                    <label className="xyz-cell">
                      <span>Pos X</span>
                      <input
                        type="number"
                        step={5}
                        className="cad-input mono"
                        value={posDraft.x}
                        onChange={(e) => setPosDraft((p) => ({ ...p, x: e.target.value }))}
                      />
                    </label>
                    <label className="xyz-cell">
                      <span>Pos Y</span>
                      <input
                        type="number"
                        step={5}
                        className="cad-input mono"
                        value={posDraft.y}
                        onChange={(e) => setPosDraft((p) => ({ ...p, y: e.target.value }))}
                      />
                    </label>
                    <label className="xyz-cell">
                      <span>Base Z</span>
                      <input
                        type="number"
                        step={1}
                        className="cad-input mono"
                        value={posDraft.z}
                        onChange={(e) => setPosDraft((p) => ({ ...p, z: e.target.value }))}
                      />
                    </label>
                    <button
                      type="button"
                      className="mini-btn accent self-end"
                      onClick={handleApplyPositionMove}
                    >
                      Move
                    </button>
                  </div>

                  <div className="plate-snap-row">
                    <button
                      type="button"
                      className="mini-btn"
                      onClick={() => handleSnapPlatePreset('center')}
                    >
                      Center (0,0)
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      onClick={() => handleSnapPlatePreset('drop-z')}
                    >
                      Drop Z=0
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      title="Move to Front-Left corner"
                      onClick={() => handleSnapPlatePreset('fl')}
                    >
                      FL
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      title="Move to Front-Right corner"
                      onClick={() => handleSnapPlatePreset('fr')}
                    >
                      FR
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      title="Move to Back-Left corner"
                      onClick={() => handleSnapPlatePreset('bl')}
                    >
                      BL
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      title="Move to Back-Right corner"
                      onClick={() => handleSnapPlatePreset('br')}
                    >
                      BR
                    </button>
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* 3. MESH REPAIR & PRINTABILITY */}
          <section className="panel-card">
            <div className="panel-head">
              <h3>
                <Wrench className="w-3.5 h-3.5 inline mr-1 text-cyan-400" />
                Printability &amp; Repair
              </h3>
              {stats.nonManifoldEdges === 0 && stats.invertedNormals === 0 ? (
                <span className="badge-ok">
                  <CheckCircle2 className="w-3 h-3" /> Manifold
                </span>
              ) : (
                <span className="badge-warn">Needs Fix</span>
              )}
            </div>

            <div className="diag-grid mono">
              <div>Tris: {stats.triangleCount.toLocaleString()}</div>
              <div>Parts / Shells: {stats.partCount} / {stats.shellCount}</div>
              <div>Non-manifold: {stats.nonManifoldEdges}</div>
              <div>Inverted: {stats.invertedNormals}</div>
              <div>Overhangs &gt;45°: {stats.overhangTriangles}</div>
              <div>
                Bed Fit:{' '}
                <span className={stats.fitsBuildVolume ? 'text-emerald-400' : 'text-amber-400'}>
                  {stats.fitsBuildVolume ? 'OK' : 'Exceeds'}
                </span>
              </div>
            </div>

            <div className="bool-btn-row mt-2">
              <button
                type="button"
                disabled={booleanBusy}
                className="mini-btn"
                onClick={handleRepairMesh}
              >
                Auto-Repair Mesh
              </button>
            </div>
          </section>

          {/* EXPORT CTA */}
          <button
            type="button"
            className="btn-primary w-full py-2.5"
            onClick={() => setExportOpen(true)}
          >
            <Download className="w-4 h-4" /> Export Slicer-Ready .3MF / .STL
          </button>
        </aside>
      </div>

      {colorPickerState && (
        <ColorPickerPopover
          color={toolheads[colorPickerState.slotId]?.color ?? '#06B6D4'}
          slotCode={toolheads[colorPickerState.slotId]?.code ?? 'T0'}
          anchorRect={colorPickerState.rect}
          onChange={(nextHex) => updateSlot(colorPickerState.slotId, { color: nextHex })}
          onClose={() => setColorPickerState(null)}
        />
      )}

      {exportOpen && (
        <ExportModal
          isOpen={exportOpen}
          meshData={meshData}
          stats={stats}
          toolheads={toolheads}
          importedPrintSettings={importedPrintSettings}
          onClose={() => setExportOpen(false)}
          onStatusToast={showToast}
          onFitToPlate={() => handleFitToBuildPlate(250)}
        />
      )}
    </div>
  );
}

export default App;
