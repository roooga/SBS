import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Brush,
  Camera,
  CheckCircle2,
  Compass,
  Copy,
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
  Pin,
  PinOff,
  Plus,
  Redo2,
  Shuffle,
  Sparkles,
  Spline,
  Trash2,
  Undo2,
  Upload,
  Wand2,
  Wrench,
  X,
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
  validateTriangleSlotLength,
} from './core/meshUtils';
import { parseOBJ } from './core/objIO';
import { applyAxisRangePaint, generateDefaultRangeBands } from './core/paintEngine';
import { smoothSeamCutAndDespeckle } from './core/partBoundaryEngine';
import {
  applyPrintableTexturePaint,
  buildCustomTextureTileFromImage,
  getPatternUsedTones,
  parseHexBytes,
  quantizeRgbaToSelectedColors,
  rematchPaletteColors,
  renderCustomTexturePreviewDataUrl,
  renderTexturePreviewDataUrl,
  resolveEffectiveTextureToolheadMap,
  subdivideMeshMidpoint,
  TEXTURE_LIBRARY,
} from './core/texturePaintEngine';
import {
  AI_ASSIST_DEFAULT_VIEWS,
  AI_ASSIST_PROMPT_STYLES,
  AI_ASSIST_RESOLUTION,
  AI_ASSIST_VIEWS,
  AiAssistCapturedView,
  AiAssistPaletteColor,
  AiAssistPromptStyle,
  AiAssistViewName,
  buildAiAssistPrompt,
  computeAiAssistCoverage,
  getAiAssistPreviewFileName,
  normalizePaletteHex,
  sanitizeAiAssistModelName,
} from './core/aiAssistEngine';
import {
  AiAssistImportedView,
  AiAssistPreviewMode,
  AiAssistTriangleProjectionData,
  alignImportedImageToSilhouette,
  assertSlotsInPalette,
  backProjectAndFillMeshColors,
  BackProjectViewInput,
  buildSnappedPalette,
  computeRegistrationIoU,
  decodeImageFileToRgba,
  fillSlotsMultiSourceBFS,
  freezeProjectionTriangleColors,
  logViewSlotSamples,
  matchViewFromFilename,
  meshPositionsMatch,
  rgbaToPngObjectUrl,
  validateAndResampleImage,
} from './core/aiAssistImportEngine';
import {
  assignClustersToToolheads,
  assignClusterToToolheadSlot,
  buildAssignmentResultFromMapping,
  buildTriToolheadsFromMapping,
  carryPinsAcrossRecluster,
  ClusterToolheadRow,
  ColorReductionProgress,
  ColorReductionResult,
  DEFAULT_CLUSTER_THRESHOLD,
  reconcileToolheadsWithReduction,
  ToolheadAssignmentResult,
} from './core/aiAssistColorReduce';
import type { ReduceWorkerResponse } from './workers/aiAssistReduce.worker';
import {
  AiAssistDiagnosticRoi,
  AiAssistDiagnosticRunCapture,
  buildAiAssistSampleDiagnosticReport,
  downloadTextFile,
} from './core/aiAssistDiagnosticExport';
import {
  AiAssistSessionSummary,
  computeMeshFileHash,
  deleteAiAssistSession,
  listAiAssistSessions,
  loadAiAssistSession,
  saveAiAssistSession,
} from './core/aiAssistSessionDb';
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
  SlotStrokeDelta,
  SmartFillMode,
  TextureProjectionMode,
  ToolheadId,
  ToolheadSlot,
  ViewportPerfMetrics,
  ViewportRuntimeError,
} from './types/studio';

const MAX_STROKE_HISTORY = 30;
const REMOUNT_WINDOW_MS = 10_000;
const MOUNT_GUARD_KEY = '__SBS_MOUNT_GUARD__';

type HistoryEntry =
  | {
      kind: 'slot-stroke';
      label: string;
      triCount: number;
      delta: SlotStrokeDelta;
    }
  | {
      kind: 'mesh';
      label: string;
      mesh: EditableMeshData;
      slots: Int8Array | Uint8Array;
      manual: Uint8Array;
      manualEntries: Array<[number, number]>;
    };

interface MountGuardState {
  timestamps: number[];
  loopBroken: boolean;
  lastError: ViewportRuntimeError | null;
}

function getMountGuardState(): MountGuardState {
  const win = window as unknown as Record<string, MountGuardState | undefined>;
  if (!win[MOUNT_GUARD_KEY]) {
    let saved: MountGuardState | null = null;
    try {
      const raw = sessionStorage.getItem(MOUNT_GUARD_KEY);
      if (raw) saved = JSON.parse(raw) as MountGuardState;
    } catch {
      // ignore storage failures
    }
    win[MOUNT_GUARD_KEY] = saved ?? { timestamps: [], loopBroken: false, lastError: null };
  }
  return win[MOUNT_GUARD_KEY]!;
}

function persistMountGuardState(state: MountGuardState): void {
  try {
    sessionStorage.setItem(MOUNT_GUARD_KEY, JSON.stringify(state));
  } catch {
    // ignore storage failures
  }
}

function stripSlotArraysFromMesh(m: EditableMeshData): EditableMeshData {
  if (m.triangleSlot === undefined && m.triangleManual === undefined) return m;
  const copy = { ...m };
  delete copy.triangleSlot;
  delete copy.triangleManual;
  return copy;
}

interface HexSyncInputProps {
  value: string;
  className?: string;
  ariaLabel?: string;
  onCommitHex: (hex: string) => void;
}

const HexSyncInput: React.FC<HexSyncInputProps> = ({
  value,
  className,
  ariaLabel,
  onCommitHex,
}) => {
  const [draft, setDraft] = useState(value);
  useEffect(() => {
    setDraft(value);
  }, [value]);

  return (
    <input
      type="text"
      className={className}
      value={draft}
      aria-label={ariaLabel}
      onClick={(e) => e.stopPropagation()}
      onChange={(e) => {
        const next = e.target.value;
        setDraft(next);
        if (/^#?[0-9a-fA-F]{6}$/.test(next.trim())) {
          onCommitHex(normalizePaletteHex(next));
        }
      }}
      onBlur={() => {
        const clean = draft.trim();
        if (/^#?[0-9a-fA-F]{3,6}$/.test(clean)) {
          const norm = normalizePaletteHex(clean);
          setDraft(norm);
          onCommitHex(norm);
        } else {
          setDraft(value);
        }
      }}
    />
  );
};

interface RangeNumberInputProps {
  value: number;
  step?: number;
  className?: string;
  ariaLabel?: string;
  onCommitNumber: (val: number) => void;
}

const RangeNumberInput: React.FC<RangeNumberInputProps> = ({
  value,
  step = 0.5,
  className,
  ariaLabel,
  onCommitNumber,
}) => {
  const [draft, setDraft] = useState(() => String(value));
  const focusedRef = useRef(false);

  useEffect(() => {
    if (!focusedRef.current) {
      setDraft(String(value));
    }
  }, [value]);

  return (
    <input
      type="number"
      step={step}
      className={className}
      aria-label={ariaLabel}
      value={draft}
      onFocus={() => {
        focusedRef.current = true;
      }}
      onChange={(e) => {
        const raw = e.target.value;
        setDraft(raw);
        const trimmed = raw.trim();
        if (trimmed === '' || raw === '-' || trimmed === '-' || trimmed === '.' || trimmed === '-.') {
          return;
        }
        const parsed = Number(trimmed);
        if (Number.isFinite(parsed)) {
          onCommitNumber(parsed);
        }
      }}
      onBlur={() => {
        focusedRef.current = false;
        const trimmed = draft.trim();
        const parsed = Number(trimmed);
        if (trimmed !== '' && Number.isFinite(parsed)) {
          setDraft(String(parsed));
          onCommitNumber(parsed);
        } else {
          setDraft(String(value));
        }
      }}
    />
  );
};

function createRangeBandsByAxis(
  boundsMin: readonly [number, number, number],
  boundsMax: readonly [number, number, number]
): Record<RangeAxis, RangeBand[]> {
  return {
    x: generateDefaultRangeBands(boundsMin[0], boundsMax[0], 4),
    y: generateDefaultRangeBands(boundsMin[1], boundsMax[1], 4),
    z: generateDefaultRangeBands(boundsMin[2], boundsMax[2], 4),
  };
}

interface ViewportErrorBoundaryProps {
  loopBroken: boolean;
  onError: (err: ViewportRuntimeError) => void;
  runtimeError: ViewportRuntimeError | null;
  children: React.ReactNode;
}

interface ViewportErrorBoundaryState {
  hasError: boolean;
  errorMessage: string | null;
}

class ViewportErrorBoundary extends React.Component<
  ViewportErrorBoundaryProps,
  ViewportErrorBoundaryState
> {
  constructor(props: ViewportErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: null };
  }

  static getDerivedStateFromError(error: Error): ViewportErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || 'Viewport render error',
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error('[ViewportErrorBoundary]', error);
    const guard = getMountGuardState();
    const errObj: ViewportRuntimeError = {
      source: 'boundary',
      message: error?.message || 'Viewport render error',
      stack: error?.stack || info.componentStack || undefined,
    };
    guard.lastError = errObj;
    persistMountGuardState(guard);
    this.props.onError(errObj);
  }

  render(): React.ReactNode {
    if (this.state.hasError || this.props.loopBroken) {
      const msg =
        this.state.errorMessage ||
        this.props.runtimeError?.message ||
        'Viewport stopped after repeated errors.';
      return (
        <div
          role="alert"
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '24px',
            background: '#14171f',
            color: '#f87171',
            textAlign: 'center',
            gap: '8px',
            zIndex: 20,
          }}
        >
          <strong style={{ fontSize: '15px' }}>
            {this.props.loopBroken ? 'Auto-Recovery Stopped (Remount Loop)' : '3D Viewport Error'}
          </strong>
          <span style={{ fontSize: '13px', maxWidth: '520px', color: '#fecaca' }}>
            {msg}
          </span>
        </div>
      );
    }
    return this.props.children;
  }
}

export function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Explicit remount loop breaker (> 2 mounts within 10s stops auto-recovery & displays last error)
  const [remountLoopBroken, setRemountLoopBroken] = useState<boolean>(() => {
    return getMountGuardState().loopBroken;
  });
  const [runtimeError, setRuntimeError] = useState<ViewportRuntimeError | null>(() => {
    const g = getMountGuardState();
    return g.loopBroken ? g.lastError : null;
  });
  const [forceRawFallback, setForceRawFallback] = useState<boolean>(false);
  const [perfMetrics, setPerfMetrics] = useState<ViewportPerfMetrics>({
    paintMs: 0,
    uploadMs: 0,
    renderMs: 0,
  });

  useEffect(() => {
    const guard = getMountGuardState();
    const now = Date.now();
    guard.timestamps = guard.timestamps.filter((t) => now - t <= REMOUNT_WINDOW_MS);
    guard.timestamps.push(now);
    if (guard.timestamps.length > 2) {
      guard.loopBroken = true;
      if (!guard.lastError) {
        guard.lastError = {
          source: 'remount-loop',
          message: `Stopped auto-recovery: app mounted ${guard.timestamps.length} times within 10 seconds.`,
          stack: new Error('Remount loop detected').stack,
        };
      }
      setRemountLoopBroken(true);
      setRuntimeError(guard.lastError);
    } else {
      // Clear non-loop historical error on fresh mount so old HMR errors do not linger across reloads
      guard.lastError = null;
    }
    persistMountGuardState(guard);
  }, []);

  const reportViewportError = useCallback((err: ViewportRuntimeError) => {
    const guard = getMountGuardState();
    guard.lastError = err;
    persistMountGuardState(guard);
    setRuntimeError(err);
    if (err.source === 'slot-mismatch') {
      setForceRawFallback(true);
    }
  }, []);

  const clearRuntimeError = useCallback(() => {
    const guard = getMountGuardState();
    guard.lastError = null;
    persistMountGuardState(guard);
    setRuntimeError(null);
  }, []);

  // Model-owned per-triangle slot & manual mark arrays live on mutable refs OUTSIDE React state
  const initialSampleRef = useRef<EditableMeshData | null>(null);
  if (!initialSampleRef.current) {
    const s = createGeometricBadgeSample();
    initialSampleRef.current = {
      ...s,
      originalToolheads: new Uint8Array(s.faceToolheads),
    };
  }
  const triangleSlotRef = useRef<Int8Array>(
    new Int8Array(initialSampleRef.current.faceToolheads)
  );
  const triangleManualRef = useRef<Uint8Array>(
    new Uint8Array(initialSampleRef.current.faceToolheads.length)
  );
  const manualMarksRef = useRef<Map<number, number>>(new Map());
  const modelGenerationRef = useRef<number>(0);
  const nextClusterIdCounterRef = useRef<number>(0);
  const skipNextAutoSessionRef = useRef<boolean>(false);
  const resetViewportResourcesRef = useRef<{
    disposeGeometryAndMaterials: () => void;
    recreateAndClearIdTarget: () => void;
  } | null>(null);
  const enqueueDirtyTrisRef = useRef<
    ((tris?: Uint32Array | number[] | null) => void) | null
  >(null);
  const pushColoursToMeshRef = useRef<
    | ((
        dirtyTris?: ArrayLike<number> | null,
        overrides?: {
          toolheads?: ToolheadSlot[];
          projectionFrozen?: boolean;
          frozenColorRevision?: number;
        }
      ) => void)
    | null
  >(null);
  const pushColoursToMesh = useCallback(
    (
      dirtyTris?: ArrayLike<number> | null,
      overrides?: {
        toolheads?: ToolheadSlot[];
        projectionFrozen?: boolean;
        frozenColorRevision?: number;
      }
    ) => {
      pushColoursToMeshRef.current?.(dirtyTris ?? null, overrides);
    },
    []
  );
  const validatePipelineMeshRef = useRef<
    ((context: string) => { valid: boolean; reason?: string }) | null
  >(null);
  const validatePipelineMesh = useCallback((context: string) => {
    return validatePipelineMeshRef.current?.(context) ?? { valid: true };
  }, []);
  const pendingSlotSyncRef = useRef<{
    slots: Int8Array;
    manual: Uint8Array;
    manualEntries?: Array<[number, number]>;
  } | null>(null);
  const [slotRevision, setSlotRevision] = useState(0);

  // Sample & Geometry State (never stores triangleSlot or triangleManual in React state)
  const withOriginalColors = useCallback((m: EditableMeshData): EditableMeshData => {
    const triCount = m.faceToolheads.length;
    const hasOrig = Boolean(m.originalToolheads && m.originalToolheads.length === triCount);
    const cleaned = stripSlotArraysFromMesh(m);
    if (hasOrig) return cleaned;
    return {
      ...cleaned,
      originalToolheads: new Uint8Array(m.faceToolheads),
    };
  }, []);

  const [meshData, setMeshData] = useState<EditableMeshData>(() =>
    stripSlotArraysFromMesh(initialSampleRef.current!)
  );
  const meshDataRef = useRef(meshData);
  meshDataRef.current = meshData;

  const validateSlotsOnce = useCallback(
    (
      slots: Int8Array | Uint8Array | undefined | null,
      triCount: number,
      context: string
    ): boolean => {
      const check = validateTriangleSlotLength(slots, triCount, context);
      if (!check.valid && check.error) {
        console.error(check.error);
        reportViewportError({
          source: 'slot-mismatch',
          message: check.error,
          stack: new Error(check.error).stack,
        });
        setForceRawFallback(true);
        return false;
      }
      setForceRawFallback(false);
      return true;
    },
    [reportViewportError]
  );

  // Atomically commit new geometry slot arrays in lockstep with React rendering meshData
  useLayoutEffect(() => {
    const pending = pendingSlotSyncRef.current;
    if (!pending) return;
    pendingSlotSyncRef.current = null;
    const triCount = Math.floor(meshData.positions.length / 9);
    triangleSlotRef.current = pending.slots;
    triangleManualRef.current = pending.manual;
    if (pending.manualEntries !== undefined) {
      manualMarksRef.current = new Map(pending.manualEntries);
    }
    const ok = validateSlotsOnce(pending.slots, triCount, 'mesh-load');
    if (ok && !remountLoopBroken) {
      setRuntimeError((prev) => (prev?.source === 'slot-mismatch' ? null : prev));
    }
    enqueueDirtyTrisRef.current?.();
  }, [meshData, validateSlotsOnce, remountLoopBroken]);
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
  const [fillEnclosedHoles, setFillEnclosedHoles] = useState(false);

  // Range Paint Bands (preserved independently per X / Y / Z axis)
  const [rangeAxis, setRangeAxis] = useState<RangeAxis>('z');
  const [rangeBandsByAxis, setRangeBandsByAxis] = useState<Record<RangeAxis, RangeBand[]>>(() => {
    const initMesh = initialSampleRef.current ?? createGeometricBadgeSample();
    const initStats = computeMeshStats(initMesh);
    return createRangeBandsByAxis(initStats.boundsMin, initStats.boundsMax);
  });
  const [pickRangeTarget, setPickRangeTarget] = useState<{
    bandIndex: number;
    field: 'min' | 'max';
  } | null>(null);
  const [rangeDimensionsByAxis, setRangeDimensionsByAxis] = useState<
    Record<RangeAxis, RangeDimensionOverlay[]>
  >({ x: [], y: [], z: [] });

  const rangeBands = rangeBandsByAxis[rangeAxis];
  const rangeDimensions = rangeDimensionsByAxis[rangeAxis];

  const setRangeBands = useCallback(
    (updater: RangeBand[] | ((prev: RangeBand[]) => RangeBand[])) => {
      setRangeBandsByAxis((prev) => {
        const cur = prev[rangeAxis];
        const next = typeof updater === 'function' ? updater(cur) : updater;
        return { ...prev, [rangeAxis]: next };
      });
    },
    [rangeAxis]
  );

  const setRangeDimensions = useCallback(
    (
      updater:
        | RangeDimensionOverlay[]
        | ((prev: RangeDimensionOverlay[]) => RangeDimensionOverlay[])
    ) => {
      setRangeDimensionsByAxis((prev) => {
        const cur = prev[rangeAxis];
        const next = typeof updater === 'function' ? updater(cur) : updater;
        return { ...prev, [rangeAxis]: next };
      });
    },
    [rangeAxis]
  );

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

  // AI Assist Paint State
  const [aiSelectedViews, setAiSelectedViews] = useState<AiAssistViewName[]>(
    () => [...AI_ASSIST_DEFAULT_VIEWS]
  );
  const [aiPalette, setAiPalette] = useState<AiAssistPaletteColor[]>([]);
  const [aiPromptStyle, setAiPromptStyle] = useState<AiAssistPromptStyle>('Realistic');
  const [aiCapturedViews, setAiCapturedViews] = useState<
    Partial<Record<AiAssistViewName, AiAssistCapturedView>>
  >({});
  const [aiCaptureBusy, setAiCaptureBusy] = useState<boolean>(false);
  const aiAssistCaptureRef = useRef<
    | ((
        views: AiAssistViewName[],
        modelName: string
      ) => Promise<Partial<Record<AiAssistViewName, AiAssistCapturedView>>>)
    | null
  >(null);
  const aiAssistPreviewRef = useRef<
    | ((
        projectionData: AiAssistTriangleProjectionData,
        mode: AiAssistPreviewMode,
        showUnassigned: boolean,
        triToolheads?: Int8Array | Uint8Array | null,
        toolheadColors?: readonly [string, string, string, string] | null,
        frozenColors?: Uint8Array | null,
        frozenHasColor?: Uint8Array | null
      ) => Promise<Partial<Record<AiAssistViewName, string>>>)
    | null
  >(null);
  const livePalettePreviewRef = useRef<
    ((slotIndex: number | null, hex?: string) => void) | null
  >(null);
  const aiPreviewInFlightRef = useRef<boolean>(false);
  const aiPreviewDirtyWhileBusyRef = useRef<boolean>(false);
  const [aiPreviewRerunSeq, setAiPreviewRerunSeq] = useState<number>(0);
  const aiPromptTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  const aiImportFileInputRef = useRef<HTMLInputElement | null>(null);
  const aiCapturedViewsRef = useRef<
    Partial<Record<AiAssistViewName, AiAssistCapturedView>>
  >({});
  aiCapturedViewsRef.current = aiCapturedViews;

  // AI Assist Import Stage & Persisted Session State
  type RawImportedFileRecord = {
    id: string;
    fileName: string;
    originalUrl: string;
    srcWidth: number;
    srcHeight: number;
    srcRgba: Uint8ClampedArray;
    assignedView: AiAssistViewName | null;
    acceptedAnyway: boolean;
    previewMode: 'original' | 'imported' | 'difference';
  };
  const [aiRawImports, setAiRawImports] = useState<RawImportedFileRecord[]>([]);
  const [aiImportedRows, setAiImportedRows] = useState<AiAssistImportedView[]>([]);
  const [aiSavedSessions, setAiSavedSessions] = useState<AiAssistSessionSummary[]>([]);
  const [aiActiveSessionId, setAiActiveSessionId] = useState<string | null>(null);
  const [aiSessionError, setAiSessionError] = useState<string | null>(null);
  const [aiProjectionData, setAiProjectionData] =
    useState<AiAssistTriangleProjectionData | null>(null);
  const [aiReduction, setAiReduction] = useState<ColorReductionResult | null>(null);
  const aiReductionRef = useRef<ColorReductionResult | null>(null);
  aiReductionRef.current = aiReduction;
  const aiProjectionDataRef = useRef<AiAssistTriangleProjectionData | null>(null);
  aiProjectionDataRef.current = aiProjectionData;
  const [aiDiagRoi, setAiDiagRoi] = useState<AiAssistDiagnosticRoi | null>(null);
  const aiDiagRoiRef = useRef<AiAssistDiagnosticRoi | null>(null);
  aiDiagRoiRef.current = aiDiagRoi;
  const aiDiagRunRef = useRef<AiAssistDiagnosticRunCapture | null>(null);
  const [aiClusterThreshold, setAiClusterThreshold] = useState<number>(DEFAULT_CLUSTER_THRESHOLD);
  const aiClusterThresholdRef = useRef<number>(aiClusterThreshold);
  aiClusterThresholdRef.current = aiClusterThreshold;
  const aiLastViewInputsRef = useRef<BackProjectViewInput[]>([]);
  const [aiReduceProgress, setAiReduceProgress] = useState<ColorReductionProgress | null>(null);
  const [aiClusterToToolhead, setAiClusterToToolhead] = useState<ToolheadId[]>([]);
  const [aiPinnedClusters, setAiPinnedClusters] = useState<Record<number, ToolheadId>>({});
  const [aiHighlightedCluster, setAiHighlightedCluster] = useState<number | null>(null);
  const aiReductionSeededRef = useRef<boolean>(false);
  const aiLastAssignmentRowsRef = useRef<ClusterToolheadRow[]>([]);
  const aiClusterToToolheadRef = useRef<ToolheadId[]>([]);
  aiClusterToToolheadRef.current = aiClusterToToolhead;
  const aiAssignmentRef = useRef<ToolheadAssignmentResult | null>(null);
  const [projectionFrozen, setProjectionFrozen] = useState<boolean>(false);
  const projectionFrozenRef = useRef<boolean>(false);
  projectionFrozenRef.current = projectionFrozen;
  const frozenTriColorsRef = useRef<Uint8Array | null>(null);
  const frozenTriHasColorRef = useRef<Uint8Array | null>(null);
  const [frozenColorRevision, setFrozenColorRevision] = useState<number>(0);
  const frozenColorRevisionRef = useRef<number>(0);
  frozenColorRevisionRef.current = frozenColorRevision;
  const aiCapturePositionsRef = useRef<Float32Array | null>(null);
  const skipNextProjectionEffectRef = useRef<boolean>(false);
  const prevAiMeshTriCountRef = useRef<number>(
    Math.floor(initialSampleRef.current.positions.length / 9)
  );
  const aiReduceWorkerRef = useRef<Worker | null>(null);
  const aiReduceJobIdRef = useRef<number>(0);
  const toolheadsRef = useRef<ToolheadSlot[]>(toolheads);
  toolheadsRef.current = toolheads;
  const [aiPreviewMode, setAiPreviewMode] = useState<AiAssistPreviewMode>('toolheads');
  const [aiShowUnassigned, setAiShowUnassigned] = useState<boolean>(false);
  const [aiPreviewUrls, setAiPreviewUrls] = useState<
    Partial<Record<AiAssistViewName, string>>
  >({});
  const [aiPreviewBusy, setAiPreviewBusy] = useState<boolean>(false);
  const aiImportedRowsRef = useRef<AiAssistImportedView[]>([]);
  aiImportedRowsRef.current = aiImportedRows;
  const aiRawImportsRef = useRef<RawImportedFileRecord[]>([]);
  aiRawImportsRef.current = aiRawImports;
  const aiPreviewUrlsRef = useRef<Partial<Record<AiAssistViewName, string>>>({});
  aiPreviewUrlsRef.current = aiPreviewUrls;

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
  const [colorPickerState, setColorPickerState] = useState<
    | {
        kind: 'slot';
        slotId: ToolheadId;
        rect: { top: number; left: number; bottom: number; right: number };
      }
    | {
        kind: 'palette';
        paletteId: string;
        rect: { top: number; left: number; bottom: number; right: number };
      }
    | null
  >(null);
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
  const [importProgress, setImportProgress] = useState<{ percent: number; stage: string } | null>(null);
  const [smoothBusy, setSmoothBusy] = useState(false);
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

  const revokeCapturedViews = (
    viewsMap: Partial<Record<AiAssistViewName, AiAssistCapturedView>>
  ) => {
    for (const v of Object.values(viewsMap)) {
      if (!v) continue;
      if (v.previewUrl) URL.revokeObjectURL(v.previewUrl);
      const anyV = v as unknown as Record<string, unknown>;
      if (anyV.bitmap && typeof (anyV.bitmap as ImageBitmap).close === 'function') {
        (anyV.bitmap as ImageBitmap).close();
      }
    }
  };

  const revokeImportedRowsUrls = (rows: readonly AiAssistImportedView[]) => {
    for (const r of rows) {
      if (r.resampledUrl) URL.revokeObjectURL(r.resampledUrl);
      if (r.differenceUrl) URL.revokeObjectURL(r.differenceUrl);
    }
  };

  const revokePreviewUrls = (urls: Partial<Record<AiAssistViewName, string>>) => {
    for (const u of Object.values(urls)) {
      if (u) URL.revokeObjectURL(u);
    }
  };

  const cancelAiReduceWorker = useCallback(() => {
    aiReduceJobIdRef.current++;
    if (aiReduceWorkerRef.current) {
      aiReduceWorkerRef.current.terminate();
      aiReduceWorkerRef.current = null;
    }
    setAiReduceProgress(null);
  }, []);

  const setSlot = useCallback(
    (
      triangleIndex: number,
      slotIndex: number,
      validPaletteSet?: ReadonlySet<number> | null,
      allowUnassigned: boolean = false
    ) => {
      const slots = triangleSlotRef.current;
      if (triangleIndex < 0 || triangleIndex >= slots.length) {
        throw new Error(
          `setSlot out of bounds: triangleIndex=${triangleIndex}, len=${slots.length}`
        );
      }
      if (allowUnassigned && slotIndex === -1) {
        slots[triangleIndex] = -1;
        return;
      }
      const isValidToolhead =
        Number.isInteger(slotIndex) && slotIndex >= 0 && slotIndex <= 3;
      const inPalette = validPaletteSet ? validPaletteSet.has(slotIndex) : isValidToolhead;
      if (!isValidToolhead || !inPalette) {
        const expected = validPaletteSet ? Array.from(validPaletteSet).join(',') : '0,1,2,3';
        throw new Error(
          `setSlot invalid slotIndex=${slotIndex} for triangle ${triangleIndex} (valid palette: [${expected}])`
        );
      }
      slots[triangleIndex] = slotIndex;
    },
    []
  );

  const markTriangles = useCallback(
    (indices: ArrayLike<number>, slot: number) => {
      const slots = triangleSlotRef.current;
      const manual = triangleManualRef.current;
      const manualMarks = manualMarksRef.current;
      const triCount = slots.length;
      const clamped = Math.max(0, Math.min(3, Math.trunc(slot)));
      const freezeActive =
        projectionFrozenRef.current &&
        frozenTriColorsRef.current !== null &&
        frozenTriHasColorRef.current !== null &&
        frozenTriColorsRef.current.length === triCount * 3 &&
        frozenTriHasColorRef.current.length === triCount;
      const [fr, fg, fb] = freezeActive
        ? parseHexBytes(toolheadsRef.current[clamped]?.color ?? '#FFFFFF')
        : [0, 0, 0];
      const frozenColors = frozenTriColorsRef.current;
      const frozenHas = frozenTriHasColorRef.current;
      for (let i = 0; i < indices.length; i++) {
        const t = indices[i];
        if (t < 0 || t >= triCount) continue;
        manualMarks.set(t, clamped);
        setSlot(t, clamped);
        if (manual.length === triCount) {
          manual[t] = 1;
        }
        if (freezeActive && frozenColors && frozenHas) {
          const fo = t * 3;
          frozenColors[fo] = fr;
          frozenColors[fo + 1] = fg;
          frozenColors[fo + 2] = fb;
          frozenHas[t] = 1;
        }
      }
      enqueueDirtyTrisRef.current?.(indices as Uint32Array | number[]);
    },
    [setSlot]
  );

  const unmarkTriangles = useCallback(
    (indices: ArrayLike<number>, fallbackSlots?: Int8Array | Uint8Array | null) => {
      const slots = triangleSlotRef.current;
      const manual = triangleManualRef.current;
      const manualMarks = manualMarksRef.current;
      const triCount = slots.length;
      const clusterSlots = aiAssignmentRef.current?.triToolheads ?? null;
      const origSlots = meshDataRef.current.originalToolheads;
      const faceSlots = meshDataRef.current.faceToolheads;
      const freezeActive =
        projectionFrozenRef.current &&
        frozenTriColorsRef.current !== null &&
        frozenTriHasColorRef.current !== null &&
        frozenTriColorsRef.current.length === triCount * 3 &&
        frozenTriHasColorRef.current.length === triCount;
      const frozenColors = frozenTriColorsRef.current;
      const frozenHas = frozenTriHasColorRef.current;
      for (let i = 0; i < indices.length; i++) {
        const t = indices[i];
        if (t < 0 || t >= triCount) continue;
        manualMarks.delete(t);
        if (manual.length === triCount) {
          manual[t] = 0;
        }
        const rawFb =
          fallbackSlots && fallbackSlots.length === triCount
            ? fallbackSlots[t]
            : clusterSlots && clusterSlots.length === triCount
              ? clusterSlots[t]
              : origSlots && origSlots.length === triCount
                ? origSlots[t]
                : faceSlots.length === triCount
                  ? faceSlots[t]
                  : -1;
        const fb = rawFb >= 0 && rawFb <= 3 ? rawFb : -1;
        setSlot(t, fb, null, fb === -1);
        if (freezeActive && frozenColors && frozenHas) {
          if (fb >= 0 && fb <= 3) {
            const [fr, fg, fbByte] = parseHexBytes(toolheadsRef.current[fb]?.color ?? '#FFFFFF');
            const fo = t * 3;
            frozenColors[fo] = fr;
            frozenColors[fo + 1] = fg;
            frozenColors[fo + 2] = fbByte;
            frozenHas[t] = 1;
          } else {
            frozenHas[t] = 0;
          }
        }
      }
      enqueueDirtyTrisRef.current?.(indices as Uint32Array | number[]);
    },
    [setSlot]
  );

  const applyManualMarks = useCallback(() => {
    const manualMarks = manualMarksRef.current;
    if (manualMarks.size === 0) return;
    const slots = triangleSlotRef.current;
    const manual = triangleManualRef.current;
    const triCount = slots.length;
    const updated: number[] = [];
    manualMarks.forEach((slotIdx, t) => {
      if (t < 0 || t >= triCount) return;
      const clamped = Math.max(0, Math.min(3, Math.trunc(slotIdx)));
      setSlot(t, clamped);
      if (manual.length === triCount) {
        manual[t] = 1;
      }
      updated.push(t);
    });
    if (updated.length > 0) {
      enqueueDirtyTrisRef.current?.(updated);
      setSlotRevision((r) => r + 1);
    }
  }, [setSlot]);

  const resetAll = useCallback(
    (nextTriangleCount: number) => {
      modelGenerationRef.current += 1;
      skipNextAutoSessionRef.current = true;

      // 1. Geometry: dispose old BufferGeometry, materials and GPU buffers, then drop reference
      resetViewportResourcesRef.current?.disposeGeometryAndMaterials();

      // 2. Triangle ID target: dispose and recreate the ID render target, then clear it
      resetViewportResourcesRef.current?.recreateAndClearIdTarget();

      // 3. Captures: empty captures and release canvas / ImageBitmap / ImageData / mask / object URLs
      revokeCapturedViews(aiCapturedViewsRef.current);
      aiCapturedViewsRef.current = {};
      setAiCapturedViews({});

      // 4. Gemini imports: empty imported images & release masks, scale factor, IoU & accepted pixel counts
      for (const raw of aiRawImportsRef.current) {
        if (raw.originalUrl) URL.revokeObjectURL(raw.originalUrl);
      }
      aiRawImportsRef.current = [];
      setAiRawImports([]);
      revokeImportedRowsUrls(aiImportedRowsRef.current);
      aiImportedRowsRef.current = [];
      setAiImportedRows([]);
      revokePreviewUrls(aiPreviewUrlsRef.current);
      aiPreviewUrlsRef.current = {};
      setAiPreviewUrls({});

      // 5. Clusters: empty cluster list, cluster-to-slot map, cached centroids & reset cluster counter
      setAiProjectionData(null);
      setAiReduction(null);
      setAiDiagRoi(null);
      aiDiagRoiRef.current = null;
      aiDiagRunRef.current = null;
      setAiClusterToToolhead([]);
      aiClusterToToolheadRef.current = [];
      setAiPinnedClusters({});
      setAiHighlightedCluster(null);
      aiLastAssignmentRowsRef.current = [];
      aiReductionSeededRef.current = false;
      nextClusterIdCounterRef.current = 0;
      prevAiMeshTriCountRef.current = nextTriangleCount;
      projectionFrozenRef.current = false;
      setProjectionFrozen(false);
      frozenTriColorsRef.current = null;
      frozenTriHasColorRef.current = null;
      aiCapturePositionsRef.current = null;
      skipNextProjectionEffectRef.current = false;

      // 6. Assignment: reallocate assignment buffer to new triangle count and set every triangle to -1
      const freshSlots = new Int8Array(nextTriangleCount);
      freshSlots.fill(-1);
      const freshManual = new Uint8Array(nextTriangleCount);
      triangleSlotRef.current = freshSlots;
      triangleManualRef.current = freshManual;
      pendingSlotSyncRef.current = {
        slots: freshSlots,
        manual: freshManual,
        manualEntries: [],
      };

      // 7. Manual marks: clear Map
      manualMarksRef.current.clear();

      // 8. Undo and redo: clear both stacks
      setUndoStack([]);
      setRedoStack([]);

      // 9. Toolhead slots: reset T0 to T3 to default colours and material types
      setToolheads(DEFAULT_TOOLHEADS.map((t) => ({ ...t })));

      // 10. Panel and stats: reset every displayed number and status
      setAiActiveSessionId(null);
      setAiSessionError(null);
      setAiReduceProgress(null);
      setAiPreviewBusy(false);
      setAiCaptureBusy(false);
      setRuntimeError(null);
      setRemountLoopBroken(false);
      setForceRawFallback(false);
      setPerfMetrics({ paintMs: 0, uploadMs: 0, renderMs: 0 });
      {
        const guard = getMountGuardState();
        guard.lastError = null;
        guard.loopBroken = false;
        persistMountGuardState(guard);
      }

      // 11. UI state: reset selected tool, selected slot, brush size, style dropdown & close popover
      setActiveTool('brush');
      setActiveToolhead(0);
      setBrushRadius(8);
      setBrushAngleFalloff(65);
      setAiPromptStyle('Realistic');
      setAiPalette([]);
      setAiSelectedViews([...AI_ASSIST_DEFAULT_VIEWS]);
      setAiPreviewMode('toolheads');
      setAiShowUnassigned(false);
      setAiClusterThreshold(DEFAULT_CLUSTER_THRESHOLD);
      aiLastViewInputsRef.current = [];
      setPickRangeTarget(null);
      setRangeDimensionsByAxis({ x: [], y: [], z: [] });
      setColorPickerState(null);

      // 12. Workers: terminate/reset clustering worker
      cancelAiReduceWorker();

      // 13. Log exact cleared summary
      console.log(`[reset] model state cleared, triangles: ${nextTriangleCount}`);
    },
    [cancelAiReduceWorker]
  );

  const commitSlotStroke = useCallback(
    (delta: SlotStrokeDelta, label: string) => {
      const triCount = Math.floor(meshDataRef.current.positions.length / 9);
      setUndoStack((prev) => [
        ...prev.slice(-(MAX_STROKE_HISTORY - 1)),
        { kind: 'slot-stroke', label, triCount, delta },
      ]);
      setRedoStack([]);
      setSlotRevision((r) => r + 1);
      pushColoursToMesh(delta.triIndices);
      showToast(label);
    },
    [pushColoursToMesh, showToast]
  );

  const syncFrozenBuffersFromSlots = useCallback(
    (slotsArr: ArrayLike<number>, fallbackFaces: Uint8Array, triCount: number) => {
      const nextFrozen = new Uint8Array(triCount * 3);
      const nextFrozenHas = new Uint8Array(triCount);
      const slotBytes = toolheadsRef.current.map((t) => parseHexBytes(t.color));
      for (let t = 0; t < triCount; t++) {
        const s = slotsArr[t];
        const slotIdx = s >= 0 && s <= 3 ? s : fallbackFaces[t] ?? 0;
        const rgb = slotBytes[slotIdx] ?? slotBytes[0];
        if (rgb) {
          const fo = t * 3;
          nextFrozen[fo] = rgb[0];
          nextFrozen[fo + 1] = rgb[1];
          nextFrozen[fo + 2] = rgb[2];
          nextFrozenHas[t] = 1;
        }
      }
      frozenTriColorsRef.current = nextFrozen;
      frozenTriHasColorRef.current = nextFrozenHas;
      setFrozenColorRevision((r) => r + 1);
    },
    []
  );

  const commitState = useCallback(
    (nextMesh: EditableMeshData, label: string) => {
      const prevTriCount = Math.floor(meshData.positions.length / 9);
      const nextTriCount = Math.floor(nextMesh.positions.length / 9);
      const prevSlots = triangleSlotRef.current;
      const prevManual = triangleManualRef.current;
      const prevManualEntries = Array.from(manualMarksRef.current.entries());

      setUndoStack((prev) => {
        const next: HistoryEntry[] = [
          ...prev.slice(-(MAX_STROKE_HISTORY - 1)),
          {
            kind: 'mesh',
            label,
            mesh: cloneMeshData(stripSlotArraysFromMesh(meshData)),
            slots: new Int8Array(prevSlots),
            manual: new Uint8Array(prevManual),
            manualEntries: prevManualEntries,
          },
        ];
        // Keep undo memory bounded under ~200 MB for large multi-plate 3MF models
        let totalBytes = 0;
        for (let i = next.length - 1; i >= 0; i--) {
          const entry = next[i];
          if (entry.kind === 'mesh') {
            totalBytes += entry.mesh.positions.byteLength + entry.slots.byteLength;
          } else {
            totalBytes += entry.delta.triIndices.byteLength * 2;
          }
          if (totalBytes > 200 * 1024 * 1024 && i > 0) {
            return next.slice(i);
          }
        }
        return next;
      });

      // Populate ref-backed triangleSlot / triangleManual without storing them in React state
      let nextSlots: Int8Array;
      let nextManual: Uint8Array;
      const nextManualMap = new Map<number, number>();
      if (nextMesh.triangleSlot && nextMesh.triangleSlot.length === nextTriCount) {
        nextSlots = new Int8Array(nextMesh.triangleSlot);
      } else if (nextTriCount === prevTriCount && prevSlots.length === prevTriCount) {
        nextSlots = new Int8Array(prevSlots);
      } else {
        nextSlots = new Int8Array(nextMesh.faceToolheads);
      }
      if (nextMesh.triangleManual && nextMesh.triangleManual.length === nextTriCount) {
        nextManual = new Uint8Array(nextMesh.triangleManual);
      } else if (nextTriCount === prevTriCount && prevManual.length === prevTriCount) {
        nextManual = new Uint8Array(prevManual);
      } else {
        nextManual = new Uint8Array(nextTriCount);
      }

      if (nextMesh.positions === meshData.positions && nextTriCount === prevTriCount) {
        for (let t = 0; t < nextTriCount; t++) {
          if (nextMesh.faceToolheads[t] !== meshData.faceToolheads[t]) {
            nextSlots[t] = nextMesh.faceToolheads[t];
            nextManual[t] = 1;
          }
        }
      }

      if (nextTriCount === prevTriCount) {
        manualMarksRef.current.forEach((slotVal, t) => {
          if (t >= 0 && t < nextTriCount) {
            nextManualMap.set(t, slotVal);
          }
        });
      }
      for (let t = 0; t < nextTriCount; t++) {
        if (nextManual[t] === 1 && nextSlots[t] >= 0 && nextSlots[t] <= 3) {
          nextManualMap.set(t, nextSlots[t]);
        }
      }

      pendingSlotSyncRef.current = {
        slots: nextSlots,
        manual: nextManual,
        manualEntries: Array.from(nextManualMap.entries()),
      };
      setRedoStack([]);
      setMeshData(stripSlotArraysFromMesh(nextMesh));
      setSlotRevision((r) => r + 1);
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
      if (last.kind === 'slot-stroke') {
        const slots = triangleSlotRef.current;
        const manual = triangleManualRef.current;
        const manualMarks = manualMarksRef.current;
        const { triIndices, prevSlots, prevManual, prevFrozenRgb, prevFrozenHas } = last.delta;
        const frozenColors = projectionFrozenRef.current ? frozenTriColorsRef.current : null;
        const frozenHas = projectionFrozenRef.current ? frozenTriHasColorRef.current : null;
        const restoreFrozen = Boolean(
          frozenColors &&
            frozenHas &&
            frozenColors.length === last.triCount * 3 &&
            frozenHas.length === last.triCount &&
            prevFrozenRgb &&
            prevFrozenHas
        );
        if (slots.length === last.triCount && manual.length === last.triCount) {
          for (let i = 0; i < triIndices.length; i++) {
            const t = triIndices[i];
            const ps = prevSlots[i];
            setSlot(t, ps, null, ps === -1);
            const pm = prevManual[i];
            if (pm === 255 || pm === 0) {
              manualMarks.delete(t);
              manual[t] = 0;
            } else {
              // Note: prevManual stores raw slot index (0..3) when manualMarks was set; for legacy 1/0 fallback use slot
              const slotMark = pm <= 3 ? pm : Math.max(0, Math.min(3, prevSlots[i]));
              manualMarks.set(t, slotMark);
              manual[t] = 1;
            }
            if (restoreFrozen && frozenColors && frozenHas && prevFrozenRgb && prevFrozenHas) {
              const ro = i * 3;
              const fo = t * 3;
              frozenColors[fo] = prevFrozenRgb[ro];
              frozenColors[fo + 1] = prevFrozenRgb[ro + 1];
              frozenColors[fo + 2] = prevFrozenRgb[ro + 2];
              frozenHas[t] = prevFrozenHas[i];
            }
          }
          pushColoursToMesh(triIndices);
        }
        setRedoStack((r) => [...r.slice(-(MAX_STROKE_HISTORY - 1)), last]);
        setSlotRevision((rev) => rev + 1);
        showToast(`Undo: ${last.label}`);
        return prev.slice(0, -1);
      }

      const curSlots = triangleSlotRef.current;
      const curManual = triangleManualRef.current;
      const curManualEntries = Array.from(manualMarksRef.current.entries());
      setRedoStack((r) => [
        ...r.slice(-(MAX_STROKE_HISTORY - 1)),
        {
          kind: 'mesh',
          label: last.label,
          mesh: cloneMeshData(stripSlotArraysFromMesh(meshData)),
          slots: new Int8Array(curSlots),
          manual: new Uint8Array(curManual),
          manualEntries: curManualEntries,
        },
      ]);
      if (projectionFrozenRef.current) {
        syncFrozenBuffersFromSlots(
          last.slots,
          last.mesh.faceToolheads,
          Math.floor(last.mesh.positions.length / 9)
        );
      }
      pendingSlotSyncRef.current = {
        slots: new Int8Array(last.slots),
        manual: new Uint8Array(last.manual),
        manualEntries: last.manualEntries,
      };
      setMeshData(stripSlotArraysFromMesh(last.mesh));
      setSlotRevision((rev) => rev + 1);
      showToast(`Undo: ${last.label}`);
      return prev.slice(0, -1);
    });
  }, [meshData, showToast]);

  const handleRedo = useCallback(() => {
    setRedoStack((prev) => {
      if (prev.length === 0) return prev;
      const next = prev[prev.length - 1];
      if (next.kind === 'slot-stroke') {
        const slots = triangleSlotRef.current;
        const manual = triangleManualRef.current;
        const manualMarks = manualMarksRef.current;
        const { triIndices, nextSlots, nextManual, nextFrozenRgb, nextFrozenHas } = next.delta;
        const frozenColors = projectionFrozenRef.current ? frozenTriColorsRef.current : null;
        const frozenHas = projectionFrozenRef.current ? frozenTriHasColorRef.current : null;
        const restoreFrozen = Boolean(
          frozenColors &&
            frozenHas &&
            frozenColors.length === next.triCount * 3 &&
            frozenHas.length === next.triCount &&
            nextFrozenRgb &&
            nextFrozenHas
        );
        if (slots.length === next.triCount && manual.length === next.triCount) {
          for (let i = 0; i < triIndices.length; i++) {
            const t = triIndices[i];
            const ns = nextSlots[i];
            setSlot(t, ns, null, ns === -1);
            const nm = nextManual[i];
            if (nm === 255) {
              manualMarks.delete(t);
              manual[t] = 0;
            } else {
              const slotMark = nm <= 3 ? nm : Math.max(0, Math.min(3, nextSlots[i]));
              manualMarks.set(t, slotMark);
              manual[t] = 1;
            }
            if (restoreFrozen && frozenColors && frozenHas && nextFrozenRgb && nextFrozenHas) {
              const ro = i * 3;
              const fo = t * 3;
              frozenColors[fo] = nextFrozenRgb[ro];
              frozenColors[fo + 1] = nextFrozenRgb[ro + 1];
              frozenColors[fo + 2] = nextFrozenRgb[ro + 2];
              frozenHas[t] = nextFrozenHas[i];
            }
          }
          pushColoursToMesh(triIndices);
        }
        setUndoStack((u) => [...u.slice(-(MAX_STROKE_HISTORY - 1)), next]);
        setSlotRevision((rev) => rev + 1);
        showToast(`Redo: ${next.label}`);
        return prev.slice(0, -1);
      }

      const curSlots = triangleSlotRef.current;
      const curManual = triangleManualRef.current;
      const curManualEntries = Array.from(manualMarksRef.current.entries());
      setUndoStack((u) => [
        ...u.slice(-(MAX_STROKE_HISTORY - 1)),
        {
          kind: 'mesh',
          label: next.label,
          mesh: cloneMeshData(stripSlotArraysFromMesh(meshData)),
          slots: new Int8Array(curSlots),
          manual: new Uint8Array(curManual),
          manualEntries: curManualEntries,
        },
      ]);
      if (projectionFrozenRef.current) {
        syncFrozenBuffersFromSlots(
          next.slots,
          next.mesh.faceToolheads,
          Math.floor(next.mesh.positions.length / 9)
        );
      }
      pendingSlotSyncRef.current = {
        slots: new Int8Array(next.slots),
        manual: new Uint8Array(next.manual),
        manualEntries: next.manualEntries,
      };
      setMeshData(stripSlotArraysFromMesh(next.mesh));
      setSlotRevision((rev) => rev + 1);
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
    if (
      tool !== 'ai-assist' &&
      tool !== 'orbit' &&
      !projectionFrozenRef.current &&
      aiProjectionData &&
      aiReduceProgress === null
    ) {
      handleApplyAiProjection();
    }
    setActiveTool(tool);
    if (tool !== 'transform') setPickPlatePointMode(false);
  };

  // Load any model file cleanly, always calling resetAll() before building new geometry
  const loadModelFile = async (file: File) => {
    if (importingName) return;
    const ext = file.name.split('.').pop()?.toLowerCase();
    const baseName = file.name.replace(/\.[^.]+$/, '');
    let loadGen = ++modelGenerationRef.current;
    const yieldToPaint = () =>
      new Promise<void>((resolve) => {
        if (typeof requestAnimationFrame === 'function') {
          requestAnimationFrame(() => setTimeout(resolve, 0));
        } else {
          setTimeout(resolve, 0);
        }
      });
    const reportProgress = (percent: number, stage: string) => {
      if (modelGenerationRef.current !== loadGen) return;
      setImportProgress({
        percent: Math.max(0, Math.min(100, Math.round(percent))),
        stage,
      });
    };

    setImportingName(file.name);
    reportProgress(2, 'Reading file...');
    showToast(`Importing ${file.name}...`);
    await yieldToPaint();
    try {
      const buf = await file.arrayBuffer();
      if (modelGenerationRef.current !== loadGen) return;

      let imported: EditableMeshData;
      let nextPlates: Parsed3MFPlate[] = [];
      let nextPrintSettings: Imported3MFPrintSettings | null = null;
      let extractedColors: string[] = [];
      let extractedFilaments: Array<string | undefined> = [];

      if (ext === 'stl') {
        reportProgress(20, 'Parsing STL triangles...');
        await yieldToPaint();
        if (modelGenerationRef.current !== loadGen) return;
        imported = parseSTL(buf, baseName);
        reportProgress(56, 'STL geometry loaded');
      } else if (ext === 'obj') {
        reportProgress(20, 'Parsing OBJ mesh...');
        await yieldToPaint();
        if (modelGenerationRef.current !== loadGen) return;
        const text = new TextDecoder().decode(buf);
        imported = parseOBJ(text, baseName);
        reportProgress(56, 'OBJ geometry loaded');
      } else if (ext === '3mf') {
        const res = await parse3MF(buf, baseName, (percent, stage) => {
          reportProgress(percent, stage);
        });
        if (modelGenerationRef.current !== loadGen) return;
        imported = res.mesh;
        nextPlates = res.plates;
        nextPrintSettings = res.extractedPrintSettings ?? null;
        extractedColors = res.extractedColors;
        extractedFilaments = res.extractedFilaments;
      } else {
        showToast(`Unsupported format: .${ext}`);
        return;
      }

      if (modelGenerationRef.current !== loadGen) return;
      if (imported.positions.length < 9) {
        throw new Error('File contains 0 triangles.');
      }

      const triCount = Math.floor(imported.positions.length / 9);
      reportProgress(64, 'Analyzing mesh topology & stats...');
      await yieldToPaint();
      if (modelGenerationRef.current !== loadGen) return;

      const st = computeMeshStats(imported);

      reportProgress(78, 'Detecting models & range bands...');
      await yieldToPaint();
      if (modelGenerationRef.current !== loadGen) return;

      const detected = extractPlateModels(imported);
      const multiModelNote =
        detected.models.length > 1 ? ` • ${detected.models.length} models on plate` : '';
      const plateNote =
        nextPlates.length > 1 ? ` • ${nextPlates.length} plates detected` : '';

      reportProgress(90, `Uploading geometry & building BVH (${triCount.toLocaleString()} tris)...`);
      await yieldToPaint();
      if (modelGenerationRef.current !== loadGen) return;

      const cleanImported = stripSlotArraysFromMesh(withOriginalColors(imported));

      // Call resetAll() and commit the matching meshData in one synchronous React batch so
      // triangleSlotRef.current.length always matches meshData's triangle count on render.
      resetAll(triCount);
      loadGen = modelGenerationRef.current;

      if (extractedColors.length > 0 || extractedFilaments.length > 0) {
        setToolheads((prev) =>
          prev.map((slot, idx) => {
            const extFil = extractedFilaments[idx];
            const nextFilament: FilamentType =
              extFil === 'PLA' || extFil === 'PETG' || extFil === 'TPU' || extFil === 'ABS'
                ? extFil
                : slot.filament;
            return {
              ...slot,
              color: extractedColors[idx] ?? slot.color,
              filament: nextFilament,
            };
          })
        );
      }

      setImportedPlates(nextPlates);
      setActivePlateIndex(0);
      setImportedPrintSettings(nextPrintSettings);
      setSelectedModelIds([]);
      setHiddenModelIds([]);
      setEditingModelId(null);
      setPickModelMode(false);
      setPickRangeTarget(null);
      setRangeDimensionsByAxis({ x: [], y: [], z: [] });
      setRangeBandsByAxis(createRangeBandsByAxis(st.boundsMin, st.boundsMax));
      setMeshData(cleanImported);
      setSlotRevision((r) => r + 1);
      reportProgress(100, 'Ready');
      await yieldToPaint();
      if (modelGenerationRef.current !== loadGen) return;

      showToast(
        `Imported ${file.name} (${st.triangleCount.toLocaleString()} tris${plateNote}${multiModelNote})`
      );
      setTimeout(() => setCameraFitKey((k) => k + 1), 30);
    } catch (err) {
      showToast(`Import failed: ${(err as Error).message}`);
    } finally {
      setImportingName(null);
      setImportProgress(null);
    }
  };

  // Import .stl / .obj / .3mf (file picker)
  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    await loadModelFile(file);
  };

  // Drag & drop model file onto viewport/shell
  const handleDropModelFile = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = Array.from(e.dataTransfer.files ?? []).find((f) =>
      /\.(stl|obj|3mf)$/i.test(f.name)
    );
    if (!file) return;
    await loadModelFile(file);
  };

  // Load built-in example model cleanly with full reset
  const handleLoadExampleModel = () => {
    const sample = createGeometricBadgeSample();
    const triCount = Math.floor(sample.positions.length / 9);
    resetAll(triCount);
    setImportedPlates([]);
    setActivePlateIndex(0);
    setImportedPrintSettings(null);
    setSelectedModelIds([]);
    setHiddenModelIds([]);
    setEditingModelId(null);
    setPickModelMode(false);
    setPickRangeTarget(null);
    setRangeDimensionsByAxis({ x: [], y: [], z: [] });
    const st = computeMeshStats(sample);
    setRangeBandsByAxis(createRangeBandsByAxis(st.boundsMin, st.boundsMax));
    setMeshData(stripSlotArraysFromMesh(withOriginalColors(sample)));
    setSlotRevision((r) => r + 1);
    showToast(`Loaded example model (${st.triangleCount.toLocaleString()} tris)`);
    setTimeout(() => setCameraFitKey((k) => k + 1), 30);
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
    setRangeDimensionsByAxis({ x: [], y: [], z: [] });
    const st = computeMeshStats(targetPlate.mesh);
    setRangeBandsByAxis(createRangeBandsByAxis(st.boundsMin, st.boundsMax));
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

  // Range Paint (X, Y, Z) — switching axis preserves custom bands & overlays per axis
  const handleSelectRangeAxis = (nextAxis: RangeAxis) => {
    setRangeAxis(nextAxis);
    setPickRangeTarget(null);
  };

  const buildEffectiveMeshSnapshot = (): EditableMeshData => {
    const triCount = Math.floor(meshData.positions.length / 9);
    const curSlots = triangleSlotRef.current;
    const curManual = triangleManualRef.current;
    const effFaces = new Uint8Array(triCount);
    const slotCopy = new Int8Array(triCount);
    for (let t = 0; t < triCount; t++) {
      const s = curSlots.length === triCount ? curSlots[t] : -1;
      slotCopy[t] = s;
      effFaces[t] = s >= 0 && s <= 3 ? s : (meshData.faceToolheads[t] ?? 0);
    }
    return {
      ...meshData,
      faceToolheads: effFaces,
      triangleSlot: slotCopy,
      triangleManual:
        curManual.length === triCount ? new Uint8Array(curManual) : new Uint8Array(triCount),
    };
  };

  const applyToolResultViaMarkTriangles = (
    nextSlots: Int8Array | Uint8Array,
    nextMan: Uint8Array | null,
    label: string
  ): boolean => {
    const triCount = Math.floor(meshData.positions.length / 9);
    const curSlots = triangleSlotRef.current;
    const manualMarks = manualMarksRef.current;
    if (curSlots.length !== triCount || nextSlots.length !== triCount) return false;

    const changedIdx: number[] = [];
    for (let t = 0; t < triCount; t++) {
      const wantMark = nextMan ? nextMan[t] === 1 : true;
      const targetSlot = nextSlots[t];
      if (!wantMark || targetSlot < 0 || targetSlot > 3) continue;
      if (curSlots[t] !== targetSlot || manualMarks.get(t) !== targetSlot) {
        changedIdx.push(t);
      }
    }
    if (changedIdx.length === 0) return false;

    const n = changedIdx.length;
    const triIndices = new Uint32Array(n);
    const prevSlotsArr = new Int8Array(n);
    const nextSlotsArr = new Int8Array(n);
    const prevManArr = new Uint8Array(n);
    const nextManArr = new Uint8Array(n);
    const freezeActive = Boolean(
      projectionFrozenRef.current &&
        frozenTriColorsRef.current &&
        frozenTriHasColorRef.current &&
        frozenTriColorsRef.current.length === triCount * 3 &&
        frozenTriHasColorRef.current.length === triCount
    );
    const prevFrozenRgb = freezeActive ? new Uint8Array(n * 3) : undefined;
    const prevFrozenHas = freezeActive ? new Uint8Array(n) : undefined;
    const nextFrozenRgb = freezeActive ? new Uint8Array(n * 3) : undefined;
    const nextFrozenHas = freezeActive ? new Uint8Array(n) : undefined;
    const frozenColors = frozenTriColorsRef.current;
    const frozenHas = frozenTriHasColorRef.current;
    const buckets: [number[], number[], number[], number[]] = [[], [], [], []];

    for (let i = 0; i < n; i++) {
      const t = changedIdx[i];
      const targetSlot = Math.max(0, Math.min(3, nextSlots[t]));
      triIndices[i] = t;
      prevSlotsArr[i] = curSlots[t];
      nextSlotsArr[i] = targetSlot;
      prevManArr[i] = manualMarks.has(t) ? manualMarks.get(t)! : 255;
      nextManArr[i] = targetSlot;
      if (freezeActive && prevFrozenRgb && prevFrozenHas && frozenColors && frozenHas) {
        const ro = i * 3;
        const fo = t * 3;
        prevFrozenRgb[ro] = frozenColors[fo];
        prevFrozenRgb[ro + 1] = frozenColors[fo + 1];
        prevFrozenRgb[ro + 2] = frozenColors[fo + 2];
        prevFrozenHas[i] = frozenHas[t];
      }
      buckets[targetSlot].push(t);
    }

    for (let s = 0; s < 4; s++) {
      if (buckets[s].length > 0) {
        markTriangles(buckets[s], s);
      }
    }

    if (freezeActive && nextFrozenRgb && nextFrozenHas && frozenColors && frozenHas) {
      for (let i = 0; i < n; i++) {
        const t = changedIdx[i];
        const ro = i * 3;
        const fo = t * 3;
        nextFrozenRgb[ro] = frozenColors[fo];
        nextFrozenRgb[ro + 1] = frozenColors[fo + 1];
        nextFrozenRgb[ro + 2] = frozenColors[fo + 2];
        nextFrozenHas[i] = frozenHas[t];
      }
    }

    commitSlotStroke(
      {
        triIndices,
        prevSlots: prevSlotsArr,
        nextSlots: nextSlotsArr,
        prevManual: prevManArr,
        nextManual: nextManArr,
        prevFrozenRgb,
        nextFrozenRgb,
        prevFrozenHas,
        nextFrozenHas,
      },
      label
    );
    return true;
  };

  const canUndoSmooth =
    undoStack.length > 0 && undoStack[undoStack.length - 1].label.startsWith('Smooth Seams');

  const handleSmoothSeamCutAndDespeckle = async () => {
    if (smoothBusy || importingName) return;
    setSmoothBusy(true);
    showToast('Smoothing colour borders & removing specks...');
    await new Promise<void>((resolve) => {
      if (typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() => setTimeout(resolve, 0));
      } else {
        setTimeout(resolve, 0);
      }
    });
    try {
      const working = cloneMeshData(buildEffectiveMeshSnapshot());
      const res = smoothSeamCutAndDespeckle(working);
      if (!res.changed) {
        showToast('Colour borders are already smooth');
        return;
      }
      const nextTriCount = Math.floor(res.mesh.positions.length / 9);
      if (aiProjectionDataRef.current || projectionFrozenRef.current) {
        if (aiPreviewMode === 'raw') {
          setAiPreviewMode('toolheads');
        }
        if (!projectionFrozenRef.current) {
          projectionFrozenRef.current = true;
          setProjectionFrozen(true);
        }
        syncFrozenBuffersFromSlots(
          res.mesh.triangleSlot ?? res.mesh.faceToolheads,
          res.mesh.faceToolheads,
          nextTriCount
        );
      }
      commitState(
        res.mesh,
        `Smooth Seams: Despeckle (${res.despeckledTriangles.toLocaleString()} triangles smoothed)`
      );
    } catch (err) {
      showToast(`Smooth Seams failed: ${(err as Error).message}`);
    } finally {
      setSmoothBusy(false);
    }
  };

  const handleApplyRangePaint = () => {
    const axisLabel = rangeAxis.toUpperCase();
    if (rangeBands.length === 0) {
      showToast(`Add at least one ${axisLabel} range band before applying`);
      return;
    }
    const working = cloneMeshData(buildEffectiveMeshSnapshot());
    const changed = applyAxisRangePaint(working, rangeBands, rangeAxis, selectedModelMask);
    const scopeSuffix = selectedModelsLabel ? ` on ${selectedModelsLabel}` : '';
    // Remove drawn dimensions for the applied axis once user applies Range Paint
    setRangeDimensions([]);
    setPickRangeTarget(null);
    if (!changed) {
      showToast(`${axisLabel} ranges already match current colors${scopeSuffix}`);
      return;
    }
    const label = `Applied ${rangeBands.length}-Zone ${axisLabel}-Range Paint${scopeSuffix}`;
    if (
      working.positions.length === meshData.positions.length &&
      working.triangleSlot &&
      applyToolResultViaMarkTriangles(working.triangleSlot, working.triangleManual ?? null, label)
    ) {
      return;
    }
    if (projectionFrozenRef.current && working.triangleSlot) {
      syncFrozenBuffersFromSlots(
        working.triangleSlot,
        working.faceToolheads,
        Math.floor(working.positions.length / 9)
      );
    }
    commitState(working, label);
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
    const meshView = buildEffectiveMeshSnapshot();
    const res = applyPrintableTexturePaint(meshView, {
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
      const label = `${opts.label}${suffix}`;
      if (
        res.refinedTriangles === 0 &&
        res.mesh.positions.length === meshData.positions.length &&
        res.mesh.triangleSlot &&
        applyToolResultViaMarkTriangles(res.mesh.triangleSlot, res.mesh.triangleManual ?? null, label)
      ) {
        return;
      }
      commitState(res.mesh, label);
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

  // AI Assist Paint Helpers & Handlers
  const selectSavedAiSession = useCallback(async (sessionId: string) => {
    const gen = modelGenerationRef.current;
    try {
      const loaded = await loadAiAssistSession(sessionId);
      if (!loaded || gen !== modelGenerationRef.current) return;
      aiCapturePositionsRef.current = new Float32Array(meshDataRef.current.positions);
      setAiActiveSessionId(sessionId);
      setAiSessionError(null);
      setAiCapturedViews((prev) => {
        revokeCapturedViews(prev);
        return loaded.views;
      });
    } catch (err) {
      if (gen !== modelGenerationRef.current) return;
      setAiSessionError((err as Error).message || 'Failed to load saved session.');
    }
  }, []);

  // Refresh saved sessions from IndexedDB when mount or mesh positions change
  useEffect(() => {
    if (projectionFrozenRef.current) {
      return;
    }
    let cancelled = false;
    const gen = modelGenerationRef.current;
    const skipAuto = skipNextAutoSessionRef.current;
    skipNextAutoSessionRef.current = false;
    const meshHash = computeMeshFileHash(meshData.positions);

    (async () => {
      try {
        const list = await listAiAssistSessions();
        if (cancelled || gen !== modelGenerationRef.current || projectionFrozenRef.current) return;
        setAiSavedSessions(list);

        if (skipAuto) {
          return;
        }

        const activeSummary = list.find((s) => s.sessionId === aiActiveSessionId);
        if (activeSummary && activeSummary.fileHash === meshHash) {
          return;
        }

        const matching = list.find((s) => s.fileHash === meshHash) ?? null;
        if (matching) {
          const loaded = await loadAiAssistSession(matching.sessionId);
          if (
            cancelled ||
            gen !== modelGenerationRef.current ||
            projectionFrozenRef.current ||
            !loaded
          ) {
            return;
          }
          aiCapturePositionsRef.current = new Float32Array(meshDataRef.current.positions);
          setAiActiveSessionId(matching.sessionId);
          setAiCapturedViews((prev) => {
            revokeCapturedViews(prev);
            return loaded.views;
          });
        }
      } catch {
        // IndexedDB unavailable in non-browser environment
      }
    })();

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meshData.positions]);

  useEffect(() => {
    return () => {
      revokeCapturedViews(aiCapturedViewsRef.current);
      revokeImportedRowsUrls(aiImportedRowsRef.current);
      revokePreviewUrls(aiPreviewUrlsRef.current);
      for (const r of aiRawImportsRef.current) {
        if (r.originalUrl) URL.revokeObjectURL(r.originalUrl);
      }
    };
  }, []);

  useEffect(() => {
    (window as unknown as Record<string, unknown>).__SBS_AI_ASSIST_VIEWS__ =
      aiCapturedViews;
  }, [aiCapturedViews]);

  const sharedToolheadHexes = useMemo<[string, string, string, string]>(
    () => [
      toolheads[0]?.color ?? '#FFFFFF',
      toolheads[1]?.color ?? '#06B6D4',
      toolheads[2]?.color ?? '#F97316',
      toolheads[3]?.color ?? '#1E293B',
    ],
    [toolheads]
  );

  useEffect(() => () => cancelAiReduceWorker(), [cancelAiReduceWorker]);

  // Reset first-run T0-T3 cluster seeding only when mesh triangle count changes externally
  const aiMeshTriCount = Math.floor(meshData.positions.length / 9);
  useEffect(() => {
    if (prevAiMeshTriCountRef.current === aiMeshTriCount) return;
    prevAiMeshTriCountRef.current = aiMeshTriCount;
    cancelAiReduceWorker();
    aiReductionSeededRef.current = false;
    aiLastAssignmentRowsRef.current = [];
    nextClusterIdCounterRef.current = 0;
    setAiReduction(null);
    setAiClusterToToolhead([]);
    setAiPinnedClusters({});
    setAiHighlightedCluster(null);
  }, [aiMeshTriCount, cancelAiReduceWorker]);

  const aiTriToolheads: Uint8Array | null = useMemo(() => {
    if (!aiReduction || aiReduction.clusters.length === 0) return null;
    if (aiClusterToToolhead.length !== aiReduction.clusters.length) return null;
    return buildTriToolheadsFromMapping(
      aiReduction.triCluster,
      aiReduction.clusters.length,
      aiClusterToToolhead
    );
  }, [aiReduction, aiClusterToToolhead]);

  const aiAssignment: ToolheadAssignmentResult | null = useMemo(() => {
    if (!aiReduction || aiReduction.clusters.length === 0) return null;
    if (aiClusterToToolhead.length !== aiReduction.clusters.length) return null;
    return buildAssignmentResultFromMapping(
      aiReduction,
      aiClusterToToolhead,
      sharedToolheadHexes,
      aiPinnedClusters,
      aiTriToolheads
    );
  }, [aiReduction, aiClusterToToolhead, sharedToolheadHexes, aiPinnedClusters, aiTriToolheads]);

  aiAssignmentRef.current = aiAssignment;
  aiLastAssignmentRowsRef.current = aiAssignment?.rows ?? [];

  const aiViewportColorOverride = useMemo(() => {
    if (!aiProjectionData) return null;
    return {
      mode: aiPreviewMode,
      projectionData: aiProjectionData,
      showUnassigned: aiShowUnassigned,
      triToolheads: aiAssignment?.triToolheads ?? null,
      triCluster: aiReduction?.triCluster ?? null,
      highlightedCluster: aiHighlightedCluster,
    };
  }, [
    aiProjectionData,
    aiPreviewMode,
    aiShowUnassigned,
    aiAssignment?.triToolheads,
    aiReduction?.triCluster,
    aiHighlightedCluster,
  ]);

  useEffect(() => {
    (window as unknown as Record<string, unknown>).__SBS_AI_ASSIST_PROJECTION__ =
      aiProjectionData;
  }, [aiProjectionData]);

  useEffect(() => {
    (window as unknown as Record<string, unknown>).__SBS_AI_ASSIST_REDUCTION__ = {
      reduction: aiReduction,
      assignment: aiAssignment,
      toolheadHexes: sharedToolheadHexes,
      highlightedCluster: aiHighlightedCluster,
    };
  }, [aiReduction, aiAssignment, sharedToolheadHexes, aiHighlightedCluster]);

  const lockDiagnosticRoiFromHighlighted = useCallback(() => {
    const red = aiReductionRef.current;
    const hlIdx = aiHighlightedCluster;
    if (!red || hlIdx === null || hlIdx < 0) {
      showToast('Highlight a cluster row (e.g. #9D2026) in Reduced Clusters first.');
      return null;
    }
    const ids: number[] = [];
    const tc = red.triCluster;
    for (let t = 0; t < tc.length; t++) {
      if (tc[t] === hlIdx) ids.push(t);
    }
    if (ids.length === 0) {
      showToast('Highlighted cluster contains 0 triangles.');
      return null;
    }
    const row = aiAssignmentRef.current?.rows.find((r) => r.clusterIndex === hlIdx);
    const nextRoi: AiAssistDiagnosticRoi = {
      triIds: new Uint32Array(ids),
      sourceClusterHex: row?.clusterHex ?? red.clusters[hlIdx]?.hex ?? '#UNKNOWN',
      sourceClusterIndex: hlIdx,
      sourceViews: [...(aiDiagRunRef.current?.assignedViews ?? [])],
      capturedAtIso: new Date().toISOString(),
    };
    aiDiagRoiRef.current = nextRoi;
    setAiDiagRoi(nextRoi);
    showToast(
      `Locked ROI: ${nextRoi.triIds.length.toLocaleString()} tris from ${nextRoi.sourceClusterHex}`
    );
    return nextRoi;
  }, [aiHighlightedCluster]);

  const exportDiagnosticSamplesFile = useCallback(
    (fileName: string, runLabel: string) => {
      const roi = aiDiagRoiRef.current;
      const runCapture = aiDiagRunRef.current;
      const proj = aiProjectionDataRef.current;
      const red = aiReductionRef.current;
      if (!roi) {
        showToast('Lock ROI from the highlighted 5-view red cluster first.');
        return null;
      }
      if (!runCapture || !proj || !red) {
        showToast('Run Re-cluster at Threshold 10 first.');
        return null;
      }
      const report = buildAiAssistSampleDiagnosticReport({
        runLabel,
        roi,
        runCapture,
        projectionData: proj,
        reduction: red,
      });
      downloadTextFile(fileName, report);
      showToast(`Exported ${fileName}`);
      return report;
    },
    []
  );

  useEffect(() => {
    (window as unknown as Record<string, unknown>).__SBS_AI_DIAGNOSTIC__ = {
      lockRoiFromHighlighted: () => lockDiagnosticRoiFromHighlighted(),
      getRoiInfo: () =>
        aiDiagRoiRef.current
          ? {
              sourceClusterHex: aiDiagRoiRef.current.sourceClusterHex,
              sourceClusterIndex: aiDiagRoiRef.current.sourceClusterIndex,
              triangleCount: aiDiagRoiRef.current.triIds.length,
              sourceViews: aiDiagRoiRef.current.sourceViews,
            }
          : null,
      exportFiveViews: () =>
        exportDiagnosticSamplesFile('aiassist-samples-fiveviews-t10.txt', 'All Five Views @ T10'),
      exportFrontBack: () =>
        exportDiagnosticSamplesFile('aiassist-samples-frontback-t10.txt', 'Front + Back @ T10'),
    };
  }, [lockDiagnosticRoiFromHighlighted, exportDiagnosticSamplesFile]);

  useEffect(() => {
    (window as unknown as Record<string, unknown>).__SBS_DEBUG__ = {
      getTriangleSlot: () => triangleSlotRef.current,
      getTriangleManual: () => triangleManualRef.current,
      getManualMarks: () => Array.from(manualMarksRef.current.entries()),
      getManualEditCount: () => manualMarksRef.current.size,
      getModelGeneration: () => modelGenerationRef.current,
      getClusterCounter: () => nextClusterIdCounterRef.current,
      getMountGuard: () => getMountGuardState(),
      isProjectionFrozen: () => projectionFrozenRef.current,
      getFrozenColorInfo: () => ({
        hasColors: Boolean(frozenTriColorsRef.current),
        len: frozenTriColorsRef.current?.length ?? 0,
      }),
      pushColoursToMesh: (dirtyTris?: ArrayLike<number> | null) => pushColoursToMesh(dirtyTris),
      validatePipelineMesh: (context: string) => validatePipelineMesh(context),
      markTriangles: (indices: number[], slot: number) => markTriangles(indices, slot),
      applyManualMarks: () => applyManualMarks(),
      resetAll: (triCount: number) => resetAll(triCount),
      setTriangleSlotForTest: (nextSlots: Int8Array | Uint8Array) => {
        triangleSlotRef.current = new Int8Array(nextSlots);
        const triCount = Math.floor(meshDataRef.current.positions.length / 9);
        const ok = validateSlotsOnce(triangleSlotRef.current, triCount, 'test');
        if (ok) {
          setRuntimeError((prev) => (prev?.source === 'slot-mismatch' ? null : prev));
        }
        enqueueDirtyTrisRef.current?.();
        setSlotRevision((r) => r + 1);
      },
    };
  }, [validateSlotsOnce, markTriangles, applyManualMarks, resetAll]);

  const applyColorReductionRun = useCallback(
    (proj: AiAssistTriangleProjectionData, isFirstRun: boolean) => {
      cancelAiReduceWorker();
      const gen = modelGenerationRef.current;
      const jobId = ++aiReduceJobIdRef.current;
      const worker = new Worker(
        new URL('./workers/aiAssistReduce.worker.ts', import.meta.url),
        { type: 'module' }
      );
      aiReduceWorkerRef.current = worker;
      const pendingDiagRun: AiAssistDiagnosticRunCapture = {
        assignedViews: aiLastViewInputsRef.current.map((v) => v.viewName ?? v.rowId ?? 'unknown'),
        threshold: aiClusterThresholdRef.current,
        preReductionFilledColors: new Float32Array(proj.filledColors),
        capturedAtIso: new Date().toISOString(),
      };
      setAiReduceProgress({
        restart: 0,
        totalRestarts: 10,
        iteration: 0,
        maxIterations: 40,
        percent: 0,
      });

      worker.onmessage = (ev: MessageEvent<ReduceWorkerResponse>) => {
        const msg = ev.data;
        if (gen !== modelGenerationRef.current || msg.jobId !== aiReduceJobIdRef.current) {
          if (gen !== modelGenerationRef.current) {
            worker.terminate();
            if (aiReduceWorkerRef.current === worker) aiReduceWorkerRef.current = null;
          }
          return;
        }
        if (msg.type === 'progress') {
          setAiReduceProgress(msg.progress);
          return;
        }
        if (aiReduceWorkerRef.current === worker) {
          worker.terminate();
          aiReduceWorkerRef.current = null;
        }
        setAiReduceProgress(null);

        if (msg.type === 'error') {
          showToast(`Colour clustering failed: ${msg.message}`);
          return;
        }

        const rawRed = msg.result;
        const baseClusterIdx = nextClusterIdCounterRef.current;
        const red: ColorReductionResult = {
          ...rawRed,
          clusters: rawRed.clusters.map((c, idx) => ({
            ...c,
            clusterIndex: baseClusterIdx + idx,
          })),
        };
        nextClusterIdCounterRef.current = baseClusterIdx + rawRed.clusters.length;
        aiDiagRunRef.current = pendingDiagRun;
        setAiReduction(red);
        setAiHighlightedCluster(null);
        if (red.clusters.length === 0) {
          setAiPinnedClusters({});
          setAiClusterToToolhead([]);
          return;
        }
        const nextPins = isFirstRun
          ? {}
          : carryPinsAcrossRecluster(aiLastAssignmentRowsRef.current, rawRed.clusters);
        const { nextSlots, clusterToToolhead } = reconcileToolheadsWithReduction(
          toolheadsRef.current,
          rawRed,
          nextPins,
          isFirstRun,
          aiClusterToToolheadRef.current
        );
        const nextSlotHexes = nextSlots.map((t) => t.color) as [string, string, string, string];
        const nextAssign = buildAssignmentResultFromMapping(
          rawRed,
          clusterToToolhead,
          nextSlotHexes,
          nextPins
        );
        aiReductionSeededRef.current = true;
        toolheadsRef.current = nextSlots;
        setToolheads(nextSlots);
        setAiPinnedClusters(nextPins);
        setAiClusterToToolhead(clusterToToolhead);
        const triCount = Math.floor(meshDataRef.current.positions.length / 9);
        if (nextAssign.triToolheads.length === triCount) {
          // LAYER 2 (derived): Build fixed snapped integer RGB palette & seed sampled triangles via snapToPalette
          const validPaletteSlots = Array.from(new Set<number>(clusterToToolhead));
          const validPaletteSet = new Set<number>(validPaletteSlots);
          const snappedSlotPalette = buildSnappedPalette(nextSlotHexes);

          if (triangleSlotRef.current.length !== triCount) {
            triangleSlotRef.current = new Int8Array(triCount).fill(-1);
          }
          if (triangleManualRef.current.length !== triCount) {
            triangleManualRef.current = new Uint8Array(triCount);
          }
          const slots = triangleSlotRef.current;
          const manualMarks = manualMarksRef.current;

          const seededMask = new Uint8Array(triCount);
          for (let t = 0; t < triCount; t++) {
            if (manualMarks.has(t)) continue;
            const isAssigned = proj.triStatus[t] === 1 || proj.triStatus[t] === 2;
            seededMask[t] = isAssigned ? 1 : 0;
            if (isAssigned && nextAssign.triToolheads[t] <= 3) {
              setSlot(t, nextAssign.triToolheads[t], validPaletteSet);
            } else {
              setSlot(t, -1, validPaletteSet, true);
            }
          }

          // Log per-view and per-slot accepted sample counts
          if (aiLastViewInputsRef.current.length > 0) {
            logViewSlotSamples(aiLastViewInputsRef.current, slots, 4);
          }

          // LAYER 3 (fill): Nearest-slot BFS + disconnected-shell fallback + invariant assertions
          fillSlotsMultiSourceBFS({
            positions: meshDataRef.current.positions,
            faceParts: meshDataRef.current.faceParts ?? null,
            slots,
            setSlot: (triIdx, slotIdx) => setSlot(triIdx, slotIdx, validPaletteSet),
            seededMask,
            sampleCounts: proj.sampleCounts,
            manualMarks,
            validPaletteIndices: validPaletteSlots,
          });

          // Snap projection filledColors to exact palette entry of each slot (no blended RGBs)
          for (let t = 0; t < triCount; t++) {
            if (manualMarks.has(t)) continue;
            const s = slots[t];
            if (s >= 0 && s <= 3 && snappedSlotPalette[s]) {
              const rgb = snappedSlotPalette[s];
              const o = t * 3;
              proj.filledColors[o] = rgb[0];
              proj.filledColors[o + 1] = rgb[1];
              proj.filledColors[o + 2] = rgb[2];
            }
          }

          // LAYER 4 (manual): Apply manual paint marks LAST so nothing overwrites them
          applyManualMarks();
          validateSlotsOnce(slots, triCount, 'reduction');
          setSlotRevision((r) => r + 1);
          pushColoursToMesh(null, { toolheads: nextSlots });
          validatePipelineMesh('reduction');
        }
      };

      worker.onerror = (err) => {
        if (gen !== modelGenerationRef.current || jobId !== aiReduceJobIdRef.current) return;
        if (aiReduceWorkerRef.current === worker) {
          worker.terminate();
          aiReduceWorkerRef.current = null;
        }
        setAiReduceProgress(null);
        showToast(`Colour clustering error: ${err.message || 'Worker failed'}`);
      };

      const curMesh = meshDataRef.current;
      const curManual = new Uint8Array(proj.triStatus.length);
      manualMarksRef.current.forEach((_, t) => {
        if (t >= 0 && t < curManual.length) curManual[t] = 1;
      });
      const posCopy = new Float32Array(curMesh.positions);
      const filledCopy = new Float32Array(proj.filledColors);
      const statusCopy = new Uint8Array(proj.triStatus);
      const sampleCountsCopy = new Uint32Array(proj.sampleCounts);
      const rawAssignedCopy = new Uint8Array(proj.rawAssigned);
      const facePartsCopy = curMesh.faceParts ? new Uint32Array(curMesh.faceParts) : undefined;
      const transfers: ArrayBuffer[] = [
        posCopy.buffer,
        filledCopy.buffer,
        statusCopy.buffer,
        curManual.buffer,
        sampleCountsCopy.buffer,
        rawAssignedCopy.buffer,
      ];
      if (facePartsCopy) transfers.push(facePartsCopy.buffer);
      worker.postMessage(
        {
          jobId,
          positions: posCopy,
          filledColors: filledCopy,
          triStatus: statusCopy,
          triangleManual: curManual,
          sampleCounts: sampleCountsCopy,
          rawAssigned: rawAssignedCopy,
          faceParts: facePartsCopy,
          threshold: aiClusterThresholdRef.current,
        },
        transfers
      );
    },
    [cancelAiReduceWorker, applyManualMarks, setSlot, validateSlotsOnce, pushColoursToMesh, validatePipelineMesh]
  );

  // Samples the painted views and rewrites per-triangle projected colours; gated behind projectionFrozen
  const projectFromImages = useCallback(
    async (
      rawImports: RawImportedFileRecord[],
      capturedViews: Partial<Record<AiAssistViewName, AiAssistCapturedView>>,
      targetMesh: EditableMeshData,
      isCancelled: () => boolean
    ) => {
      if (projectionFrozenRef.current) {
        return;
      }
      const gen = modelGenerationRef.current;

      if (rawImports.length === 0) {
        cancelAiReduceWorker();
        setAiImportedRows((prev) => {
          revokeImportedRowsUrls(prev);
          return [];
        });
        setAiProjectionData(null);
        setAiReduction(null);
        aiDiagRunRef.current = null;
        setAiClusterToToolhead([]);
        setAiPinnedClusters({});
        setAiHighlightedCluster(null);
        aiReductionSeededRef.current = false;
        setAiPreviewUrls((prev) => {
          revokePreviewUrls(prev);
          return {};
        });
        pushColoursToMesh();
        return;
      }

      const evaluated: AiAssistImportedView[] = [];
      const backProjectInputs: BackProjectViewInput[] = [];

      for (const raw of rawImports) {
        if (!raw.assignedView) {
          evaluated.push({
            id: raw.id,
            fileName: raw.fileName,
            originalUrl: raw.originalUrl,
            srcWidth: raw.srcWidth,
            srcHeight: raw.srcHeight,
            assignedView: null,
            status: 'unassigned',
            previewMode: raw.previewMode,
          });
          continue;
        }

        const storedView = capturedViews[raw.assignedView];
        if (!storedView) {
          evaluated.push({
            id: raw.id,
            fileName: raw.fileName,
            originalUrl: raw.originalUrl,
            srcWidth: raw.srcWidth,
            srcHeight: raw.srcHeight,
            assignedView: raw.assignedView,
            status: 'needs_recapture',
            errorMessage: 're-capture needed',
            previewMode: raw.previewMode,
          });
          continue;
        }

        const resampledRes = validateAndResampleImage(
          raw.srcRgba,
          raw.srcWidth,
          raw.srcHeight,
          storedView.resolution.width,
          storedView.resolution.height
        );

        if (!resampledRes.ok) {
          evaluated.push({
            id: raw.id,
            fileName: raw.fileName,
            originalUrl: raw.originalUrl,
            srcWidth: raw.srcWidth,
            srcHeight: raw.srcHeight,
            assignedView: raw.assignedView,
            status: 'rejected_aspect',
            errorMessage: resampledRes.error,
            previewMode: 'original',
          });
          continue;
        }

        const res = resampledRes.result;
        const aligned = alignImportedImageToSilhouette(
          res.rgba,
          res.width,
          res.height,
          storedView.idBuffer
        );
        const reg = computeRegistrationIoU(
          aligned.rgba,
          storedView.idBuffer,
          aligned.backgroundRgb
        );
        const resampledUrl = await rgbaToPngObjectUrl(aligned.rgba, res.width, res.height);
        const differenceUrl = await rgbaToPngObjectUrl(
          reg.differenceRgba,
          res.width,
          res.height
        );
        if (isCancelled() || gen !== modelGenerationRef.current || projectionFrozenRef.current) {
          URL.revokeObjectURL(resampledUrl);
          URL.revokeObjectURL(differenceUrl);
          return;
        }

        const status = reg.flagged ? 'low_iou' : 'ok';
        evaluated.push({
          id: raw.id,
          fileName: raw.fileName,
          originalUrl: raw.originalUrl,
          srcWidth: raw.srcWidth,
          srcHeight: raw.srcHeight,
          assignedView: raw.assignedView,
          status,
          scaleFactor: res.scaleFactor,
          resampledRgba: aligned.rgba,
          resampledUrl,
          differenceUrl,
          iou: reg.iou,
          acceptedAnyway: raw.acceptedAnyway,
          previewMode: raw.previewMode,
        });

        if (!reg.flagged || raw.acceptedAnyway) {
          backProjectInputs.push({
            rowId: raw.id,
            viewName: raw.assignedView,
            idBuffer: storedView.idBuffer,
            depthBuffer: storedView.depthBuffer,
            cameraMatrix: storedView.cameraMatrix,
            cameraWorldMatrix: storedView.cameraWorldMatrix,
            projectionMatrix: storedView.projectionMatrix,
            rgba: aligned.rgba,
            width: res.width,
            height: res.height,
          });
        }
      }

      if (isCancelled() || gen !== modelGenerationRef.current || projectionFrozenRef.current) return;
      aiLastViewInputsRef.current = backProjectInputs;
      setAiImportedRows((prev) => {
        revokeImportedRowsUrls(prev);
        return evaluated;
      });

      if (backProjectInputs.length > 0) {
        const proj = backProjectAndFillMeshColors(
          targetMesh,
          backProjectInputs,
          0,
          manualMarksRef.current
        );
        if (!isCancelled() && gen === modelGenerationRef.current && !projectionFrozenRef.current) {
          setAiProjectionData(proj);
          applyManualMarks();
          pushColoursToMesh();
          validatePipelineMesh('projectFromImages');
          applyColorReductionRun(proj, !aiReductionSeededRef.current);
        }
      } else {
        setAiProjectionData(null);
        setAiReduction(null);
        aiDiagRunRef.current = null;
        setAiClusterToToolhead([]);
        setAiPinnedClusters({});
        setAiHighlightedCluster(null);
        setAiPreviewUrls((prev) => {
          revokePreviewUrls(prev);
          return {};
        });
        pushColoursToMesh();
      }
    },
    [cancelAiReduceWorker, applyManualMarks, applyColorReductionRun, pushColoursToMesh]
  );

  // Evaluate imported files against current session views & back-project whenever either changes (unless frozen)
  useEffect(() => {
    if (projectionFrozenRef.current) {
      return;
    }
    if (skipNextProjectionEffectRef.current) {
      skipNextProjectionEffectRef.current = false;
      return;
    }
    let cancelled = false;
    void projectFromImages(aiRawImports, aiCapturedViews, meshData, () => cancelled);

    return () => {
      cancelled = true;
    };
  }, [aiRawImports, aiCapturedViews, meshData, projectFromImages]);

  // Render offscreen 5-camera preview whenever projection, unified T0-T3 palette, frozen palette, or preview toggles change
  const aiPreviewRenderSeqRef = useRef<number>(0);
  useEffect(() => {
    let cancelled = false;
    const gen = modelGenerationRef.current;
    const previewFn = aiAssistPreviewRef.current;
    if (!aiProjectionData || !previewFn) {
      return;
    }

    const seq = ++aiPreviewRenderSeqRef.current;
    const delayMs = 180;
    const timer = window.setTimeout(() => {
      if (cancelled || gen !== modelGenerationRef.current || seq !== aiPreviewRenderSeqRef.current) {
        return;
      }
      if (aiPreviewInFlightRef.current) {
        aiPreviewDirtyWhileBusyRef.current = true;
        return;
      }
      aiPreviewInFlightRef.current = true;
      aiPreviewDirtyWhileBusyRef.current = false;
      setAiPreviewBusy(true);
      const curSlots = triangleSlotRef.current;
      const previewSlots =
        curSlots.length === stats.triangleCount ? curSlots : aiAssignment?.triToolheads ?? null;
      const frozenCols = projectionFrozenRef.current ? frozenTriColorsRef.current : null;
      const frozenMask = projectionFrozenRef.current ? frozenTriHasColorRef.current : null;

      previewFn(
        aiProjectionData,
        aiPreviewMode,
        aiShowUnassigned,
        previewSlots,
        sharedToolheadHexes,
        frozenCols,
        frozenMask
      )
        .then((urls) => {
          if (
            cancelled ||
            gen !== modelGenerationRef.current ||
            seq !== aiPreviewRenderSeqRef.current
          ) {
            revokePreviewUrls(urls);
            return;
          }
          setAiPreviewUrls((prev) => {
            revokePreviewUrls(prev);
            return urls;
          });
        })
        .catch((err) => {
          if (!cancelled && gen === modelGenerationRef.current) {
            showToast(`Preview render failed: ${(err as Error).message}`);
          }
        })
        .finally(() => {
          aiPreviewInFlightRef.current = false;
          if (gen === modelGenerationRef.current && aiPreviewDirtyWhileBusyRef.current) {
            aiPreviewDirtyWhileBusyRef.current = false;
            setAiPreviewRerunSeq((v) => v + 1);
            return;
          }
          if (
            !cancelled &&
            gen === modelGenerationRef.current &&
            seq === aiPreviewRenderSeqRef.current
          ) {
            setAiPreviewBusy(false);
          }
        });
    }, delayMs);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    aiProjectionData,
    aiPreviewMode,
    aiShowUnassigned,
    aiAssignment?.triToolheads,
    slotRevision,
    stats.triangleCount,
    sharedToolheadHexes,
    projectionFrozen,
    frozenColorRevision,
    aiPreviewRerunSeq,
  ]);

  const aiCapturedList = useMemo(
    () =>
      AI_ASSIST_VIEWS.map((name) => aiCapturedViews[name]).filter(
        (v): v is AiAssistCapturedView => Boolean(v)
      ),
    [aiCapturedViews]
  );

  const aiCoverage = useMemo(() => {
    if (aiCapturedList.length === 0) return null;
    return computeAiAssistCoverage(aiCapturedList, stats.triangleCount, 1);
  }, [aiCapturedList, stats.triangleCount]);

  const missingAiViews = useMemo(
    () => AI_ASSIST_VIEWS.filter((v) => !aiCapturedViews[v]),
    [aiCapturedViews]
  );

  const showAiCoverageWarning = Boolean(
    aiCoverage && aiCoverage.percent < 80 && missingAiViews.length > 0
  );

  const aiUsedToolheadSet = useMemo(() => {
    if (!aiAssignment || aiAssignment.rows.length === 0) return null;
    return new Set<ToolheadId>(aiAssignment.rows.map((r) => r.toolhead));
  }, [aiAssignment]);

  const aiPreFillUnassignedCount = useMemo(
    () => (aiProjectionData ? aiProjectionData.preFillUnassignedCount : 0),
    [aiProjectionData]
  );

  // One source of truth: export always reads ref-backed triangleSlot
  const effectiveExportMesh = useMemo(() => {
    const slots = triangleSlotRef.current;
    if (slots.length === stats.triangleCount) {
      const synced = new Uint8Array(stats.triangleCount);
      for (let t = 0; t < stats.triangleCount; t++) {
        const s = slots[t];
        synced[t] = s >= 0 && s <= 3 ? s : (meshData.faceToolheads[t] ?? 0);
      }
      return {
        ...meshData,
        faceToolheads: synced,
      };
    }
    return meshData;
  }, [meshData, stats.triangleCount, slotRevision]);

  const aiPromptText = useMemo(() => {
    const explicitPalette = aiPalette.filter(
      (row) => row.partName.trim().length > 0 || row.hex.trim().length > 0
    );
    return buildAiAssistPrompt(aiSelectedViews, explicitPalette, aiPromptStyle);
  }, [aiSelectedViews, aiPalette, aiPromptStyle]);

  const handleToggleAiView = (view: AiAssistViewName) => {
    setAiSelectedViews((prev) => {
      const exists = prev.includes(view);
      if (exists && prev.length <= 1) {
        return prev;
      }
      const next = exists ? prev.filter((v) => v !== view) : [...prev, view];
      return AI_ASSIST_VIEWS.filter((v) => next.includes(v));
    });
  };

  const handleUpdateAiPaletteRow = (
    id: string,
    field: 'partName' | 'hex',
    value: string
  ) => {
    setAiPalette((prev) =>
      prev.map((row) => (row.id === id ? { ...row, [field]: value } : row))
    );
  };

  const handleRemoveAiPaletteRow = (id: string) => {
    setAiPalette((prev) => prev.filter((row) => row.id !== id));
  };

  const handleAddAiPaletteRow = (anchorRect?: {
    top: number;
    left: number;
    bottom: number;
    right: number;
  }) => {
    const newId = `palette-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    setAiPalette((prev) => [
      ...prev,
      {
        id: newId,
        partName: `Color ${prev.length + 1}`,
        hex: '#38BDF8',
      },
    ]);
    if (anchorRect) {
      setColorPickerState({
        kind: 'palette',
        paletteId: newId,
        rect: anchorRect,
      });
    }
  };

  const handleCaptureAiAssistViews = async () => {
    const captureFn = aiAssistCaptureRef.current;
    if (!captureFn || aiCaptureBusy) return;
    if (aiSelectedViews.length === 0) {
      showToast('Select at least 1 view to capture');
      return;
    }
    const gen = modelGenerationRef.current;
    const capturePositionsSnapshot = new Float32Array(meshDataRef.current.positions);
    setAiCaptureBusy(true);
    setAiSessionError(null);
    try {
      const ordered = AI_ASSIST_VIEWS.filter((v) => aiSelectedViews.includes(v));
      const captured = await captureFn(ordered, meshData.name);
      if (gen !== modelGenerationRef.current) {
        revokeCapturedViews(captured);
        return;
      }
      projectionFrozenRef.current = false;
      setProjectionFrozen(false);
      frozenTriColorsRef.current = null;
      frozenTriHasColorRef.current = null;
      aiCapturePositionsRef.current = capturePositionsSnapshot;
      setAiCapturedViews((prev) => {
        revokeCapturedViews(prev);
        return captured;
      });
      const count = Object.keys(captured).length;

      const fileHash = computeMeshFileHash(meshData.positions);
      const saveRes = await saveAiAssistSession({
        modelId: sanitizeAiAssistModelName(meshData.name),
        modelName: meshData.name,
        fileHash,
        triangleCount: stats.triangleCount,
        capturedViews: captured,
      });
      if (gen !== modelGenerationRef.current) return;
      setAiSavedSessions(saveRes.sessions);
      if (saveRes.ok && saveRes.sessions[0]) {
        setAiActiveSessionId(saveRes.sessions[0].sessionId);
        showToast(`Captured & saved ${count} clean ${AI_ASSIST_RESOLUTION}×${AI_ASSIST_RESOLUTION} views`);
      } else if (saveRes.quotaExceeded) {
        const msg =
          saveRes.error ??
          'Storage quota exceeded. Delete an old saved session and capture again.';
        setAiSessionError(msg);
        showToast(msg);
      } else {
        if (saveRes.error) setAiSessionError(saveRes.error);
        showToast(`Captured ${count} clean ${AI_ASSIST_RESOLUTION}×${AI_ASSIST_RESOLUTION} views`);
      }
    } catch (err) {
      if (gen === modelGenerationRef.current) {
        showToast(`Capture failed: ${(err as Error).message}`);
      }
    } finally {
      if (gen === modelGenerationRef.current) {
        setAiCaptureBusy(false);
      }
    }
  };

  const handleImportAiColourImages = async (
    e: React.ChangeEvent<HTMLInputElement>
  ) => {
    const files = Array.from(e.target.files ?? []);
    e.target.value = '';
    if (files.length === 0) return;

    const added: RawImportedFileRecord[] = [];
    for (const file of files) {
      try {
        const decoded = await decodeImageFileToRgba(file);
        const originalUrl = URL.createObjectURL(file);
        const matched = matchViewFromFilename(file.name);
        added.push({
          id: `ai-imp-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          fileName: file.name,
          originalUrl,
          srcWidth: decoded.width,
          srcHeight: decoded.height,
          srcRgba: decoded.rgba,
          assignedView: matched,
          acceptedAnyway: false,
          previewMode: 'imported',
        });
      } catch (err) {
        showToast(`Could not read ${file.name}: ${(err as Error).message}`);
      }
    }

    if (added.length > 0) {
      setAiRawImports((prev) => [...prev, ...added]);
    }
  };

  const handleAssignImportedView = (id: string, nextView: AiAssistViewName | null) => {
    setAiRawImports((prev) =>
      prev.map((r) =>
        r.id === id ? { ...r, assignedView: nextView, acceptedAnyway: false } : r
      )
    );
  };

  const handleAcceptFlaggedIoU = (id: string) => {
    setAiRawImports((prev) =>
      prev.map((r) => (r.id === id ? { ...r, acceptedAnyway: true } : r))
    );
  };

  const handleChangeImportedPreviewMode = (
    id: string,
    mode: 'original' | 'imported' | 'difference'
  ) => {
    setAiRawImports((prev) =>
      prev.map((r) => (r.id === id ? { ...r, previewMode: mode } : r))
    );
  };

  const handleRemoveImportedRow = (id: string) => {
    setAiRawImports((prev) => {
      const removed = prev.find((r) => r.id === id);
      if (removed?.originalUrl) URL.revokeObjectURL(removed.originalUrl);
      return prev.filter((r) => r.id !== id);
    });
  };

  const handleAssignClusterToolhead = (clusterIdx: number, targetTh: ToolheadId) => {
    if (!aiReduction) return;
    const { nextMapping, nextPinnedMap } = assignClusterToToolheadSlot(
      aiClusterToToolhead,
      clusterIdx,
      targetTh,
      aiPinnedClusters
    );
    setAiClusterToToolhead(nextMapping);
    setAiPinnedClusters(nextPinnedMap);
    const slotHexes = toolheads.map((t) => t.color) as [string, string, string, string];
    const nextAssign = buildAssignmentResultFromMapping(
      aiReduction,
      nextMapping,
      slotHexes,
      nextPinnedMap
    );
    const triCount = Math.floor(meshDataRef.current.positions.length / 9);
    if (nextAssign.triToolheads.length === triCount && triangleSlotRef.current.length === triCount) {
      const slots = triangleSlotRef.current;
      const manualMarks = manualMarksRef.current;
      const validPaletteSlots = Array.from(new Set<number>(nextMapping));
      const validPaletteSet = new Set<number>(validPaletteSlots);
      const freezeActive = Boolean(
        projectionFrozenRef.current &&
          frozenTriColorsRef.current &&
          frozenTriHasColorRef.current &&
          frozenTriColorsRef.current.length === triCount * 3 &&
          frozenTriHasColorRef.current.length === triCount
      );
      const slotRgbBytes = slotHexes.map((hex) => parseHexBytes(hex));
      const frozenColors = frozenTriColorsRef.current;
      const frozenHas = frozenTriHasColorRef.current;
      for (let t = 0; t < triCount; t++) {
        if (manualMarks.has(t)) continue;
        const s = nextAssign.triToolheads[t] <= 3 ? nextAssign.triToolheads[t] : -1;
        setSlot(t, s, validPaletteSet, s === -1);
        if (freezeActive && frozenColors && frozenHas) {
          if (s >= 0 && s <= 3 && slotRgbBytes[s]) {
            const fo = t * 3;
            frozenColors[fo] = slotRgbBytes[s][0];
            frozenColors[fo + 1] = slotRgbBytes[s][1];
            frozenColors[fo + 2] = slotRgbBytes[s][2];
            frozenHas[t] = 1;
          } else {
            frozenHas[t] = 0;
          }
        }
      }
      assertSlotsInPalette(slots, validPaletteSlots, manualMarks);
      applyManualMarks();
      if (freezeActive) {
        setFrozenColorRevision((r) => r + 1);
      }
      setSlotRevision((r) => r + 1);
      pushColoursToMesh();
      validatePipelineMesh('reassignToolhead');
    }
  };

  const handleApplyAiProjection = () => {
    const triCount = Math.floor(meshDataRef.current.positions.length / 9);
    if (triCount <= 0 || !aiProjectionData || aiReduceProgress !== null) return;
    const snap = freezeProjectionTriangleColors({
      triCount,
      projectionData: aiProjectionData,
      mode: aiPreviewMode,
      showUnassigned: aiShowUnassigned,
      forceRawFallback,
      slots: triangleSlotRef.current,
      assignSlots: aiAssignmentRef.current?.triToolheads ?? null,
      manualMask: triangleManualRef.current,
      manualMarks: manualMarksRef.current,
      toolheadHexes: sharedToolheadHexes,
    });
    frozenTriColorsRef.current = snap.colors;
    frozenTriHasColorRef.current = snap.hasColor;
    projectionFrozenRef.current = true;
    setProjectionFrozen(true);
    setFrozenColorRevision((r) => r + 1);
    showToast(
      `Projection applied (${snap.coloredCount.toLocaleString()} triangles frozen${
        snap.hasUncoloredTriangles
          ? `, ${snap.uncoloredCount.toLocaleString()} uncolored`
          : ''
      })`
    );
    pushColoursToMesh(null, { projectionFrozen: true });
    validatePipelineMesh('apply');
  };

  const handleTogglePinCluster = (clusterIdx: number) => {
    const currentTh = aiClusterToToolhead[clusterIdx];
    if (currentTh === undefined) return;
    setAiPinnedClusters((prev) => {
      const next = { ...prev };
      if (next[clusterIdx] !== undefined) {
        delete next[clusterIdx];
      } else {
        next[clusterIdx] = currentTh;
      }
      return next;
    });
  };

  const handleReclusterAiColors = () => {
    if (aiReduceProgress !== null) return;
    if (!aiProjectionData && aiLastViewInputsRef.current.length === 0) return;

    // 1. Un-freeze projection state and discard frozen triangle colours
    projectionFrozenRef.current = false;
    setProjectionFrozen(false);
    frozenTriColorsRef.current = null;
    frozenTriHasColorRef.current = null;
    setFrozenColorRevision((r) => r + 1);

    // 2. Discard every manual edit
    manualMarksRef.current.clear();
    if (triangleManualRef.current.length > 0) {
      triangleManualRef.current.fill(0);
    }

    // 3. Restore the model transform that was used for the captures
    const curMesh = meshDataRef.current;
    let targetMesh = curMesh;
    const capturePos = aiCapturePositionsRef.current;
    if (
      capturePos &&
      capturePos.length === curMesh.positions.length &&
      !meshPositionsMatch(curMesh.positions, capturePos)
    ) {
      const restored = stripSlotArraysFromMesh({
        ...curMesh,
        positions: new Float32Array(capturePos),
      });
      skipNextProjectionEffectRef.current = true;
      skipNextAutoSessionRef.current = true;
      meshDataRef.current = restored;
      setMeshData(restored);
      targetMesh = restored;
    }

    // 4. Re-run the projection & colour reduction exactly as today
    if (aiLastViewInputsRef.current.length > 0) {
      const proj = backProjectAndFillMeshColors(
        targetMesh,
        aiLastViewInputsRef.current,
        0,
        manualMarksRef.current
      );
      setAiProjectionData(proj);
      pushColoursToMesh(null, { projectionFrozen: false });
      validatePipelineMesh('recluster');
      applyColorReductionRun(proj, !aiReductionSeededRef.current);
    } else if (aiProjectionData) {
      pushColoursToMesh(null, { projectionFrozen: false });
      validatePipelineMesh('recluster');
      applyColorReductionRun(aiProjectionData, !aiReductionSeededRef.current);
    } else {
      pushColoursToMesh(null, { projectionFrozen: false });
      validatePipelineMesh('recluster');
    }
  };

  const handleCancelAiRecluster = () => {
    cancelAiReduceWorker();
    showToast('Re-cluster cancelled — previous slot assignment kept');
  };

  const handleDeleteSavedSession = async (sessionId: string) => {
    try {
      const updated = await deleteAiAssistSession(sessionId);
      setAiSavedSessions(updated);
      setAiSessionError(null);
      if (aiActiveSessionId === sessionId) {
        if (updated[0]) {
          await selectSavedAiSession(updated[0].sessionId);
        } else {
          setAiActiveSessionId(null);
          setAiCapturedViews((prev) => {
            revokeCapturedViews(prev);
            return {};
          });
        }
      }
      showToast('Deleted saved AI Assist session');
    } catch (err) {
      showToast(`Failed to delete session: ${(err as Error).message}`);
    }
  };

  const handleCopyAiPrompt = async () => {
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(aiPromptText);
      } else if (aiPromptTextareaRef.current) {
        aiPromptTextareaRef.current.select();
        document.execCommand('copy');
      }
      showToast('AI Assist prompt copied to clipboard');
    } catch {
      if (aiPromptTextareaRef.current) {
        aiPromptTextareaRef.current.select();
        document.execCommand('copy');
      }
      showToast('AI Assist prompt copied to clipboard');
    }
  };

  const handleDownloadAiImages = () => {
    if (aiCapturedList.length === 0) {
      showToast('Capture views first before downloading');
      return;
    }
    aiCapturedList.forEach((cap, idx) => {
      window.setTimeout(() => {
        const url = URL.createObjectURL(cap.pngBlob);
        const a = document.createElement('a');
        a.href = url;
        a.download = cap.fileName;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      }, idx * 120);
    });
    showToast(`Downloading ${aiCapturedList.length} PNG ${aiCapturedList.length === 1 ? 'image' : 'images'}`);
  };

  const handleExportAiPreviewPngs = () => {
    const entries = AI_ASSIST_VIEWS.map((viewName) => ({
      viewName,
      url: aiPreviewUrls[viewName],
    })).filter((e): e is { viewName: AiAssistViewName; url: string } => Boolean(e.url));

    if (entries.length === 0) {
      showToast('No preview images available to export');
      return;
    }

    entries.forEach(({ viewName, url }, idx) => {
      window.setTimeout(() => {
        const a = document.createElement('a');
        a.href = url;
        a.download = getAiAssistPreviewFileName(meshData.name, viewName);
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
      }, idx * 120);
    });
    showToast(`Exporting ${entries.length} preview PNGs (${aiPreviewMode})`);
  };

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
    const nextToolheads = toolheadsRef.current.map((s) =>
      s.id === id ? { ...s, ...patch } : s
    );
    toolheadsRef.current = nextToolheads;
    setToolheads(nextToolheads);
    if (patch.color !== undefined) {
      livePalettePreviewRef.current?.(null);
      const triCount = Math.floor(meshDataRef.current.positions.length / 9);
      const frozenColors = frozenTriColorsRef.current;
      const frozenHas = frozenTriHasColorRef.current;
      const slots = triangleSlotRef.current;
      const manualMarks = manualMarksRef.current;
      let nextFrozenRev = frozenColorRevisionRef.current;
      if (
        projectionFrozenRef.current &&
        frozenColors &&
        frozenHas &&
        frozenColors.length === triCount * 3 &&
        frozenHas.length === triCount &&
        slots.length === triCount
      ) {
        const [rawR, rawG, rawB] = parseHexBytes(patch.color);
        const fr = Math.max(0, Math.min(255, Math.round(rawR) || 0));
        const fg = Math.max(0, Math.min(255, Math.round(rawG) || 0));
        const fb = Math.max(0, Math.min(255, Math.round(rawB) || 0));
        for (let t = 0; t < triCount; t++) {
          if (slots[t] === id || manualMarks.get(t) === id) {
            const fo = t * 3;
            frozenColors[fo] = fr;
            frozenColors[fo + 1] = fg;
            frozenColors[fo + 2] = fb;
            frozenHas[t] = 1;
          }
        }
        nextFrozenRev = frozenColorRevisionRef.current + 1;
        frozenColorRevisionRef.current = nextFrozenRev;
        setFrozenColorRevision(nextFrozenRev);
      }
      pushColoursToMesh(null, {
        toolheads: nextToolheads,
        frozenColorRevision: nextFrozenRev,
      });
      validatePipelineMesh('paletteEdit');
    }
  };

  const totalTris = Math.max(1, stats.triangleCount);

  return (
    <div
      className="studio-shell"
      onDragOver={(e) => e.preventDefault()}
      onDrop={handleDropModelFile}
    >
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
          <button
            type="button"
            className="top-btn"
            onClick={handleLoadExampleModel}
            title="Load built-in example model (resets workspace)"
          >
            <Box className="w-3.5 h-3.5" /> Example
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
          <button
            type="button"
            className={`tool-btn ${activeTool === 'transform' ? 'active' : ''}`}
            onClick={() => selectTool('transform')}
            title="Transform & Scale — Rotate X/Y/Z, Scale & Move anywhere on Plate"
          >
            <Move3d className="w-4 h-4" />
            <span>Transform</span>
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

          <button
            type="button"
            className={`tool-btn ai-assist-highlight ${activeTool === 'ai-assist' ? 'active' : ''}`}
            onClick={() => selectTool('ai-assist')}
            title="AI Assist Paint — Capture clean 1024x1024 views and generate Gemini coloring prompt"
          >
            <Wand2 className="w-4 h-4" />
            <span>AI Assist Paint</span>
          </button>

          <div className="left-toolbar-bottom">
            <div className="tool-section-label finish">FINISH</div>
            <button
              type="button"
              className="tool-btn smooth-seam-btn"
              onClick={handleSmoothSeamCutAndDespeckle}
              disabled={Boolean(importingName) || smoothBusy}
              title="Despeckle + Majority Smooth — Remove colour specks and saw-tooth boundary spikes while keeping exact triangle count"
            >
              <Spline className="w-4 h-4" />
              <span>{smoothBusy ? 'Smoothing...' : 'Smooth Seams'}</span>
            </button>
            {canUndoSmooth && (
              <button
                type="button"
                className="tool-btn undo-smooth-btn"
                onClick={handleUndo}
                disabled={smoothBusy}
                title="Undo the just-applied Smooth Seams"
              >
                <Undo2 className="w-4 h-4" />
                <span>Undo Smooth</span>
              </button>
            )}
          </div>
        </aside>

        {/* CENTER 3D VIEWPORT */}
        <main className="viewport-stage">
          <ViewportErrorBoundary
            loopBroken={remountLoopBroken}
            onError={reportViewportError}
            runtimeError={runtimeError}
          >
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
              fillEnclosedHoles={fillEnclosedHoles}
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
              triangleSlotRef={triangleSlotRef}
              triangleManualRef={triangleManualRef}
              manualMarksRef={manualMarksRef}
              markTriangles={markTriangles}
              unmarkTriangles={unmarkTriangles}
              resetViewportResourcesRef={resetViewportResourcesRef}
              onCommitSlotStroke={commitSlotStroke}
              slotRevision={slotRevision}
              forceRawFallback={forceRawFallback}
              onRuntimeError={reportViewportError}
              onPerfMetrics={setPerfMetrics}
              enqueueDirtyTrisRef={enqueueDirtyTrisRef}
              pickPlatePointMode={activeTool === 'transform' && pickPlatePointMode}
              onMoveModelToPlatePoint={handleMoveModelToPlatePoint}
              onHoverInfo={setHoverInfo}
              aiAssistCaptureRef={aiAssistCaptureRef}
              aiAssistPreviewRef={aiAssistPreviewRef}
              aiViewportColorOverride={aiViewportColorOverride}
              projectionFrozen={projectionFrozen}
              projectionFrozenRef={projectionFrozenRef}
              toolheadsRef={toolheadsRef}
              frozenTriColorsRef={frozenTriColorsRef}
              frozenTriHasColorRef={frozenTriHasColorRef}
              frozenColorRevision={frozenColorRevision}
              pushColoursToMeshRef={pushColoursToMeshRef}
              livePalettePreviewRef={livePalettePreviewRef}
              validatePipelineMeshRef={validatePipelineMeshRef}
              onPipelineStatusError={(msg) => setToast(msg)}
            />
          </ViewportErrorBoundary>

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
            <div
              className="import-progress-card"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={importProgress?.percent ?? 0}
              aria-label={`Importing ${importingName}`}
            >
              <div className="import-progress-head">
                <span className="import-progress-title">Importing {importingName}</span>
                <span className="import-progress-pct">{importProgress?.percent ?? 0}%</span>
              </div>
              <div className="import-progress-track">
                <div
                  className="import-progress-fill"
                  style={{ width: `${importProgress?.percent ?? 0}%` }}
                />
              </div>
              <div className="import-progress-stage">
                {importProgress?.stage ?? 'Parsing geometry & building BVH...'}
              </div>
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
          {runtimeError && activeTool !== 'ai-assist' && (
            <section
              className="panel-card border border-rose-500/60 bg-rose-950/30"
              data-testid="panel-runtime-error"
              role="status"
            >
              <div className="panel-head">
                <h3 className="text-rose-300">Error ({runtimeError.source})</h3>
                <div className="flex items-center gap-1.5">
                  {forceRawFallback && <span className="badge-warn">Raw fallback</span>}
                  <button
                    type="button"
                    className="mini-btn"
                    onClick={clearRuntimeError}
                    title="Dismiss error"
                  >
                    Dismiss
                  </button>
                </div>
              </div>
              <p className="text-[11px] text-rose-200">{runtimeError.message}</p>
              {runtimeError.stack && (
                <pre className="text-[10px] leading-tight whitespace-pre-wrap break-all text-rose-300/80 max-h-24 overflow-auto mono">
                  {runtimeError.stack}
                </pre>
              )}
            </section>
          )}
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
                const isUnusedInAi =
                  aiUsedToolheadSet !== null && !aiUsedToolheadSet.has(slot.id);
                const pct = ((stats.toolheadTriangles[slot.id] / totalTris) * 100).toFixed(0);
                return (
                  <div
                    key={slot.id}
                    className={`toolhead-row ${isSelected ? 'selected' : ''} ${
                      isUnusedInAi ? 'unused' : ''
                    }`}
                    onClick={() => setActiveToolhead(slot.id)}
                  >
                    <div className="toolhead-top">
                      <button
                        type="button"
                        className="swatch-picker"
                        style={{ backgroundColor: slot.color }}
                        onClick={(e) => {
                          e.stopPropagation();
                          livePalettePreviewRef.current?.(null);
                          const r = e.currentTarget.getBoundingClientRect();
                          setColorPickerState((prev) =>
                            prev?.kind === 'slot' && prev.slotId === slot.id
                              ? null
                              : {
                                  kind: 'slot',
                                  slotId: slot.id,
                                  rect: { top: r.top, left: r.left, bottom: r.bottom, right: r.right },
                                }
                          );
                        }}
                        title={`Change ${slot.code} color (${slot.color})`}
                        aria-label={`Change ${slot.code} color`}
                      />
                      <HexSyncInput
                        className="slot-hex-input mono"
                        value={slot.color}
                        ariaLabel={`${slot.code} hex`}
                        onCommitHex={(hex) => updateSlot(slot.id, { color: hex })}
                      />
                      <span className="slot-code mono">{slot.code}</span>
                      {isUnusedInAi && (
                        <span className="slot-unused-badge mono">Unused</span>
                      )}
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
                        : activeTool === 'ai-assist'
                          ? 'AI ASSIST PAINT'
                          : activeTool}
              </span>
            </div>

            {activeTool === 'brush' && (
              <div className="settings-stack">
                <div className="setting-item">
                  <div className="setting-label">
                    <span>Brush Slot</span>
                    <span className="mono">T{activeToolhead}</span>
                  </div>
                  <div className="segmented-row" role="group" aria-label="Brush slot">
                    {toolheads.map((th) => (
                      <button
                        key={th.id}
                        type="button"
                        className={`seg-btn inline-flex items-center justify-center gap-1.5 ${
                          activeToolhead === th.id ? 'active' : ''
                        }`}
                        onClick={() => setActiveToolhead(th.id)}
                        title={`Paint with Slot T${th.id} (${th.name})`}
                      >
                        <span
                          className="inline-block w-2.5 h-2.5 rounded-full border border-white/30"
                          style={{ backgroundColor: th.color }}
                        />
                        <span>T{th.id}</span>
                      </button>
                    ))}
                  </div>
                </div>
                <div className="setting-item">
                  <div className="setting-label">
                    <span>Brush Radius</span>
                    <span className="mono">{brushRadius.toFixed(1)} mm</span>
                  </div>
                  <input
                    type="range"
                    min={0.2}
                    max={35}
                    step={0.1}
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
                      Click any face to flood-fill connected faces within the edge angle threshold.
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
                {fillMode === 'angle' && (
                  <label className="cad-checkbox">
                    <input
                      type="checkbox"
                      checked={fillEnclosedHoles}
                      onChange={(e) => setFillEnclosedHoles(e.target.checked)}
                    />
                    <span>Fill enclosed areas inside selection</span>
                  </label>
                )}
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
                          id: `band-${rangeAxis}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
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
                          <RangeNumberInput
                            step={0.5}
                            className="band-num-inline"
                            ariaLabel={`Band ${idx + 1} Start (${rangeAxis.toUpperCase()})`}
                            value={band.min}
                            onCommitNumber={(v) => {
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
                          <RangeNumberInput
                            step={0.5}
                            className="band-num-inline"
                            ariaLabel={`Band ${idx + 1} End (${rangeAxis.toUpperCase()})`}
                            value={band.max}
                            onCommitNumber={(v) => {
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
                      <span
                        className={`rot-axis-badge mono ${
                          ax === 'x' ? 'axis-text-x' : ax === 'y' ? 'axis-text-y' : ''
                        }`}
                      >
                        {ax.toUpperCase()}
                      </span>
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
                        className={`mini-btn ${
                          ax === 'x' ? 'axis-text-x' : ax === 'y' ? 'axis-text-y' : ''
                        }`}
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
                      <span className="axis-text-x">X mm</span>
                      <input
                        type="number"
                        step={1}
                        className="cad-input mono"
                        value={scaleDraftMm.x}
                        onChange={(e) => handleChangeScaleMmInput('x', e.target.value)}
                      />
                    </label>
                    <label className="xyz-cell">
                      <span className="axis-text-y">Y mm</span>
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
                          <span className="axis-text-x">X %</span>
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
                          <span className="axis-text-y">Y %</span>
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
                      <span className="axis-text-x">Pos X</span>
                      <input
                        type="number"
                        step={5}
                        className="cad-input mono"
                        value={posDraft.x}
                        onChange={(e) => setPosDraft((p) => ({ ...p, x: e.target.value }))}
                      />
                    </label>
                    <label className="xyz-cell">
                      <span className="axis-text-y">Pos Y</span>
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

            {activeTool === 'ai-assist' && (
              <div className="settings-stack">
                {/* 1. Views */}
                <div className="setting-item">
                  <div className="setting-label">
                    <span>1. Views</span>
                    <span className="mono text-[10px] text-slate-400">
                      {aiSelectedViews.length} selected
                    </span>
                  </div>
                  <div className="ai-views-row">
                    {AI_ASSIST_VIEWS.map((viewName) => {
                      const isChecked = aiSelectedViews.includes(viewName);
                      const isLast = isChecked && aiSelectedViews.length <= 1;
                      return (
                        <label
                          key={viewName}
                          className={`ai-view-pill ${isChecked ? 'active' : ''}`}
                          title={isLast ? 'At least one view is required' : `Include ${viewName} view`}
                        >
                          <input
                            type="checkbox"
                            checked={isChecked}
                            disabled={isLast}
                            onChange={() => handleToggleAiView(viewName)}
                          />
                          <span>{viewName}</span>
                        </label>
                      );
                    })}
                  </div>
                </div>

                {/* 2. Resolution */}
                <div className="setting-item">
                  <div className="setting-label">
                    <span>2. Resolution</span>
                    <span className="mono text-cyan-300">
                      {AI_ASSIST_RESOLUTION} x {AI_ASSIST_RESOLUTION}
                    </span>
                  </div>
                </div>

                {/* 3. Style & Palette */}
                <div className="setting-item">
                  <div className="setting-label">
                    <span>3. Style &amp; Palette</span>
                    <button
                      type="button"
                      className="mini-btn accent inline-flex items-center gap-1"
                      onClick={(e) => {
                        const r = e.currentTarget.getBoundingClientRect();
                        handleAddAiPaletteRow({
                          top: r.top,
                          left: r.left,
                          bottom: r.bottom,
                          right: r.right,
                        });
                      }}
                    >
                      <Plus className="w-3 h-3" /> Add colour
                    </button>
                  </div>
                  <div className="ai-style-row">
                    <span className="text-[11px] text-slate-300">Style</span>
                    <select
                      className="cad-select text-xs flex-1"
                      aria-label="Prompt colour style"
                      value={aiPromptStyle}
                      onChange={(e) =>
                        setAiPromptStyle(e.target.value as AiAssistPromptStyle)
                      }
                    >
                      {AI_ASSIST_PROMPT_STYLES.map((styleOpt) => (
                        <option key={styleOpt} value={styleOpt}>
                          {styleOpt}
                        </option>
                      ))}
                    </select>
                  </div>
                  {aiPalette.length > 0 && (
                    <div className="ai-palette-list">
                      {aiPalette.map((row) => {
                        const safeHex = /^#[0-9a-fA-F]{6}$/.test(normalizePaletteHex(row.hex))
                          ? normalizePaletteHex(row.hex)
                          : '#38BDF8';
                        return (
                          <div key={row.id} className="ai-palette-row">
                            <button
                              type="button"
                              className="swatch-picker"
                              style={{ backgroundColor: safeHex }}
                              title={`Pick colour for ${row.partName || 'part'} (${safeHex})`}
                              aria-label={`Pick colour for ${row.partName || 'part'}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                const r = e.currentTarget.getBoundingClientRect();
                                setColorPickerState((prev) =>
                                  prev?.kind === 'palette' && prev.paletteId === row.id
                                    ? null
                                    : {
                                        kind: 'palette',
                                        paletteId: row.id,
                                        rect: {
                                          top: r.top,
                                          left: r.left,
                                          bottom: r.bottom,
                                          right: r.right,
                                        },
                                      }
                                );
                              }}
                            />
                            <input
                              type="text"
                              className="cad-input text-xs"
                              value={row.partName}
                              placeholder="Part name"
                              aria-label="Part name"
                              onChange={(e) =>
                                handleUpdateAiPaletteRow(row.id, 'partName', e.target.value)
                              }
                            />
                            <HexSyncInput
                              className="slot-hex-input mono"
                              value={row.hex}
                              ariaLabel={`Hex colour for ${row.partName || 'part'}`}
                              onCommitHex={(hex) =>
                                handleUpdateAiPaletteRow(row.id, 'hex', hex)
                              }
                            />
                            <button
                              type="button"
                              className="ai-remove-btn"
                              title="Remove colour"
                              aria-label="Remove colour"
                              onClick={() => handleRemoveAiPaletteRow(row.id)}
                            >
                              <X className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* 4. Capture views & thumbnail strip */}
                <button
                  type="button"
                  className="btn-primary w-full inline-flex items-center justify-center gap-1.5"
                  onClick={handleCaptureAiAssistViews}
                  disabled={aiCaptureBusy || aiSelectedViews.length === 0}
                >
                  <Camera className="w-3.5 h-3.5" />
                  {aiCaptureBusy ? 'Capturing views...' : 'Capture views'}
                </button>

                {aiCapturedList.length > 0 && (
                  <div className="ai-thumb-strip">
                    {aiCapturedList.map((cap) => (
                      <div key={cap.view} className="ai-thumb-card">
                        <img
                          src={cap.previewUrl}
                          alt={cap.fileName}
                          className="ai-thumb-img"
                        />
                        <span className="ai-thumb-name mono" title={cap.fileName}>
                          {cap.fileName}
                        </span>
                      </div>
                    ))}
                  </div>
                )}

                {/* 5. Coverage & pipeline counts */}
                <div
                  className={`ai-coverage-line ${showAiCoverageWarning ? 'warn' : ''}`}
                >
                  {aiCoverage ? (
                    <>
                      <span className="font-semibold">
                        Triangles covered: {aiCoverage.percent.toFixed(1)}% (
                        {aiCoverage.visibleTriangles.toLocaleString()} /{' '}
                        {aiCoverage.totalTriangles.toLocaleString()})
                      </span>
                      <span>
                        Silhouette pixels: {aiCoverage.silhouettePercent.toFixed(1)}% (
                        {aiCoverage.coveredSilhouettePixels.toLocaleString()} /{' '}
                        {aiCoverage.totalSilhouettePixels.toLocaleString()})
                      </span>
                      {aiProjectionData && (
                        <>
                          <span className="mono text-[10px] text-slate-300">
                            Zero-sample (pre-fill):{' '}
                            {aiProjectionData.preFillUnassignedCount.toLocaleString()} |
                            Still unassigned:{' '}
                            {aiProjectionData.stillUnassignedCount.toLocaleString()} (
                            {aiProjectionData.unassignedAreaPercent.toFixed(1)}% area) |
                            Shadow-rejected:{' '}
                            {aiProjectionData.shadowRejectedCount.toLocaleString()} |
                            Shadow pairs merged:{' '}
                            {(aiReduction?.shadowMergedCount ?? 0).toLocaleString()}
                          </span>
                          {aiProjectionData.perViewAssignedCounts.length > 0 && (
                            <span className="mono text-[10px] text-slate-300">
                              Assigned per view:{' '}
                              {aiProjectionData.perViewAssignedCounts
                                .map((v) => `${v.viewLabel}: ${v.count.toLocaleString()}`)
                                .join(' | ')}
                            </span>
                          )}
                          {projectionFrozen && (
                            <span className="mono text-[10px] text-emerald-300 font-semibold">
                              Projection: applied
                            </span>
                          )}
                        </>
                      )}
                      {showAiCoverageWarning && (
                        <span className="text-[10px]">
                          Warning: triangle coverage is below 80% — missing view
                          {missingAiViews.length > 1 ? 's' : ''}:{' '}
                          {missingAiViews.join(', ')}.
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="text-slate-400">
                      Coverage: — (click Capture views to measure)
                    </span>
                  )}
                </div>

                {/* 6. Copy prompt, Download images & prompt textarea */}
                <div className="ai-action-row">
                  <button
                    type="button"
                    className="mini-btn accent inline-flex items-center justify-center gap-1"
                    onClick={handleCopyAiPrompt}
                  >
                    <Copy className="w-3.5 h-3.5" /> Copy prompt
                  </button>
                  <button
                    type="button"
                    className="mini-btn inline-flex items-center justify-center gap-1"
                    onClick={handleDownloadAiImages}
                    disabled={aiCapturedList.length === 0}
                  >
                    <Download className="w-3.5 h-3.5" /> Download images
                  </button>
                </div>

                <textarea
                  ref={aiPromptTextareaRef}
                  readOnly
                  className="ai-prompt-textarea mono"
                  value={aiPromptText}
                  rows={12}
                  aria-label="Generated AI Assist prompt"
                />

                {/* STAGE 2: Import, Sessions, Registration, Back-projection & Preview */}
                <div className="ai-import-divider">
                  <div className="setting-label">
                    <span>Import &amp; Back-Projection</span>
                    <span className="mono text-[10px] text-slate-400">
                      {aiSavedSessions.length}/3 sessions
                    </span>
                  </div>

                  {aiSessionError && (
                    <div className="ai-coverage-line warn">
                      <span className="text-[10px] font-semibold">{aiSessionError}</span>
                    </div>
                  )}

                  {aiSavedSessions.length > 0 && (
                    <div className="ai-sessions-list">
                      {aiSavedSessions.map((sess) => {
                        const isActive = sess.sessionId === aiActiveSessionId;
                        const timeLabel = new Date(sess.timestamp).toLocaleTimeString([], {
                          hour: '2-digit',
                          minute: '2-digit',
                        });
                        return (
                          <div
                            key={sess.sessionId}
                            className={`ai-session-row ${isActive ? 'active' : ''}`}
                          >
                            <button
                              type="button"
                              className="ai-session-pick"
                              onClick={() => selectSavedAiSession(sess.sessionId)}
                              title={`Session ${sess.sessionId} (${sess.views.join(', ')})`}
                            >
                              <span className="font-semibold truncate">
                                {sess.modelName} ({timeLabel})
                              </span>
                              <span className="mono text-[9.5px] text-slate-400 truncate">
                                {sess.views.join(', ')} • #{sess.fileHash.slice(0, 8)}
                              </span>
                            </button>
                            <button
                              type="button"
                              className="ai-remove-btn"
                              title="Delete saved session"
                              aria-label="Delete saved session"
                              onClick={() => handleDeleteSavedSession(sess.sessionId)}
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  <input
                    ref={aiImportFileInputRef}
                    type="file"
                    multiple
                    accept="image/*"
                    className="hidden"
                    onChange={handleImportAiColourImages}
                  />
                  <button
                    type="button"
                    className="btn-primary w-full inline-flex items-center justify-center gap-1.5"
                    onClick={() => aiImportFileInputRef.current?.click()}
                  >
                    <ImagePlus className="w-3.5 h-3.5" />
                    Import colour images
                  </button>

                  {aiImportedRows.length > 0 && (
                    <div className="ai-import-list">
                      {aiImportedRows.map((row) => {
                        const stored = row.assignedView
                          ? aiCapturedViews[row.assignedView]
                          : undefined;
                        const activeThumbUrl =
                          row.previewMode === 'original' && stored?.previewUrl
                            ? stored.previewUrl
                            : row.previewMode === 'difference' && row.differenceUrl
                              ? row.differenceUrl
                              : row.resampledUrl ?? row.originalUrl;
                        const viewDiag = aiProjectionData?.viewDiagnosticsByRowId[row.id];
                        const isZeroAccepted = Boolean(
                          viewDiag && viewDiag.acceptedPixels === 0
                        );
                        const isFlagged =
                          row.status === 'rejected_aspect' ||
                          row.status === 'needs_recapture' ||
                          (row.status === 'low_iou' && !row.acceptedAnyway) ||
                          isZeroAccepted;
                        const isOk =
                          !isZeroAccepted &&
                          (row.status === 'ok' ||
                            (row.status === 'low_iou' && Boolean(row.acceptedAnyway)));

                        return (
                          <div
                            key={row.id}
                            className={`ai-import-row ${isFlagged ? 'flagged' : ''}`}
                          >
                            <div className="ai-import-row-main">
                              <img
                                src={activeThumbUrl}
                                alt={row.fileName}
                                className="ai-import-thumb"
                              />
                              <div className="ai-import-meta">
                                <span
                                  className="text-[11px] font-medium truncate"
                                  title={row.fileName}
                                >
                                  {row.fileName}
                                </span>
                                <span
                                  className={`ai-status-chip mono ${
                                    isOk ? 'ok' : isFlagged ? 'err' : ''
                                  }`}
                                >
                                  {isZeroAccepted && viewDiag?.zeroAcceptedReason}
                                  {!isZeroAccepted &&
                                    row.status === 'rejected_aspect' &&
                                    row.errorMessage}
                                  {!isZeroAccepted &&
                                    row.status === 'needs_recapture' &&
                                    're-capture needed'}
                                  {!isZeroAccepted &&
                                    row.status === 'unassigned' &&
                                    'Assign view'}
                                  {!isZeroAccepted &&
                                    row.status === 'low_iou' &&
                                    !row.acceptedAnyway &&
                                    `ALIGNED IoU ${(row.iou ?? 0).toFixed(3)} (<0.95) • ${row.scaleFactor?.toFixed(2)}×`}
                                  {!isZeroAccepted &&
                                    row.status === 'low_iou' &&
                                    row.acceptedAnyway &&
                                    `Accepted ALIGNED IoU ${(row.iou ?? 0).toFixed(3)} • ${row.scaleFactor?.toFixed(2)}×`}
                                  {!isZeroAccepted &&
                                    row.status === 'ok' &&
                                    `OK • ALIGNED IoU ${(row.iou ?? 0).toFixed(3)} • ${row.scaleFactor?.toFixed(2)}×`}
                                </span>
                                {viewDiag && (
                                  <span className="mono text-[9.5px] text-slate-400">
                                    Read: {viewDiag.readPixels.toLocaleString()} • Bg:{' '}
                                    {viewDiag.skippedBackground.toLocaleString()} • Edge:{' '}
                                    {viewDiag.skippedSilhouetteEdge.toLocaleString()} •
                                    Accepted: {viewDiag.acceptedPixels.toLocaleString()}
                                  </span>
                                )}
                              </div>
                              <button
                                type="button"
                                className="ai-remove-btn"
                                title="Remove imported image"
                                aria-label="Remove imported image"
                                onClick={() => handleRemoveImportedRow(row.id)}
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            </div>

                            <div className="ai-import-row-controls">
                              <select
                                className="cad-select text-[10.5px]"
                                value={row.assignedView ?? ''}
                                aria-label={`Assign view for ${row.fileName}`}
                                onChange={(e) =>
                                  handleAssignImportedView(
                                    row.id,
                                    (e.target.value || null) as AiAssistViewName | null
                                  )
                                }
                              >
                                <option value="">Assign view...</option>
                                {AI_ASSIST_VIEWS.map((v) => (
                                  <option key={v} value={v}>
                                    {v}
                                  </option>
                                ))}
                              </select>

                              {row.status === 'low_iou' && (
                                <>
                                  {(['original', 'imported', 'difference'] as const).map(
                                    (m) => (
                                      <button
                                        key={m}
                                        type="button"
                                        className={`mini-btn ${row.previewMode === m ? 'accent' : ''}`}
                                        onClick={() =>
                                          handleChangeImportedPreviewMode(row.id, m)
                                        }
                                      >
                                        {m === 'original'
                                          ? 'Original'
                                          : m === 'imported'
                                            ? 'Imported'
                                            : 'Difference'}
                                      </button>
                                    )
                                  )}
                                  {!row.acceptedAnyway && (
                                    <button
                                      type="button"
                                      className="mini-btn warn"
                                      onClick={() => handleAcceptFlaggedIoU(row.id)}
                                    >
                                      Accept anyway
                                    </button>
                                  )}
                                </>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {aiProjectionData && (
                    <>
                      <div className="ai-action-row">
                        <div className="segmented flex-1">
                          <button
                            type="button"
                            className={`seg-btn ${aiPreviewMode === 'raw' ? 'active' : ''}`}
                            onClick={() => setAiPreviewMode('raw')}
                          >
                            Raw
                          </button>
                          <button
                            type="button"
                            className={`seg-btn ${aiPreviewMode === 'filled' ? 'active' : ''}`}
                            onClick={() => setAiPreviewMode('filled')}
                          >
                            Filled
                          </button>
                          <button
                            type="button"
                            className={`seg-btn ${aiPreviewMode === 'toolheads' ? 'active' : ''}`}
                            onClick={() => setAiPreviewMode('toolheads')}
                          >
                            T0–T3
                          </button>
                        </div>
                        <label
                          className={`ai-view-pill ${
                            aiPreFillUnassignedCount === 0
                              ? 'disabled'
                              : aiShowUnassigned
                                ? 'active'
                                : ''
                          }`}
                          title={
                            aiPreFillUnassignedCount === 0
                              ? 'All triangles received at least one back-projection sample'
                              : 'Paint pre-fill zero-sample triangles bright magenta in the 3D viewport'
                          }
                        >
                          <input
                            type="checkbox"
                            disabled={aiPreFillUnassignedCount === 0}
                            checked={aiPreFillUnassignedCount > 0 && aiShowUnassigned}
                            onChange={(e) => setAiShowUnassigned(e.target.checked)}
                          />
                          <span>
                            {aiPreFillUnassignedCount === 0
                              ? '0 unassigned'
                              : 'Show unassigned'}
                          </span>
                        </label>
                      </div>

                      <div className="ai-preview-counts mono">
                        <span>
                          Assigned: {aiProjectionData.assignedCount.toLocaleString()} (
                          {aiProjectionData.assignedPercent.toFixed(1)}%) •{' '}
                          {aiProjectionData.totalAcceptedPixels.toLocaleString()} accepted px
                        </span>
                        <span>
                          Zero-sample before fill:{' '}
                          {aiProjectionData.preFillUnassignedCount.toLocaleString()} (
                          {aiProjectionData.preFillUnassignedPercent.toFixed(1)}%)
                        </span>
                        <span>
                          Filled: {aiProjectionData.filledCount.toLocaleString()} (
                          {aiProjectionData.filledPercent.toFixed(1)}%)
                        </span>
                        <span>
                          Still unassigned after fill:{' '}
                          {aiProjectionData.stillUnassignedCount.toLocaleString()} (
                          {aiProjectionData.stillUnassignedPercent.toFixed(1)}% •{' '}
                          {aiProjectionData.unassignedAreaPercent.toFixed(1)}% area)
                        </span>
                        {aiProjectionData.perViewAssignedCounts.length > 0 && (
                          <span>
                            Per-view assigned:{' '}
                            {aiProjectionData.perViewAssignedCounts
                              .map((v) => `${v.viewLabel}: ${v.count.toLocaleString()}`)
                              .join(' • ')}
                          </span>
                        )}
                        <span>
                          Shadow-rejected (step 7):{' '}
                          {aiProjectionData.shadowRejectedCount.toLocaleString()}
                          {aiProjectionData.lowConfidenceCount > 0
                            ? ` (${aiProjectionData.lowConfidenceCount.toLocaleString()} low-conf filled)`
                            : ''}
                        </span>
                        <span>
                          Shadow pairs merged (step 8):{' '}
                          {(aiReduction?.shadowMergedCount ?? 0).toLocaleString()}
                        </span>
                        {aiAssignment && (
                          <span className="text-cyan-300 font-semibold">
                            Toolheads in use: {aiAssignment.toolheadsInUseCount} / 4
                          </span>
                        )}
                        {projectionFrozen && (
                          <span className="text-emerald-300 font-semibold">
                            Projection: applied
                          </span>
                        )}
                      </div>

                      {aiProjectionData || (aiAssignment && aiAssignment.rows.length > 0) || aiReduceProgress ? (
                        <>
                          <div className="setting-label">
                            <span>Reduced Clusters (Click row to highlight)</span>
                            <div className="flex items-center gap-1.5">
                              <label
                                className="inline-flex items-center gap-1 text-[10px] text-slate-300 mono"
                                title="Max-channel distance THRESHOLD for palette discovery & close-pair merging (default 10)"
                              >
                                <span>THRESHOLD</span>
                                <input
                                  type="number"
                                  min={1}
                                  max={64}
                                  value={aiClusterThreshold}
                                  disabled={aiReduceProgress !== null}
                                  onChange={(e) => {
                                    const val = Math.max(
                                      1,
                                      Math.min(64, Number(e.target.value) || DEFAULT_CLUSTER_THRESHOLD)
                                    );
                                    setAiClusterThreshold(val);
                                    aiClusterThresholdRef.current = val;
                                    if (!projectionFrozenRef.current && aiProjectionData) {
                                      applyColorReductionRun(aiProjectionData, false);
                                    } else {
                                      pushColoursToMesh();
                                    }
                                  }}
                                  className="slot-hex-input mono w-11 text-center"
                                  aria-label="Palette distance threshold"
                                />
                              </label>
                              <button
                                type="button"
                                className="mini-btn"
                                disabled={aiReduceProgress !== null}
                                onClick={handleReclusterAiColors}
                                title="Un-freeze projection, restore capture transform, discard manual edits, and re-run projection & clustering"
                              >
                                {aiReduceProgress ? 'Clustering...' : 'Re-cluster'}
                              </button>
                              <button
                                type="button"
                                className={`mini-btn ${projectionFrozen ? 'accent' : ''}`}
                                disabled={!aiProjectionData || aiReduceProgress !== null || projectionFrozen}
                                aria-pressed={projectionFrozen}
                                onClick={handleApplyAiProjection}
                                title={
                                  projectionFrozen
                                    ? 'Projection is applied and frozen per triangle — transforms will turn painted colours without re-projecting'
                                    : 'Freeze current per-triangle projection colours so model transforms turn the painted result'
                                }
                              >
                                {projectionFrozen ? 'Applied' : 'Apply'}
                              </button>
                            </div>
                          </div>
                          {aiReduction && (
                            <div className="mono text-[10px] text-slate-400">
                              Palette minDist: {aiReduction.minDist} • Snap radius:{' '}
                              {aiReduction.snapRadius.toFixed(1)} (≤ minDist / 2)
                            </div>
                          )}

                          {aiReduceProgress && (
                            <div className="ai-recluster-progress">
                              <div className="ai-recluster-progress-head mono">
                                <span>
                                  Restart {aiReduceProgress.restart}/{aiReduceProgress.totalRestarts}{' '}
                                  • Iter {aiReduceProgress.iteration} ({aiReduceProgress.percent}%)
                                </span>
                                <button
                                  type="button"
                                  className="mini-btn warn"
                                  onClick={handleCancelAiRecluster}
                                >
                                  Cancel
                                </button>
                              </div>
                              <div className="ai-recluster-bar-track">
                                <div
                                  className="ai-recluster-bar-fill"
                                  style={{ width: `${aiReduceProgress.percent}%` }}
                                />
                              </div>
                            </div>
                          )}

                          {aiAssignment && aiAssignment.rows.length > 0 ? (
                            <div className="ai-cluster-table">
                            <div className="ai-cluster-head mono">
                              <span>Cluster</span>
                              <span>Toolhead</span>
                              <span>Area</span>
                              <span>ΔE</span>
                              <span>Pin</span>
                            </div>
                            {aiAssignment.rows.map((cr) => {
                              const thNorm = normalizePaletteHex(cr.toolheadHex);
                              const thSwatch = /^#[0-9A-F]{6}$/.test(thNorm)
                                ? thNorm
                                : '#FFFFFF';
                              const isHl = aiHighlightedCluster === cr.clusterIndex;
                              return (
                                <div
                                  key={cr.clusterIndex}
                                  className={`ai-cluster-row mono ${isHl ? 'highlighted' : ''}`}
                                  onClick={() =>
                                    setAiHighlightedCluster((prev) =>
                                      prev === cr.clusterIndex ? null : cr.clusterIndex
                                    )
                                  }
                                  title={
                                    isHl
                                      ? 'Click to clear highlight'
                                      : `Highlight cluster ${cr.clusterHex} in 3D viewport`
                                  }
                                >
                                  <div className="ai-cluster-cell-swatch">
                                    <span
                                      className="ai-cluster-dot"
                                      style={{ backgroundColor: cr.clusterHex }}
                                    />
                                    <span className="truncate">{cr.clusterHex}</span>
                                  </div>
                                  <div
                                    className="ai-cluster-th-cell"
                                    onClick={(e) => e.stopPropagation()}
                                  >
                                    <button
                                      type="button"
                                      className="ai-cluster-th-swatch"
                                      style={{ backgroundColor: thSwatch }}
                                      title={`Change T${cr.toolhead} color (${cr.toolheadHex})`}
                                      aria-label={`Pick T${cr.toolhead} colour`}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        const r = e.currentTarget.getBoundingClientRect();
                                        setColorPickerState((prev) =>
                                          prev?.kind === 'slot' && prev.slotId === cr.toolhead
                                            ? null
                                            : {
                                                kind: 'slot',
                                                slotId: cr.toolhead,
                                                rect: {
                                                  top: r.top,
                                                  left: r.left,
                                                  bottom: r.bottom,
                                                  right: r.right,
                                                },
                                              }
                                        );
                                      }}
                                    />
                                    <select
                                      className="cad-select text-[10px]"
                                      value={cr.toolhead}
                                      aria-label={`Toolhead for cluster ${cr.clusterHex}`}
                                      onChange={(e) =>
                                        handleAssignClusterToolhead(
                                          cr.clusterIndex,
                                          Number(e.target.value) as ToolheadId
                                        )
                                      }
                                    >
                                      {([0, 1, 2, 3] as ToolheadId[]).map((optTh) => (
                                        <option key={optTh} value={optTh}>
                                          T{optTh}
                                        </option>
                                      ))}
                                    </select>
                                  </div>
                                  <span>{cr.areaPercent.toFixed(1)}%</span>
                                  <span>{cr.deltaE.toFixed(1)}</span>
                                  <button
                                    type="button"
                                    className={`ai-pin-btn ${cr.pinned ? 'pinned' : ''}`}
                                    title={
                                      cr.pinned
                                        ? 'Pinned — click to unpin'
                                        : 'Pin row to keep toolhead on re-cluster'
                                    }
                                    aria-label={`Pin cluster ${cr.clusterIndex}`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleTogglePinCluster(cr.clusterIndex);
                                    }}
                                  >
                                    {cr.pinned ? (
                                      <Pin className="w-3 h-3" />
                                    ) : (
                                      <PinOff className="w-3 h-3" />
                                    )}
                                  </button>
                                  {cr.mergeNote && (
                                    <span className="ai-cluster-merge-note" title={cr.mergeNote}>
                                      {cr.mergeNote}
                                    </span>
                                  )}
                                </div>
                              );
                            })}
                            </div>
                          ) : !aiReduceProgress ? (
                            <div className="text-[10px] text-slate-400 px-1.5 py-1 rounded border border-slate-700/60 bg-slate-900/50">
                              Mesh geometry updated (e.g., Smooth Seams). Click <strong>Re-cluster</strong> to refresh cluster rows.
                            </div>
                          ) : null}

                          <div className="mt-2 p-2 rounded border border-slate-700/70 bg-slate-900/60 space-y-1.5">
                            <div className="flex items-center justify-between text-[10px] text-slate-300 mono">
                              <span>Diagnostic ROI Export (Opt-In)</span>
                              {aiDiagRoi && (
                                <span className="text-emerald-400">
                                  {aiDiagRoi.sourceClusterHex} ({aiDiagRoi.triIds.length.toLocaleString()} tris)
                                </span>
                              )}
                            </div>
                            <div className="flex flex-wrap gap-1.5">
                              <button
                                type="button"
                                className="mini-btn"
                                disabled={aiHighlightedCluster === null || aiReduceProgress !== null}
                                onClick={lockDiagnosticRoiFromHighlighted}
                                title="Click the red #9D2026 cluster row above in the 5-view run, then lock its triangle IDs"
                              >
                                {aiHighlightedCluster !== null ? 'Lock Highlighted ROI' : 'Select Cluster First'}
                              </button>
                              <button
                                type="button"
                                className="mini-btn"
                                disabled={!aiDiagRoi || !aiReduction || aiReduceProgress !== null}
                                onClick={() =>
                                  exportDiagnosticSamplesFile(
                                    'aiassist-samples-fiveviews-t10.txt',
                                    'All Five Views @ T10'
                                  )
                                }
                              >
                                Export 5-view .txt
                              </button>
                            </div>
                          </div>
                        </>
                      ) : null}

                      <button
                        type="button"
                        className="mini-btn accent w-full inline-flex items-center justify-center gap-1.5"
                        onClick={handleExportAiPreviewPngs}
                        disabled={aiPreviewBusy || Object.keys(aiPreviewUrls).length === 0}
                      >
                        <Download className="w-3.5 h-3.5" />
                        Export PNG
                      </button>

                      <div className="ai-thumb-strip">
                        {AI_ASSIST_VIEWS.map((viewName) => {
                          const pUrl = aiPreviewUrls[viewName];
                          if (!pUrl) return null;
                          return (
                            <div key={viewName} className="ai-thumb-card">
                              <img
                                src={pUrl}
                                alt={`${viewName} preview`}
                                className="ai-thumb-img"
                              />
                              <span className="ai-thumb-name mono">
                                {viewName} ({aiPreviewMode}
                                {aiPreviewBusy ? '…' : ''})
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </>
                  )}
                </div>

                {/* Live Performance Timings & Error Panel */}
                <div className="ai-section">
                  <div className="setting-label">
                    <span>Frame Timings (16 ms budget)</span>
                    {(perfMetrics.paintMs > 16 ||
                      perfMetrics.uploadMs > 16 ||
                      perfMetrics.renderMs > 16) && (
                      <span className="text-[10px] font-semibold text-rose-400">
                        &gt; 16 ms warning
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-3 gap-1.5 text-[11px] mono" data-testid="perf-timings">
                    <div
                      className={`px-2 py-1 rounded border ${
                        perfMetrics.paintMs > 16
                          ? 'border-rose-500/60 bg-rose-950/40 text-rose-300'
                          : 'border-slate-700/70 bg-slate-900/50 text-slate-300'
                      }`}
                    >
                      Paint: {perfMetrics.paintMs.toFixed(2)} ms
                    </div>
                    <div
                      className={`px-2 py-1 rounded border ${
                        perfMetrics.uploadMs > 16
                          ? 'border-rose-500/60 bg-rose-950/40 text-rose-300'
                          : 'border-slate-700/70 bg-slate-900/50 text-slate-300'
                      }`}
                    >
                      Upload: {perfMetrics.uploadMs.toFixed(2)} ms
                    </div>
                    <div
                      className={`px-2 py-1 rounded border ${
                        perfMetrics.renderMs > 16
                          ? 'border-rose-500/60 bg-rose-950/40 text-rose-300'
                          : 'border-slate-700/70 bg-slate-900/50 text-slate-300'
                      }`}
                    >
                      Render: {perfMetrics.renderMs.toFixed(2)} ms
                    </div>
                  </div>
                </div>

                {runtimeError && (
                  <div
                    role="status"
                    data-testid="panel-runtime-error"
                    className="p-2.5 rounded border border-rose-500/60 bg-rose-950/40 text-rose-200 text-[11px] space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2 font-semibold text-rose-300">
                      <span>Error ({runtimeError.source})</span>
                      <div className="flex items-center gap-1.5">
                        {forceRawFallback && <span className="text-[10px]">Raw fallback active</span>}
                        <button
                          type="button"
                          className="mini-btn"
                          onClick={clearRuntimeError}
                          title="Dismiss error"
                        >
                          Dismiss
                        </button>
                      </div>
                    </div>
                    <div>{runtimeError.message}</div>
                    {runtimeError.stack && (
                      <pre className="text-[10px] leading-tight whitespace-pre-wrap break-all text-rose-300/80 max-h-28 overflow-auto">
                        {runtimeError.stack}
                      </pre>
                    )}
                  </div>
                )}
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

      {colorPickerState && colorPickerState.kind === 'slot' && (
        <ColorPickerPopover
          color={toolheads[colorPickerState.slotId]?.color ?? '#06B6D4'}
          slotCode={toolheads[colorPickerState.slotId]?.code ?? 'T0'}
          anchorRect={colorPickerState.rect}
          onLivePreview={(nextHex) =>
            livePalettePreviewRef.current?.(colorPickerState.slotId, nextHex)
          }
          onChange={(nextHex) => updateSlot(colorPickerState.slotId, { color: nextHex })}
          onClose={() => {
            livePalettePreviewRef.current?.(null);
            setColorPickerState(null);
          }}
        />
      )}

      {colorPickerState && colorPickerState.kind === 'palette' && (() => {
        const palRow = aiPalette.find((p) => p.id === colorPickerState.paletteId);
        if (!palRow) return null;
        return (
          <ColorPickerPopover
            color={normalizePaletteHex(palRow.hex)}
            slotCode={palRow.partName.trim() || 'Colour'}
            anchorRect={colorPickerState.rect}
            onChange={(nextHex) =>
              handleUpdateAiPaletteRow(palRow.id, 'hex', normalizePaletteHex(nextHex))
            }
            onClose={() => setColorPickerState(null)}
          />
        );
      })()}

      {exportOpen && (
        <ExportModal
          isOpen={exportOpen}
          meshData={effectiveExportMesh}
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
