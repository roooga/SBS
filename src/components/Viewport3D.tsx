import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { MeshBVH } from 'three-mesh-bvh';
import { SNAPMAKER_U1 } from '../constants/snapmakerU1';
import {
  analyzeTopology,
  buildViewportGeometry,
  computePerTriangleNormals,
  MeshTopology,
  translateMesh,
  validateTriangleSlotLength,
} from '../core/meshUtils';

const SRGB_TO_LINEAR_LUT: Float32Array = (() => {
  const lut = new Float32Array(256);
  const c = new THREE.Color();
  for (let i = 0; i < 256; i++) {
    c.setRGB(i / 255, 0, 0, THREE.SRGBColorSpace);
    lut[i] = Number.isFinite(c.r) ? Math.max(0, Math.min(1, c.r)) : 0;
  }
  return lut;
})();
import {
  createMultiMaterialShader,
  safeSetHexToThreeColor,
  setShaderLivePreviewColor,
  updateShaderPalette,
} from '../core/multiMaterialShader';
import {
  collectAxisRangeTriangles,
  collectBrushTrianglesBVH,
  collectSmartFillTriangles,
  smartFillByAngle,
} from '../core/paintEngine';
import {
  AiAssistCapturedView,
  AiAssistViewName,
  captureAiAssistViewsOffscreen,
  clearAiAssistIdRenderTarget,
  createAiAssistIdRenderTarget,
} from '../core/aiAssistEngine';
import {
  AiAssistPreviewMode,
  AiAssistTriangleProjectionData,
  renderPerTrianglePreviewViews,
} from '../core/aiAssistImportEngine';
import {
  ActiveTool,
  EditableMeshData,
  RangeAxis,
  RangeDimensionOverlay,
  SlotStrokeDelta,
  SmartFillMode,
  ToolheadId,
  ToolheadSlot,
  ViewportPerfMetrics,
  ViewportRuntimeError,
} from '../types/studio';
import { CameraPreset, ViewCube } from './ViewCube';

interface Viewport3DProps {
  meshData: EditableMeshData;
  secondaryMesh: EditableMeshData | null;
  secondaryOffset: [number, number, number];
  toolheads: ToolheadSlot[];
  activeToolhead: ToolheadId;
  activeTool: ActiveTool;
  brushRadius: number;
  brushAngleFalloff: number;
  precisionEditMode: 'color' | 'erase';
  precisionBrushRadius: number;
  fillMode: SmartFillMode;
  fillAngleThreshold: number;
  fillMatchColor: boolean;
  fillEnclosedHoles?: boolean;
  showBuildPlate: boolean;
  showBuildVolume: boolean;
  showWireframe: boolean;
  showOverhangs: boolean;
  showZContours: boolean;
  cameraFitKey: number;
  selectedModelMask: Uint8Array | null;
  hiddenModelMask: Uint8Array | null;
  pickModelMode: boolean;
  onPickModelAtTriangle: (triangleIndex: number) => void;
  pickRangePoint: {
    axis: RangeAxis;
    bandId: string;
    field: 'min' | 'max';
    partnerPoint?: [number, number, number];
  } | null;
  rangeDimensions: RangeDimensionOverlay[];
  onPickRangePointComplete: (coord: number, point: [number, number, number]) => void;
  onCommitMesh: (next: EditableMeshData, label: string) => void;
  triangleSlotRef?: React.MutableRefObject<Int8Array>;
  triangleManualRef?: React.MutableRefObject<Uint8Array>;
  manualMarksRef?: React.MutableRefObject<Map<number, number>>;
  markTriangles?: (indices: ArrayLike<number>, slot: number) => void;
  unmarkTriangles?: (indices: ArrayLike<number>, fallbackSlots?: Int8Array | Uint8Array | null) => void;
  resetViewportResourcesRef?: React.MutableRefObject<{
    disposeGeometryAndMaterials: () => void;
    recreateAndClearIdTarget: () => void;
  } | null>;
  onCommitSlotStroke: (delta: SlotStrokeDelta, label: string) => void;
  slotRevision?: number;
  forceRawFallback?: boolean;
  onRuntimeError?: (err: ViewportRuntimeError) => void;
  onPerfMetrics?: (metrics: ViewportPerfMetrics) => void;
  enqueueDirtyTrisRef?: React.MutableRefObject<
    ((tris?: Uint32Array | number[] | null) => void) | null
  >;
  pickPlatePointMode: boolean;
  onMoveModelToPlatePoint: (x: number, y: number) => void;
  onHoverInfo: (info: string | null) => void;
  aiAssistCaptureRef?: React.MutableRefObject<
    | ((
        views: AiAssistViewName[],
        modelName: string
      ) => Promise<Partial<Record<AiAssistViewName, AiAssistCapturedView>>>)
    | null
  >;
  aiAssistPreviewRef?: React.MutableRefObject<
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
  >;
  aiViewportColorOverride?: {
    mode: AiAssistPreviewMode;
    projectionData: AiAssistTriangleProjectionData;
    showUnassigned: boolean;
    triToolheads?: Int8Array | Uint8Array | null;
    triCluster?: Int16Array | null;
    highlightedCluster?: number | null;
  } | null;
  projectionFrozen?: boolean;
  projectionFrozenRef?: React.MutableRefObject<boolean>;
  toolheadsRef?: React.MutableRefObject<ToolheadSlot[]>;
  frozenTriColorsRef?: React.MutableRefObject<Uint8Array | null>;
  frozenTriHasColorRef?: React.MutableRefObject<Uint8Array | null>;
  frozenColorRevision?: number;
  pushColoursToMeshRef?: React.MutableRefObject<
    | ((
        dirtyTris?: ArrayLike<number> | null,
        overrides?: {
          toolheads?: ToolheadSlot[];
          projectionFrozen?: boolean;
          frozenColorRevision?: number;
        }
      ) => void)
    | null
  >;
  livePalettePreviewRef?: React.MutableRefObject<
    ((slotIndex: number | null, hex?: string) => void) | null
  >;
  validatePipelineMeshRef?: React.MutableRefObject<
    ((context: string) => { valid: boolean; reason?: string }) | null
  >;
  onPipelineStatusError?: (message: string) => void;
}

function createBuildPlateTexture(): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  // Dark textured PEI sheet background
  ctx.fillStyle = '#151922';
  ctx.fillRect(0, 0, size, size);

  const plateMm = SNAPMAKER_U1.buildVolume.x; // 270
  const pxPerMm = size / plateMm;

  // Minor 10mm grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.11)';
  ctx.lineWidth = 1;
  for (let mm = -135; mm <= 135; mm += 10) {
    const p = (mm + 135) * pxPerMm;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, size);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, p);
    ctx.lineTo(size, p);
    ctx.stroke();
  }

  // Major 50mm grid centered on (0,0)
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.22)';
  ctx.lineWidth = 1.5;
  for (let mm = -100; mm <= 100; mm += 50) {
    const p = (mm + 135) * pxPerMm;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, size);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, p);
    ctx.lineTo(size, p);
    ctx.stroke();
  }

  // Center Origin Crosshair (X = red, Y = emerald)
  const center = size / 2;
  ctx.strokeStyle = 'rgba(244, 63, 94, 0.55)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(center, center);
  ctx.lineTo(size - 20, center);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(16, 185, 129, 0.55)';
  ctx.beginPath();
  ctx.moveTo(center, center);
  ctx.lineTo(center, 20);
  ctx.stroke();

  // Outer perimeter border
  ctx.strokeStyle = 'rgba(6, 182, 212, 0.55)';
  ctx.lineWidth = 4;
  ctx.strokeRect(4, 4, size - 8, size - 8);

  // Snapmaker U1 Silkscreen Markings (bottom/front edge in Three.js texture UV)
  ctx.fillStyle = 'rgba(148, 163, 184, 0.45)';
  ctx.font = 'bold 24px "JetBrains Mono", monospace';
  ctx.textAlign = 'left';
  ctx.fillText('SNAPMAKER U1  |  270 × 270 × 270 mm', 26, size - 26);

  // T0-T3 front dock indicator ticks
  const dockColors = ['#F1F5F9', '#06B6D4', '#F97316', '#64748B'];
  for (let i = 0; i < 4; i++) {
    ctx.fillStyle = dockColors[i];
    ctx.fillRect(28 + i * 54, 18, 40, 6);
    ctx.fillStyle = 'rgba(203, 213, 225, 0.5)';
    ctx.font = '600 13px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`T${i}`, 28 + i * 54, 40);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function disposeGroupChildren(group: THREE.Group): void {
  while (group.children.length > 0) {
    const child = group.children[group.children.length - 1];
    group.remove(child);
    const anyChild = child as unknown as {
      geometry?: THREE.BufferGeometry;
      material?: THREE.Material | THREE.Material[];
    };
    if (anyChild.geometry) anyChild.geometry.dispose();
    const mats = Array.isArray(anyChild.material)
      ? anyChild.material
      : anyChild.material
        ? [anyChild.material]
        : [];
    for (const mat of mats) {
      const mAny = mat as unknown as { map?: THREE.Texture | null };
      if (mAny.map) mAny.map.dispose();
      mat.dispose();
    }
  }
}

function createDimensionLabelSprite(text: string, accentHex: string): THREE.Sprite {
  const w = 320;
  const h = 68;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = 'rgba(11, 16, 26, 0.92)';
  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 3;
  const r = 14;
  ctx.beginPath();
  ctx.moveTo(r + 2, 4);
  ctx.lineTo(w - r - 2, 4);
  ctx.quadraticCurveTo(w - 2, 4, w - 2, r + 4);
  ctx.lineTo(w - 2, h - r - 4);
  ctx.quadraticCurveTo(w - 2, h - 4, w - r - 2, h - 4);
  ctx.lineTo(r + 2, h - 4);
  ctx.quadraticCurveTo(2, h - 4, 2, h - r - 4);
  ctx.lineTo(2, r + 4);
  ctx.quadraticCurveTo(2, 4, r + 2, 4);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#F8FAFC';
  ctx.font = 'bold 23px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, w / 2, h / 2 + 1);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    depthTest: false,
    depthWrite: false,
    transparent: true,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(30, 6.4, 1);
  sprite.renderOrder = 25;
  return sprite;
}

function addCadAxisDimension(
  group: THREE.Group,
  dim: {
    axis: RangeAxis;
    p1: [number, number, number];
    p2: [number, number, number];
    min: number;
    max: number;
    colorHex: string;
  },
  modelCenter: THREE.Vector3
): void {
  const { axis, p1, p2, min, max, colorHex } = dim;
  const v1 = new THREE.Vector3(p1[0], p1[1], p1[2]);
  const v2 = new THREE.Vector3(p2[0], p2[1], p2[2]);
  const mid = new THREE.Vector3().addVectors(v1, v2).multiplyScalar(0.5);

  const d1 = new THREE.Vector3();
  const d2 = new THREE.Vector3();
  const extDir = new THREE.Vector3();
  const axisVec = new THREE.Vector3(
    axis === 'x' ? 1 : 0,
    axis === 'y' ? 1 : 0,
    axis === 'z' ? 1 : 0
  );

  if (axis === 'z') {
    extDir.set(mid.x - modelCenter.x, mid.y - modelCenter.y, 0);
    if (extDir.lengthSq() < 0.25) extDir.set(0.75, -0.66, 0);
    extDir.normalize();
    const projDiff = Math.abs((v1.x - v2.x) * extDir.x + (v1.y - v2.y) * extDir.y);
    const shift = Math.max(14, projDiff * 0.55 + 11);
    const ax = mid.x + extDir.x * shift;
    const ay = mid.y + extDir.y * shift;
    d1.set(ax, ay, v1.z);
    d2.set(ax, ay, v2.z);
  } else if (axis === 'x') {
    extDir.set(0, mid.y - modelCenter.y, mid.z - modelCenter.z);
    if (extDir.lengthSq() < 0.25) extDir.set(0, -0.55, 0.835);
    extDir.normalize();
    const projDiff = Math.abs((v1.y - v2.y) * extDir.y + (v1.z - v2.z) * extDir.z);
    const shift = Math.max(14, projDiff * 0.55 + 11);
    const ay = mid.y + extDir.y * shift;
    const az = mid.z + extDir.z * shift;
    d1.set(v1.x, ay, az);
    d2.set(v2.x, ay, az);
  } else {
    extDir.set(mid.x - modelCenter.x, 0, mid.z - modelCenter.z);
    if (extDir.lengthSq() < 0.25) extDir.set(0.55, 0, 0.835);
    extDir.normalize();
    const projDiff = Math.abs((v1.x - v2.x) * extDir.x + (v1.z - v2.z) * extDir.z);
    const shift = Math.max(14, projDiff * 0.55 + 11);
    const ax = mid.x + extDir.x * shift;
    const az = mid.z + extDir.z * shift;
    d1.set(ax, v1.y, az);
    d2.set(ax, v2.y, az);
  }

  const color = new THREE.Color(colorHex);
  const segPts: number[] = [];
  const pushSeg = (a: THREE.Vector3, b: THREE.Vector3) => {
    segPts.push(a.x, a.y, a.z, b.x, b.y, b.z);
  };

  const over1 = d1.clone().addScaledVector(extDir, 2.2);
  const over2 = d2.clone().addScaledVector(extDir, 2.2);
  pushSeg(v1, over1);
  pushSeg(v2, over2);
  pushSeg(d1, d2);

  const dimDir = new THREE.Vector3().subVectors(d2, d1);
  const spanLen = dimDir.length();
  if (spanLen > 0.2) {
    dimDir.divideScalar(spanLen);
  } else {
    dimDir.copy(axisVec);
  }
  const arrowLen = Math.min(3.2, Math.max(1.4, spanLen * 0.25));
  const wing = arrowLen * 0.45;
  const a1Back = d1.clone().addScaledVector(dimDir, arrowLen);
  pushSeg(d1, a1Back.clone().addScaledVector(extDir, wing));
  pushSeg(d1, a1Back.clone().addScaledVector(extDir, -wing));

  const a2Back = d2.clone().addScaledVector(dimDir, -arrowLen);
  pushSeg(d2, a2Back.clone().addScaledVector(extDir, wing));
  pushSeg(d2, a2Back.clone().addScaledVector(extDir, -wing));

  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(segPts, 3));
  const lineMat = new THREE.LineBasicMaterial({
    color,
    depthTest: false,
    depthWrite: false,
    transparent: true,
    opacity: 0.96,
  });
  const lines = new THREE.LineSegments(lineGeo, lineMat);
  lines.renderOrder = 22;
  group.add(lines);

  const ptGeo = new THREE.SphereGeometry(0.95, 12, 10);
  const ptMat = new THREE.MeshBasicMaterial({
    color,
    depthTest: false,
    depthWrite: false,
  });
  const m1 = new THREE.Mesh(ptGeo, ptMat);
  m1.position.copy(v1);
  m1.renderOrder = 23;
  const m2 = new THREE.Mesh(ptGeo.clone(), ptMat.clone());
  m2.position.copy(v2);
  m2.renderOrder = 23;
  group.add(m1, m2);

  const span = Math.abs(max - min);
  const labelText = `${axis.toUpperCase()}: ${min.toFixed(1)}–${max.toFixed(1)} (${span.toFixed(1)}mm)`;
  const sprite = createDimensionLabelSprite(labelText, colorHex);
  sprite.position
    .copy(d1)
    .add(d2)
    .multiplyScalar(0.5)
    .addScaledVector(extDir, 4.5);
  group.add(sprite);
}

export const Viewport3D: React.FC<Viewport3DProps> = (props) => {
  const {
    meshData,
    secondaryMesh,
    secondaryOffset,
    toolheads,
    activeToolhead,
    activeTool,
    brushRadius,
    brushAngleFalloff,
    precisionEditMode,
    precisionBrushRadius,
    fillMode,
    fillAngleThreshold,
    fillMatchColor,
    fillEnclosedHoles = false,
    showBuildPlate,
    showBuildVolume,
    showWireframe,
    showOverhangs,
    showZContours,
    cameraFitKey,
    selectedModelMask,
    hiddenModelMask,
    pickModelMode,
    onPickModelAtTriangle,
    pickRangePoint,
    rangeDimensions,
    onPickRangePointComplete,
    onCommitMesh,
    slotRevision,
    forceRawFallback,
    enqueueDirtyTrisRef,
    pickPlatePointMode,
    onMoveModelToPlatePoint,
    onHoverInfo,
    aiAssistCaptureRef,
    aiAssistPreviewRef,
    aiViewportColorOverride,
    projectionFrozen,
    projectionFrozenRef,
    toolheadsRef,
    frozenTriColorsRef,
    frozenTriHasColorRef,
    frozenColorRevision,
    pushColoursToMeshRef,
    livePalettePreviewRef,
    validatePipelineMeshRef,
  } = props;

  const containerRef = useRef<HTMLDivElement>(null);
  const [camQuat, setCamQuat] = useState(() => new THREE.Quaternion());

  // Default refs so child handlers/render loop never read `.current` off an undefined prop ref
  const defaultTriangleSlotRef = useRef<Int8Array>(new Int8Array(0));
  const defaultTriangleManualRef = useRef<Uint8Array>(new Uint8Array(0));
  const defaultManualMarksRef = useRef<Map<number, number>>(new Map());
  const defaultFrozenColorsRef = useRef<Uint8Array | null>(null);
  const defaultFrozenHasRef = useRef<Uint8Array | null>(null);
  const defaultProjectionFrozenRef = useRef<boolean>(false);
  const defaultToolheadsRef = useRef<ToolheadSlot[]>(props.toolheads);
  defaultToolheadsRef.current = props.toolheads;
  const noopMarkTriangles = (_indices: ArrayLike<number>, _slot?: number | Int8Array | Uint8Array | null) => {};

  const resolvedProps = {
    ...props,
    triangleSlotRef: props.triangleSlotRef ?? defaultTriangleSlotRef,
    triangleManualRef: props.triangleManualRef ?? defaultTriangleManualRef,
    manualMarksRef: props.manualMarksRef ?? defaultManualMarksRef,
    frozenTriColorsRef: props.frozenTriColorsRef ?? defaultFrozenColorsRef,
    frozenTriHasColorRef: props.frozenTriHasColorRef ?? defaultFrozenHasRef,
    projectionFrozenRef: projectionFrozenRef ?? defaultProjectionFrozenRef,
    toolheadsRef: toolheadsRef ?? defaultToolheadsRef,
    markTriangles: props.markTriangles ?? noopMarkTriangles,
    unmarkTriangles: props.unmarkTriangles ?? noopMarkTriangles,
  };

  // Mutable refs for Three.js scene objects & latest props in event handlers
  const propsRef = useRef(resolvedProps);
  propsRef.current = resolvedProps;

  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const idRenderTargetRef = useRef<THREE.WebGLRenderTarget | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const mainMeshRef = useRef<THREE.Mesh | null>(null);
  const wireframeRef = useRef<THREE.LineSegments | null>(null);
  const secondaryMeshRef = useRef<THREE.Mesh | null>(null);
  const buildPlateGroupRef = useRef<THREE.Group | null>(null);
  const volumeCageRef = useRef<THREE.LineSegments | null>(null);
  const shaderMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const platePlaneMeshRef = useRef<THREE.Mesh | null>(null);

  // Cached geometry analysis for active meshData
  const prevPositionsRef = useRef<Float32Array | null>(null);
  const bvhRef = useRef<MeshBVH | null>(null);
  const faceNormalsRef = useRef<Float32Array>(new Float32Array(0));
  const topologyRef = useRef<MeshTopology | null>(null);

  // Active sparse stroke tracker (no full array copy or setState per pointer event)
  const activeStrokeRef = useRef<{
    tool: ActiveTool;
    changedMap: Map<number, { prevSlot: number; prevManual: number }>;
  } | null>(null);
  const isPaintingStrokeRef = useRef(false);
  const lastPreviewFaceRef = useRef<string>('');
  const lastPreviewCountRef = useRef<number>(0);
  const smartFillFuncsRef = useRef({ collectSmartFillTriangles, smartFillByAngle });

  // Persistent GPU colour & highlight attributes + RAF batch-upload state
  const customColorAttrRef = useRef<THREE.BufferAttribute | null>(null);
  const hlAttrRef = useRef<THREE.BufferAttribute | null>(null);
  const uploadDirtyRef = useRef(false);
  const fullUploadNeededRef = useRef(true);
  const dirtyTrisRef = useRef<number[]>([]);
  const localPushColoursRef = useRef<
    (
      dirtyTris?: ArrayLike<number> | null,
      overrides?: {
        toolheads?: ToolheadSlot[];
        projectionFrozen?: boolean;
        frozenColorRevision?: number;
      }
    ) => void
  >(() => {});
  const invalidateRef = useRef<() => void>(() => {});
  const lastSyncedToolheadsRef = useRef<ToolheadSlot[] | null>(null);
  const lastSyncedDepsSnapshotRef = useRef<{
    activeTool: Viewport3DProps['activeTool'];
    aiViewportColorOverride: Viewport3DProps['aiViewportColorOverride'];
    meshData: EditableMeshData;
    forceRawFallback: boolean | undefined;
    projectionFrozen: boolean | undefined;
    frozenColorRevision: number | undefined;
  } | null>(null);

  // One-shot error loggers for paint / attribute upload / WebGL render / slot mismatch (never kill render loop)
  const paintFailedRef = useRef(false);
  const uploadErrorLoggedRef = useRef(false);
  const renderErrorLoggedRef = useRef(false);
  const animateErrorLoggedRef = useRef(false);
  const rafFrameCountRef = useRef(0);
  const invalidateRenderCountRef = useRef(0);
  const contextLostRef = useRef(false);
  const slotMismatchSigRef = useRef<string>('');
  const perfMetricsRef = useRef<ViewportPerfMetrics>({ paintMs: 0, uploadMs: 0, renderMs: 0 });
  const lastPerfEmitTimeRef = useRef(0);
  smartFillFuncsRef.current = { collectSmartFillTriangles, smartFillByAngle };

  // Interactive 3D range-point pick state + live CAD axis dimension preview
  const rangeHoverPointRef = useRef<[number, number, number] | null>(null);
  const rangeDimsGroupRef = useRef<THREE.Group | null>(null);
  const modelCenterRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 0, 20));
  const syncRangeDimsRef = useRef<() => void>(() => {});
  const wireMeshRef = wireframeRef;

  // Interactive 3D XY-plate drag state for Transform tool
  const moveDragRef = useRef<{
    basePositions: Float32Array;
    startX: number;
    startY: number;
    planeZ: number;
    accumDx: number;
    accumDy: number;
    allowedMask: Uint8Array | null;
  } | null>(null);

  // Initialize Three.js Scene (Z-Up)
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0c0f14');
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(
      45,
      container.clientWidth / Math.max(1, container.clientHeight),
      0.5,
      3000
    );
    camera.up.set(0, 0, 1); // Native Z-up!
    camera.position.set(145, -165, 130);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    rendererRef.current = renderer;
    idRenderTargetRef.current = createAiAssistIdRenderTarget();
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0, 20);
    controls.maxDistance = 900;
    controls.minDistance = 12;
    controls.update();
    controlsRef.current = controls;

    // Build Plate Group (270x270mm)
    const plateGroup = new THREE.Group();
    const plateTex = createBuildPlateTexture();
    const plateGeo = new THREE.PlaneGeometry(
      SNAPMAKER_U1.buildVolume.x,
      SNAPMAKER_U1.buildVolume.y
    );
    const plateMat = new THREE.MeshBasicMaterial({
      map: plateTex,
      side: THREE.DoubleSide,
    });
    const plateMesh = new THREE.Mesh(plateGeo, plateMat);
    plateMesh.position.set(0, 0, -0.05);
    plateGroup.add(plateMesh);
    platePlaneMeshRef.current = plateMesh;

    // Outer ambient studio grid beyond plate
    const outerGrid = new THREE.GridHelper(600, 30, 0x1e293b, 0x111827);
    outerGrid.rotation.x = Math.PI / 2; // rotate from XZ to XY plane (Z-up)
    outerGrid.position.z = -0.15;
    plateGroup.add(outerGrid);

    scene.add(plateGroup);
    buildPlateGroupRef.current = plateGroup;

    // Build Volume Cage (270 x 270 x 270 mm)
    const boxGeo = new THREE.BoxGeometry(
      SNAPMAKER_U1.buildVolume.x,
      SNAPMAKER_U1.buildVolume.y,
      SNAPMAKER_U1.buildVolume.z
    );
    const edgesGeo = new THREE.EdgesGeometry(boxGeo);
    const cageMat = new THREE.LineBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.25,
    });
    const cage = new THREE.LineSegments(edgesGeo, cageMat);
    cage.position.set(0, 0, SNAPMAKER_U1.buildVolume.z / 2);
    scene.add(cage);
    volumeCageRef.current = cage;
    boxGeo.dispose();

    // Main Editable Mesh
    const shaderMat = createMultiMaterialShader(propsRef.current.toolheads);
    shaderMatRef.current = shaderMat;
    const mainMesh = new THREE.Mesh(new THREE.BufferGeometry(), shaderMat);
    mainMesh.frustumCulled = false;
    scene.add(mainMesh);
    mainMeshRef.current = mainMesh;

    // Wireframe Overlay
    const wireMat = new THREE.LineBasicMaterial({
      color: 0x0f172a,
      transparent: true,
      opacity: 0.35,
    });
    const wireSegments = new THREE.LineSegments(new THREE.BufferGeometry(), wireMat);
    wireSegments.visible = false;
    scene.add(wireSegments);
    wireframeRef.current = wireSegments;

    // CAD Dimension Overlay Group for Range Paint picking
    const rangeDimsGroup = new THREE.Group();
    scene.add(rangeDimsGroup);
    rangeDimsGroupRef.current = rangeDimsGroup;

    const refreshRangeDimensionsOverlay = () => {
      const grp = rangeDimsGroupRef.current;
      if (!grp) return;
      disposeGroupChildren(grp);
      const p = propsRef.current;
      const center = modelCenterRef.current;

      const drawSinglePointDot = (pt: [number, number, number], colorHex: string) => {
        const dotGeo = new THREE.SphereGeometry(1.0, 12, 10);
        const dotMat = new THREE.MeshBasicMaterial({
          color: colorHex,
          depthTest: false,
          depthWrite: false,
        });
        const dot = new THREE.Mesh(dotGeo, dotMat);
        dot.position.set(pt[0], pt[1], pt[2]);
        dot.renderOrder = 24;
        grp.add(dot);
      };

      for (let i = 0; i < p.rangeDimensions.length; i++) {
        const d = p.rangeDimensions[i];
        const col = p.toolheads[d.toolhead]?.color ?? '#22d3ee';
        if (d.p1 && d.p2) {
          addCadAxisDimension(
            grp,
            {
              axis: d.axis,
              p1: d.p1,
              p2: d.p2,
              min: d.min,
              max: d.max,
              colorHex: col,
            },
            center
          );
        } else if (d.p1 || d.p2) {
          drawSinglePointDot((d.p1 ?? d.p2)!, col);
        }
      }

      if (p.pickRangePoint !== null && !p.pickModelMode) {
        const hover = rangeHoverPointRef.current;
        const partner = p.pickRangePoint.partnerPoint;
        const activeCol = p.toolheads[p.activeToolhead]?.color ?? '#22d3ee';
        if (partner && hover) {
          const axIdx = p.pickRangePoint.axis === 'x' ? 0 : p.pickRangePoint.axis === 'y' ? 1 : 2;
          const lo = Math.min(partner[axIdx], hover[axIdx]);
          const hi = Math.max(partner[axIdx], hover[axIdx]);
          addCadAxisDimension(
            grp,
            {
              axis: p.pickRangePoint.axis,
              p1: partner,
              p2: hover,
              min: lo,
              max: hi,
              colorHex: activeCol,
            },
            center
          );
        } else if (hover) {
          drawSinglePointDot(hover, activeCol);
        }
      }
    };
    syncRangeDimsRef.current = refreshRangeDimensionsOverlay;

    // Secondary Boolean Preview Mesh
    const secMat = new THREE.MeshStandardMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.42,
      roughness: 0.4,
      metalness: 0.1,
      wireframe: false,
      side: THREE.DoubleSide,
    });
    const secLight = new THREE.DirectionalLight(0xffffff, 1.2);
    secLight.position.set(80, -100, 180);
    scene.add(secLight);
    scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const secMesh = new THREE.Mesh(new THREE.BufferGeometry(), secMat);
    secMesh.visible = false;
    scene.add(secMesh);
    secondaryMeshRef.current = secMesh;

    // Raycaster helpers
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    const updatePointer = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
    };

    const raycastModelBVH = (): THREE.Intersection | null => {
      const bvh = bvhRef.current;
      if (!bvh) return null;
      const hidden = propsRef.current.hiddenModelMask;
      const hit = bvh.raycastFirst(raycaster.ray, THREE.DoubleSide);
      if (!hit) return null;
      if (!hidden || hit.faceIndex == null || hidden[hit.faceIndex] === 0) {
        return hit;
      }
      const allHits = bvh.raycast(raycaster.ray, THREE.DoubleSide);
      allHits.sort((a, b) => a.distance - b.distance);
      for (let i = 0; i < allHits.length; i++) {
        const h = allHits[i];
        if (h.faceIndex == null || hidden[h.faceIndex] === 0) return h;
      }
      return null;
    };

    const reportPathError = (
      source: ViewportRuntimeError['source'],
      err: unknown
    ) => {
      const e = err instanceof Error ? err : new Error(String(err));
      console.error(`[Viewport3D:${source}]`, e);
      propsRef.current.onRuntimeError?.({
        source,
        message: e.message || String(err),
        stack: e.stack,
      });
    };

    const buildSlotStrokeDelta = (
      changedMap: Map<
        number,
        {
          prevSlot: number;
          prevManual: number;
          prevR?: number;
          prevG?: number;
          prevB?: number;
          prevHas?: number;
        }
      >
    ): SlotStrokeDelta => {
      const p = propsRef?.current;
      const slots = p?.triangleSlotRef?.current ?? defaultTriangleSlotRef.current;
      const manualMarks = p?.manualMarksRef?.current ?? defaultManualMarksRef.current;
      const isFrozen = Boolean(p?.projectionFrozenRef?.current ?? p?.projectionFrozen);
      const frozenColors = isFrozen ? p?.frozenTriColorsRef?.current ?? null : null;
      const frozenHas = isFrozen ? p?.frozenTriHasColorRef?.current ?? null : null;
      const n = changedMap.size;
      const triIndices = new Uint32Array(n);
      const prevSlots = new Int8Array(n);
      const nextSlots = new Int8Array(n);
      const prevManual = new Uint8Array(n);
      const nextManual = new Uint8Array(n);
      const hasFrozen = Boolean(frozenColors && frozenHas);
      const prevFrozenRgb = hasFrozen ? new Uint8Array(n * 3) : undefined;
      const nextFrozenRgb = hasFrozen ? new Uint8Array(n * 3) : undefined;
      const prevFrozenHas = hasFrozen ? new Uint8Array(n) : undefined;
      const nextFrozenHas = hasFrozen ? new Uint8Array(n) : undefined;
      let idx = 0;
      changedMap.forEach((entry, triIdx) => {
        triIndices[idx] = triIdx;
        prevSlots[idx] = entry.prevSlot;
        nextSlots[idx] = triIdx < slots.length ? slots[triIdx] : -1;
        prevManual[idx] = entry.prevManual;
        nextManual[idx] = manualMarks.has(triIdx) ? manualMarks.get(triIdx)! : 255;
        if (hasFrozen && prevFrozenRgb && nextFrozenRgb && prevFrozenHas && nextFrozenHas) {
          const ro = idx * 3;
          prevFrozenRgb[ro] = entry.prevR ?? 0;
          prevFrozenRgb[ro + 1] = entry.prevG ?? 0;
          prevFrozenRgb[ro + 2] = entry.prevB ?? 0;
          prevFrozenHas[idx] = entry.prevHas ?? 0;
          if (triIdx * 3 + 2 < frozenColors!.length && triIdx < frozenHas!.length) {
            nextFrozenRgb[ro] = frozenColors![triIdx * 3];
            nextFrozenRgb[ro + 1] = frozenColors![triIdx * 3 + 1];
            nextFrozenRgb[ro + 2] = frozenColors![triIdx * 3 + 2];
            nextFrozenHas[idx] = frozenHas![triIdx];
          }
        }
        idx++;
      });
      return {
        triIndices,
        prevSlots,
        nextSlots,
        prevManual,
        nextManual,
        prevFrozenRgb,
        nextFrozenRgb,
        prevFrozenHas,
        nextFrozenHas,
      };
    };

    const recordAndMutateTriangles = (
      triIndices: ArrayLike<number>,
      targetSlot: ToolheadId,
      targetManual: 0 | 1,
      eraseToOriginal: boolean,
      allowedMask: Uint8Array | null,
      changedMap: Map<
        number,
        {
          prevSlot: number;
          prevManual: number;
          prevR?: number;
          prevG?: number;
          prevB?: number;
          prevHas?: number;
        }
      > | null
    ) => {
      const p = propsRef?.current;
      if (!p || !p.meshData || !p.meshData.positions) return;
      const triCount = Math.floor(p.meshData.positions.length / 9);
      const slots = p.triangleSlotRef?.current;
      const manualMarks = p.manualMarksRef?.current ?? defaultManualMarksRef.current;
      const isFrozen = Boolean(p.projectionFrozenRef?.current ?? p.projectionFrozen);
      const frozenColors = isFrozen ? p.frozenTriColorsRef?.current ?? null : null;
      const frozenHas = isFrozen ? p.frozenTriHasColorRef?.current ?? null : null;
      if (!slots || slots.length !== triCount) {
        return;
      }
      const orig = p.meshData.originalToolheads;
      const filtered: number[] = [];
      for (let i = 0; i < triIndices.length; i++) {
        const t = triIndices[i];
        if (t < 0 || t >= triCount) continue;
        if (allowedMask && allowedMask[t] === 0) continue;
        const resolvedSlot = eraseToOriginal
          ? orig && t < orig.length
            ? orig[t]
            : 0
          : targetSlot;
        const prevSlot = slots[t];
        const prevMark = manualMarks.has(t) ? manualMarks.get(t)! : 255;
        const nextMark = eraseToOriginal ? 255 : resolvedSlot;
        if (
          prevSlot !== resolvedSlot ||
          prevMark !== nextMark ||
          (targetManual === 1 && prevMark === 255) ||
          Boolean(frozenColors && frozenHas)
        ) {
          if (changedMap && !changedMap.has(t)) {
            changedMap.set(t, {
              prevSlot,
              prevManual: prevMark,
              prevR: frozenColors && t * 3 + 2 < frozenColors.length ? frozenColors[t * 3] : 0,
              prevG: frozenColors && t * 3 + 2 < frozenColors.length ? frozenColors[t * 3 + 1] : 0,
              prevB: frozenColors && t * 3 + 2 < frozenColors.length ? frozenColors[t * 3 + 2] : 0,
              prevHas: frozenHas && t < frozenHas.length ? frozenHas[t] : 0,
            });
          }
          filtered.push(t);
        }
      }
      if (filtered.length > 0) {
        if (eraseToOriginal) {
          p.unmarkTriangles(filtered);
        } else {
          p.markTriangles(filtered, targetSlot);
        }
      }
    };

    const applyBrushStrokeAtHit = (hit: THREE.Intersection) => {
      if (paintFailedRef.current) return;
      const tStart = performance.now();
      try {
        const p = propsRef?.current;
        if (!p || !p.meshData || !p.meshData.positions) return;
        const triCount = Math.floor(p.meshData.positions.length / 9);
        const slots = p.triangleSlotRef?.current;
        if (!slots || slots.length !== triCount) {
          return;
        }
        const faceNormals = faceNormalsRef.current;

        if (p.activeTool === 'triangle' && hit.faceIndex != null) {
          let targets: number[];
          if (p.precisionBrushRadius > 0.01 && hit.face) {
            targets = collectBrushTrianglesBVH(
              p.meshData,
              bvhRef.current,
              faceNormals,
              hit.point,
              hit.face.normal,
              p.precisionBrushRadius,
              145,
              p.selectedModelMask
            );
            if (
              !targets.includes(hit.faceIndex) &&
              (!p.selectedModelMask || p.selectedModelMask[hit.faceIndex] !== 0)
            ) {
              targets.push(hit.faceIndex);
            }
          } else {
            targets =
              !p.selectedModelMask || p.selectedModelMask[hit.faceIndex] !== 0
                ? [hit.faceIndex]
                : [];
          }
          const isErase = p.precisionEditMode === 'erase';
          recordAndMutateTriangles(
            targets,
            p.activeToolhead,
            isErase ? 0 : 1,
            isErase,
            p.selectedModelMask,
            activeStrokeRef.current?.changedMap ?? null
          );
        } else if (p.activeTool === 'brush' && hit.face) {
          const selected = collectBrushTrianglesBVH(
            p.meshData,
            bvhRef.current,
            faceNormals,
            hit.point,
            hit.face.normal,
            p.brushRadius,
            p.brushAngleFalloff,
            p.selectedModelMask
          );
          recordAndMutateTriangles(
            selected,
            p.activeToolhead,
            1,
            false,
            p.selectedModelMask,
            activeStrokeRef.current?.changedMap ?? null
          );
        }
        perfMetricsRef.current.paintMs = performance.now() - tStart;
      } catch (err) {
        paintFailedRef.current = true;
        activeStrokeRef.current = null;
        isPaintingStrokeRef.current = false;
        reportPathError('paint', err);
      }
    };

    const onPointerDown = (e: PointerEvent) => {
      const p = propsRef.current;

      if (p.pickModelMode && e.button === 0 && !e.altKey) {
        updatePointer(e);
        const hit = raycastModelBVH();
        if (hit && hit.faceIndex != null) {
          p.onPickModelAtTriangle(hit.faceIndex);
          controls.enabled = true;
          return;
        }
        controls.enabled = true;
        return;
      }

      if (p.pickRangePoint !== null && e.button === 0 && !e.altKey) {
        updatePointer(e);
        const hit = raycastModelBVH();
        if (
          !hit ||
          hit.faceIndex == null ||
          (p.selectedModelMask && p.selectedModelMask[hit.faceIndex] === 0)
        ) {
          controls.enabled = true;
          return;
        }
        const pt: [number, number, number] = [hit.point.x, hit.point.y, hit.point.z];
        const axIdx = p.pickRangePoint.axis === 'x' ? 0 : p.pickRangePoint.axis === 'y' ? 1 : 2;
        const coord = pt[axIdx];
        rangeHoverPointRef.current = null;
        controls.enabled = true;
        p.onPickRangePointComplete(coord, pt);
        syncRangeDimsRef.current();
        return;
      }

      if (p.activeTool === 'transform' && p.pickPlatePointMode && e.button === 0 && !e.altKey) {
        updatePointer(e);
        const platePlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
        const targetPt = new THREE.Vector3();
        if (raycaster.ray.intersectPlane(platePlane, targetPt)) {
          controls.enabled = true;
          p.onMoveModelToPlatePoint(targetPt.x, targetPt.y);
          return;
        }
        controls.enabled = true;
        return;
      }

      // Right/middle click, Alt+Left, or non-stroke tools (orbit, height, texture) always orbit
      if (
        e.button !== 0 ||
        e.altKey ||
        p.activeTool === 'orbit' ||
        p.activeTool === 'height' ||
        p.activeTool === 'texture' ||
        p.activeTool === 'ai-assist'
      ) {
        controls.enabled = true;
        return;
      }

      updatePointer(e);
      const hit = raycastModelBVH();

      if (!hit) {
        // Clicked empty space -> allow seamless orbiting
        controls.enabled = true;
        return;
      }

      controls.enabled = false;

      if (p.activeTool === 'transform') {
        if (
          hit.faceIndex == null ||
          (p.selectedModelMask && p.selectedModelMask[hit.faceIndex] === 0)
        ) {
          controls.enabled = true;
          return;
        }
        const dragPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -hit.point.z);
        const planeHit = new THREE.Vector3();
        const ok = raycaster.ray.intersectPlane(dragPlane, planeHit);
        moveDragRef.current = {
          basePositions: new Float32Array(p.meshData.positions),
          startX: ok ? planeHit.x : hit.point.x,
          startY: ok ? planeHit.y : hit.point.y,
          planeZ: hit.point.z,
          accumDx: 0,
          accumDy: 0,
          allowedMask: p.selectedModelMask,
        };
        return;
      }

      if (p.activeTool === 'brush' || p.activeTool === 'triangle') {
        isPaintingStrokeRef.current = true;
        activeStrokeRef.current = {
          tool: p.activeTool,
          changedMap: new Map(),
        };
        applyBrushStrokeAtHit(hit);
      } else if (p.activeTool === 'fill' && hit.faceIndex != null && !paintFailedRef.current) {
        if (p.selectedModelMask && p.selectedModelMask[hit.faceIndex] === 0) {
          return;
        }
        const tFill0 = performance.now();
        try {
          if (!topologyRef.current && p.meshData.positions.length >= 9) {
            topologyRef.current = analyzeTopology(p.meshData.positions);
          }
          if (topologyRef.current) {
            const slots = p.triangleSlotRef?.current;
            const triCount = Math.floor(p.meshData.positions.length / 9);
            if (!slots || slots.length !== triCount) return;
            const effFaces = new Uint8Array(triCount);
            for (let t = 0; t < triCount; t++) {
              const s = slots[t];
              effFaces[t] = s >= 0 && s <= 3 ? s : p.meshData.faceToolheads[t] ?? 0;
            }
            const meshView: EditableMeshData = {
              ...p.meshData,
              faceToolheads: effFaces,
            };
            const region = smartFillFuncsRef.current.collectSmartFillTriangles(
              meshView,
              topologyRef.current,
              faceNormalsRef.current,
              hit.faceIndex,
              p.fillAngleThreshold,
              p.fillMatchColor,
              p.fillMode,
              82,
              bvhRef.current,
              null,
              null,
              p.selectedModelMask,
              Boolean(p.fillEnclosedHoles)
            );
            const changedMap = new Map<number, { prevSlot: number; prevManual: number }>();
            recordAndMutateTriangles(
              region,
              p.activeToolhead,
              1,
              false,
              p.selectedModelMask,
              changedMap
            );
            perfMetricsRef.current.paintMs = performance.now() - tFill0;
            if (changedMap.size > 0) {
              const label =
                p.fillMode === 'part'
                  ? `Smart Fill Part (${region.length} faces)`
                  : `Smart Fill (${region.length} faces)`;
              p.onCommitSlotStroke(buildSlotStrokeDelta(changedMap), label);
            }
          }
        } catch (err) {
          paintFailedRef.current = true;
          reportPathError('paint', err);
        }
      }
    };

    const setPreviewTriangles = (triIndices: ArrayLike<number> | null) => {
      lastPreviewCountRef.current = triIndices ? triIndices.length : 0;
      if (!mainMeshRef || !mainMeshRef.current) return;
      const mesh = mainMeshRef.current;
      if (!mesh.geometry || !mesh.geometry.attributes) return;
      const attr = mesh.geometry.getAttribute('aPreview') as THREE.BufferAttribute | undefined;
      if (!attr || !attr.array) return;
      const arr = attr.array as Float32Array;
      arr.fill(0);
      if (triIndices && triIndices.length > 0) {
        const triCount = Math.floor(arr.length / 3);
        for (let i = 0; i < triIndices.length; i++) {
          const t = triIndices[i];
          if (t >= 0 && t < triCount) {
            arr[t * 3] = 1;
            arr[t * 3 + 1] = 1;
            arr[t * 3 + 2] = 1;
          }
        }
      }
      attr.needsUpdate = true;
    };

    const onPointerMove = (e: PointerEvent) => {
      const p = propsRef.current;
      updatePointer(e);
      const hit = raycastModelBVH();

      if (p.pickRangePoint !== null && !p.pickModelMode) {
        const { axis, field, partnerPoint } = p.pickRangePoint;
        const hitAllowed =
          hit &&
          hit.faceIndex != null &&
          (!p.selectedModelMask || p.selectedModelMask[hit.faceIndex] !== 0);
        if (hitAllowed && hit) {
          const pt: [number, number, number] = [hit.point.x, hit.point.y, hit.point.z];
          rangeHoverPointRef.current = pt;
          const axIdx = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
          const coord = pt[axIdx];
          const axisUpper = axis.toUpperCase();
          if (partnerPoint) {
            const lo = Math.min(partnerPoint[axIdx], coord);
            const hi = Math.max(partnerPoint[axIdx], coord);
            const preview = collectAxisRangeTriangles(
              p.meshData,
              axis,
              lo,
              hi,
              p.selectedModelMask
            );
            setPreviewTriangles(preview);
            p.onHoverInfo(
              `Pick ${field === 'min' ? 'Start' : 'End'} (${axisUpper}): ${coord.toFixed(1)} mm (${lo.toFixed(1)}..${hi.toFixed(1)}) • Click on model`
            );
          } else {
            const preview = collectAxisRangeTriangles(
              p.meshData,
              axis,
              coord - 0.6,
              coord + 0.6,
              p.selectedModelMask
            );
            setPreviewTriangles(preview.length > 0 ? preview : [hit.faceIndex!]);
            p.onHoverInfo(
              `Pick ${field === 'min' ? 'Start' : 'End'} (${axisUpper}): ${coord.toFixed(1)} mm • Click point on model`
            );
          }
          syncRangeDimsRef.current();
        } else {
          rangeHoverPointRef.current = null;
          setPreviewTriangles(null);
          syncRangeDimsRef.current();
          p.onHoverInfo(
            `Pick ${field === 'min' ? 'Start' : 'End'} (${axis.toUpperCase()}): Click a point on the model`
          );
        }
        if (shaderMatRef.current) {
          shaderMatRef.current.uniforms.uBrushActive.value = 0;
        }
        return;
      }

      if (moveDragRef.current) {
        const drag = moveDragRef.current;
        const dragPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -drag.planeZ);
        const planeHit = new THREE.Vector3();
        if (raycaster.ray.intersectPlane(dragPlane, planeHit)) {
          const dx = planeHit.x - drag.startX;
          const dy = planeHit.y - drag.startY;
          drag.accumDx = dx;
          drag.accumDy = dy;
          const posAttr = mainMesh.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
          if (posAttr) {
            const arr = posAttr.array as Float32Array;
            const base = drag.basePositions;
            const triCount = Math.floor(base.length / 9);
            const mask = drag.allowedMask;
            for (let t = 0; t < triCount; t++) {
              const o = t * 9;
              if (mask && mask[t] === 0) {
                for (let k = 0; k < 9; k++) arr[o + k] = base[o + k];
              } else {
                for (let v = 0; v < 9; v += 3) {
                  arr[o + v] = base[o + v] + dx;
                  arr[o + v + 1] = base[o + v + 1] + dy;
                  arr[o + v + 2] = base[o + v + 2];
                }
              }
            }
            posAttr.needsUpdate = true;
          }
          p.onHoverInfo(
            `Moving on plate: ΔX:${dx >= 0 ? '+' : ''}${dx.toFixed(1)}  ΔY:${dy >= 0 ? '+' : ''}${dy.toFixed(1)} mm • Release to place`
          );
        }
        return;
      }

      if (p.activeTool === 'transform' && p.pickPlatePointMode && !p.pickModelMode) {
        const platePlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
        const pt = new THREE.Vector3();
        if (raycaster.ray.intersectPlane(platePlane, pt)) {
          p.onHoverInfo(
            `Click plate to move model center to X:${pt.x.toFixed(1)}  Y:${pt.y.toFixed(1)} mm`
          );
        } else {
          p.onHoverInfo('Click any point on the 270×270mm plate to move model there');
        }
        if (shaderMatRef.current) {
          shaderMatRef.current.uniforms.uBrushActive.value = 0;
        }
        return;
      }

      // Update live hover preview
      const paintPreviewTool =
        !p.pickModelMode &&
        (p.activeTool === 'brush' ||
          p.activeTool === 'fill' ||
          p.activeTool === 'triangle');

      if (hit && paintPreviewTool && !isPaintingStrokeRef.current) {
        if (p.activeTool === 'brush' && hit.face) {
          const selected = collectBrushTrianglesBVH(
            p.meshData,
            bvhRef.current,
            faceNormalsRef.current,
            hit.point,
            hit.face.normal,
            p.brushRadius,
            p.brushAngleFalloff,
            p.selectedModelMask
          );
          lastPreviewFaceRef.current = '';
          setPreviewTriangles(selected);
        } else if (p.activeTool === 'fill' && hit.faceIndex != null) {
          if (p.selectedModelMask && p.selectedModelMask[hit.faceIndex] === 0) {
            if (lastPreviewFaceRef.current !== 'cleared' || lastPreviewCountRef.current > 0) {
              lastPreviewFaceRef.current = 'cleared';
              setPreviewTriangles(null);
            }
          } else {
            if (!topologyRef.current && p.meshData.positions.length >= 9) {
              topologyRef.current = analyzeTopology(p.meshData.positions);
            }
            if (topologyRef.current) {
              const sig = `fill|${p.fillMode}|${hit.faceIndex}|${p.fillAngleThreshold}|${p.fillMatchColor}|${Boolean(p.fillEnclosedHoles)}`;
              if (lastPreviewFaceRef.current !== sig) {
                lastPreviewFaceRef.current = sig;
                const selected = smartFillFuncsRef.current.collectSmartFillTriangles(
                  p.meshData,
                  topologyRef.current,
                  faceNormalsRef.current,
                  hit.faceIndex,
                  p.fillAngleThreshold,
                  p.fillMatchColor,
                  p.fillMode,
                  82,
                  bvhRef.current,
                  null,
                  null,
                  p.selectedModelMask,
                  Boolean(p.fillEnclosedHoles)
                );
                setPreviewTriangles(selected);
              }
            }
          }
        } else if (p.activeTool === 'triangle' && hit.faceIndex != null) {
          if (p.precisionBrushRadius > 0.01 && hit.face) {
            const selected = collectBrushTrianglesBVH(
              p.meshData,
              bvhRef.current,
              faceNormalsRef.current,
              hit.point,
              hit.face.normal,
              p.precisionBrushRadius,
              145,
              p.selectedModelMask
            );
            if (
              !selected.includes(hit.faceIndex) &&
              (!p.selectedModelMask || p.selectedModelMask[hit.faceIndex] !== 0)
            ) {
              selected.push(hit.faceIndex);
            }
            lastPreviewFaceRef.current = '';
            setPreviewTriangles(selected);
          } else if (!p.selectedModelMask || p.selectedModelMask[hit.faceIndex] !== 0) {
            const sig = `triangle|${hit.faceIndex}`;
            if (lastPreviewFaceRef.current !== sig) {
              lastPreviewFaceRef.current = sig;
              setPreviewTriangles([hit.faceIndex]);
            }
          } else {
            lastPreviewFaceRef.current = 'cleared';
            setPreviewTriangles(null);
          }
        }
      } else if (lastPreviewFaceRef.current !== 'cleared' || lastPreviewCountRef.current > 0) {
        lastPreviewFaceRef.current = 'cleared';
        setPreviewTriangles(null);
      }

      if (hit) {
        const zStr = hit.point.z.toFixed(1);
        const slots = p.triangleSlotRef?.current ?? defaultTriangleSlotRef.current;
        const thIdx =
          hit.faceIndex != null && hit.faceIndex < slots.length
            ? slots[hit.faceIndex] >= 0
              ? slots[hit.faceIndex]
              : p.meshData.faceToolheads[hit.faceIndex] ?? 0
            : hit.faceIndex != null
              ? p.meshData.faceToolheads[hit.faceIndex] ?? 0
              : 0;
        const partId =
          hit.faceIndex != null &&
          p.meshData.faceParts &&
          p.meshData.faceParts.length > hit.faceIndex
            ? p.meshData.faceParts[hit.faceIndex]
            : null;
        const partLabel =
          partId && p.meshData.facePartNames?.[partId]
            ? p.meshData.facePartNames[partId]
            : partId
              ? `Part ${partId}`
              : null;
        const partSuffix = partLabel ? `  •  ${partLabel}` : '';
        const pickSuffix = p.pickModelMode
          ? '  •  Click to toggle model selection'
          : p.activeTool === 'transform'
            ? '  •  Drag LMB to move on plate'
            : '';
        const previewSuffix =
          !p.pickModelMode && lastPreviewCountRef.current > 0
            ? `  •  ${lastPreviewCountRef.current} tris highlighted`
            : '';
        p.onHoverInfo(
          `X:${hit.point.x.toFixed(1)}  Y:${hit.point.y.toFixed(1)}  Z:${zStr} mm  •  T${thIdx}${partSuffix}${pickSuffix}${previewSuffix}`
        );
      } else {
        p.onHoverInfo(
          p.pickModelMode ? 'Pick Models Mode: Click models on the plate to select together' : null
        );
      }

      // Update shader brush color & ring uniform
      if (shaderMatRef.current) {
        shaderMatRef.current.uniforms.uBrushColor.value.set(
          p.activeTool === 'triangle' && p.precisionEditMode === 'erase'
            ? '#f43f5e'
            : p.toolheads[p.activeToolhead]?.color ?? '#06B6D4'
        );
        if (!p.pickModelMode && hit && p.activeTool === 'brush') {
          shaderMatRef.current.uniforms.uBrushActive.value = 1;
          shaderMatRef.current.uniforms.uBrushPos.value.copy(hit.point);
          shaderMatRef.current.uniforms.uBrushRadius.value = p.brushRadius;
        } else {
          shaderMatRef.current.uniforms.uBrushActive.value = 0;
        }
      }

      if (isPaintingStrokeRef.current && hit) {
        applyBrushStrokeAtHit(hit);
      }
    };

    const onPointerUp = () => {
      controls.enabled = true;
      if (moveDragRef.current) {
        const drag = moveDragRef.current;
        moveDragRef.current = null;
        const p = propsRef.current;
        if (Math.hypot(drag.accumDx, drag.accumDy) >= 0.05) {
          const moved = translateMesh(
            p.meshData,
            drag.accumDx,
            drag.accumDy,
            0,
            drag.allowedMask
          );
          p.onCommitMesh(
            moved,
            `Moved model (ΔX ${drag.accumDx >= 0 ? '+' : ''}${drag.accumDx.toFixed(1)}, ΔY ${drag.accumDy >= 0 ? '+' : ''}${drag.accumDy.toFixed(1)} mm)`
          );
        } else {
          const posAttr = mainMesh.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
          if (posAttr) {
            (posAttr.array as Float32Array).set(drag.basePositions);
            posAttr.needsUpdate = true;
          }
        }
        return;
      }

      if (isPaintingStrokeRef.current) {
        isPaintingStrokeRef.current = false;
        const stroke = activeStrokeRef.current;
        activeStrokeRef.current = null;
        const p = propsRef.current;
        if (stroke && stroke.changedMap.size > 0) {
          const label =
            p.activeTool === 'triangle'
              ? p.precisionEditMode === 'erase'
                ? 'Precision Edit Erase'
                : 'Precision Edit Paint'
              : 'Brush Paint';
          p.onCommitSlotStroke(buildSlotStrokeDelta(stroke.changedMap), label);
          p.onPerfMetrics?.({ ...perfMetricsRef.current });
        }
      }
    };

    const dom = renderer.domElement;
    const onWebglContextLost = (e: Event) => {
      e.preventDefault();
      contextLostRef.current = true;
      const msg = 'Viewport error: WebGL context lost (GPU memory limit or driver reset)';
      console.error('[Viewport3D] WebGL context lost during rendering');
      propsRef.current.onPipelineStatusError?.(msg);
      reportPathError('render', new Error(msg));
    };
    const onWebglContextRestored = () => {
      contextLostRef.current = false;
      fullUploadNeededRef.current = true;
      localPushColoursRef.current(null);
    };
    dom.addEventListener('webglcontextlost', onWebglContextLost);
    dom.addEventListener('webglcontextrestored', onWebglContextRestored);
    const onPointerLeave = () => {
      lastPreviewFaceRef.current = 'cleared';
      setPreviewTriangles(null);
      if (shaderMatRef.current) {
        shaderMatRef.current.uniforms.uBrushActive.value = 0;
      }
      propsRef.current.onHoverInfo(null);
    };
    dom.addEventListener('pointerdown', onPointerDown);
    dom.addEventListener('pointerleave', onPointerLeave);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);

    let isMounted = true;
    let rafId = 0;
    let invalidateRafId = 0;
    let needsRender = false;
    let lastQuatCheck = 0;

    const clamp01 = (v: number): number => (Number.isFinite(v) ? (v < 0 ? 0 : v > 1 ? 1 : v) : 0);

    const invalidate = () => {
      if (!isMounted || !rendererRef?.current || !sceneRef?.current || !cameraRef?.current) return;
      needsRender = true;
      if (!invalidateRafId) {
        invalidateRafId = requestAnimationFrame(() => {
          invalidateRafId = 0;
          try {
            if (!isMounted || !needsRender) return;
            if (!rendererRef?.current || !sceneRef?.current || !cameraRef?.current) {
              return;
            }
            needsRender = false;
            const tRen0 = performance.now();
            rendererRef.current.render(sceneRef.current, cameraRef.current);
            invalidateRenderCountRef.current += 1;
            if (perfMetricsRef?.current) {
              perfMetricsRef.current.renderMs = performance.now() - tRen0;
            }
          } catch (err) {
            if (!renderErrorLoggedRef.current) {
              renderErrorLoggedRef.current = true;
              const e = err instanceof Error ? err : new Error(String(err));
              console.error('[Viewport3D:invalidate]', e.message, e.stack ?? e);
              reportPathError('render', e);
            }
          }
        });
      }
    };
    invalidateRef.current = invalidate;

    const pushColoursToMesh = (
      explicitTris?: ArrayLike<number> | null,
      overrides?: {
        toolheads?: ToolheadSlot[];
        projectionFrozen?: boolean;
        frozenColorRevision?: number;
      }
    ) => {
      const logDebug = (trianglesWritten: number, needsUpdateSet: boolean, reason?: string) => {
        if ((window as unknown as Record<string, unknown>).__SBS_DEBUG_PUSH_COLOURS__) {
          console.log(
            `[pushColoursToMesh] trianglesWritten=${trianglesWritten} needsUpdate=${needsUpdateSet}${
              reason ? ` (${reason})` : ''
            }`
          );
        }
      };

      try {
        if (!mainMeshRef || !mainMeshRef.current) {
          logDebug(0, false, 'no-mesh');
          return;
        }
        const mainMesh = mainMeshRef.current;
        if (!mainMesh.geometry || !mainMesh.geometry.attributes) {
          logDebug(0, false, 'no-geometry');
          return;
        }
        if (!shaderMatRef || !shaderMatRef.current) {
          logDebug(0, false, 'no-shader');
          return;
        }
        const mat = shaderMatRef.current;

        const p = propsRef?.current;
        if (!p || !p.meshData || !p.meshData.positions) {
          logDebug(0, false, 'no-meshData');
          return;
        }
        const triCount = Math.floor(p.meshData.positions.length / 9);
        if (triCount <= 0 || !mainMesh.geometry.attributes.position) {
          uploadDirtyRef.current = false;
          fullUploadNeededRef.current = false;
          dirtyTrisRef.current.length = 0;
          logDebug(0, false, 'empty-mesh');
          return;
        }

        const effectiveToolheads = overrides?.toolheads ?? p.toolheadsRef?.current ?? p.toolheads;
        updateShaderPalette(mat, effectiveToolheads);
        setShaderLivePreviewColor(mat, null);

        const slots = p.triangleSlotRef?.current ?? null;
        if (!slots) {
          logDebug(0, false, 'no-slots');
          return;
        }
        const manualMarks = p.manualMarksRef?.current ?? defaultManualMarksRef.current;
        const manual = p.triangleManualRef?.current ?? null;
        const slotCheck = validateTriangleSlotLength(slots, triCount, 'upload');
        const isForcedRaw = Boolean(p.forceRawFallback || !slotCheck.valid);

        if (!p.forceRawFallback && !slotCheck.valid) {
          const sig = `${slots.length}:${triCount}`;
          if (slotMismatchSigRef.current !== sig) {
            slotMismatchSigRef.current = sig;
            console.error(slotCheck.error);
            p.onRuntimeError?.({
              source: 'slot-mismatch',
              message: slotCheck.error!,
              stack: new Error(slotCheck.error).stack,
            });
          }
        } else if (slotCheck.valid) {
          slotMismatchSigRef.current = '';
        }

        // Write exclusively in-place into the existing Float32Array (itemSize=3, length=triCount*9); never reallocate or re-add
        const customAttr =
          (mainMesh.geometry.getAttribute('aCustomTriColor') as THREE.BufferAttribute | undefined) ??
          customColorAttrRef.current ??
          null;
        const toolheadAttr = mainMesh.geometry.getAttribute('aToolhead') as THREE.BufferAttribute | undefined;
        const hlAttr =
          (mainMesh.geometry.getAttribute('aClusterHighlight') as THREE.BufferAttribute | undefined) ??
          hlAttrRef.current ??
          null;

        const override = p.aiViewportColorOverride ?? null;
        const mode = override?.mode ?? 'toolheads';
        const projectionData = override?.projectionData ?? null;
        const showUnassigned = override?.showUnassigned ?? false;
        const triCluster = override?.triCluster ?? null;
        const highlightedCluster = override?.highlightedCluster ?? null;

        if (isForcedRaw) {
          mat.uniforms.uForceRaw.value = 1;
          mat.uniforms.uUseCustomTriColor.value = 0;
          uploadDirtyRef.current = false;
          fullUploadNeededRef.current = false;
          dirtyTrisRef.current.length = 0;
          invalidate();
          logDebug(0, false, 'forced-raw');
          return;
        }

        const isRawModeToggle = Boolean(
          p.activeTool === 'ai-assist' && override && mode === 'raw' && !showUnassigned
        );
        mat.uniforms.uForceRaw.value = isRawModeToggle ? 1 : 0;

        const hasModelSlots = Boolean(slots && slots.length === triCount);
        const hasManual = Boolean(manual && manual.length === triCount);
        const triToolheads = hasModelSlots ? slots : override?.triToolheads ?? null;
        const isFrozen =
          overrides?.projectionFrozen ??
          Boolean(p.projectionFrozenRef?.current ?? p.projectionFrozen);
        const frozenColors = isFrozen ? p.frozenTriColorsRef?.current ?? null : null;
        const frozenHas = isFrozen ? p.frozenTriHasColorRef?.current ?? null : null;
        const hasFrozenArray = Boolean(
          isFrozen &&
            frozenColors &&
            frozenColors.length === triCount * 3 &&
            frozenHas &&
            frozenHas.length === triCount
        );

        if (!override && !hasModelSlots && !hasFrozenArray) {
          mat.uniforms.uUseCustomTriColor.value = 0;
          if (hlAttr && hlAttr.array instanceof Float32Array && fullUploadNeededRef.current) {
            hlAttr.array.fill(0);
            hlAttr.clearUpdateRanges();
            hlAttr.needsUpdate = true;
          }
          uploadDirtyRef.current = false;
          fullUploadNeededRef.current = false;
          dirtyTrisRef.current.length = 0;
          invalidate();
          logDebug(0, false, 'no-color-source');
          return;
        }

        const useCustom = hasFrozenArray
          ? true
          : override
            ? Boolean(projectionData && projectionData.totalTriangles === triCount)
            : hasModelSlots;
        mat.uniforms.uUseCustomTriColor.value = useCustom ? 1 : 0;

        let writtenCount = 0;
        let needsUpdateSet = false;

        if (
          useCustom &&
          customAttr &&
          customAttr.itemSize === 3 &&
          customAttr.array instanceof Float32Array &&
          customAttr.array.length === triCount * 9
        ) {
          const dst = customAttr.array;
          const thArr =
            toolheadAttr &&
            toolheadAttr.itemSize === 1 &&
            toolheadAttr.array instanceof Float32Array &&
            toolheadAttr.array.length === triCount * 3
              ? toolheadAttr.array
              : null;

          // Precompute safe clamped linear RGB triplets once outside triangle loop (zero allocations per tri)
          const cTmp = new THREE.Color();
          const slotRgb: Array<[number, number, number]> = effectiveToolheads.map((sl) => {
            safeSetHexToThreeColor(cTmp, sl?.color);
            return [clamp01(cTmp.r), clamp01(cTmp.g), clamp01(cTmp.b)];
          });
          safeSetHexToThreeColor(cTmp, '#ff00ff');
          const magR = clamp01(cTmp.r), magG = clamp01(cTmp.g), magB = clamp01(cTmp.b);
          safeSetHexToThreeColor(cTmp, '#cbd5e1');
          const neutR = clamp01(cTmp.r), neutG = clamp01(cTmp.g), neutB = clamp01(cTmp.b);
          const useAiProjection = Boolean(
            override && projectionData && p.activeTool === 'ai-assist'
          );
          const hasMapManual = manualMarks.size > 0;

          const writeTriColor = (t: number) => {
            let r = neutR;
            let g = neutG;
            let b = neutB;
            const manualMapSlot = hasMapManual ? manualMarks.get(t) : undefined;
            const isManualTri = manualMapSlot !== undefined || (hasManual && manual![t] === 1);
            const rawSlot = triToolheads && triToolheads.length === triCount ? triToolheads[t] : -1;
            const manualSlot =
              manualMapSlot !== undefined
                ? manualMapSlot
                : rawSlot >= 0 && rawSlot <= 3
                  ? rawSlot
                  : 0;
            const slotIdx = isManualTri ? manualSlot : rawSlot;

            if (hasFrozenArray) {
              if (frozenHas![t] === 1) {
                const fo = t * 3;
                const fr = Math.max(0, Math.min(255, Math.round(frozenColors![fo]) || 0));
                const fg = Math.max(0, Math.min(255, Math.round(frozenColors![fo + 1]) || 0));
                const fb = Math.max(0, Math.min(255, Math.round(frozenColors![fo + 2]) || 0));
                r = SRGB_TO_LINEAR_LUT[fr];
                g = SRGB_TO_LINEAR_LUT[fg];
                b = SRGB_TO_LINEAR_LUT[fb];
              }
            } else if (useAiProjection && projectionData) {
              if (isManualTri && slotIdx >= 0 && slotIdx <= 3 && slotRgb[slotIdx]) {
                const sc = slotRgb[slotIdx];
                r = sc[0]; g = sc[1]; b = sc[2];
              } else {
                const isPreFillUnassigned = projectionData.rawAssigned[t] === 0;
                if (showUnassigned && isPreFillUnassigned) {
                  r = magR; g = magG; b = magB;
                } else if (slotIdx >= 0 && slotIdx <= 3 && slotRgb[slotIdx]) {
                  const sc = slotRgb[slotIdx];
                  r = sc[0]; g = sc[1]; b = sc[2];
                }
              }
            } else if (triToolheads && triToolheads.length === triCount) {
              const fbSlot = p.meshData.faceToolheads[t] ?? 0;
              const resolved =
                slotIdx >= 0 && slotIdx <= 3 && slotRgb[slotIdx]
                  ? slotRgb[slotIdx]
                  : slotRgb[fbSlot >= 0 && fbSlot <= 3 ? fbSlot : 0];
              if (resolved) {
                r = resolved[0]; g = resolved[1]; b = resolved[2];
              }
            }

            const cr = clamp01(r);
            const cg = clamp01(g);
            const cb = clamp01(b);
            const base = t * 9;
            dst[base] = cr; dst[base + 1] = cg; dst[base + 2] = cb;
            dst[base + 3] = cr; dst[base + 4] = cg; dst[base + 5] = cb;
            dst[base + 6] = cr; dst[base + 7] = cg; dst[base + 8] = cb;
            if (thArr) {
              const rawTh = slotIdx >= 0 && slotIdx <= 3 ? slotIdx : p.meshData.faceToolheads[t] ?? 0;
              const thVal = Number.isFinite(rawTh) ? Math.max(0, Math.min(3, rawTh)) : 0;
              const to = t * 3;
              thArr[to] = thVal;
              thArr[to + 1] = thVal;
              thArr[to + 2] = thVal;
            }
          };

          const hasPartialExplicit = Boolean(explicitTris && explicitTris.length > 0);
          const doFullUpload =
            (!hasPartialExplicit && explicitTris === undefined && fullUploadNeededRef.current) ||
            explicitTris === null ||
            (explicitTris === undefined && dirtyTrisRef.current.length === 0);

          if (doFullUpload) {
            for (let t = 0; t < triCount; t++) {
              writeTriColor(t);
            }
            customAttr.clearUpdateRanges();
            customAttr.needsUpdate = true;
            if (toolheadAttr) {
              toolheadAttr.clearUpdateRanges();
              toolheadAttr.needsUpdate = true;
            }
            writtenCount = triCount;
            needsUpdateSet = true;
            if (overrides?.toolheads) {
              lastSyncedToolheadsRef.current = overrides.toolheads;
              lastSyncedDepsSnapshotRef.current = {
                activeTool: p.activeTool,
                aiViewportColorOverride: p.aiViewportColorOverride,
                meshData: p.meshData,
                forceRawFallback: p.forceRawFallback,
                projectionFrozen: isFrozen,
                frozenColorRevision: overrides?.frozenColorRevision ?? p.frozenColorRevision,
              };
            } else {
              lastSyncedToolheadsRef.current = null;
              lastSyncedDepsSnapshotRef.current = null;
            }
          } else {
            const list = hasPartialExplicit ? explicitTris! : dirtyTrisRef.current;
            let minTri = triCount;
            let maxTri = -1;
            for (let i = 0; i < list.length; i++) {
              const t = list[i];
              if (t < 0 || t >= triCount) continue;
              writeTriColor(t);
              writtenCount++;
              if (t < minTri) minTri = t;
              if (t > maxTri) maxTri = t;
            }
            if (maxTri >= minTri) {
              const startIdx = minTri * 9;
              const spanLen = Math.min(dst.length - startIdx, (maxTri - minTri + 1) * 9);
              customAttr.clearUpdateRanges();
              if (spanLen > 0) {
                customAttr.addUpdateRange(startIdx, spanLen);
              }
              customAttr.needsUpdate = true;
              if (toolheadAttr && thArr) {
                const thStart = minTri * 3;
                const thSpan = Math.min(thArr.length - thStart, (maxTri - minTri + 1) * 3);
                toolheadAttr.clearUpdateRanges();
                if (thSpan > 0) {
                  toolheadAttr.addUpdateRange(thStart, thSpan);
                }
                toolheadAttr.needsUpdate = true;
              }
              needsUpdateSet = true;
            }
          }
        }

        if (
          hlAttr &&
          hlAttr.array instanceof Float32Array &&
          hlAttr.array.length === triCount * 3 &&
          (fullUploadNeededRef.current || explicitTris === null)
        ) {
          const hlArr = hlAttr.array;
          if (
            override &&
            highlightedCluster !== null &&
            highlightedCluster !== undefined &&
            triCluster &&
            triCluster.length === triCount
          ) {
            for (let t = 0; t < triCount; t++) {
              const val = triCluster[t] === highlightedCluster ? 1.0 : 0.0;
              hlArr[t * 3] = val;
              hlArr[t * 3 + 1] = val;
              hlArr[t * 3 + 2] = val;
            }
          } else {
            hlArr.fill(0);
          }
          hlAttr.clearUpdateRanges();
          hlAttr.needsUpdate = true;
        }

        uploadDirtyRef.current = false;
        fullUploadNeededRef.current = false;
        dirtyTrisRef.current.length = 0;
        invalidate();
        logDebug(writtenCount, needsUpdateSet);
      } catch (err) {
        uploadDirtyRef.current = false;
        fullUploadNeededRef.current = false;
        dirtyTrisRef.current.length = 0;
        if (!uploadErrorLoggedRef.current) {
          uploadErrorLoggedRef.current = true;
          const e = err instanceof Error ? err : new Error(String(err));
          console.error('[Viewport3D:pushColoursToMesh]', e.message, e.stack ?? e);
          reportPathError('upload', e);
        }
        logDebug(0, false, 'error');
      }
    };

    const validatePipelineMesh = (context: string): { valid: boolean; reason?: string } => {
      const scene = sceneRef.current;
      const mainMesh = mainMeshRef.current;
      const p = propsRef.current;
      const triCount = Math.floor((p?.meshData?.positions?.length ?? 0) / 9);
      const inScene = Boolean(
        scene &&
          mainMesh &&
          mainMesh.parent === scene &&
          scene.children.includes(mainMesh) &&
          mainMesh.visible
      );
      const geo = mainMesh?.geometry ?? null;
      const colorAttr =
        (geo?.getAttribute('color') as THREE.BufferAttribute | undefined) ??
        (geo?.getAttribute('aCustomTriColor') as THREE.BufferAttribute | undefined) ??
        null;
      const hasColorAttr = Boolean(colorAttr && colorAttr.array instanceof Float32Array);
      const expectedVec3Count = triCount * 3;
      const actualVec3Count = colorAttr ? colorAttr.count : 0;
      const arrayLen = colorAttr?.array?.length ?? 0;
      const lengthMatches = Boolean(
        colorAttr &&
          colorAttr.itemSize === 3 &&
          actualVec3Count === expectedVec3Count &&
          arrayLen === triCount * 9
      );

      let nonZeroEntries = 0;
      if (hasColorAttr && colorAttr && colorAttr.array instanceof Float32Array) {
        const arr = colorAttr.array;
        for (let i = 0; i + 2 < arr.length; i += 3) {
          if (arr[i] > 0 || arr[i + 1] > 0 || arr[i + 2] > 0) {
            nonZeroEntries++;
          }
        }
      }

      const worldPos = new THREE.Vector3();
      if (mainMesh) {
        mainMesh.updateWorldMatrix(true, false);
        mainMesh.getWorldPosition(worldPos);
      }
      if (geo && !geo.boundingSphere) {
        geo.computeBoundingSphere();
      }
      const bsRadius = geo?.boundingSphere?.radius ?? 0;

      const issues: string[] = [];
      if (contextLostRef.current) issues.push('WebGL context lost');
      if (!inScene) issues.push('mesh is not in the scene');
      if (!hasColorAttr) issues.push('geometry.attributes.color missing');
      else if (!lengthMatches) {
        issues.push(
          `color attribute count ${actualVec3Count} (arrayLen=${arrayLen}) does not match expected ${expectedVec3Count} vec3s`
        );
      }
      if (triCount > 0 && nonZeroEntries === 0) {
        issues.push('colour array is all zeros');
      }
      if (triCount > 0 && (!Number.isFinite(bsRadius) || bsRadius <= 0)) {
        issues.push(`invalid bounding sphere radius (${bsRadius})`);
      }

      const summary =
        `[mesh-validate:${context}] inScene=${inScene} hasColorAttr=${hasColorAttr} ` +
        `colorVec3Count=${actualVec3Count}/${expectedVec3Count} arrayLen=${arrayLen} ` +
        `nonZero=${nonZeroEntries} worldPos=(${worldPos.x.toFixed(2)},${worldPos.y.toFixed(2)},${worldPos.z.toFixed(2)}) ` +
        `boundingRadius=${bsRadius.toFixed(2)}`;

      if (issues.length > 0) {
        const reason = issues.join('; ');
        console.error(`${summary} | ERROR: ${reason}`);
        propsRef.current?.onPipelineStatusError?.(`Viewport error: ${reason}`);
        return { valid: false, reason };
      }

      console.log(summary);
      return { valid: true };
    };

    localPushColoursRef.current = pushColoursToMesh;
    if (pushColoursToMeshRef) {
      pushColoursToMeshRef.current = pushColoursToMesh;
    }
    if (livePalettePreviewRef) {
      livePalettePreviewRef.current = (slotIndex: number | null, hex?: string) => {
        const mat = shaderMatRef?.current;
        if (!mat) return;
        if (slotIndex !== null && mat.uniforms.uForceRaw.value >= 0.5) {
          return;
        }
        setShaderLivePreviewColor(mat, slotIndex, hex);
        invalidate();
      };
    }
    if (validatePipelineMeshRef) {
      validatePipelineMeshRef.current = validatePipelineMesh;
    }

    const flushDirtyAttributes = () => pushColoursToMesh();

    const onResize = () => {
      try {
        if (!container || !rendererRef?.current || !cameraRef?.current || !sceneRef?.current) return;
        const w = container.clientWidth;
        const h = Math.max(1, container.clientHeight);
        cameraRef.current.aspect = w / h;
        cameraRef.current.updateProjectionMatrix();
        rendererRef.current.setSize(w, h);
        uploadDirtyRef.current = Boolean(
          mainMeshRef?.current?.geometry?.attributes?.position
        );
        rendererRef.current.render(sceneRef.current, cameraRef.current);
      } catch (err) {
        if (!renderErrorLoggedRef.current) {
          renderErrorLoggedRef.current = true;
          const e = err instanceof Error ? err : new Error(String(err));
          console.error('[Viewport3D:resize]', e.message, e.stack ?? e);
          reportPathError('render', e);
        }
      }
    };
    const resizeObserver = new ResizeObserver(onResize);
    resizeObserver.observe(container);

    const animate = (now: number) => {
      if (!isMounted) {
        rafId = 0;
        return;
      }
      try {
        rafFrameCountRef.current += 1;
        if (!rendererRef?.current || !rendererRef.current.domElement?.isConnected) return;
        if (!mainMeshRef || !mainMeshRef.current) return;
        const mesh = mainMeshRef.current;
        if (!mesh.geometry || !mesh.geometry.attributes) return;

        if (controlsRef?.current) {
          controlsRef.current.update();
        }
        if (shaderMatRef?.current?.uniforms?.uTime) {
          shaderMatRef.current.uniforms.uTime.value = now * 0.001;
        }

        if (uploadDirtyRef?.current) {
          const tUp0 = performance.now();
          flushDirtyAttributes();
          if (perfMetricsRef?.current) {
            perfMetricsRef.current.uploadMs = performance.now() - tUp0;
          }
        }

        if (now - lastQuatCheck > 40 && cameraRef?.current) {
          lastQuatCheck = now;
          setCamQuat(cameraRef.current.quaternion.clone());
        }

        if (rendererRef?.current && sceneRef?.current && cameraRef?.current) {
          needsRender = false;
          const tRen0 = performance.now();
          rendererRef.current.render(sceneRef.current, cameraRef.current);
          if (perfMetricsRef?.current) {
            perfMetricsRef.current.renderMs = performance.now() - tRen0;
          }
        }

        if (lastPerfEmitTimeRef && perfMetricsRef?.current && now - lastPerfEmitTimeRef.current >= 220) {
          lastPerfEmitTimeRef.current = now;
          propsRef?.current?.onPerfMetrics?.({ ...perfMetricsRef.current });
        }
      } catch (err) {
        if (!animateErrorLoggedRef.current) {
          animateErrorLoggedRef.current = true;
          const e = err instanceof Error ? err : new Error(String(err));
          console.error('[Viewport3D:animate]', e.message, e.stack ?? e);
          reportPathError('render', e);
        }
      } finally {
        if (isMounted && rendererRef?.current && rendererRef.current.domElement?.isConnected) {
          rafId = requestAnimationFrame(animate);
        } else {
          rafId = 0;
        }
      }
    };
    if (renderer.domElement.isConnected && containerRef.current) {
      rafId = requestAnimationFrame(animate);
    }

    return () => {
      isMounted = false;
      invalidateRef.current = () => {};
      localPushColoursRef.current = () => {};
      if (pushColoursToMeshRef) {
        pushColoursToMeshRef.current = null;
      }
      if (livePalettePreviewRef) {
        livePalettePreviewRef.current = null;
      }
      if (validatePipelineMeshRef) {
        validatePipelineMeshRef.current = null;
      }
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      if (invalidateRafId) {
        cancelAnimationFrame(invalidateRafId);
        invalidateRafId = 0;
      }
      resizeObserver.disconnect();
      dom.removeEventListener('webglcontextlost', onWebglContextLost);
      dom.removeEventListener('webglcontextrestored', onWebglContextRestored);
      dom.removeEventListener('pointerdown', onPointerDown);
      dom.removeEventListener('pointerleave', onPointerLeave);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      controls.dispose();
      plateTex.dispose();
      plateGeo.dispose();
      plateMat.dispose();
      edgesGeo.dispose();
      cageMat.dispose();
      shaderMat.dispose();
      wireMat.dispose();
      if (rangeDimsGroupRef.current) {
        disposeGroupChildren(rangeDimsGroupRef.current);
      }
      if (idRenderTargetRef.current) {
        idRenderTargetRef.current.dispose();
        idRenderTargetRef.current = null;
      }
      secMat.dispose();
      renderer.dispose();
      rendererRef.current = null;
      if (dom.parentElement === container) {
        container.removeChild(dom);
      }
    };
  }, []);

  // Rebuild Geometry + BVH when positions change; keep persistent material & persistent aCustomTriColor attribute
  useEffect(() => {
    if (!mainMeshRef || !mainMeshRef.current || !wireframeRef || !wireframeRef.current) return;
    const mainMesh = mainMeshRef.current;
    const wireMesh = wireframeRef.current;

    lastPreviewFaceRef.current = '';
    lastPreviewCountRef.current = 0;

    if (!meshData || !meshData.positions || meshData.positions.length < 9) {
      prevPositionsRef.current = meshData?.positions ?? null;
      topologyRef.current = null;
      bvhRef.current = null;
      faceNormalsRef.current = new Float32Array(0);
      customColorAttrRef.current = null;
      hlAttrRef.current = null;
      uploadDirtyRef.current = false;
      fullUploadNeededRef.current = false;
      dirtyTrisRef.current.length = 0;
      const oldGeo = mainMesh.geometry;
      mainMesh.geometry = new THREE.BufferGeometry();
      oldGeo?.dispose();
      const oldWire = wireMesh.geometry;
      wireMesh.geometry = new THREE.BufferGeometry();
      oldWire?.dispose();
      invalidateRef.current();
      return;
    }

    if (
      prevPositionsRef.current === meshData.positions &&
      mainMesh.geometry?.attributes &&
      mainMesh.geometry.getAttribute('aToolhead')
    ) {
      fullUploadNeededRef.current = true;
      localPushColoursRef.current(null);
      return;
    }

    prevPositionsRef.current = meshData.positions;
    topologyRef.current = null;

    const triCount = Math.floor(meshData.positions.length / 9);
    const existingGeo = mainMesh.geometry;
    const existingPosAttr = existingGeo?.getAttribute('position') as THREE.BufferAttribute | undefined;
    const existingNormAttr = existingGeo?.getAttribute('normal') as THREE.BufferAttribute | undefined;
    const existingOverhangAttr = existingGeo?.getAttribute('aOverhang') as THREE.BufferAttribute | undefined;
    const existingColorAttr =
      (existingGeo?.getAttribute('aCustomTriColor') as THREE.BufferAttribute | undefined) ??
      customColorAttrRef.current ??
      null;

    // Keep the exact same mesh & BufferGeometry on transforms / same-triCount updates; mutate in place without disposing
    if (
      triCount > 0 &&
      existingGeo &&
      existingPosAttr &&
      existingPosAttr.array instanceof Float32Array &&
      existingPosAttr.array.length === triCount * 9 &&
      existingNormAttr &&
      existingNormAttr.array instanceof Float32Array &&
      existingNormAttr.array.length === triCount * 9 &&
      existingColorAttr &&
      existingColorAttr.itemSize === 3 &&
      existingColorAttr.array instanceof Float32Array &&
      existingColorAttr.array.length === triCount * 9
    ) {
      existingPosAttr.array.set(meshData.positions);
      existingPosAttr.needsUpdate = true;

      const faceNormals = computePerTriangleNormals(meshData.positions);
      const normDst = existingNormAttr.array;
      const ohDst =
        existingOverhangAttr &&
        existingOverhangAttr.array instanceof Float32Array &&
        existingOverhangAttr.array.length === triCount * 3
          ? existingOverhangAttr.array
          : null;
      let minZ = Infinity;
      for (let i = 2; i < meshData.positions.length; i += 3) {
        if (meshData.positions[i] < minZ) minZ = meshData.positions[i];
      }
      const sinThreshold = Math.sin((SNAPMAKER_U1.overhangThresholdDeg * Math.PI) / 180);

      for (let t = 0; t < triCount; t++) {
        const nx = faceNormals[t * 3];
        const ny = faceNormals[t * 3 + 1];
        const nz = faceNormals[t * 3 + 2];
        const no = t * 9;
        normDst[no] = nx; normDst[no + 1] = ny; normDst[no + 2] = nz;
        normDst[no + 3] = nx; normDst[no + 4] = ny; normDst[no + 5] = nz;
        normDst[no + 6] = nx; normDst[no + 7] = ny; normDst[no + 8] = nz;
        if (ohDst) {
          const avgZ = (meshData.positions[no + 2] + meshData.positions[no + 5] + meshData.positions[no + 8]) / 3;
          const onPlate = avgZ <= minZ + 0.08 && nz < -0.95;
          let overhangStrength = 0;
          if (!onPlate && nz < -sinThreshold) {
            overhangStrength = Math.min(1, (-nz - sinThreshold) / Math.max(0.05, 1 - sinThreshold));
          }
          ohDst[t * 3] = overhangStrength;
          ohDst[t * 3 + 1] = overhangStrength;
          ohDst[t * 3 + 2] = overhangStrength;
        }
      }
      existingNormAttr.needsUpdate = true;
      if (existingOverhangAttr && ohDst) {
        existingOverhangAttr.needsUpdate = true;
      }
      if (!existingGeo.getAttribute('color')) {
        existingGeo.setAttribute('color', existingColorAttr);
      }
      customColorAttrRef.current = existingColorAttr;
      existingGeo.computeBoundingBox();
      existingGeo.computeBoundingSphere();
      if (existingGeo.boundingBox) {
        existingGeo.boundingBox.getCenter(modelCenterRef.current);
      }
      if (mainMesh.parent !== sceneRef.current && sceneRef.current) {
        sceneRef.current.add(mainMesh);
      }
      mainMesh.visible = true;
      fullUploadNeededRef.current = true;
      localPushColoursRef.current(null);

      bvhRef.current = new MeshBVH(
        existingGeo,
        { maxLeafTris: triCount > 250_000 ? 16 : 8, indirect: true } as any
      );
      faceNormalsRef.current = faceNormals;

      if (propsRef.current.showWireframe) {
        const wireGeo = new THREE.WireframeGeometry(existingGeo);
        const oldWire = wireMesh.geometry;
        wireMesh.geometry = wireGeo;
        oldWire?.dispose();
      } else {
        const oldWire = wireMesh.geometry;
        wireMesh.geometry = new THREE.BufferGeometry();
        oldWire?.dispose();
      }
      return;
    }

    const geo = buildViewportGeometry(meshData, SNAPMAKER_U1.overhangThresholdDeg);
    if (
      customColorAttrRef.current &&
      customColorAttrRef.current.count === triCount * 3 &&
      customColorAttrRef.current.itemSize === 3 &&
      customColorAttrRef.current.array instanceof Float32Array
    ) {
      geo.setAttribute('aCustomTriColor', customColorAttrRef.current);
      geo.setAttribute('color', customColorAttrRef.current);
    } else {
      const builtCustom = geo.getAttribute('aCustomTriColor') as THREE.BufferAttribute | undefined;
      customColorAttrRef.current = builtCustom ?? null;
      if (builtCustom && !geo.getAttribute('color')) {
        geo.setAttribute('color', builtCustom);
      }
    }
    if (hlAttrRef.current && hlAttrRef.current.count === triCount * 3) {
      geo.setAttribute('aClusterHighlight', hlAttrRef.current);
    } else {
      const builtHl = geo.getAttribute('aClusterHighlight') as THREE.BufferAttribute | undefined;
      hlAttrRef.current = builtHl ?? null;
    }

    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    if (geo.boundingBox) {
      geo.boundingBox.getCenter(modelCenterRef.current);
    }
    const oldGeo = mainMesh.geometry;
    mainMesh.geometry = geo;
    if (mainMesh.parent !== sceneRef.current && sceneRef.current) {
      sceneRef.current.add(mainMesh);
    }
    mainMesh.visible = true;
    fullUploadNeededRef.current = true;
    localPushColoursRef.current(null);
    if (oldGeo && oldGeo !== geo) {
      oldGeo.dispose();
    }

    // Build BVH with indirect:true so triangle indices match triangleSlot 1:1
    if (triCount > 0) {
      bvhRef.current = new MeshBVH(
        geo,
        { maxLeafTris: triCount > 250_000 ? 16 : 8, indirect: true } as any
      );
      faceNormalsRef.current = computePerTriangleNormals(meshData.positions);
    } else {
      bvhRef.current = null;
      faceNormalsRef.current = new Float32Array(0);
    }

    // Only build WireframeGeometry if wireframe overlay is active (saves huge RAM on large meshes)
    if (propsRef.current.showWireframe) {
      const wireGeo = new THREE.WireframeGeometry(geo);
      const oldWire = wireMesh.geometry;
      wireMesh.geometry = wireGeo;
      oldWire?.dispose();
    } else {
      const oldWire = wireMesh.geometry;
      wireMesh.geometry = new THREE.BufferGeometry();
      oldWire?.dispose();
    }
  }, [meshData]);

  // Clear stale hover preview when switching tools or tool settings
  useEffect(() => {
    lastPreviewFaceRef.current = '';
    lastPreviewCountRef.current = 0;
    rangeHoverPointRef.current = null;
    moveDragRef.current = null;
    syncRangeDimsRef.current();
    if (!mainMeshRef || !mainMeshRef.current) return;
    const mainMesh = mainMeshRef.current;
    if (!mainMesh.geometry || !mainMesh.geometry.attributes) return;
    const attr = mainMesh.geometry.getAttribute('aPreview') as THREE.BufferAttribute | undefined;
    if (attr && attr.array) {
      (attr.array as Float32Array).fill(0);
      attr.needsUpdate = true;
    }
  }, [activeTool, activeToolhead, brushRadius, brushAngleFalloff, precisionEditMode, precisionBrushRadius, fillMode, fillAngleThreshold, fillMatchColor, fillEnclosedHoles, selectedModelMask, pickModelMode, pickRangePoint, pickPlatePointMode]);

  // Sync CAD dimension overlays for picked Range Paint spans
  useEffect(() => {
    syncRangeDimsRef.current();
  }, [rangeDimensions, toolheads, activeToolhead, meshData, pickRangePoint]);

  // Sync active model isolation mask & hidden model visibility into GPU `aModelDim`
  // (2 = hidden/discard, 1 = dimmed/non-selected, 0 = active)
  useEffect(() => {
    if (!mainMeshRef || !mainMeshRef.current) return;
    const mainMesh = mainMeshRef.current;
    if (!mainMesh.geometry || !mainMesh.geometry.attributes) return;
    const attr = mainMesh.geometry.getAttribute('aModelDim') as THREE.BufferAttribute | undefined;
    if (!attr || !attr.array) return;
    const arr = attr.array as Float32Array;
    const triCount = Math.floor(arr.length / 3);
    const hasSel = Boolean(selectedModelMask && selectedModelMask.length === triCount);
    const hasHidden = Boolean(hiddenModelMask && hiddenModelMask.length === triCount);
    if (!hasSel && !hasHidden) {
      arr.fill(0);
    } else {
      for (let t = 0; t < triCount; t++) {
        let dim = 0;
        if (hasHidden && hiddenModelMask![t] === 1) dim = 2;
        else if (hasSel && selectedModelMask![t] === 0) dim = 1;
        arr[t * 3] = dim;
        arr[t * 3 + 1] = dim;
        arr[t * 3 + 2] = dim;
      }
    }
    attr.needsUpdate = true;
  }, [selectedModelMask, hiddenModelMask, meshData]);

  // Push triangle colours & schedule a redraw whenever palette, mode, slots, or freeze state changes
  useEffect(() => {
    const snap = lastSyncedDepsSnapshotRef.current;
    if (
      lastSyncedToolheadsRef.current === toolheads &&
      snap &&
      snap.activeTool === activeTool &&
      snap.aiViewportColorOverride === aiViewportColorOverride &&
      snap.meshData === meshData &&
      snap.forceRawFallback === forceRawFallback &&
      snap.projectionFrozen === projectionFrozen &&
      snap.frozenColorRevision === frozenColorRevision
    ) {
      lastSyncedToolheadsRef.current = null;
      lastSyncedDepsSnapshotRef.current = null;
      return;
    }
    lastSyncedToolheadsRef.current = null;
    lastSyncedDepsSnapshotRef.current = null;
    fullUploadNeededRef.current = true;
    localPushColoursRef.current(null);
  }, [activeTool, aiViewportColorOverride, toolheads, meshData, forceRawFallback, projectionFrozen, frozenColorRevision]);

  useEffect(() => {
    if (!enqueueDirtyTrisRef) return;
    enqueueDirtyTrisRef.current = (tris?: Uint32Array | number[] | null) => {
      if (tris && tris.length > 0 && !fullUploadNeededRef.current) {
        for (let i = 0; i < tris.length; i++) {
          dirtyTrisRef.current.push(tris[i]);
        }
        uploadDirtyRef.current = true;
        invalidateRef.current();
      } else {
        fullUploadNeededRef.current = true;
        uploadDirtyRef.current = true;
        invalidateRef.current();
      }
    };
    return () => {
      enqueueDirtyTrisRef.current = null;
    };
  }, [enqueueDirtyTrisRef]);

  useEffect(() => {
    if (slotRevision !== undefined && (dirtyTrisRef.current.length > 0 || fullUploadNeededRef.current)) {
      localPushColoursRef.current();
    }
  }, [slotRevision]);

  // Auto-frame camera when importing or switching models
  useEffect(() => {
    if (cameraFitKey === 0) return;
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    const mainMesh = mainMeshRef.current;
    if (!cam || !ctrl || !mainMesh) return;
    const bs = mainMesh.geometry.boundingSphere;
    const bb = mainMesh.geometry.boundingBox;
    if (!bs || !bb || bs.radius <= 0.01) return;

    const center = new THREE.Vector3();
    bb.getCenter(center);
    ctrl.target.copy(center);
    const dist = Math.max(80, Math.min(600, bs.radius * 2.6));
    cam.position.set(center.x + dist * 0.62, center.y - dist * 0.72, center.z + dist * 0.55);
    cam.lookAt(center);
    ctrl.update();
    setCamQuat(cam.quaternion.clone());
  }, [cameraFitKey]);

  // Update Secondary Boolean Preview Mesh
  useEffect(() => {
    const secMesh = secondaryMeshRef.current;
    if (!secMesh) return;
    if (!secondaryMesh) {
      secMesh.visible = false;
      return;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(secondaryMesh.positions), 3)
    );
    geo.computeVertexNormals();
    const old = secMesh.geometry;
    secMesh.geometry = geo;
    old.dispose();
    secMesh.position.set(secondaryOffset[0], secondaryOffset[1], secondaryOffset[2]);
    secMesh.visible = true;
  }, [secondaryMesh, secondaryOffset]);

  // Update shader uniforms when palette or toggles change
  useEffect(() => {
    if (!shaderMatRef.current) return;
    updateShaderPalette(shaderMatRef.current, toolheads);
    shaderMatRef.current.uniforms.uShowOverhang.value = showOverhangs ? 1 : 0;
    shaderMatRef.current.uniforms.uShowZContours.value = showZContours ? 1 : 0;
  }, [toolheads, showOverhangs, showZContours]);

  useEffect(() => {
    if (buildPlateGroupRef.current) buildPlateGroupRef.current.visible = showBuildPlate;
    if (volumeCageRef.current) volumeCageRef.current.visible = showBuildVolume;
    const wireMesh = wireframeRef?.current;
    const mainMesh = mainMeshRef?.current;
    if (wireMesh && wireMesh.geometry && mainMesh && mainMesh.geometry && mainMesh.geometry.attributes) {
      wireMesh.visible = showWireframe;
      if (showWireframe && wireMesh.geometry.attributes.position === undefined && mainMesh.geometry.attributes.position) {
        const wireGeo = new THREE.WireframeGeometry(mainMesh.geometry);
        const oldWire = wireMesh.geometry;
        wireMesh.geometry = wireGeo;
        oldWire.dispose();
      }
    }
  }, [showBuildPlate, showBuildVolume, showWireframe]);

  useEffect(() => {
    if (!props.resetViewportResourcesRef) return;
    props.resetViewportResourcesRef.current = {
      disposeGeometryAndMaterials: () => {
        const mainMesh = mainMeshRef.current;
        if (mainMesh) {
          const oldGeo = mainMesh.geometry;
          mainMesh.geometry = new THREE.BufferGeometry();
          oldGeo.dispose();
        }
        const wireMesh = wireframeRef.current;
        if (wireMesh) {
          const oldWire = wireMesh.geometry;
          wireMesh.geometry = new THREE.BufferGeometry();
          oldWire.dispose();
        }
        const secMesh = secondaryMeshRef.current;
        if (secMesh) {
          const oldSec = secMesh.geometry;
          secMesh.geometry = new THREE.BufferGeometry();
          oldSec.dispose();
        }
        if (shaderMatRef.current) {
          const freshMat = createMultiMaterialShader(propsRef.current.toolheads);
          const oldMat = shaderMatRef.current;
          shaderMatRef.current = freshMat;
          if (mainMesh) mainMesh.material = freshMat;
          oldMat.dispose();
        }
        customColorAttrRef.current = null;
        hlAttrRef.current = null;
        prevPositionsRef.current = null;
        bvhRef.current = null;
        topologyRef.current = null;
        faceNormalsRef.current = new Float32Array(0);
        activeStrokeRef.current = null;
        dirtyTrisRef.current.length = 0;
        uploadDirtyRef.current = false;
        fullUploadNeededRef.current = true;
      },
      recreateAndClearIdTarget: () => {
        if (idRenderTargetRef.current) {
          idRenderTargetRef.current.dispose();
          idRenderTargetRef.current = null;
        }
        const nextRt = createAiAssistIdRenderTarget();
        idRenderTargetRef.current = nextRt;
        if (rendererRef.current) {
          clearAiAssistIdRenderTarget(rendererRef.current, nextRt);
        }
      },
    };
    return () => {
      if (props.resetViewportResourcesRef) {
        props.resetViewportResourcesRef.current = null;
      }
    };
  }, [props.resetViewportResourcesRef]);

  useEffect(() => {
    if (!aiAssistCaptureRef) return;
    aiAssistCaptureRef.current = async (views, modelName) => {
      const renderer = rendererRef.current;
      if (!renderer) {
        throw new Error('3D WebGL renderer is not initialized.');
      }
      const p = propsRef.current;
      const meshView: EditableMeshData = {
        ...p.meshData,
        triangleSlot: p.triangleSlotRef?.current ?? defaultTriangleSlotRef.current,
        triangleManual: p.triangleManualRef?.current ?? defaultTriangleManualRef.current,
      };
      return captureAiAssistViewsOffscreen(
        renderer,
        meshView,
        p.toolheads,
        views,
        modelName,
        p.hiddenModelMask,
        idRenderTargetRef.current
      );
    };
    return () => {
      aiAssistCaptureRef.current = null;
    };
  }, [aiAssistCaptureRef]);

  useEffect(() => {
    if (!aiAssistPreviewRef) return;
    aiAssistPreviewRef.current = async (
      projectionData,
      mode,
      showUnassigned,
      triToolheads,
      toolheadColors,
      frozenColors,
      frozenHasColor
    ) => {
      const renderer = rendererRef.current;
      if (!renderer) {
        throw new Error('3D WebGL renderer is not initialized.');
      }
      const p = propsRef.current;
      const meshView: EditableMeshData = {
        ...p.meshData,
        triangleSlot: p.triangleSlotRef?.current ?? defaultTriangleSlotRef.current,
        triangleManual: p.triangleManualRef?.current ?? defaultTriangleManualRef.current,
      };
      return renderPerTrianglePreviewViews(
        renderer,
        meshView,
        projectionData,
        mode,
        showUnassigned,
        p.hiddenModelMask,
        undefined,
        triToolheads,
        toolheadColors,
        p.manualMarksRef?.current ?? defaultManualMarksRef.current,
        frozenColors,
        frozenHasColor,
        faceNormalsRef.current
      );
    };
    return () => {
      aiAssistPreviewRef.current = null;
    };
  }, [aiAssistPreviewRef]);

  const handleCameraPreset = (preset: CameraPreset) => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;

    const target = new THREE.Vector3(0, 0, 18);
    ctrl.target.copy(target);

    const dist = 210;
    switch (preset) {
      case 'iso':
        cam.position.set(145, -165, 130);
        break;
      case 'top':
        cam.position.set(0, -0.01, dist);
        break;
      case 'bottom':
        cam.position.set(0, -0.01, -dist);
        break;
      case 'front':
        cam.position.set(0, -dist, 22);
        break;
      case 'back':
        cam.position.set(0, dist, 22);
        break;
      case 'right':
        cam.position.set(dist, 0, 22);
        break;
      case 'left':
        cam.position.set(-dist, 0, 22);
        break;
    }
    cam.lookAt(target);
    ctrl.update();
    setCamQuat(cam.quaternion.clone());
  };

  return (
    <div className="viewport-root">
      <div
        ref={containerRef}
        className={`viewport-canvas-host${
          pickModelMode ||
          pickRangePoint !== null ||
          (activeTool === 'transform' && pickPlatePointMode)
            ? ' pick-model-cursor'
            : activeTool === 'transform'
              ? ' move-model-cursor'
              : ''
        }`}
      />
      <ViewCube cameraQuaternion={camQuat} onSelectPreset={handleCameraPreset} />

      <div className="viewport-hud-bottom">
        <span className="hud-chip">
          <strong>LMB</strong> {activeTool === 'orbit' ? 'Orbit' : 'Apply Tool'}
        </span>
        <span className="hud-chip">
          <strong>RMB / Alt+Drag</strong> Orbit
        </span>
        <span className="hud-chip">
          <strong>Scroll</strong> Zoom
        </span>
        <span className="hud-chip">
          <strong>Ctrl+Z / Y</strong> Undo / Redo
        </span>
      </div>
    </div>
  );
};
