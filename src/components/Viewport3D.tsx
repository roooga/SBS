import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { MeshBVH } from 'three-mesh-bvh';
import { SNAPMAKER_U1 } from '../constants/snapmakerU1';
import {
  buildViewportGeometry,
  cloneMeshData,
  computePerTriangleNormals,
  analyzeTopology,
  MeshTopology,
  translateMesh,
} from '../core/meshUtils';
import {
  createMultiMaterialShader,
  updateShaderPalette,
} from '../core/multiMaterialShader';
import {
  applyPrecisionEditTriangles,
  applyToolheadToTriangles,
  buildScreenVisibilityBuffer,
  collectAreaTrianglesInScreenRegion,
  collectAxisRangeTriangles,
  collectBrushTrianglesBVH,
  collectSmartFillTriangles,
  paintSphereBrushBVH,
  ScreenVisibilityBuffer,
  smartFillByAngle,
} from '../core/paintEngine';
import {
  ActiveTool,
  EditableMeshData,
  RangeAxis,
  RangeDimensionOverlay,
  SmartFillMode,
  ToolheadId,
  ToolheadSlot,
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
  pickPlatePointMode: boolean;
  onMoveModelToPlatePoint: (x: number, y: number) => void;
  onHoverInfo: (info: string | null) => void;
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

  ctx.textAlign = 'right';
  ctx.fillStyle = 'rgba(6, 182, 212, 0.55)';
  ctx.font = '600 18px "JetBrains Mono", monospace';
  ctx.fillText('4-TOOLHEAD INDEPENDENT • NO PURGE TOWER', size - 26, size - 26);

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
    pickPlatePointMode,
    onMoveModelToPlatePoint,
    onHoverInfo,
  } = props;

  const containerRef = useRef<HTMLDivElement>(null);
  const [camQuat, setCamQuat] = useState(() => new THREE.Quaternion());
  const [areaDragPts, setAreaDragPts] = useState<Array<{ x: number; y: number }>>([]);

  // Mutable refs for Three.js scene objects & latest props in event handlers
  const propsRef = useRef(props);
  propsRef.current = props;

  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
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

  // Active stroke working buffer
  const strokeWorkingMeshRef = useRef<EditableMeshData | null>(null);
  const isPaintingStrokeRef = useRef(false);
  const lastPreviewFaceRef = useRef<string>('');
  const lastPreviewCountRef = useRef<number>(0);
  const smartFillFuncsRef = useRef({ collectSmartFillTriangles, smartFillByAngle });
  smartFillFuncsRef.current = { collectSmartFillTriangles, smartFillByAngle };

  // Smart Fill By-Angle hold-and-drag area selection buffers
  const anglePressRef = useRef<{
    startX: number;
    startY: number;
    isDraggingArea: boolean;
    hitFaceIndex: number | null;
  } | null>(null);
  const areaDragPtsRef = useRef<Array<{ x: number; y: number }>>([]);
  const areaVisBufRef = useRef<ScreenVisibilityBuffer | null>(null);

  // Interactive 3D range-point pick state + live CAD axis dimension preview
  const rangeHoverPointRef = useRef<[number, number, number] | null>(null);
  const rangeDimsGroupRef = useRef<THREE.Group | null>(null);
  const modelCenterRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 0, 20));
  const syncRangeDimsRef = useRef<() => void>(() => {});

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

    const applyBrushStrokeAtHit = (hit: THREE.Intersection) => {
      const p = propsRef.current;
      if (!strokeWorkingMeshRef.current) {
        strokeWorkingMeshRef.current = cloneMeshData(p.meshData);
      }
      const working = strokeWorkingMeshRef.current;
      const faceNormals = faceNormalsRef.current;

      if (p.activeTool === 'triangle' && hit.faceIndex != null) {
        let targets: number[];
        if (p.precisionBrushRadius > 0.01 && hit.face) {
          targets = collectBrushTrianglesBVH(
            working,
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
        const changedTris = applyPrecisionEditTriangles(
          working,
          targets,
          p.activeToolhead,
          p.precisionEditMode === 'erase',
          p.selectedModelMask
        );
        if (changedTris.length > 0) {
          const attr = mainMesh.geometry.getAttribute('aToolhead') as THREE.BufferAttribute;
          if (attr) {
            for (let i = 0; i < changedTris.length; i++) {
              const t = changedTris[i];
              const v = working.faceToolheads[t];
              const idx = t * 3;
              attr.setX(idx, v);
              attr.setX(idx + 1, v);
              attr.setX(idx + 2, v);
            }
            attr.needsUpdate = true;
          }
        }
        return;
      }

      if (p.activeTool === 'brush' && hit.face) {
        const changed = paintSphereBrushBVH(
          working,
          bvhRef.current,
          faceNormals,
          hit.point,
          hit.face.normal,
          p.brushRadius,
          p.brushAngleFalloff,
          p.activeToolhead,
          p.selectedModelMask
        );
        if (changed) {
          const attr = mainMesh.geometry.getAttribute('aToolhead') as THREE.BufferAttribute;
          if (attr) {
            const arr = attr.array as Float32Array;
            const triCount = working.faceToolheads.length;
            for (let t = 0; t < triCount; t++) {
              const v = working.faceToolheads[t];
              arr[t * 3] = v;
              arr[t * 3 + 1] = v;
              arr[t * 3 + 2] = v;
            }
            attr.needsUpdate = true;
          }
        }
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

      // Smart Fill -> By Angle: single click fills by angle threshold; hold & drag selects area and paints on release
      if (
        p.activeTool === 'fill' &&
        p.fillMode === 'angle' &&
        e.button === 0 &&
        !e.altKey
      ) {
        updatePointer(e);
        const hit = raycastModelBVH();
        const rect = renderer.domElement.getBoundingClientRect();
        const pt = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        anglePressRef.current = {
          startX: pt.x,
          startY: pt.y,
          isDraggingArea: false,
          hitFaceIndex: hit && hit.faceIndex != null ? hit.faceIndex : null,
        };
        areaDragPtsRef.current = [pt];
        areaVisBufRef.current = null;
        controls.enabled = false;
        return;
      }

      // Right/middle click, Alt+Left, or non-stroke tools (orbit, height, texture) always orbit
      if (
        e.button !== 0 ||
        e.altKey ||
        p.activeTool === 'orbit' ||
        p.activeTool === 'height' ||
        p.activeTool === 'texture'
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
        strokeWorkingMeshRef.current = cloneMeshData(p.meshData);
        applyBrushStrokeAtHit(hit);
      } else if (p.activeTool === 'fill' && hit.faceIndex != null) {
        if (p.selectedModelMask && p.selectedModelMask[hit.faceIndex] === 0) {
          return;
        }
        if (!topologyRef.current && p.meshData.positions.length >= 9) {
          topologyRef.current = analyzeTopology(p.meshData.positions);
        }
        if (topologyRef.current) {
          const working = cloneMeshData(p.meshData);
          const res = smartFillFuncsRef.current.smartFillByAngle(
            working,
            topologyRef.current,
            faceNormalsRef.current,
            hit.faceIndex,
            p.fillAngleThreshold,
            p.activeToolhead,
            p.fillMatchColor,
            p.fillMode,
            82,
            bvhRef.current,
            null,
            null,
            p.selectedModelMask
          );
          if (res.changed) {
            const label =
              p.fillMode === 'part'
                ? `Smart Fill Part (${res.paintedCount} faces)`
                : `Smart Fill (${res.paintedCount} faces)`;
            p.onCommitMesh(working, label);
          }
        }
      }
    };

    const setPreviewTriangles = (triIndices: ArrayLike<number> | null) => {
      lastPreviewCountRef.current = triIndices ? triIndices.length : 0;
      const attr = mainMesh.geometry.getAttribute('aPreview') as THREE.BufferAttribute | undefined;
      if (!attr) return;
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

    const collectFromCursorArea = (
      pts: Array<{ x: number; y: number }>,
      p: Viewport3DProps,
      seedFaceIndex: number | null
    ): Int32Array => {
      if (pts.length < 2) return new Int32Array(0);
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      camera.updateMatrixWorld();
      const vp = new THREE.Matrix4().multiplyMatrices(
        camera.projectionMatrix,
        camera.matrixWorldInverse
      );
      if (!areaVisBufRef.current) {
        areaVisBufRef.current = buildScreenVisibilityBuffer(
          p.meshData,
          vp.elements,
          w,
          h,
          p.hiddenModelMask
        );
      }
      if (seedFaceIndex !== null && !topologyRef.current && p.meshData.positions.length >= 9) {
        topologyRef.current = analyzeTopology(p.meshData.positions);
      }
      const a = pts[0];
      const b = pts[pts.length - 1];
      return collectAreaTrianglesInScreenRegion(
        p.meshData,
        faceNormalsRef.current,
        vp.elements,
        [camera.position.x, camera.position.y, camera.position.z],
        w,
        h,
        {
          shape: 'box',
          minX: Math.min(a.x, b.x),
          minY: Math.min(a.y, b.y),
          maxX: Math.max(a.x, b.x),
          maxY: Math.max(a.y, b.y),
        },
        {
          frontFacingOnly: true,
          occludeHidden: true,
          visibilityBuffer: areaVisBufRef.current,
          allowedMask: p.selectedModelMask,
          hiddenMask: p.hiddenModelMask,
          seedFaceIndex,
          topology: topologyRef.current,
        }
      );
    };

    const onPointerMove = (e: PointerEvent) => {
      const p = propsRef.current;
      if (anglePressRef.current) {
        const press = anglePressRef.current;
        const rect = renderer.domElement.getBoundingClientRect();
        const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
        const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
        if (!press.isDraggingArea && Math.hypot(x - press.startX, y - press.startY) >= 5) {
          press.isDraggingArea = true;
        }
        if (press.isDraggingArea) {
          const pts = [{ x: press.startX, y: press.startY }, { x, y }];
          areaDragPtsRef.current = pts;
          setAreaDragPts(pts);
          const live = collectFromCursorArea(pts, p, press.hitFaceIndex);
          setPreviewTriangles(live);
          p.onHoverInfo(
            `Selecting area: ${live.length.toLocaleString()} tris highlighted — release to paint`
          );
        }
        return;
      }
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
              const sig = `fill|${p.fillMode}|${hit.faceIndex}|${p.fillAngleThreshold}|${p.fillMatchColor}`;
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
                  p.selectedModelMask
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
        const thIdx =
          hit.faceIndex != null ? p.meshData.faceToolheads[hit.faceIndex] ?? 0 : 0;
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
      if (anglePressRef.current) {
        const press = anglePressRef.current;
        anglePressRef.current = null;
        const pts = areaDragPtsRef.current;
        areaDragPtsRef.current = [];
        setAreaDragPts([]);
        lastPreviewFaceRef.current = '';
        setPreviewTriangles(null);
        const p = propsRef.current;
        p.onHoverInfo(null);

        if (press.isDraggingArea && pts.length >= 2) {
          const selected = collectFromCursorArea(pts, p, press.hitFaceIndex);
          areaVisBufRef.current = null;
          if (selected.length > 0) {
            const working = cloneMeshData(p.meshData);
            const res = applyToolheadToTriangles(
              working,
              selected,
              p.activeToolhead,
              p.selectedModelMask
            );
            if (res.changed) {
              p.onCommitMesh(working, `Smart Fill Area (${res.paintedCount} faces)`);
            }
          }
        } else {
          areaVisBufRef.current = null;
          if (
            press.hitFaceIndex !== null &&
            (!p.selectedModelMask || p.selectedModelMask[press.hitFaceIndex] !== 0)
          ) {
            if (!topologyRef.current && p.meshData.positions.length >= 9) {
              topologyRef.current = analyzeTopology(p.meshData.positions);
            }
            if (topologyRef.current) {
              const working = cloneMeshData(p.meshData);
              const res = smartFillFuncsRef.current.smartFillByAngle(
                working,
                topologyRef.current,
                faceNormalsRef.current,
                press.hitFaceIndex,
                p.fillAngleThreshold,
                p.activeToolhead,
                p.fillMatchColor,
                p.fillMode,
                82,
                bvhRef.current,
                null,
                null,
                p.selectedModelMask
              );
              if (res.changed) {
                p.onCommitMesh(working, `Smart Fill (${res.paintedCount} faces)`);
              }
            }
          }
        }
        return;
      }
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

      if (isPaintingStrokeRef.current && strokeWorkingMeshRef.current) {
        isPaintingStrokeRef.current = false;
        const committed = strokeWorkingMeshRef.current;
        strokeWorkingMeshRef.current = null;
        const p = propsRef.current;
        const label =
          p.activeTool === 'triangle'
            ? p.precisionEditMode === 'erase'
              ? 'Precision Edit Erase'
              : 'Precision Edit Paint'
            : 'Brush Paint';
        p.onCommitMesh(committed, label);
      }
    };

    const dom = renderer.domElement;
    const onPointerLeave = () => {
      if (anglePressRef.current) return;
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

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = Math.max(1, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const resizeObserver = new ResizeObserver(onResize);
    resizeObserver.observe(container);

    let rafId = 0;
    let lastQuatCheck = 0;
    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      if (shaderMatRef.current) {
        shaderMatRef.current.uniforms.uTime.value = now * 0.001;
      }
      if (now - lastQuatCheck > 40) {
        lastQuatCheck = now;
        setCamQuat(camera.quaternion.clone());
      }
      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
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
      secMat.dispose();
      renderer.dispose();
      if (dom.parentElement === container) {
        container.removeChild(dom);
      }
    };
  }, []);

  // Rebuild Geometry + BVH when positions change; fast in-place attribute update on paint-only commits
  useEffect(() => {
    const mainMesh = mainMeshRef.current;
    const wireMesh = wireframeRef.current;
    if (!mainMesh || !wireMesh) return;

    lastPreviewFaceRef.current = '';
    lastPreviewCountRef.current = 0;

    if (prevPositionsRef.current === meshData.positions && mainMesh.geometry.getAttribute('aToolhead')) {
      const attr = mainMesh.geometry.getAttribute('aToolhead') as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      const triCount = meshData.faceToolheads.length;
      for (let t = 0; t < triCount; t++) {
        const v = meshData.faceToolheads[t];
        arr[t * 3] = v;
        arr[t * 3 + 1] = v;
        arr[t * 3 + 2] = v;
      }
      attr.needsUpdate = true;
      return;
    }

    prevPositionsRef.current = meshData.positions;
    topologyRef.current = null;

    const geo = buildViewportGeometry(meshData, SNAPMAKER_U1.overhangThresholdDeg);
    geo.computeBoundingBox();
    if (geo.boundingBox) {
      geo.boundingBox.getCenter(modelCenterRef.current);
    }
    const oldGeo = mainMesh.geometry;
    mainMesh.geometry = geo;
    oldGeo.dispose();

    // Build BVH with indirect:true so triangle indices match original meshData.faceToolheads 1:1
    const triCount = Math.floor(meshData.positions.length / 9);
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
      oldWire.dispose();
    } else {
      const oldWire = wireMesh.geometry;
      wireMesh.geometry = new THREE.BufferGeometry();
      oldWire.dispose();
    }
  }, [meshData]);

  // Clear stale hover preview when switching tools or tool settings
  useEffect(() => {
    lastPreviewFaceRef.current = '';
    lastPreviewCountRef.current = 0;
    rangeHoverPointRef.current = null;
    moveDragRef.current = null;
    anglePressRef.current = null;
    areaDragPtsRef.current = [];
    areaVisBufRef.current = null;
    setAreaDragPts([]);
    syncRangeDimsRef.current();
    const mainMesh = mainMeshRef.current;
    if (!mainMesh) return;
    const attr = mainMesh.geometry.getAttribute('aPreview') as THREE.BufferAttribute | undefined;
    if (attr) {
      (attr.array as Float32Array).fill(0);
      attr.needsUpdate = true;
    }
  }, [activeTool, activeToolhead, brushRadius, brushAngleFalloff, precisionEditMode, precisionBrushRadius, fillMode, fillAngleThreshold, fillMatchColor, selectedModelMask, pickModelMode, pickRangePoint, pickPlatePointMode]);

  // Sync CAD dimension overlays for picked Range Paint spans
  useEffect(() => {
    syncRangeDimsRef.current();
  }, [rangeDimensions, toolheads, activeToolhead, meshData, pickRangePoint]);

  // Sync active model isolation mask & hidden model visibility into GPU `aModelDim`
  // (2 = hidden/discard, 1 = dimmed/non-selected, 0 = active)
  useEffect(() => {
    const mainMesh = mainMeshRef.current;
    if (!mainMesh) return;
    const attr = mainMesh.geometry.getAttribute('aModelDim') as THREE.BufferAttribute | undefined;
    if (!attr) return;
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
    const wireMesh = wireframeRef.current;
    const mainMesh = mainMeshRef.current;
    if (wireMesh && mainMesh) {
      wireMesh.visible = showWireframe;
      if (showWireframe && wireMesh.geometry.attributes.position === undefined && mainMesh.geometry.attributes.position) {
        const wireGeo = new THREE.WireframeGeometry(mainMesh.geometry);
        const oldWire = wireMesh.geometry;
        wireMesh.geometry = wireGeo;
        oldWire.dispose();
      }
    }
  }, [showBuildPlate, showBuildVolume, showWireframe]);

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
      {activeTool === 'fill' &&
        fillMode === 'angle' &&
        areaDragPts.length >= 2 && (
          <svg className="cursor-area-overlay" aria-hidden="true">
            <rect
              x={Math.min(areaDragPts[0].x, areaDragPts[areaDragPts.length - 1].x)}
              y={Math.min(areaDragPts[0].y, areaDragPts[areaDragPts.length - 1].y)}
              width={Math.abs(areaDragPts[areaDragPts.length - 1].x - areaDragPts[0].x)}
              height={Math.abs(areaDragPts[areaDragPts.length - 1].y - areaDragPts[0].y)}
              fill="rgba(34, 211, 238, 0.14)"
              stroke="#22d3ee"
              strokeWidth={2}
              strokeDasharray="6 4"
            />
          </svg>
        )}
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
