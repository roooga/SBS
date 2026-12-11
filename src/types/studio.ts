export type ToolheadId = 0 | 1 | 2 | 3;

export type FilamentType = 'PLA' | 'PETG' | 'TPU' | 'ABS';

export interface ToolheadSlot {
  id: ToolheadId;
  code: 'T0' | 'T1' | 'T2' | 'T3';
  extruderNumber: 1 | 2 | 3 | 4;
  name: string;
  color: string;
  filament: FilamentType;
}

export type ToolCategory = 'create' | 'paint' | 'prep';

export type ActiveTool =
  | 'orbit'
  | 'brush'
  | 'fill'
  | 'height'
  | 'triangle'
  | 'texture'
  | 'transform'
  | 'ai-assist';

export type TextureProjectionMode = 'triplanar-smooth' | 'wrap360' | 'planar';

export interface TexturePatternDef {
  id: string;
  name: string;
  defaultScaleMm: number;
  colorLevels: 2 | 3 | 4;
  description: string;
}

export interface CustomTextureTile {
  name: string;
  width: number;
  height: number;
  /** Quantized pattern tone indices (0..colorCount-1) per pixel */
  levels: Uint8Array;
  /** Detected or user-selected color count in this texture (1..4) */
  colorCount?: 1 | 2 | 3 | 4;
  previewDataUrl?: string;
  /** Active dominant RGB hex colors used for texture quantization */
  extractedColors?: string[];
  /** Closest filament palette colors mapped to active Toolheads T0..T(colorCount-1) */
  matchedPaletteColors?: string[];
  /** Full list of extracted colors discovered in the uploaded image before user filtering */
  baseExtractedColors?: string[];
  /** Per-extracted-color checkbox mask matching `baseExtractedColors` */
  enabledColors?: boolean[];
  /** Cached RGBA pixels at tile resolution for instant re-quantization when checkboxes change */
  rawRgba?: Uint8ClampedArray;
  /** ID of the filament palette used for snapping (or 'exact') */
  matchedPaletteId?: string;
}

export type PrimitiveType = 'cube' | 'sphere' | 'cylinder' | 'cone' | 'torus' | 'text';

export type BooleanOp = 'union' | 'subtract' | 'intersect';

export type SmartFillMode = 'smart' | 'part' | 'angle';

export type CursorAreaShape = 'box' | 'lasso';

export type RangeAxis = 'x' | 'y' | 'z';

export interface RangeBand {
  id: string;
  min: number;
  max: number;
  toolhead: ToolheadId;
}

export interface RangeDimensionOverlay {
  id: string;
  bandId: string;
  axis: RangeAxis;
  p1?: [number, number, number];
  p2?: [number, number, number];
  min: number;
  max: number;
  toolhead: ToolheadId;
}

export interface HeightBand {
  id: string;
  minZ: number;
  maxZ: number;
  toolhead: ToolheadId;
}

export interface MirrorAxes {
  x: boolean;
  y: boolean;
  z: boolean;
}

export interface MeshStats {
  triangleCount: number;
  vertexCount: number;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  dimensions: [number, number, number]; // X, Y (depth), Z (height in print space!)
  toolheadTriangles: [number, number, number, number];
  overhangTriangles: number;
  nonManifoldEdges: number;
  invertedNormals: number;
  shellCount: number;
  partCount: number;
  fitsBuildVolume: boolean;
}

export interface PlateModelInfo {
  id: number;
  source: 'part' | 'shell';
  name: string;
  triangleCount: number;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  dimensions: [number, number, number];
  dominantToolhead: ToolheadId;
}

export interface SlotStrokeDelta {
  triIndices: Uint32Array;
  prevSlots: Int8Array | Uint8Array;
  nextSlots: Int8Array | Uint8Array;
  prevManual: Uint8Array;
  nextManual: Uint8Array;
  prevFrozenRgb?: Uint8Array;
  nextFrozenRgb?: Uint8Array;
  prevFrozenHas?: Uint8Array;
  nextFrozenHas?: Uint8Array;
}

export interface ViewportPerfMetrics {
  paintMs: number;
  uploadMs: number;
  renderMs: number;
}

export interface ViewportRuntimeError {
  source: 'paint' | 'upload' | 'render' | 'slot-mismatch' | 'boundary' | 'remount-loop';
  message: string;
  stack?: string;
}

export interface EditableMeshData {
  name: string;
  /** Non-indexed triangle positions in print space (Z-up: X, Y depth, Z height) — 9 floats per tri */
  positions: Float32Array;
  /** Per-triangle toolhead index (0..3) — synced mirror of triangleSlot for compatibility */
  faceToolheads: Uint8Array;
  /** Single source of truth per-triangle slot index (-1 unassigned, 0..3 slot) — owned by model */
  triangleSlot?: Int8Array | Uint8Array;
  /** Per-triangle flag (1 = edited by hand tool, 0 = auto/AI) — survives re-cluster until cleared */
  triangleManual?: Uint8Array;
  /** Optional per-triangle imported/initial toolhead index (0..3) used to restore original colors when erasing */
  originalToolheads?: Uint8Array;
  /** Optional per-triangle imported part ID (1..N) to separate touching imported components */
  faceParts?: Uint32Array;
  /** Optional human-readable names keyed by `faceParts` ID */
  facePartNames?: Record<number, string>;
}

export interface VoxelCell {
  x: number;
  y: number;
  z: number;
  toolhead: ToolheadId;
}

export interface VoxelSceneState {
  voxelSize: number; // mm per voxel
  cells: Map<string, ToolheadId>; // key = `${x},${y},${z}`
}
