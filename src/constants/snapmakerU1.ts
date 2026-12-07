import { ToolheadSlot } from '../types/studio';

export const SNAPMAKER_U1 = {
  name: 'Snapmaker U1',
  buildVolume: {
    x: 270, // mm
    y: 270, // mm
    z: 270, // mm
  },
  toolheadCount: 4,
  overhangThresholdDeg: 45,
  nozzleDiameterMm: 0.4,
} as const;

export const DEFAULT_TOOLHEADS: ToolheadSlot[] = [
  {
    id: 0,
    code: 'T0',
    extruderNumber: 1,
    name: 'Arctic White',
    color: '#F1F5F9',
    filament: 'PLA',
  },
  {
    id: 1,
    code: 'T1',
    extruderNumber: 2,
    name: 'Snapmaker Cyan',
    color: '#06B6D4',
    filament: 'PLA',
  },
  {
    id: 2,
    code: 'T2',
    extruderNumber: 3,
    name: 'Signal Orange',
    color: '#F97316',
    filament: 'PLA',
  },
  {
    id: 3,
    code: 'T3',
    extruderNumber: 4,
    name: 'Carbon Slate',
    color: '#475569',
    filament: 'PLA',
  },
];

export interface FilamentSwatchDef {
  hex: string;
  name: string;
}

export interface FilamentPaletteDef {
  id: string;
  name: string;
  swatches: FilamentSwatchDef[];
}

export const STUDIO_FILAMENT_SWATCHES: FilamentSwatchDef[] = [
  { hex: '#F8FAFC', name: 'Arctic White' },
  { hex: '#CBD5E1', name: 'Light Silver' },
  { hex: '#64748B', name: 'Steel Slate' },
  { hex: '#1E293B', name: 'Charcoal' },
  { hex: '#09090B', name: 'Onyx Black' },
  { hex: '#D6C7B2', name: 'Warm Beige' },
  { hex: '#EF4444', name: 'Coral Red' },
  { hex: '#DC2626', name: 'Crimson Red' },
  { hex: '#F97316', name: 'Signal Orange' },
  { hex: '#F59E0B', name: 'Amber Gold' },
  { hex: '#EAB308', name: 'Sunburst Yellow' },
  { hex: '#84CC16', name: 'Lime Green' },
  { hex: '#22C55E', name: 'Grass Green' },
  { hex: '#10B981', name: 'Emerald' },
  { hex: '#14B8A6', name: 'Deep Teal' },
  { hex: '#06B6D4', name: 'Snapmaker Cyan' },
  { hex: '#0EA5E9', name: 'Sky Blue' },
  { hex: '#3B82F6', name: 'Cobalt Blue' },
  { hex: '#6366F1', name: 'Indigo' },
  { hex: '#8B5CF6', name: 'Violet' },
  { hex: '#A855F7', name: 'Royal Purple' },
  { hex: '#EC4899', name: 'Magenta Rose' },
  { hex: '#92400E', name: 'Cocoa Brown' },
  { hex: '#D97706', name: 'Bronze Ochre' },
];

export const FILAMENT_PRESETS: string[] = STUDIO_FILAMENT_SWATCHES.map((s) => s.hex);

export const FILAMENT_PRESET_PALETTES: FilamentPaletteDef[] = [
  {
    id: 'studio',
    name: 'Studio Filament (24)',
    swatches: STUDIO_FILAMENT_SWATCHES,
  },
  {
    id: 'matte-earth',
    name: 'Matte & Earth PLA',
    swatches: [
      { hex: '#F5F0E6', name: 'Matte Ivory' },
      { hex: '#DDD6C5', name: 'Warm Sand' },
      { hex: '#B89F80', name: 'Natural Wood' },
      { hex: '#8D6E63', name: 'Clay Taupe' },
      { hex: '#5D4037', name: 'Dark Walnut' },
      { hex: '#C2593F', name: 'Terracotta' },
      { hex: '#D9822B', name: 'Desert Ochre' },
      { hex: '#6B8E23', name: 'Olive Moss' },
      { hex: '#84A98C', name: 'Matte Sage' },
      { hex: '#354F52', name: 'Pine Slate' },
      { hex: '#4A6FA5', name: 'Denim Blue' },
      { hex: '#2B2D42', name: 'Matte Charcoal' },
      { hex: '#18181B', name: 'Matte Black' },
    ],
  },
  {
    id: 'pastel-pop',
    name: 'Pastel & Vivid PLA',
    swatches: [
      { hex: '#FFFFFF', name: 'Pure White' },
      { hex: '#FDE68A', name: 'Lemon Cream' },
      { hex: '#FDBA74', name: 'Peach Cream' },
      { hex: '#FDA4AF', name: 'Blush Rose' },
      { hex: '#F472B6', name: 'Bubblegum Pink' },
      { hex: '#C084FC', name: 'Soft Lavender' },
      { hex: '#93C5FD', name: 'Baby Blue' },
      { hex: '#67E8F9', name: 'Ice Cyan' },
      { hex: '#6EE7B7', name: 'Mint Green' },
      { hex: '#A3E635', name: 'Neon Lime' },
      { hex: '#FACC15', name: 'Neon Yellow' },
      { hex: '#FB7185', name: 'Flamingo Coral' },
      { hex: '#1E293B', name: 'Deep Navy' },
    ],
  },
];

/**
 * PrusaSlicer / OrcaSlicer / Bambu Studio TriangleSelector hex tokens
 * for unsplit whole-triangle extruder assignment (1-based extruder 1..4).
 */
export const SLICER_PAINT_COLOR_CODES: Record<0 | 1 | 2 | 3, string> = {
  0: '4',  // Extruder 1 (T0)
  1: '8',  // Extruder 2 (T1)
  2: '0C', // Extruder 3 (T2)
  3: '1C', // Extruder 4 (T3)
};
