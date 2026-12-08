import { ToolheadSlot } from '../types/studio';
import { U1_04_PRESET_DELTAS, U1_BASE_PROCESS_TEMPLATE } from './u1Templates';

export interface Imported3MFPrintSettings {
  rawProjectSettings?: Record<string, unknown>;
  objectOverrides?: Record<string, string>;
  sourceApplication?: string;
  sourcePrinterName?: string;
}

export interface AdaptedU1SettingsResult {
  projectSettings: Record<string, unknown>;
  objectOverrides: Record<string, string>;
  sourcePrinter: string | null;
  isNativeU1Source: boolean;
  preservedSummary: string[];
  adaptations: string[];
}

const VALID_U1_BED_TYPES = new Set([
  'Textured PEI Plate',
  'Smooth PEI Plate',
  'Cool Plate',
  'High Temp Plate',
  'Graphic Effect Plate',
]);

// Machine / slicer / object meta keys blocked from object-level overrides & system diffs
const STRUCTURAL_OBJECT_META_KEYS = new Set([
  'name',
  'extruder',
  'face_count',
  'matrix',
  'source_file',
  'source_object_id',
  'source_volume_id',
  'wipe_tower',
  'enable_prime_tower',
]);

const NON_PROCESS_DIFF_KEYS = new Set([
  'printer_model',
  'printer_settings_id',
  'printer_inherits',
  'printer_variant',
  'printer_structure',
  'printer_technology',
  'printer_notes',
  'nozzle_diameter',
  'printable_area',
  'printable_height',
  'bed_exclude_area',
  'curr_bed_type',
  'default_bed_type',
  'default_print_profile',
  'default_filament_profile',
  'print_settings_id',
  'inherits',
  'inherits_group',
  'different_settings_to_system',
  'version',
  'from',
  'name',
  'wipe_tower_x',
  'wipe_tower_y',
  'extruder_clearance_height_to_rod',
  'extruder_clearance_height_to_lid',
  'extruder_clearance_radius',
  'head_wrap_detect_zone',
  'single_extruder_multi_material',
  'single_extruder_multi_material_priming',
  'enable_long_retraction_when_cut',
  'enable_filament_ramming',
  'enable_arc_fitting',
  'ooze_prevention',
  'standby_temperature_delta',
  'tool_change_temprature_wait',
  'preheat_steps',
  'preheat_time',
  'cooling_tube_length',
  'cooling_tube_retraction',
  'parking_pos_retraction',
  'extra_loading_move',
  'gcode_flavor',
  'accel_to_decel_enable',
  'enable_exclude_object',
  'gcode_label_objects',
  'emit_machine_limits_to_gcode',
  'flush_volumes_matrix',
  'flush_volumes_vector',
  'wiping_volumes_extruders',
  'flush_multiplier',
  'purge_in_prime_tower',
  'upward_compatible_machine',
  'print_compatible_printers',
  'compatible_printers',
  'setting_id',
  'is_custom_defined',
  'thumbnails',
  'thumbnails_format',
  'filename_format',
]);

// Baseline tuning keys preserved only if explicitly modified in source different_settings_to_system[0]
const U1_TUNING_BASELINE_KEYS = new Set([
  'default_acceleration',
  'inner_wall_acceleration',
  'outer_wall_acceleration',
  'top_surface_acceleration',
  'travel_acceleration',
  'initial_layer_acceleration',
  'bridge_acceleration',
  'internal_solid_infill_acceleration',
  'sparse_infill_acceleration',
  'travel_jerk',
  'default_jerk',
  'infill_jerk',
  'initial_layer_jerk',
  'inner_wall_jerk',
  'outer_wall_jerk',
  'top_surface_jerk',
  'wipe_speed',
  'role_based_wipe_speed',
  'bridge_flow',
  'elefant_foot_compensation',
  'elefant_foot_compensation_layers',
  'ensure_vertical_shell_thickness',
  'max_bridge_length',
  'skeleton_infill_density',
  'skeleton_infill_line_width',
  'skin_infill_density',
  'skin_infill_line_width',
  'seam_slope_conditional',
  'seam_slope_inner_walls',
  'seam_slope_min_length',
  'seam_slope_start_height',
]);

interface U1ProcessPresetDef {
  id: string;
  mappedBase: string;
  layerHeight: string;
}

const U1_04_PROFILES_BY_SOURCE_BASE: Record<string, U1ProcessPresetDef> = {
  '0.08mm Extra Fine': { id: '0.08mm-extra-fine', mappedBase: '0.08 Extra Fine', layerHeight: '0.08' },
  '0.08mm High Quality': { id: '0.08mm-high-quality', mappedBase: '0.08 High Quality', layerHeight: '0.08' },
  '0.12mm Fine': { id: '0.12mm-fine', mappedBase: '0.12 Fine', layerHeight: '0.12' },
  '0.12mm High Quality': { id: '0.12mm-high-quality', mappedBase: '0.12 High Quality', layerHeight: '0.12' },
  '0.16mm High Quality': { id: '0.16mm-high-quality', mappedBase: '0.16 High Quality', layerHeight: '0.16' },
  '0.16mm Optimal': { id: '0.16mm-optimal', mappedBase: '0.16 Optimal', layerHeight: '0.16' },
  '0.20mm Standard': { id: '0.20mm-standard', mappedBase: '0.20 Standard', layerHeight: '0.20' },
  '0.20mm Strength': { id: '0.20mm-strength', mappedBase: '0.20 Strength', layerHeight: '0.20' },
  '0.24mm Draft': { id: '0.24mm-draft', mappedBase: '0.24 Draft', layerHeight: '0.24' },
  '0.28mm Extra Draft': { id: '0.28mm-extra-draft', mappedBase: '0.28 Extra Draft', layerHeight: '0.28' },
};

const U1_04_LAYER_FALLBACKS: Record<string, string> = {
  '0.08': '0.08mm-high-quality',
  '0.12': '0.12mm-high-quality',
  '0.16': '0.16mm-high-quality',
  '0.20': '0.20mm-standard',
  '0.24': '0.24mm-draft',
  '0.28': '0.28mm-extra-draft',
};

interface GenericMaterialDefaults {
  type: 'PLA' | 'PETG' | 'TPU' | 'ABS' | 'ASA' | 'PA' | 'PC';
  preset: string;
  density: string;
  flowRatio: string;
  maxVolumetricSpeed: string;
  nozzleTemp: string;
  nozzleTempLow: string;
  nozzleTempHigh: string;
  coolPlateTemp: string;
  hotPlateTemp: string;
  texturedPlateTemp: string;
  engPlateTemp: string;
  supertackPlateTemp: string;
  graphicPlateTemp: string;
  fanMin: string;
  fanMax: string;
  fanCoolingLayerTime: string;
  closeFanFirstLayers: string;
  overhangFanSpeed: string;
  overhangFanThreshold: string;
  additionalCoolingFanSpeed: string;
  duringPrintExhaustFan: string;
  completePrintExhaustFan: string;
  slowDownLayerTime: string;
  slowDownMinSpeed: string;
  pressureAdvance: string;
  vitrificationTemp: string;
  retractionLength: string;
  longRetractionsWhenCut: string;
  retractionDistWhenCut: string;
  coolingFinalSpeed: string;
  coolingInitialSpeed: string;
  coolingMoves: string;
  loadingSpeed: string;
  loadingSpeedStart: string;
  unloadingSpeed: string;
  unloadingSpeedStart: string;
  rammingFlow: string;
  rammingVolume: string;
  endGcode: string;
}

const DEFAULT_PLA_PROFILE: GenericMaterialDefaults = {
  type: 'PLA',
  preset: 'Generic PLA',
  density: '1.27',
  flowRatio: '0.98',
  maxVolumetricSpeed: '21',
  nozzleTemp: '220',
  nozzleTempLow: '190',
  nozzleTempHigh: '240',
  coolPlateTemp: '35',
  hotPlateTemp: '55',
  texturedPlateTemp: '55',
  engPlateTemp: '0',
  supertackPlateTemp: '35',
  graphicPlateTemp: '55',
  fanMin: '100',
  fanMax: '100',
  fanCoolingLayerTime: '100',
  closeFanFirstLayers: '1',
  overhangFanSpeed: '100',
  overhangFanThreshold: '50%',
  additionalCoolingFanSpeed: '100',
  duringPrintExhaustFan: '100',
  completePrintExhaustFan: '100',
  slowDownLayerTime: '10',
  slowDownMinSpeed: '20',
  pressureAdvance: '0.02',
  vitrificationTemp: '45',
  retractionLength: '0.5',
  longRetractionsWhenCut: 'nil',
  retractionDistWhenCut: 'nil',
  coolingFinalSpeed: '3.4',
  coolingInitialSpeed: '2.2',
  coolingMoves: '4',
  loadingSpeed: '28',
  loadingSpeedStart: '3',
  unloadingSpeed: '90',
  unloadingSpeedStart: '100',
  rammingFlow: '10',
  rammingVolume: '0.5',
  endGcode: '; filament end gcode \nM106 P3 S0\n',
};

const MATERIAL_PROFILE_TABLE: Record<string, GenericMaterialDefaults> = {
  PLA: DEFAULT_PLA_PROFILE,
  PETG: {
    ...DEFAULT_PLA_PROFILE,
    type: 'PETG',
    preset: 'Generic PETG',
    density: '1.25',
    flowRatio: '0.95',
    maxVolumetricSpeed: '12',
    nozzleTemp: '255',
    nozzleTempLow: '230',
    nozzleTempHigh: '270',
    coolPlateTemp: '0',
    hotPlateTemp: '80',
    texturedPlateTemp: '80',
    engPlateTemp: '80',
    supertackPlateTemp: '35',
    graphicPlateTemp: '0',
    fanMin: '40',
    fanMax: '90',
    fanCoolingLayerTime: '30',
    closeFanFirstLayers: '3',
    overhangFanSpeed: '90',
    overhangFanThreshold: '10%',
    additionalCoolingFanSpeed: '0',
    duringPrintExhaustFan: '70',
    completePrintExhaustFan: '70',
    slowDownLayerTime: '12',
    pressureAdvance: '0.04',
    vitrificationTemp: '70',
    retractionLength: 'nil',
    longRetractionsWhenCut: '1',
    retractionDistWhenCut: '18',
    rammingFlow: '15',
    endGcode: '',
  },
  TPU: {
    ...DEFAULT_PLA_PROFILE,
    type: 'TPU',
    preset: 'Generic TPU',
    density: '1.21',
    flowRatio: '1',
    maxVolumetricSpeed: '3.5',
    nozzleTemp: '230',
    nozzleTempLow: '200',
    nozzleTempHigh: '250',
    hotPlateTemp: '45',
    texturedPlateTemp: '45',
    fanMin: '80',
    fanMax: '100',
    pressureAdvance: '0.06',
    vitrificationTemp: '60',
  },
  ABS: {
    ...DEFAULT_PLA_PROFILE,
    type: 'ABS',
    preset: 'Generic ABS',
    density: '1.05',
    flowRatio: '0.95',
    maxVolumetricSpeed: '16',
    nozzleTemp: '260',
    nozzleTempLow: '240',
    nozzleTempHigh: '280',
    coolPlateTemp: '0',
    hotPlateTemp: '90',
    texturedPlateTemp: '90',
    engPlateTemp: '90',
    fanMin: '10',
    fanMax: '40',
    additionalCoolingFanSpeed: '0',
    pressureAdvance: '0.02',
    vitrificationTemp: '95',
  },
  ASA: {
    ...DEFAULT_PLA_PROFILE,
    type: 'ASA',
    preset: 'Generic ASA',
    density: '1.07',
    flowRatio: '0.95',
    maxVolumetricSpeed: '16',
    nozzleTemp: '260',
    nozzleTempLow: '240',
    nozzleTempHigh: '280',
    coolPlateTemp: '0',
    hotPlateTemp: '90',
    texturedPlateTemp: '90',
    engPlateTemp: '90',
    fanMin: '10',
    fanMax: '40',
    additionalCoolingFanSpeed: '0',
    pressureAdvance: '0.02',
    vitrificationTemp: '95',
  },
  PA: {
    ...DEFAULT_PLA_PROFILE,
    type: 'PA',
    preset: 'Generic PA',
    density: '1.14',
    flowRatio: '0.96',
    maxVolumetricSpeed: '12',
    nozzleTemp: '275',
    nozzleTempLow: '250',
    nozzleTempHigh: '300',
    coolPlateTemp: '0',
    hotPlateTemp: '90',
    texturedPlateTemp: '90',
    engPlateTemp: '90',
    fanMin: '0',
    fanMax: '30',
    additionalCoolingFanSpeed: '0',
    vitrificationTemp: '110',
  },
  PC: {
    ...DEFAULT_PLA_PROFILE,
    type: 'PC',
    preset: 'Generic PC',
    density: '1.20',
    flowRatio: '0.96',
    maxVolumetricSpeed: '12',
    nozzleTemp: '275',
    nozzleTempLow: '250',
    nozzleTempHigh: '300',
    coolPlateTemp: '0',
    hotPlateTemp: '100',
    texturedPlateTemp: '100',
    engPlateTemp: '100',
    fanMin: '0',
    fanMax: '30',
    additionalCoolingFanSpeed: '0',
    vitrificationTemp: '115',
  },
};

function getGenericMaterialDefaults(filamentType: string): GenericMaterialDefaults {
  const upper = String(filamentType || 'PLA').toUpperCase();
  if (upper.includes('PETG')) return MATERIAL_PROFILE_TABLE.PETG;
  if (upper.includes('TPU')) return MATERIAL_PROFILE_TABLE.TPU;
  if (upper.includes('ABS')) return MATERIAL_PROFILE_TABLE.ABS;
  if (upper.includes('ASA')) return MATERIAL_PROFILE_TABLE.ASA;
  if (upper.includes('PA')) return MATERIAL_PROFILE_TABLE.PA;
  if (upper.includes('PC')) return MATERIAL_PROFILE_TABLE.PC;
  return MATERIAL_PROFILE_TABLE.PLA;
}

function parseDiffKeysList(val: unknown): string[] {
  if (!val) return [];
  const rawStr = Array.isArray(val) ? String(val[0] ?? '') : String(val);
  return rawStr
    .split(/[;,\n]/)
    .map((s) => s.trim())
    .filter(Boolean);
}

/**
 * Blocks machine-, printer-, filament-, bed-, fan-, nozzle-, temperature-, and gcode-specific
 * keys from being blindly copied during process merge, matching u1_project_merge.js.
 */
function isBlockedForU1ProjectMerge(key: string): boolean {
  const k = key.toLowerCase();
  if (NON_PROCESS_DIFF_KEYS.has(k)) return true;
  return (
    k.startsWith('machine_') ||
    k.startsWith('printer_') ||
    k.startsWith('bed_') ||
    k.startsWith('fan_') ||
    k.startsWith('filament_') ||
    k.startsWith('retract') ||
    k.startsWith('deretraction') ||
    k.startsWith('extruder') ||
    k.startsWith('nozzle') ||
    k.includes('gcode') ||
    k.includes('temperature')
  );
}

function isNativeU1ScalarKey(key: string): boolean {
  return (
    Object.prototype.hasOwnProperty.call(U1_BASE_PROCESS_TEMPLATE, key) &&
    !Array.isArray(U1_BASE_PROCESS_TEMPLATE[key])
  );
}

function resolveU1ProcessPreset(raw: Record<string, unknown>): {
  presetId: string;
  resolvedLabel: string;
  layerHeight: string;
} {
  const byName = (name: unknown): U1ProcessPresetDef | null => {
    const val = typeof name === 'string' ? name.trim() : '';
    if (!val) return null;

    const bambuMatch = val.match(/(\d+(?:\.\d+)?)mm\s+(.+?)\s+@/i);
    if (bambuMatch) {
      const candidateKey = `${bambuMatch[1]}mm ${bambuMatch[2].trim()}`;
      for (const [k, def] of Object.entries(U1_04_PROFILES_BY_SOURCE_BASE)) {
        if (k.toLowerCase() === candidateKey.toLowerCase()) return def;
      }
      const fallbackId = U1_04_LAYER_FALLBACKS[bambuMatch[1]];
      if (fallbackId) {
        const found = Object.values(U1_04_PROFILES_BY_SOURCE_BASE).find((p) => p.id === fallbackId);
        if (found) return found;
      }
    }

    const u1Match = val.match(/(\d+(?:\.\d+)?)\s+(.+?)\s+@Snapmaker\s*U1/i);
    if (u1Match) {
      const candidateBase = `${u1Match[1]} ${u1Match[2].trim()}`;
      for (const def of Object.values(U1_04_PROFILES_BY_SOURCE_BASE)) {
        if (def.mappedBase.toLowerCase() === candidateBase.toLowerCase()) return def;
      }
    }

    return null;
  };

  const matched = byName(raw.print_settings_id) ?? byName(raw.default_print_profile);
  if (matched) {
    return {
      presetId: matched.id,
      resolvedLabel: `${matched.mappedBase} @Snapmaker U1 (0.4 nozzle)`,
      layerHeight: matched.layerHeight,
    };
  }

  const parsedLh =
    typeof raw.layer_height === 'number'
      ? raw.layer_height
      : typeof raw.layer_height === 'string'
        ? parseFloat(raw.layer_height)
        : NaN;
  const lh = Number.isFinite(parsedLh) && parsedLh >= 0.05 && parsedLh <= 0.36 ? parsedLh : 0.2;
  let fallbackDef = U1_04_PROFILES_BY_SOURCE_BASE['0.20mm Standard'];
  if (lh <= 0.09) fallbackDef = U1_04_PROFILES_BY_SOURCE_BASE['0.08mm High Quality'];
  else if (lh <= 0.14) fallbackDef = U1_04_PROFILES_BY_SOURCE_BASE['0.12mm High Quality'];
  else if (lh <= 0.18) fallbackDef = U1_04_PROFILES_BY_SOURCE_BASE['0.16mm Optimal'];
  else if (lh <= 0.22) fallbackDef = U1_04_PROFILES_BY_SOURCE_BASE['0.20mm Standard'];
  else if (lh <= 0.26) fallbackDef = U1_04_PROFILES_BY_SOURCE_BASE['0.24mm Draft'];
  else fallbackDef = U1_04_PROFILES_BY_SOURCE_BASE['0.28mm Extra Draft'];

  return {
    presetId: fallbackDef.id,
    resolvedLabel: `${fallbackDef.mappedBase} @Snapmaker U1 (0.4 nozzle)`,
    layerHeight: String(Number(lh.toFixed(2))),
  };
}

function clampTowerCoord4(val: unknown, fallback: string): string[] {
  const raw = Array.isArray(val) ? val[0] : val;
  const num = typeof raw === 'number' ? raw : typeof raw === 'string' ? parseFloat(raw) : NaN;
  if (!Number.isFinite(num)) return [fallback, fallback, fallback, fallback];
  const clamped = Math.max(13, Math.min(240, num));
  const v = String(Number(clamped.toFixed(1)));
  return [v, v, v, v];
}

function normalizeLineWidth(val: unknown, fallback: string): string {
  const s = typeof val === 'string' ? val.trim() : typeof val === 'number' ? String(val) : '';
  if (!s) return fallback;
  if (s.endsWith('%')) {
    const num = parseFloat(s);
    return Number.isFinite(num) && num > 0 ? s : fallback;
  }
  const num = parseFloat(s);
  return Number.isFinite(num) && num > 0.05 ? s : fallback;
}

function unwrapScalarProcessValue(val: unknown): string | null {
  const raw = Array.isArray(val) ? val[0] : val;
  if (raw === undefined || raw === null) return null;
  return String(raw);
}

/**
 * Extracts a slot value from a filament array, handling both N-element arrays and
 * Bambu Studio's flat 2*N `[cur0, def0, cur1, def1, ...]` paired array format.
 */
function getSourceFilamentSlotValue(
  raw: Record<string, unknown>,
  key: string,
  slotIndex: number,
  realFilamentCount: number
): string | null {
  const val = raw[key];
  if (!Array.isArray(val) || val.length === 0) return null;
  const targetIdx =
    (realFilamentCount > 0 && val.length === realFilamentCount * 2) ||
    (realFilamentCount === 0 && val.length === 8)
      ? slotIndex * 2
      : slotIndex;
  const item = val[targetIdx];
  if (item === undefined || item === null) return null;
  const str = String(Array.isArray(item) ? item[0] : item);
  return str;
}

function sanitizeU1ProcessValue(key: string, valStr: string): string {
  const num = Number(valStr);
  switch (key) {
    case 'solid_infill_filament':
    case 'sparse_infill_filament':
    case 'wall_filament':
      if (!Number.isFinite(num) || num < 1) return '1';
      return String(Math.floor(num));
    case 'support_filament':
    case 'support_interface_filament':
      if (!Number.isFinite(num) || num < 0) return '0';
      return String(Math.floor(num));
    case 'tree_support_wall_count':
      if (!Number.isFinite(num) || num < 0) return '0';
      return String(Math.min(2, Math.floor(num)));
    case 'raft_first_layer_expansion':
      if (!Number.isFinite(num) || num < 0) return '2';
      return valStr;
    case 'support_threshold_angle':
      if (!Number.isFinite(num) || num < 0) return '25';
      return String(Math.min(89, num));
    case 'brim_width':
    case 'flush_multiplier':
      if (!Number.isFinite(num) || num < 0) return '0';
      return valStr;
    case 'skirt_loops':
      if (!Number.isFinite(num) || num < 0) return '0';
      return String(Math.floor(num));
    case 'travel_speed':
      if (!Number.isFinite(num) || num <= 0) return '500';
      return String(Math.min(500, num));
    default:
      return valStr;
  }
}

/**
 * Translates legacy PrusaSlicer `Metadata/Slic3r_PE.config` (`key = value`) settings
 * into OrcaSlicer / Snapmaker Orca JSON keys when `project_settings.config` is absent.
 */
export function parseSlic3rPeIniSettings(iniText: string): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  const lines = iniText.split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#') || line.startsWith(';')) continue;
    const eqIdx = line.indexOf('=');
    if (eqIdx <= 0) continue;
    const key = line.slice(0, eqIdx).trim();
    const val = line.slice(eqIdx + 1).trim();
    if (!key) continue;

    switch (key) {
      case 'layer_height':
        out.layer_height = val;
        break;
      case 'first_layer_height':
        out.initial_layer_print_height = val;
        break;
      case 'perimeters':
        out.wall_loops = val;
        break;
      case 'top_solid_layers':
        out.top_shell_layers = val;
        break;
      case 'bottom_solid_layers':
        out.bottom_shell_layers = val;
        break;
      case 'fill_density':
        out.sparse_infill_density = val;
        break;
      case 'fill_pattern':
        out.sparse_infill_pattern = val;
        break;
      case 'support_material':
        out.enable_support = val === '1' || val === 'true' ? '1' : '0';
        break;
      case 'support_material_threshold':
        out.support_threshold_angle = val;
        break;
      case 'spiral_vase':
        out.spiral_mode = val === '1' || val === 'true' ? '1' : '0';
        break;
      case 'fuzzy_skin':
        out.fuzzy_skin = val === 'none' || val === '0' ? 'none' : val;
        break;
      case 'fuzzy_skin_thickness':
        out.fuzzy_skin_thickness = val;
        break;
      case 'fuzzy_skin_point_dist':
        out.fuzzy_skin_point_distance = val;
        break;
      case 'brim_width': {
        const bw = parseFloat(val);
        out.brim_width = val;
        if (Number.isFinite(bw) && bw > 0) {
          out.brim_type = 'outer_only';
        }
        break;
      }
      case 'skirts':
        out.skirt_loops = val;
        break;
      case 'seam_position':
        out.seam_position = val;
        break;
      case 'printer_model':
      case 'printer_settings_id':
        out[key] = val;
        break;
      default:
        break;
    }
  }
  return out;
}

export function isAllowedObjectOverrideKey(key: string): boolean {
  const k = key.toLowerCase();
  if (STRUCTURAL_OBJECT_META_KEYS.has(k)) return false;
  return !isBlockedForU1ProjectMerge(k);
}

/**
 * Builds a complete native Snapmaker U1 (0.4 nozzle) project_settings.config payload
 * using the verified template + selective process merge + compatibility auto-fixes +
 * 4-toolhead filament normalization pipeline.
 */
export function adaptPrintSettingsForSnapmakerU1(
  imported: Imported3MFPrintSettings | undefined | null,
  toolheads: ToolheadSlot[]
): AdaptedU1SettingsResult {
  const raw = imported?.rawProjectSettings ?? {};
  const objOverridesIn = imported?.objectOverrides ?? {};
  const adaptations: string[] = [];
  const preservedSummary: string[] = [];

  const rawPrinter =
    (typeof raw.printer_settings_id === 'string' && raw.printer_settings_id.trim()) ||
    (typeof raw.printer_model === 'string' && raw.printer_model.trim()) ||
    imported?.sourcePrinterName ||
    null;

  const isNativeU1Source = Boolean(rawPrinter && /snapmaker\s*u1/i.test(rawPrinter));

  // 1. Start from complete native Snapmaker U1 base template + resolved layer-height preset
  const presetResolution = resolveU1ProcessPreset(raw);
  const presetDelta = U1_04_PRESET_DELTAS[presetResolution.presetId] ?? {};
  const adapted: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(U1_BASE_PROCESS_TEMPLATE)) {
    adapted[k] = Array.isArray(v) ? [...v] : v;
  }
  for (const [k, v] of Object.entries(presetDelta)) {
    adapted[k] = Array.isArray(v) ? [...v] : v;
  }

  // 2. Smart selective process merge (preserve creator overrides while keeping U1 machine/fan/accel baselines)
  const sourceDiffKeys = parseDiffKeysList(raw.different_settings_to_system);
  const candidateKeys = new Set<string>();
  const processOverrideKeys = new Set<string>();

  if (sourceDiffKeys.length > 0) {
    for (const k of sourceDiffKeys) candidateKeys.add(k);
    if (raw.layer_height !== undefined) candidateKeys.add('layer_height');
    if (raw.initial_layer_print_height !== undefined) candidateKeys.add('initial_layer_print_height');
  } else {
    for (const k of Object.keys(raw)) {
      if (!U1_TUNING_BASELINE_KEYS.has(k)) {
        candidateKeys.add(k);
      }
    }
  }

  for (const key of candidateKeys) {
    if (raw[key] === undefined) continue;
    if (isBlockedForU1ProjectMerge(key)) continue;
    if (!isNativeU1ScalarKey(key)) continue;
    // Do not carry source A1M/legacy tuning values from older non-diff exports over U1 baselines
    if (sourceDiffKeys.length > 0 && isNativeU1Source && U1_TUNING_BASELINE_KEYS.has(key) && raw[key] === adapted[key]) {
      continue;
    }

    const unwrapped = unwrapScalarProcessValue(raw[key]);
    if (unwrapped === null) continue;
    const sanitized = sanitizeU1ProcessValue(key, unwrapped);
    if (sanitized !== unwrapped) {
      adaptations.push(`Clamped ${key}: ${unwrapped} → ${sanitized} for Snapmaker U1`);
    }
    // Reset negative raft_first_layer_expansion cleanly without adding it to diff
    if (key === 'raft_first_layer_expansion' && Number(unwrapped) < 0) {
      adapted[key] = '2';
      continue;
    }
    adapted[key] = sanitized;
    processOverrideKeys.add(key);
  }

  // 3. Snapmaker U1 machine identity, preset labels & bounds
  if (rawPrinter && !isNativeU1Source) {
    adaptations.push(`Printer converted "${rawPrinter}" → "Snapmaker U1 (0.4 nozzle)"`);
  }
  const rawProcessId = typeof raw.print_settings_id === 'string' ? raw.print_settings_id.trim() : '';
  if (rawProcessId && !/@Snapmaker\s*U1/i.test(rawProcessId)) {
    adaptations.push(`Mapped process preset "${rawProcessId}" → "${presetResolution.resolvedLabel}"`);
  }
  adapted.print_settings_id = presetResolution.resolvedLabel;
  adapted.default_print_profile = presetResolution.resolvedLabel;

  // Line widths normalized cleanly
  adapted.line_width = normalizeLineWidth(adapted.line_width, '0.42');
  adapted.initial_layer_line_width = normalizeLineWidth(adapted.initial_layer_line_width, '0.5');
  adapted.outer_wall_line_width = normalizeLineWidth(adapted.outer_wall_line_width, '0.42');
  adapted.inner_wall_line_width = normalizeLineWidth(adapted.inner_wall_line_width, '0.45');
  adapted.top_surface_line_width = normalizeLineWidth(adapted.top_surface_line_width, '0.42');
  adapted.sparse_infill_line_width = normalizeLineWidth(adapted.sparse_infill_line_width, '0.45');
  adapted.internal_solid_infill_line_width = normalizeLineWidth(adapted.internal_solid_infill_line_width, '0.42');
  adapted.support_line_width = normalizeLineWidth(adapted.support_line_width, '0.42');

  // Bed bounds & type adaptation checks
  const rawAreaStr = Array.isArray(raw.printable_area) ? raw.printable_area.join(',') : String(raw.printable_area ?? '');
  const rawHeightNum =
    typeof raw.printable_height === 'string' || typeof raw.printable_height === 'number'
      ? parseFloat(String(raw.printable_height))
      : NaN;
  const rawExcludes = Array.isArray(raw.bed_exclude_area) ? raw.bed_exclude_area : [];
  const hasRealExclude = rawExcludes.some((z) => String(z) !== '0x0');
  if (
    rawAreaStr &&
    (!rawAreaStr.includes('270') || (Number.isFinite(rawHeightNum) && Math.abs(rawHeightNum - 270) > 1) || hasRealExclude)
  ) {
    adaptations.push('Updated bed bounds to Snapmaker U1 270×270×270 mm & cleared foreign exclusion zones');
  }
  const rawBed = typeof raw.curr_bed_type === 'string' ? raw.curr_bed_type.trim() : '';
  if (rawBed && VALID_U1_BED_TYPES.has(rawBed)) {
    adapted.curr_bed_type = rawBed;
  } else {
    if (rawBed) adaptations.push(`Mapped bed type "${rawBed}" → "Textured PEI Plate"`);
    adapted.curr_bed_type = 'Textured PEI Plate';
  }

  if (raw.single_extruder_multi_material === '1' || raw.single_extruder_multi_material === 1) {
    adaptations.push('Disabled single-extruder AMS mode → 4 independent Snapmaker U1 toolheads');
  }
  const rawSeq = typeof raw.print_sequence === 'string' ? raw.print_sequence.trim() : '';
  if (rawSeq.toLowerCase() === 'by object' && !isNativeU1Source) {
    adapted.print_sequence = 'by layer';
    processOverrideKeys.delete('print_sequence');
    adaptations.push('Switched print sequence "by object" → "by layer" to prevent U1 gantry height collisions');
  }

  // Compatibility rule: Variable / Adaptive Layer Height + Tree Support -> Tree Hybrid
  const adaptiveLayerEnabled =
    raw.adaptive_layer_height === '1' ||
    raw.enable_adaptive_layer_height === '1' ||
    raw.variable_layer_height === '1' ||
    raw.layer_height_table !== undefined;
  const supportTree =
    String(adapted.enable_support ?? '') === '1' &&
    String(adapted.support_type ?? '').toLowerCase().includes('tree');
  const styleLower = String(adapted.support_style ?? '').toLowerCase();
  if (adaptiveLayerEnabled && supportTree && (!styleLower || styleLower === 'default' || styleLower.includes('organic'))) {
    adapted.support_style = 'tree_hybrid';
    processOverrideKeys.add('support_style');
    adaptations.push('Converted Tree Default/Organic + Adaptive Layer Height → Tree Hybrid for U1');
  }

  // Prime / Wipe tower position & bounds
  adapted.enable_prime_tower =
    isNativeU1Source && (raw.enable_prime_tower === '0' || raw.enable_prime_tower === 0) ? '0' : '1';
  adapted.purge_in_prime_tower = '0';
  adapted.wipe_tower_x = raw.wipe_tower_x !== undefined ? clampTowerCoord4(raw.wipe_tower_x, '13') : ['13', '13', '13', '13'];
  adapted.wipe_tower_y = raw.wipe_tower_y !== undefined ? clampTowerCoord4(raw.wipe_tower_y, '202') : ['202', '202', '202', '202'];

  // 4. Final U1 4-toolhead filament normalization (T0..T3, handling Bambu 2*N flat arrays)
  const rawNozzles = Array.isArray(raw.nozzle_diameter) ? raw.nozzle_diameter.map(String) : [];
  if (rawNozzles.length > 0 && (rawNozzles.length !== 4 || rawNozzles[0] !== '0.4')) {
    adaptations.push(`Normalized nozzle array [${rawNozzles.join(', ')}] → [0.4, 0.4, 0.4, 0.4] for 4 U1 toolheads`);
  }
  const rawColorCount = Array.isArray(raw.filament_colour) ? raw.filament_colour.length : 0;
  if (rawColorCount > 4) {
    adaptations.push(`Mapped ${rawColorCount} source filament slots → 4 Snapmaker U1 toolheads (T0–T3)`);
  }
  const realFilamentCount = Math.max(
    Array.isArray(raw.filament_settings_id) ? raw.filament_settings_id.length : 0,
    rawColorCount,
    Array.isArray(raw.filament_type) ? raw.filament_type.length : 0
  );

  const slots = Array.from({ length: 4 }, (_, i) => toolheads[i] ?? {
    id: i as 0 | 1 | 2 | 3,
    code: `T${i}`,
    extruderNumber: i + 1,
    name: `Toolhead ${i + 1}`,
    color: '#FFFFFF',
    filament: 'PLA',
  });

  const mats = slots.map((t) => getGenericMaterialDefaults(t.filament));

  adapted.filament_colour = slots.map((t) => t.color.toUpperCase());
  adapted.filament_type = mats.map((m) => m.type);
  adapted.filament_vendor = mats.map(() => 'Generic');
  adapted.filament_settings_id = mats.map((m) => m.preset);
  adapted.default_filament_profile = ['Snapmaker PLA'];
  adapted.default_filament_colour = ['', '', '', ''];
  adapted.filament_ids = ['', '', '', ''];
  adapted.filament_is_support = ['0', '0', '0', '0'];
  adapted.filament_soluble = ['0', '0', '0', '0'];
  adapted.filament_diameter = ['1.75', '1.75', '1.75', '1.75'];
  adapted.filament_density = mats.map((m) => m.density);
  adapted.filament_flow_ratio = mats.map((m) => m.flowRatio);
  adapted.filament_cost = ['20', '20', '20', '20'];
  adapted.filament_max_volumetric_speed = mats.map((m) => m.maxVolumetricSpeed);
  adapted.filament_minimal_purge_on_wipe_tower = ['15', '15', '15', '15'];
  adapted.filament_shrink = ['100%', '100%', '100%', '100%'];
  adapted.filament_shrinkage_compensation_z = ['100%', '100%', '100%', '100%'];
  adapted.filament_notes = ['', '', '', ''];
  adapted.filament_start_gcode = ['', '', '', ''];
  adapted.filament_end_gcode = mats.map((m) => m.endGcode);
  adapted.filament_toolchange_delay = ['0', '0', '0', '0'];
  adapted.filament_cooling_final_speed = mats.map((m) => m.coolingFinalSpeed);
  adapted.filament_cooling_initial_speed = mats.map((m) => m.coolingInitialSpeed);
  adapted.filament_cooling_moves = mats.map((m) => m.coolingMoves);
  adapted.filament_loading_speed = mats.map((m) => m.loadingSpeed);
  adapted.filament_loading_speed_start = mats.map((m) => m.loadingSpeedStart);
  adapted.filament_unloading_speed = mats.map((m) => m.unloadingSpeed);
  adapted.filament_unloading_speed_start = mats.map((m) => m.unloadingSpeedStart);
  adapted.filament_multitool_ramming = ['1', '1', '1', '1'];
  adapted.filament_multitool_ramming_flow = mats.map((m) => m.rammingFlow);
  adapted.filament_multitool_ramming_volume = mats.map((m) => m.rammingVolume);
  adapted.filament_ramming_parameters = Array(4).fill(
    '120 100 6.6 6.8 7.2 7.6 7.9 8.2 8.7 9.4 9.9 10.0| 0.05 6.6 0.45 6.8 0.95 7.8 1.45 8.3 1.95 9.7 2.45 10 2.95 7.6 3.45 7.6 3.95 7.6 4.45 7.6 4.95 7.6'
  );
  adapted.filament_stamping_distance = ['0', '0', '0', '0'];
  adapted.filament_stamping_loading_speed = ['0', '0', '0', '0'];
  adapted.filament_retract_before_wipe = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_retract_length_toolchange = ['10', '10', '10', '10'];
  adapted.filament_retract_lift_above = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_retract_lift_below = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_retract_lift_enforce = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_retract_restart_extra = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_retract_restart_extra_toolchange = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_retract_when_changing_layer = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_long_retractions_when_cut = mats.map((m) => m.longRetractionsWhenCut);
  adapted.filament_retraction_distances_when_cut = mats.map((m) => m.retractionDistWhenCut);
  adapted.filament_retraction_length = mats.map((m) => m.retractionLength);
  adapted.filament_retraction_minimum_travel = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_retraction_speed = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_deretraction_speed = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_wipe = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_wipe_distance = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_z_hop = ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_z_hop_types = ['nil', 'nil', 'nil', 'nil'];

  // Required SnOrca numeric arrays (prevents crashes & invalid-value warnings in Orca/SnOrca)
  adapted.filament_adaptive_volumetric_speed = ['0', '0', '0', '0'];
  adapted.filament_flush_temp = ['0', '0', '0', '0'];
  adapted.filament_flush_temp_fast = ['0', '0', '0', '0'];
  adapted.filament_flush_volumetric_speed = ['0', '0', '0', '0'];
  adapted.filament_self_index = ['1', '2', '3', '4'];
  adapted.filament_bridge_speed = ['25', '25', '25', '25'];
  adapted.filament_enable_overhang_speed = ['1', '1', '1', '1'];
  adapted.filament_overhang_1_4_speed = ['0', '0', '0', '0'];
  adapted.filament_overhang_2_4_speed = ['50', '50', '50', '50'];
  adapted.filament_overhang_3_4_speed = ['30', '30', '30', '30'];
  adapted.filament_overhang_4_4_speed = ['10', '10', '10', '10'];
  adapted.filament_overhang_totally_speed = ['10', '10', '10', '10'];

  // Per-slot thermal & cooling arrays (preserve explicit valid source nozzle temps when provided)
  adapted.nozzle_temperature = mats.map((m, i) => {
    const srcTemp = getSourceFilamentSlotValue(raw, 'nozzle_temperature', i, realFilamentCount);
    const num = srcTemp !== null ? Number(srcTemp) : NaN;
    return Number.isFinite(num) && num >= 150 && num <= 320 ? String(Math.round(num)) : m.nozzleTemp;
  });
  adapted.nozzle_temperature_initial_layer = mats.map((m, i) => {
    const srcTemp = getSourceFilamentSlotValue(raw, 'nozzle_temperature_initial_layer', i, realFilamentCount);
    const num = srcTemp !== null ? Number(srcTemp) : NaN;
    if (Number.isFinite(num) && num >= 150 && num <= 320) return String(Math.round(num));
    return (adapted.nozzle_temperature as string[])[i] ?? m.nozzleTemp;
  });
  adapted.nozzle_temperature_range_low = mats.map((m) => m.nozzleTempLow);
  adapted.nozzle_temperature_range_high = mats.map((m) => m.nozzleTempHigh);
  adapted.cool_plate_temp = mats.map((m) => m.coolPlateTemp);
  adapted.cool_plate_temp_initial_layer = mats.map((m) => m.coolPlateTemp);
  adapted.hot_plate_temp = mats.map((m) => m.hotPlateTemp);
  adapted.hot_plate_temp_initial_layer = mats.map((m) => m.hotPlateTemp);
  adapted.textured_plate_temp = mats.map((m) => m.texturedPlateTemp);
  adapted.textured_plate_temp_initial_layer = mats.map((m) => m.texturedPlateTemp);
  adapted.eng_plate_temp = mats.map((m) => m.engPlateTemp);
  adapted.eng_plate_temp_initial_layer = mats.map((m) => m.engPlateTemp);
  adapted.supertack_plate_temp = mats.map((m) => m.supertackPlateTemp);
  adapted.supertack_plate_temp_initial_layer = mats.map((m) => m.supertackPlateTemp);
  adapted.graphic_effect_plate_temp = mats.map((m) => m.graphicPlateTemp);
  adapted.graphic_effect_plate_temp_initial_layer = mats.map((m) => m.graphicPlateTemp);

  adapted.fan_min_speed = mats.map((m) => m.fanMin);
  adapted.fan_max_speed = mats.map((m) => m.fanMax);
  adapted.fan_cooling_layer_time = mats.map((m) => m.fanCoolingLayerTime);
  adapted.close_fan_the_first_x_layers = mats.map((m) => m.closeFanFirstLayers);
  adapted.overhang_fan_speed = mats.map((m) => m.overhangFanSpeed);
  adapted.overhang_fan_threshold = mats.map((m) => m.overhangFanThreshold);
  adapted.additional_cooling_fan_speed = mats.map((m) => m.additionalCoolingFanSpeed);
  adapted.during_print_exhaust_fan_speed = mats.map((m) => m.duringPrintExhaustFan);
  adapted.complete_print_exhaust_fan_speed = mats.map((m) => m.completePrintExhaustFan);
  adapted.slow_down_layer_time = mats.map((m) => m.slowDownLayerTime);
  adapted.slow_down_min_speed = mats.map((m) => m.slowDownMinSpeed);
  adapted.pressure_advance = mats.map((m) => m.pressureAdvance);
  adapted.temperature_vitrification = mats.map((m) => m.vitrificationTemp);

  // 5. Preserve object-level overrides & build 6-slot SnOrca diffs
  const cleanObjectOverrides: Record<string, string> = {};
  for (const [k, v] of Object.entries(objOverridesIn)) {
    if (!isAllowedObjectOverrideKey(k)) continue;
    cleanObjectOverrides[k] = sanitizeU1ProcessValue(k, v);
  }

  adapted.inherits_group = ['', '', '', ''];
  adapted.different_settings_to_system = [
    Array.from(processOverrideKeys)
      .filter((k) => !isBlockedForU1ProjectMerge(k))
      .join(';'),
    '',
    '',
    '',
    '',
    '',
  ];

  // User-facing summary of transferred creator settings
  const fuzzyMode =
    cleanObjectOverrides.fuzzy_skin ?? (typeof adapted.fuzzy_skin === 'string' ? adapted.fuzzy_skin : undefined);
  if (fuzzyMode && fuzzyMode !== 'none' && fuzzyMode !== '0') {
    const thick = cleanObjectOverrides.fuzzy_skin_thickness ?? adapted.fuzzy_skin_thickness ?? '0.2';
    const dist = cleanObjectOverrides.fuzzy_skin_point_distance ?? adapted.fuzzy_skin_point_distance ?? '0.3';
    preservedSummary.push(`Fuzzy Skin: ${fuzzyMode} (${thick} mm / ${dist} mm)`);
  }
  if (raw.layer_height) {
    preservedSummary.push(`Layer height: ${adapted.layer_height} mm`);
  }
  if (raw.wall_loops || cleanObjectOverrides.wall_loops) {
    preservedSummary.push(`Walls: ${cleanObjectOverrides.wall_loops ?? adapted.wall_loops} loops`);
  }
  if (raw.sparse_infill_density || cleanObjectOverrides.sparse_infill_density) {
    const pat = cleanObjectOverrides.sparse_infill_pattern ?? adapted.sparse_infill_pattern ?? 'grid';
    preservedSummary.push(
      `Infill: ${cleanObjectOverrides.sparse_infill_density ?? adapted.sparse_infill_density} ${pat}`
    );
  }
  if (adapted.enable_support === '1' || cleanObjectOverrides.enable_support === '1') {
    preservedSummary.push(
      `Supports: ${cleanObjectOverrides.support_type ?? adapted.support_type ?? 'enabled'}`
    );
  }
  if (adapted.spiral_mode === '1' || cleanObjectOverrides.spiral_mode === '1') {
    preservedSummary.push('Spiral / Vase mode');
  }
  if (Object.keys(raw).length > 0 && preservedSummary.length === 0) {
    preservedSummary.push(`${processOverrideKeys.size} slicer parameters preserved`);
  }

  return {
    projectSettings: adapted,
    objectOverrides: cleanObjectOverrides,
    sourcePrinter: rawPrinter,
    isNativeU1Source,
    preservedSummary,
    adaptations,
  };
}
