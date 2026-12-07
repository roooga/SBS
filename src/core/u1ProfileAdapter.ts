import { ToolheadSlot } from '../types/studio';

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

// Foreign / incompatible keys from Bambu / Prusa / Creality files that must not be copied verbatim
const FOREIGN_MACHINE_KEYS = new Set([
  'machine_start_gcode',
  'machine_end_gcode',
  'change_filament_gcode',
  'change_extrusion_role_gcode',
  'before_layer_change_gcode',
  'layer_change_gcode',
  'template_custom_gcode',
  'machine_pause_gcode',
  'time_lapse_gcode',
  'filament_start_gcode',
  'filament_end_gcode',
  'scan_first_layer',
  'enable_ams',
  'use_ams',
  'printer_notes',
  'process_notes',
  'filament_notes',
  'host_type',
  'print_host',
  'printhost_apikey',
  'printhost_cafile',
  'printhost_port',
  'printhost_user',
  'printhost_password',
  'extruder_offset',
  'extruder_colour',
  'extruder_type',
  'extruder_clearance_dist_to_rod',
  'extruder_clearance_max_radius',
  'machine_max_acceleration_extruding',
  'machine_max_acceleration_retracting',
  'machine_max_acceleration_travel',
  'machine_max_acceleration_x',
  'machine_max_acceleration_y',
  'machine_max_acceleration_z',
  'machine_max_acceleration_e',
  'machine_max_speed_x',
  'machine_max_speed_y',
  'machine_max_speed_z',
  'machine_max_speed_e',
  'machine_max_jerk_x',
  'machine_max_jerk_y',
  'machine_max_jerk_z',
  'machine_max_jerk_e',
  'machine_max_junction_deviation',
  'machine_min_extruding_rate',
  'machine_min_travel_rate',
  'machine_tool_change_time',
  'machine_load_filament_time',
  'machine_unload_filament_time',
  'auxiliary_fan',
  'air_filtration',
  'support_air_filtration',
  'support_chamber_temp_control',
  'chamber_temperatures',
  'bbl_calib_mark_logo',
  'bbl_use_printhost',
  'thumbnail',
  'thumbnail_size',
  'thumbnails',
  'thumbnails_format',
  'gcode_flavor',
  'upward_compatible_machine',
  'compatible_printers',
  'compatible_printers_condition',
  'print_compatible_printers',
  'flush_volumes_matrix',
  'flush_volumes_vector',
  'flush_multiplier',
  'wiping_volumes_extruders',
  'nozzle_type',
  'nozzle_height',
  'nozzle_volume',
  'nozzle_hrc',
  'best_object_pos',
  'support_multi_bed_types',
  'setting_id',
  'from',
  'name',
  'inherits_group',
  'is_custom_defined',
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
  'filament_ids',
  'filament_scarf_gap',
  'filament_scarf_height',
  'filament_scarf_length',
  'filament_scarf_seam_type',
  'role_base_wipe_speed',
  'smooth_coefficient',
  'smooth_speed_discontinuity_area',
  'sparse_infill_anchor',
  'sparse_infill_anchor_max',
  'internal_bridge_support_thickness',
  'ironing_direction',
  'top_area_threshold',
  'top_one_wall_type',
  'overhang_threshold_participating_cooling',
  'overhang_totally_speed',
  'initial_layer_flow_ratio',
  'printer_structure',
  'accel_to_decel_enable',
]);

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

// Complete set of per-extruder / per-filament 4-element arrays expected by Snapmaker U1 (T0..T3)
const PER_EXTRUDER_ARRAY_KEYS = new Set([
  'activate_air_filtration',
  'activate_chamber_temp_control',
  'adaptive_pressure_advance',
  'adaptive_pressure_advance_bridges',
  'adaptive_pressure_advance_model',
  'adaptive_pressure_advance_overhangs',
  'additional_cooling_fan_speed',
  'chamber_temperature',
  'close_fan_the_first_x_layers',
  'complete_print_exhaust_fan_speed',
  'cool_plate_temp',
  'cool_plate_temp_initial_layer',
  'default_filament_colour',
  'default_filament_profile',
  'deretraction_speed',
  'dont_slow_down_outer_wall',
  'during_print_exhaust_fan_speed',
  'enable_overhang_bridge_fan',
  'enable_pressure_advance',
  'eng_plate_temp',
  'eng_plate_temp_initial_layer',
  'fan_cooling_layer_time',
  'fan_max_speed',
  'fan_min_speed',
  'filament_colour',
  'filament_cost',
  'filament_density',
  'filament_deretraction_speed',
  'filament_diameter',
  'filament_flow_ratio',
  'filament_is_support',
  'filament_long_retractions_when_cut',
  'filament_max_volumetric_speed',
  'filament_minimal_purge_on_wipe_tower',
  'filament_retract_before_wipe',
  'filament_retract_restart_extra',
  'filament_retract_when_changing_layer',
  'filament_retraction_distances_when_cut',
  'filament_retraction_length',
  'filament_retraction_minimum_travel',
  'filament_retraction_speed',
  'filament_settings_id',
  'filament_shrink',
  'filament_soluble',
  'filament_type',
  'filament_vendor',
  'filament_wipe',
  'filament_wipe_distance',
  'filament_z_hop',
  'filament_z_hop_types',
  'first_layer_print_sequence',
  'full_fan_speed_layer',
  'graphic_effect_plate_temp',
  'graphic_effect_plate_temp_initial_layer',
  'hot_plate_temp',
  'hot_plate_temp_initial_layer',
  'idle_temperature',
  'internal_bridge_fan_speed',
  'ironing_fan_speed',
  'long_retractions_when_cut',
  'max_layer_height',
  'min_layer_height',
  'nozzle_temperature',
  'nozzle_temperature_initial_layer',
  'nozzle_temperature_range_high',
  'nozzle_temperature_range_low',
  'other_layers_print_sequence',
  'overhang_fan_speed',
  'overhang_fan_threshold',
  'pellet_flow_coefficient',
  'pressure_advance',
  'reduce_fan_stop_start_freq',
  'required_nozzle_HRC',
  'retract_before_wipe',
  'retract_length_toolchange',
  'retract_lift_above',
  'retract_lift_below',
  'retract_lift_enforce',
  'retract_restart_extra',
  'retract_restart_extra_toolchange',
  'retract_when_changing_layer',
  'retraction_distances_when_cut',
  'retraction_length',
  'retraction_minimum_travel',
  'retraction_speed',
  'slow_down_for_layer_cooling',
  'slow_down_layer_time',
  'slow_down_min_speed',
  'small_area_infill_flow_compensation_model',
  'supertack_plate_temp',
  'supertack_plate_temp_initial_layer',
  'support_material_interface_fan_speed',
  'temperature_vitrification',
  'textured_cool_plate_temp',
  'textured_cool_plate_temp_initial_layer',
  'textured_plate_temp',
  'textured_plate_temp_initial_layer',
  'travel_slope',
  'wipe',
  'wipe_distance',
  'z_hop',
  'z_hop_types',
  'z_hop_when_prime',
]);

const NON_PROCESS_DIFF_KEYS = new Set([
  'printer_model',
  'printer_settings_id',
  'printer_inherits',
  'printer_variant',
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
  'different_settings_to_system',
  'version',
  'wipe_tower_x',
  'wipe_tower_y',
  'extruder_clearance_height_to_rod',
  'extruder_clearance_height_to_lid',
  'extruder_clearance_radius',
]);

// Verified Snapmaker U1 (0.4 nozzle) Klipper G-code & hardware constants (from Tiger+0.16-U1.3mf)
const U1_MACHINE_START_GCODE = `;===== date: 20260128 =====================

PRINT_START
DEFECT_DETECTION_START
SET_PRINT_STATS_INFO TOTAL_LAYER={total_layer_count} CURRENT_LAYER=0
TIMELAPSE_START
M140 S{bed_temperature_initial_layer_single}
M104 T{initial_extruder} S140
M204 S10000

G28 X Y
;===== 床面异物检测 ========
T{initial_extruder}
G90
DEFECT_DETECTION_DETECT_BED
;===== 取放头检测 =================
SM_PRINT_CHECK_SWITCH_EXTRUDER

;===== 自动进料 & 挤出流量 & 预挤出 ======================
SM_PRINT_EXTRUDER_PREHEAT EXTRUDER=1 TEMP=140
SM_PRINT_AUTO_FEED EXTRUDER=0
SM_PRINT_FLOW_CALIBRATE EXTRUDER=0
SM_PRINT_EXTRUDER_PREHEAT EXTRUDER=2 TEMP=140
SM_PRINT_AUTO_FEED EXTRUDER=1
SM_PRINT_FLOW_CALIBRATE EXTRUDER=1
SM_PRINT_EXTRUDER_PREHEAT EXTRUDER=3 TEMP=140
SM_PRINT_AUTO_FEED EXTRUDER=2
SM_PRINT_FLOW_CALIBRATE EXTRUDER=2
SM_PRINT_AUTO_FEED EXTRUDER=3
SM_PRINT_FLOW_CALIBRATE EXTRUDER=3
M104 S0 T0 A0
M104 S0 T1 A0
M104 S0 T2 A0
M104 S0 T3 A0
M104 T{initial_extruder} S{nozzle_temperature[initial_extruder] - 90}

;===== 粗回零 =================
T{initial_extruder}
M106 S255
M106 P2 S0
MOVE_TO_DISCARD_FILAMENT_POSITION
M109 T{initial_extruder} S{nozzle_temperature[initial_extruder] - 90}
ROUGHLY_CLEAN_NOZZLE_WITH_DISCARD
MOVE_TO_XY_IDLE_POSITION_EXTRUDER
G28 Z I140 J140

;===== 检测钢板 =================
DETECT_BED_PLATE

;===== 深度清洁喷嘴 =================
G90
G0 Z5 F10000
MOVE_TO_DISCARD_FILAMENT_POSITION
M109 S{nozzle_temperature[initial_extruder] - 50}
ROUGHLY_CLEAN_NOZZLE
MOVE_TO_XY_IDLE_POSITION_EXTRUDER
FINELY_CLEAN_NOZZLE_STAGE_1
M104 S{nozzle_temperature[initial_extruder] - 90}
G0 Z5 F10000
MOVE_TO_DISCARD_FILAMENT_POSITION
ROUGHLY_CLEAN_NOZZLE
MOVE_TO_XY_IDLE_POSITION_EXTRUDER
FINELY_CLEAN_NOZZLE_STAGE_2

;===== 精回零 =================
M106 S255
M109 S{nozzle_temperature[initial_extruder] - 90}
M190 S{bed_temperature_initial_layer_single}
M107 P2
G90
G0 Z5 F10000
{if curr_bed_type=="High Temp Plate"}
G28 Z Z_OFFSET -0.07
{elsif curr_bed_type=="Graphic Effect Plate"}
G28 Z Z_OFFSET -0.07
{else}
G28 Z
{endif}

;===== 热床调平 =================
{if curr_bed_type=="High Temp Plate"}
BED_MESH_CALIBRATE PROBE_COUNT=11,11 Z_OFFSET=-0.07
{elsif curr_bed_type=="Graphic Effect Plate"}
BED_MESH_CALIBRATE PROBE_COUNT=11,11 Z_OFFSET=-0.07
{else}
BED_MESH_CALIBRATE PROBE_COUNT=11,11
{endif}

;===== 画起始线 =================
G90
G1 Z1.5
G0 X85 Y1 Z2 F18000
M109 S{nozzle_temperature_initial_layer[initial_extruder]}
G1 Z0.2
M83
G1 X185 E15 F360
G1 Z1.5

G90
M106 S0`;

const U1_CHANGE_FILAMENT_GCODE = `;===== date: 20251213=====================
; Change Tool[previous_extruder] -> Tool[next_extruder] (layer [layer_num])
{
local max_speed_toolchange = 350.0;
local wait_for_extruder_temp = true;
position[2] = position[2] + 2.0;
local speed_toolchange = max_speed_toolchange;
if travel_speed < max_speed_toolchange then
      speed_toolchange = travel_speed;
endif
"G91
G1 Z1.5 F1800
G90
";
"G1 F" + (speed_toolchange * 60) + "
";
if wait_for_extruder_temp and not((layer_num < 0) and (next_extruder == initial_tool)) then
      "
";
      "; " + layer_num + "
";
      if layer_num == 0 then
            "M109 S" + first_layer_temperature[next_extruder] + " T" + next_extruder + "
";
      else
            "M109 S" + temperature[next_extruder] + " T" + next_extruder + "
";
      endif
endif
"M400" + "
";
"T" + next_extruder + "
";
if filament_type[next_extruder] == "PVA" then
"SET_VELOCITY_LIMIT ACCEL=3000
";
else
endif
if previous_extruder != next_extruder and initial_extruder != next_extruder then
"SM_PRINT_PREEXTRUDE_FILAMENT INDEX=" + next_extruder + "
";
endif
"G90
";
}
`;

const U1_BEFORE_LAYER_CHANGE_GCODE = `;BEFORE_LAYER_CHANGE
;[layer_z]
G92 E0
TIMELAPSE_TAKE_FRAME
DEFECT_DETECTION_DETECT`;

const U1_LAYER_CHANGE_GCODE = `;AFTER_LAYER_CHANGE
;[layer_z]
SET_PRINT_STATS_INFO TOTAL_LAYER={total_layer_count} CURRENT_LAYER={layer_num+1}`;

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

function selectU1ProcessPreset(layerHeightVal: unknown): {
  presetId: string;
  layerHeight: string;
} {
  const parsed =
    typeof layerHeightVal === 'number'
      ? layerHeightVal
      : typeof layerHeightVal === 'string'
        ? parseFloat(layerHeightVal)
        : NaN;
  const lh = Number.isFinite(parsed) && parsed >= 0.05 && parsed <= 0.36 ? parsed : 0.2;
  const lhStr = String(Number(lh.toFixed(2)));
  if (lh <= 0.09) {
    return { presetId: '0.08 High Quality @Snapmaker U1 (0.4 nozzle)', layerHeight: lhStr };
  }
  if (lh <= 0.14) {
    return { presetId: '0.12 Fine @Snapmaker U1 (0.4 nozzle)', layerHeight: lhStr };
  }
  if (lh <= 0.18) {
    return { presetId: '0.16 Optimal @Snapmaker U1 (0.4 nozzle)', layerHeight: lhStr };
  }
  if (lh <= 0.22) {
    return { presetId: '0.20 Standard @Snapmaker U1 (0.4 nozzle)', layerHeight: lhStr };
  }
  return { presetId: '0.24 Draft @Snapmaker U1 (0.4 nozzle)', layerHeight: lhStr };
}

function clampTowerCoord4(val: unknown, fallback: string): string[] {
  const raw = Array.isArray(val) ? val[0] : val;
  const num = typeof raw === 'number' ? raw : typeof raw === 'string' ? parseFloat(raw) : NaN;
  if (!Number.isFinite(num)) return [fallback, fallback, fallback, fallback];
  const clamped = Math.max(13, Math.min(240, num));
  const v = String(Number(clamped.toFixed(1)));
  return [v, v, v, v];
}

function resizeArrayTo4(arr: unknown, fallback: string): string[] {
  if (!Array.isArray(arr) || arr.length === 0) {
    return [fallback, fallback, fallback, fallback];
  }
  const clean = arr.map((v) => (v === null || v === undefined ? fallback : String(v)));
  while (clean.length < 4) clean.push(clean[clean.length - 1] ?? fallback);
  return clean.slice(0, 4);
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
  return !STRUCTURAL_OBJECT_META_KEYS.has(key.toLowerCase()) && !FOREIGN_MACHINE_KEYS.has(key.toLowerCase());
}

/**
 * Reviews imported 3MF print settings, preserves creator print-quality/process settings
 * (such as fuzzy skin, layer height, walls, infill, supports, seam, brim, speeds),
 * and adapts any non-Snapmaker-U1 machine/bed/nozzle/extruder/G-code settings to match
 * native Snapmaker U1 (0.4 nozzle) Klipper 4-toolhead profiles.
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

  // 1. Copy safe creator process / quality settings while stripping foreign machine hardware keys
  const adapted: Record<string, unknown> = {};
  const processOverrideKeys = new Set<string>();

  for (const [key, value] of Object.entries(raw)) {
    if (FOREIGN_MACHINE_KEYS.has(key) || NON_PROCESS_DIFF_KEYS.has(key)) continue;
    if (PER_EXTRUDER_ARRAY_KEYS.has(key)) continue;
    if (value === undefined || value === null) continue;
    adapted[key] = value;
    processOverrideKeys.add(key);
  }

  // 2. Snapmaker U1 machine, Klipper firmware & 4-toolhead profile identity
  if (rawPrinter && !isNativeU1Source) {
    adaptations.push(`Printer converted "${rawPrinter}" → "Snapmaker U1 (0.4 nozzle)"`);
  }
  adapted.from = 'project';
  adapted.name = 'project_settings';
  adapted.version = '2.3.1';
  adapted.printer_model = 'Snapmaker U1';
  adapted.printer_settings_id = 'Snapmaker U1 (0.4 nozzle)';
  adapted.printer_variant = '0.4';
  adapted.printer_structure = 'undefine';
  adapted.gcode_flavor = 'klipper';
  adapted.upward_compatible_machine = [];
  adapted.print_compatible_printers = [
    'Snapmaker U1 (0.4 nozzle)',
    'Snapmaker U1 (0.4 nozzle)',
    'Snapmaker U1 (0.4 nozzle)',
    'Snapmaker U1 (0.4 nozzle)',
  ];
  adapted.inherits_group = ['', '', '', ''];
  adapted.filename_format = '{input_filename_base}_{filament_type[0]}_{print_time}.gcode';
  adapted.thumbnails = '48x48/PNG, 300x300/PNG';
  adapted.thumbnails_format = 'PNG';

  // 4 independent physical toolheads (NOT single-extruder AMS)
  if (raw.single_extruder_multi_material === '1' || raw.single_extruder_multi_material === 1) {
    adaptations.push('Disabled single-extruder AMS mode → 4 independent Snapmaker U1 toolheads');
  }
  adapted.single_extruder_multi_material = '0';
  adapted.single_extruder_multi_material_priming = '0';
  adapted.enable_long_retraction_when_cut = '0';
  adapted.enable_filament_ramming = '0';
  adapted.enable_arc_fitting = '0';
  adapted.enable_exclude_object = '1';
  adapted.gcode_label_objects = '1';
  adapted.emit_machine_limits_to_gcode = '1';
  adapted.accel_to_decel_enable = '1';
  adapted.support_air_filtration = '1';
  adapted.support_chamber_temp_control = '1';

  // Idle toolhead standby & ooze prevention
  adapted.ooze_prevention = '1';
  adapted.standby_temperature_delta = '-150';
  adapted.tool_change_temprature_wait = '0';
  adapted.preheat_steps = '1';
  adapted.preheat_time = '30';
  adapted.machine_tool_change_time = '5';
  adapted.machine_load_filament_time = '0';
  adapted.machine_unload_filament_time = '0';
  adapted.cooling_tube_length = '5';
  adapted.cooling_tube_retraction = '91.5';
  adapted.parking_pos_retraction = '92';
  adapted.extra_loading_move = '-2';
  adapted.extruder_offset = ['0x0', '0x0', '0x0', '0x0'];
  adapted.extruder_colour = ['#FCE94F', '#FCE94F', '#FCE94F', '#FCE94F'];

  // Snapmaker U1 nozzle & layer bounds
  const rawNozzles = Array.isArray(raw.nozzle_diameter) ? raw.nozzle_diameter.map(String) : [];
  if (rawNozzles.length === 0) {
    adapted.nozzle_diameter = ['0.4', '0.4', '0.4', '0.4'];
    if (Object.keys(raw).length > 0) {
      adaptations.push('Set missing nozzle diameter → 0.4 mm across T0–T3');
    }
  } else if (rawNozzles.length !== 4 || !isNativeU1Source) {
    const primaryNozzle =
      rawNozzles[0] === '0.2' || rawNozzles[0] === '0.6' || rawNozzles[0] === '0.8'
        ? isNativeU1Source
          ? rawNozzles[0]
          : '0.4'
        : '0.4';
    const normalizedNozzles = [primaryNozzle, primaryNozzle, primaryNozzle, primaryNozzle];
    adapted.nozzle_diameter = normalizedNozzles;
    if (rawNozzles.length !== 4 || primaryNozzle !== rawNozzles[0]) {
      adaptations.push(
        `Normalized nozzle array [${rawNozzles.join(', ')}] → [${normalizedNozzles.join(', ')}] for 4 U1 toolheads`
      );
    }
  } else {
    adapted.nozzle_diameter = rawNozzles;
  }
  adapted.nozzle_type = 'hardened_steel';
  adapted.nozzle_height = '2.5';
  adapted.nozzle_volume = '143';
  adapted.nozzle_hrc = '0';

  // Build volume & bed exclusions matching official Snapmaker U1 270×270×270mm bed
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
  adapted.printable_area = ['0.5x1', '270.5x1', '270.5x271', '0.5x271'];
  adapted.printable_height = '270.05';
  adapted.bed_exclude_area = ['0x0', '0x0', '0x0', '0x0'];

  // Bed Type
  const rawBed = typeof raw.curr_bed_type === 'string' ? raw.curr_bed_type.trim() : '';
  if (rawBed && VALID_U1_BED_TYPES.has(rawBed)) {
    adapted.curr_bed_type = rawBed;
  } else {
    if (rawBed) {
      adaptations.push(`Mapped bed type "${rawBed}" → "Textured PEI Plate"`);
    }
    adapted.curr_bed_type = 'Textured PEI Plate';
  }
  adapted.default_bed_type = 'Textured PEI Plate';

  // 3. Process preset mapping & line-width sanitization
  const { presetId, layerHeight } = selectU1ProcessPreset(raw.layer_height);
  const rawProcessId = typeof raw.print_settings_id === 'string' ? raw.print_settings_id.trim() : '';
  if (rawProcessId && /@Snapmaker\s*U1/i.test(rawProcessId)) {
    adapted.print_settings_id = rawProcessId;
  } else {
    if (rawProcessId) {
      adaptations.push(`Mapped process preset "${rawProcessId}" → "${presetId}"`);
    }
    adapted.print_settings_id = presetId;
  }
  adapted.default_print_profile = adapted.print_settings_id;

  adapted.layer_height =
    typeof raw.layer_height === 'string' && parseFloat(raw.layer_height) > 0
      ? raw.layer_height
      : layerHeight;
  adapted.initial_layer_print_height =
    typeof raw.initial_layer_print_height === 'string' && parseFloat(raw.initial_layer_print_height) > 0
      ? raw.initial_layer_print_height
      : adapted.layer_height;

  adapted.line_width = normalizeLineWidth(raw.line_width, '0.42');
  adapted.initial_layer_line_width = normalizeLineWidth(raw.initial_layer_line_width, '0.5');
  adapted.outer_wall_line_width = normalizeLineWidth(raw.outer_wall_line_width, '0.42');
  adapted.inner_wall_line_width = normalizeLineWidth(raw.inner_wall_line_width, '0.45');
  adapted.top_surface_line_width = normalizeLineWidth(raw.top_surface_line_width, '0.42');
  adapted.sparse_infill_line_width = normalizeLineWidth(raw.sparse_infill_line_width, '0.45');
  adapted.internal_solid_infill_line_width = normalizeLineWidth(raw.internal_solid_infill_line_width, '0.42');
  adapted.support_line_width = normalizeLineWidth(raw.support_line_width, '0.42');

  if (!adapted.wall_loops) adapted.wall_loops = '2';
  if (!adapted.sparse_infill_density) adapted.sparse_infill_density = '15%';
  if (!adapted.sparse_infill_pattern) adapted.sparse_infill_pattern = 'gyroid';
  if (!adapted.brim_type) adapted.brim_type = 'no_brim';
  if (!adapted.skirt_loops) adapted.skirt_loops = '0';

  // Ensure safe plate print sequence & U1 toolhead clearance
  const rawSeq = typeof raw.print_sequence === 'string' ? raw.print_sequence.trim() : '';
  if (rawSeq.toLowerCase() === 'by object' && !isNativeU1Source) {
    adapted.print_sequence = 'by layer';
    adaptations.push('Switched print sequence "by object" → "by layer" to prevent U1 gantry height collisions');
  } else {
    adapted.print_sequence = rawSeq || 'by layer';
  }
  adapted.extruder_clearance_height_to_rod = '27.5';
  adapted.extruder_clearance_height_to_lid = '140';
  adapted.extruder_clearance_radius = '72.5';

  // Prime / Wipe tower settings for 4-toolhead pressure stabilization (no nozzle flush purge)
  adapted.enable_prime_tower =
    isNativeU1Source && (raw.enable_prime_tower === '0' || raw.enable_prime_tower === 0) ? '0' : '1';
  adapted.purge_in_prime_tower = '0';
  adapted.prime_tower_width = isNativeU1Source && raw.prime_tower_width ? String(raw.prime_tower_width) : '30';
  adapted.prime_tower_brim_width =
    isNativeU1Source && raw.prime_tower_brim_width ? String(raw.prime_tower_brim_width) : '5';
  adapted.prime_tower_brim_chamfer = '1';
  adapted.prime_tower_brim_chamfer_max_width = '4';
  adapted.prime_volume = isNativeU1Source && raw.prime_volume ? String(raw.prime_volume) : '36';
  adapted.wipe_tower_bridging = '10';
  adapted.wipe_tower_cone_angle = '15';
  adapted.wipe_tower_extra_flow = '100%';
  adapted.wipe_tower_extra_rib_length = '8';
  adapted.wipe_tower_extra_spacing = '120%';
  adapted.wipe_tower_filament = '0';
  adapted.wipe_tower_fillet_wall = '1';
  adapted.wipe_tower_max_purge_speed = '90';
  adapted.wipe_tower_rib_width = '8';
  adapted.wipe_tower_wall_type = 'rib';
  adapted.wipe_tower_x = clampTowerCoord4(raw.wipe_tower_x, '13');
  adapted.wipe_tower_y = clampTowerCoord4(raw.wipe_tower_y, '202');
  adapted.wiping_volumes_extruders = ['70', '70', '70', '70'];
  adapted.flush_volumes_vector = ['140', '140', '140', '140'];

  // Snapmaker U1 Klipper kinematics & acceleration limits
  adapted.machine_max_acceleration_e = ['5000', '5000', '5000', '5000'];
  adapted.machine_max_acceleration_extruding = ['20000', '20000', '20000', '20000'];
  adapted.machine_max_acceleration_retracting = ['5000', '5000', '5000', '5000'];
  adapted.machine_max_acceleration_travel = ['20000', '20000', '20000', '20000'];
  adapted.machine_max_acceleration_x = ['20000', '20000', '20000', '20000'];
  adapted.machine_max_acceleration_y = ['20000', '20000', '20000', '20000'];
  adapted.machine_max_acceleration_z = ['500', '200', '200', '200'];
  adapted.machine_max_jerk_e = ['2.5', '2.5', '2.5', '2.5'];
  adapted.machine_max_jerk_x = ['9', '9', '9', '9'];
  adapted.machine_max_jerk_y = ['9', '9', '9', '9'];
  adapted.machine_max_jerk_z = ['3', '0.4', '0.4', '0.4'];
  adapted.machine_max_junction_deviation = ['0', '0', '0', '0'];
  adapted.machine_max_speed_e = ['30', '25', '25', '25'];
  adapted.machine_max_speed_x = ['500', '200', '200', '200'];
  adapted.machine_max_speed_y = ['500', '200', '200', '200'];
  adapted.machine_max_speed_z = ['20', '12', '12', '12'];
  adapted.machine_min_extruding_rate = ['0', '0', '0', '0'];
  adapted.machine_min_travel_rate = ['0', '0', '0', '0'];
  adapted.start_end_points = ['30x-3', '54x245', '54x245', '54x245'];

  // Snapmaker U1 Klipper G-code macros
  adapted.machine_start_gcode = U1_MACHINE_START_GCODE;
  adapted.machine_end_gcode = ' PRINT_END\nTIMELAPSE_STOP';
  adapted.change_filament_gcode = U1_CHANGE_FILAMENT_GCODE;
  adapted.before_layer_change_gcode = U1_BEFORE_LAYER_CHANGE_GCODE;
  adapted.layer_change_gcode = U1_LAYER_CHANGE_GCODE;
  adapted.machine_pause_gcode = 'M600';

  // 4. Normalize all per-extruder / per-filament arrays to 4 independent U1 toolheads
  let rawColorCount = 0;
  for (const fKey of PER_EXTRUDER_ARRAY_KEYS) {
    if (fKey === 'filament_colour' && Array.isArray(raw[fKey])) {
      rawColorCount = raw[fKey].length;
    }
    if (fKey in raw && Array.isArray(raw[fKey])) {
      adapted[fKey] = resizeArrayTo4(raw[fKey], String((raw[fKey] as unknown[])[0] ?? '0'));
    }
  }
  if (rawColorCount > 4) {
    adaptations.push(`Mapped ${rawColorCount} source filament slots → 4 Snapmaker U1 toolheads (T0–T3)`);
  }

  adapted.filament_colour = toolheads.map((t) => t.color.toUpperCase());
  adapted.filament_type = toolheads.map((t) => t.filament);
  adapted.filament_vendor = toolheads.map(() => 'Generic');
  adapted.filament_settings_id = toolheads.map((t) => `Generic ${t.filament}`);
  adapted.default_filament_profile = toolheads.map((t) => `Snapmaker ${t.filament}`);
  adapted.default_filament_colour = ['', '', '', ''];
  adapted.filament_ids = ['', '', '', ''];
  adapted.filament_start_gcode = ['', '', '', ''];
  adapted.filament_end_gcode = [
    '; filament end gcode \nM106 P3 S0\n',
    '; filament end gcode \nM106 P3 S0\n',
    '; filament end gcode \nM106 P3 S0\n',
    '; filament end gcode \nM106 P3 S0\n',
  ];
  adapted.filament_diameter = resizeArrayTo4(raw.filament_diameter, '1.75');
  adapted.filament_density = resizeArrayTo4(raw.filament_density, '1.27');
  adapted.filament_is_support = resizeArrayTo4(raw.filament_is_support, '0');
  adapted.filament_soluble = resizeArrayTo4(raw.filament_soluble, '0');
  adapted.max_layer_height = ['0.32', '0.32', '0.32', '0.32'];
  adapted.min_layer_height = ['0.08', '0.08', '0.08', '0.08'];
  adapted.retract_lift_below = ['269', '269', '269', '269'];
  adapted.retract_lift_enforce = ['All Surfaces', 'All Surfaces', 'All Surfaces', 'All Surfaces'];
  adapted.retract_length_toolchange = isNativeU1Source && Array.isArray(raw.retract_length_toolchange)
    ? resizeArrayTo4(raw.retract_length_toolchange, '10')
    : ['10', '10', '10', '10'];
  adapted.retraction_length = isNativeU1Source && Array.isArray(raw.retraction_length)
    ? resizeArrayTo4(raw.retraction_length, '1.5')
    : ['1.5', '1.5', '1.5', '1.5'];
  adapted.z_hop = resizeArrayTo4(raw.z_hop, '0.4');
  adapted.z_hop_types = resizeArrayTo4(raw.z_hop_types, 'Auto Lift');
  adapted.z_hop_when_prime = ['0', '0', '0', '0'];
  adapted.wipe = resizeArrayTo4(raw.wipe, '1');
  adapted.wipe_distance = resizeArrayTo4(raw.wipe_distance, '2');
  adapted.retract_when_changing_layer = resizeArrayTo4(raw.retract_when_changing_layer, '1');

  // 5. Preserve object-level overrides (e.g. per-object Fuzzy Skin on sculpted models)
  const cleanObjectOverrides: Record<string, string> = {};
  for (const [k, v] of Object.entries(objOverridesIn)) {
    if (!isAllowedObjectOverrideKey(k)) continue;
    cleanObjectOverrides[k] = v;
  }

  // Track preserved process overrides in different_settings_to_system[0] so Snorca retains them
  const preservedDiffKeys = Array.from(processOverrideKeys).filter(
    (k) => !PER_EXTRUDER_ARRAY_KEYS.has(k) && !NON_PROCESS_DIFF_KEYS.has(k)
  );
  adapted.different_settings_to_system = [
    preservedDiffKeys.join(';'),
    '',
    '',
    '',
    '',
    '',
  ];

  // Build concise user-facing summary of transferred creator settings
  const fuzzyMode =
    cleanObjectOverrides.fuzzy_skin ?? (typeof adapted.fuzzy_skin === 'string' ? adapted.fuzzy_skin : undefined);
  if (fuzzyMode && fuzzyMode !== 'none' && fuzzyMode !== '0') {
    const thick = cleanObjectOverrides.fuzzy_skin_thickness ?? adapted.fuzzy_skin_thickness ?? '0.3';
    const dist = cleanObjectOverrides.fuzzy_skin_point_distance ?? adapted.fuzzy_skin_point_distance ?? '0.8';
    preservedSummary.push(`Fuzzy Skin: ${fuzzyMode} (${thick} mm / ${dist} mm)`);
  }
  if (raw.layer_height) {
    preservedSummary.push(`Layer height: ${adapted.layer_height} mm`);
  }
  if (raw.wall_loops || cleanObjectOverrides.wall_loops) {
    preservedSummary.push(`Walls: ${cleanObjectOverrides.wall_loops ?? adapted.wall_loops} loops`);
  }
  if (raw.sparse_infill_density || cleanObjectOverrides.sparse_infill_density) {
    const pat = cleanObjectOverrides.sparse_infill_pattern ?? adapted.sparse_infill_pattern ?? 'gyroid';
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
    preservedSummary.push(`${preservedDiffKeys.length} slicer parameters preserved`);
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
