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
  'filament_adaptive_volumetric_speed',
  'filament_bridge_speed',
  'filament_colour',
  'filament_cooling_before_tower',
  'filament_cost',
  'filament_density',
  'filament_deretraction_speed',
  'filament_diameter',
  'filament_diameter_map',
  'filament_enable_overhang_speed',
  'filament_extruder_compatibility',
  'filament_extruder_variant',
  'filament_flow_ratio',
  'filament_flush_temp',
  'filament_flush_temp_fast',
  'filament_flush_volumetric_speed',
  'filament_idle_travel_cooling_enabled',
  'filament_is_support',
  'filament_long_retractions_when_cut',
  'filament_max_volumetric_speed',
  'filament_metal_stickiness',
  'filament_minimal_purge_on_wipe_tower',
  'filament_overhang_1_4_speed',
  'filament_overhang_2_4_speed',
  'filament_overhang_3_4_speed',
  'filament_overhang_4_4_speed',
  'filament_overhang_totally_speed',
  'filament_pre_cooling_temperature',
  'filament_pre_cooling_temperature_nc',
  'filament_pre_heating_enabled',
  'filament_preheat_temperature_delta',
  'filament_prime_tower_speed_factor_curve',
  'filament_ramming_travel_time',
  'filament_ramming_travel_time_nc',
  'filament_ramming_volumetric_speed',
  'filament_ramming_volumetric_speed_nc',
  'filament_retract_before_wipe',
  'filament_retract_length_nc',
  'filament_retract_length_toolchange',
  'filament_retract_restart_extra',
  'filament_retract_restart_extra_toolchange',
  'filament_retract_when_changing_layer',
  'filament_retraction_distances_when_cut',
  'filament_retraction_length',
  'filament_retraction_minimum_travel',
  'filament_retraction_speed',
  'filament_self_index',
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

// Verified Snapmaker Orca 2.3.1 scalar process keys allowed in Snapmaker U1 project_settings.config
const U1_SCALAR_PROCESS_KEYS = new Set([
  'accel_to_decel_factor',
  'adaptive_bed_mesh_margin',
  'align_infill_direction_to_model',
  'alternate_extra_wall',
  'bottom_shell_layers',
  'bottom_shell_thickness',
  'bottom_solid_infill_flow_ratio',
  'bottom_surface_density',
  'bottom_surface_pattern',
  'bridge_acceleration',
  'bridge_angle',
  'bridge_density',
  'bridge_flow',
  'bridge_no_support',
  'bridge_speed',
  'brim_ears_detection_length',
  'brim_ears_max_angle',
  'brim_object_gap',
  'brim_type',
  'brim_width',
  'calib_flowrate_topinfill_special_order',
  'counterbore_hole_bridging',
  'default_acceleration',
  'default_jerk',
  'default_junction_deviation',
  'delta_temperature',
  'detect_narrow_internal_solid_infill',
  'detect_overhang_wall',
  'detect_thin_wall',
  'disable_m73',
  'dont_filter_internal_bridges',
  'draft_shield',
  'elefant_foot_compensation',
  'elefant_foot_compensation_layers',
  'enable_change_pressure_when_wiping',
  'enable_extra_bridge_layer',
  'enable_overhang_speed',
  'enable_support',
  'enforce_support_layers',
  'ensure_vertical_shell_thickness',
  'exclude_object',
  'extra_perimeters_on_overhangs',
  'extra_solid_infills',
  'extrusion_rate_smoothing_external_perimeter_only',
  'fan_kickstart',
  'fan_speedup_overhangs',
  'fan_speedup_time',
  'fill_multiline',
  'filter_out_gap_fill',
  'flush_into_infill',
  'flush_into_objects',
  'flush_into_support',
  'flush_multiplier',
  'fuzzy_skin',
  'fuzzy_skin_first_layer',
  'fuzzy_skin_mode',
  'fuzzy_skin_noise_type',
  'fuzzy_skin_octaves',
  'fuzzy_skin_persistence',
  'fuzzy_skin_point_distance',
  'fuzzy_skin_scale',
  'fuzzy_skin_thickness',
  'gap_fill_target',
  'gap_infill_speed',
  'gcode_add_line_number',
  'gcode_comments',
  'has_scarf_joint_seam',
  'high_current_on_filament_swap',
  'hole_to_polyhole',
  'hole_to_polyhole_threshold',
  'hole_to_polyhole_twisted',
  'independent_support_layer_height',
  'infill_anchor',
  'infill_anchor_max',
  'infill_combination',
  'infill_combination_max_layer_height',
  'infill_direction',
  'infill_jerk',
  'infill_lock_depth',
  'infill_overhang_angle',
  'infill_shift_step',
  'infill_wall_overlap',
  'initial_layer_acceleration',
  'initial_layer_infill_speed',
  'initial_layer_jerk',
  'initial_layer_line_width',
  'initial_layer_min_bead_width',
  'initial_layer_print_height',
  'initial_layer_speed',
  'initial_layer_travel_speed',
  'inner_wall_acceleration',
  'inner_wall_jerk',
  'inner_wall_line_width',
  'inner_wall_speed',
  'interface_shells',
  'interlocking_beam',
  'interlocking_beam_layer_count',
  'interlocking_beam_width',
  'interlocking_boundary_avoidance',
  'interlocking_depth',
  'interlocking_orientation',
  'internal_bridge_angle',
  'internal_bridge_density',
  'internal_bridge_flow',
  'internal_bridge_speed',
  'internal_solid_infill_acceleration',
  'internal_solid_infill_line_width',
  'internal_solid_infill_pattern',
  'internal_solid_infill_speed',
  'ironing_angle',
  'ironing_flow',
  'ironing_inset',
  'ironing_pattern',
  'ironing_spacing',
  'ironing_speed',
  'ironing_type',
  'is_infill_first',
  'lateral_lattice_angle_1',
  'lateral_lattice_angle_2',
  'layer_height',
  'line_width',
  'make_overhang_printable',
  'make_overhang_printable_angle',
  'make_overhang_printable_hole_size',
  'manual_filament_change',
  'max_bridge_length',
  'max_resonance_avoidance_speed',
  'max_travel_detour_distance',
  'max_volumetric_extrusion_rate_slope',
  'max_volumetric_extrusion_rate_slope_segment_length',
  'min_bead_width',
  'min_feature_size',
  'min_length_factor',
  'min_resonance_avoidance_speed',
  'min_skirt_length',
  'min_width_top_surface',
  'minimum_sparse_infill_area',
  'mmu_segmented_region_interlocking_depth',
  'mmu_segmented_region_max_width',
  'only_one_wall_first_layer',
  'only_one_wall_top',
  'other_layers_print_sequence_nums',
  'outer_wall_acceleration',
  'outer_wall_jerk',
  'outer_wall_line_width',
  'outer_wall_speed',
  'overhang_1_4_speed',
  'overhang_2_4_speed',
  'overhang_3_4_speed',
  'overhang_4_4_speed',
  'overhang_reverse',
  'overhang_reverse_internal_only',
  'overhang_reverse_threshold',
  'pellet_modded_printer',
  'precise_outer_wall',
  'precise_z_height',
  'preferred_orientation',
  'print_flow_ratio',
  'print_order',
  'print_sequence',
  'raft_contact_distance',
  'raft_expansion',
  'raft_first_layer_density',
  'raft_first_layer_expansion',
  'raft_layers',
  'ramming_line_width_ratio',
  'ramming_pressure_advance_value',
  'reduce_crossing_wall',
  'reduce_infill_retraction',
  'resolution',
  'resonance_avoidance',
  'role_based_wipe_speed',
  'scarf_angle_threshold',
  'scarf_joint_flow_ratio',
  'scarf_joint_speed',
  'scarf_overhang_threshold',
  'seam_gap',
  'seam_position',
  'seam_slope_conditional',
  'seam_slope_entire_loop',
  'seam_slope_inner_walls',
  'seam_slope_min_length',
  'seam_slope_start_height',
  'seam_slope_steps',
  'seam_slope_type',
  'silent_mode',
  'single_loop_draft_shield',
  'skeleton_infill_density',
  'skeleton_infill_line_width',
  'skin_infill_density',
  'skin_infill_depth',
  'skin_infill_line_width',
  'skirt_distance',
  'skirt_height',
  'skirt_loops',
  'skirt_speed',
  'skirt_start_angle',
  'skirt_type',
  'slice_closing_radius',
  'slicing_mode',
  'slow_down_layers',
  'slowdown_for_curled_perimeters',
  'small_area_infill_flow_compensation',
  'small_perimeter_speed',
  'small_perimeter_threshold',
  'solid_infill_direction',
  'solid_infill_filament',
  'solid_infill_rotate_template',
  'sparse_infill_acceleration',
  'sparse_infill_density',
  'sparse_infill_filament',
  'sparse_infill_line_width',
  'sparse_infill_pattern',
  'sparse_infill_rotate_template',
  'sparse_infill_speed',
  'spiral_finishing_flow_ratio',
  'spiral_mode',
  'spiral_mode_max_xy_smoothing',
  'spiral_mode_smooth',
  'spiral_starting_flow_ratio',
  'staggered_inner_seams',
  'support_angle',
  'support_base_pattern',
  'support_base_pattern_spacing',
  'support_bottom_interface_spacing',
  'support_bottom_z_distance',
  'support_critical_regions_only',
  'support_expansion',
  'support_filament',
  'support_interface_bottom_layers',
  'support_interface_filament',
  'support_interface_loop_pattern',
  'support_interface_not_for_body',
  'support_interface_pattern',
  'support_interface_spacing',
  'support_interface_speed',
  'support_interface_top_layers',
  'support_ironing',
  'support_ironing_flow',
  'support_ironing_pattern',
  'support_ironing_spacing',
  'support_line_width',
  'support_multi_bed_types',
  'support_object_first_layer_gap',
  'support_object_xy_distance',
  'support_on_build_plate_only',
  'support_remove_small_overhang',
  'support_speed',
  'support_style',
  'support_threshold_angle',
  'support_threshold_overlap',
  'support_top_z_distance',
  'support_type',
  'symmetric_infill_y_axis',
  'thick_bridges',
  'thick_internal_bridges',
  'time_cost',
  'timelapse_type',
  'top_bottom_infill_wall_overlap',
  'top_shell_layers',
  'top_shell_thickness',
  'top_solid_infill_flow_ratio',
  'top_surface_acceleration',
  'top_surface_density',
  'top_surface_jerk',
  'top_surface_line_width',
  'top_surface_pattern',
  'top_surface_speed',
  'travel_acceleration',
  'travel_jerk',
  'travel_speed',
  'travel_speed_z',
  'tree_support_adaptive_layer_height',
  'tree_support_angle_slow',
  'tree_support_auto_brim',
  'tree_support_branch_angle',
  'tree_support_branch_angle_organic',
  'tree_support_branch_diameter',
  'tree_support_branch_diameter_angle',
  'tree_support_branch_diameter_organic',
  'tree_support_branch_distance',
  'tree_support_branch_distance_organic',
  'tree_support_brim_width',
  'tree_support_tip_diameter',
  'tree_support_top_rate',
  'tree_support_wall_count',
  'use_firmware_retraction',
  'use_relative_e_distances',
  'wall_direction',
  'wall_distribution_count',
  'wall_filament',
  'wall_generator',
  'wall_loops',
  'wall_sequence',
  'wall_transition_angle',
  'wall_transition_filter_deviation',
  'wall_transition_length',
  'wipe_before_external_loop',
  'wipe_on_loops',
  'wipe_speed',
  'wipe_tower_no_sparse_layers',
  'wipe_tower_rotation_angle',
  'xy_contour_compensation',
  'xy_hole_compensation',
  'z_offset',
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

function unwrapScalarProcessValue(val: unknown): string | null {
  const raw = Array.isArray(val) ? val[0] : val;
  if (raw === undefined || raw === null) return null;
  return String(raw);
}

function sanitizeU1ProcessValue(key: string, valStr: string): string {
  const num = Number(valStr);
  switch (key) {
    // Filament selector keys in Snapmaker Orca require 1-based extruder indices [1, 2147483647]
    case 'solid_infill_filament':
    case 'sparse_infill_filament':
    case 'wall_filament': {
      if (!Number.isFinite(num) || num < 1) return '1';
      return String(Math.floor(num));
    }
    case 'support_filament':
    case 'support_interface_filament': {
      if (!Number.isFinite(num) || num < 0) return '0';
      return String(Math.floor(num));
    }
    // Snapmaker Orca requires tree_support_wall_count in [0, 2] (-1 is Bambu 2.x "Auto")
    case 'tree_support_wall_count': {
      if (!Number.isFinite(num) || num < 0) return '0';
      return String(Math.min(2, Math.floor(num)));
    }
    case 'raft_first_layer_expansion': {
      if (!Number.isFinite(num) || num < 0) return '2';
      return valStr;
    }
    case 'support_threshold_angle': {
      if (!Number.isFinite(num) || num < 0) return '25';
      return String(Math.min(89, num));
    }
    case 'brim_width':
    case 'flush_multiplier': {
      if (!Number.isFinite(num) || num < 0) return '0';
      return valStr;
    }
    case 'skirt_loops': {
      if (!Number.isFinite(num) || num < 0) return '0';
      return String(Math.floor(num));
    }
    case 'travel_speed': {
      if (!Number.isFinite(num) || num <= 0) return '500';
      return String(Math.min(500, num));
    }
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

  // 1. Copy validated Snapmaker Orca process settings (converting Bambu 2.x 1-element arrays & clamping sentinel values)
  const adapted: Record<string, unknown> = {};
  const processOverrideKeys = new Set<string>();

  for (const [key, value] of Object.entries(raw)) {
    if (FOREIGN_MACHINE_KEYS.has(key) || NON_PROCESS_DIFF_KEYS.has(key)) continue;
    if (PER_EXTRUDER_ARRAY_KEYS.has(key)) continue;
    if (!U1_SCALAR_PROCESS_KEYS.has(key)) continue;
    const unwrapped = unwrapScalarProcessValue(value);
    if (unwrapped === null) continue;
    const sanitized = sanitizeU1ProcessValue(key, unwrapped);
    if (sanitized !== unwrapped) {
      adaptations.push(`Clamped ${key}: ${unwrapped} → ${sanitized} for Snapmaker U1`);
    }
    adapted[key] = sanitized;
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
  adapted.head_wrap_detect_zone = [];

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

  // Snapmaker U1 speed, acceleration, jerk & wipe defaults (from native Snapmaker U1 0.20 Standard profile)
  adapted.default_acceleration = '10000';
  adapted.inner_wall_acceleration = '10000';
  adapted.outer_wall_acceleration = adapted.outer_wall_acceleration ?? '5000';
  adapted.top_surface_acceleration = adapted.top_surface_acceleration ?? '2000';
  adapted.travel_acceleration = adapted.travel_acceleration ?? '10000';
  adapted.initial_layer_acceleration = adapted.initial_layer_acceleration ?? '500';
  adapted.sparse_infill_acceleration = adapted.sparse_infill_acceleration ?? '100%';
  adapted.bridge_acceleration = '50%';
  adapted.internal_solid_infill_acceleration = '100%';
  adapted.travel_jerk = '12';
  adapted.default_jerk = adapted.default_jerk ?? '0';
  adapted.infill_jerk = adapted.infill_jerk ?? '9';
  adapted.initial_layer_jerk = adapted.initial_layer_jerk ?? '9';
  adapted.inner_wall_jerk = adapted.inner_wall_jerk ?? '9';
  adapted.outer_wall_jerk = adapted.outer_wall_jerk ?? '9';
  adapted.top_surface_jerk = adapted.top_surface_jerk ?? '9';
  adapted.outer_wall_speed = adapted.outer_wall_speed ?? '200';
  adapted.inner_wall_speed = adapted.inner_wall_speed ?? '300';
  adapted.sparse_infill_speed = adapted.sparse_infill_speed ?? '270';
  adapted.internal_solid_infill_speed = adapted.internal_solid_infill_speed ?? '250';
  adapted.top_surface_speed = adapted.top_surface_speed ?? '200';
  adapted.gap_infill_speed = adapted.gap_infill_speed ?? '250';
  adapted.bridge_speed = adapted.bridge_speed ?? '50';
  adapted.internal_bridge_speed = adapted.internal_bridge_speed ?? '150%';
  adapted.internal_bridge_flow = adapted.internal_bridge_flow ?? '1';
  adapted.initial_layer_speed = adapted.initial_layer_speed ?? '30';
  adapted.initial_layer_infill_speed = adapted.initial_layer_infill_speed ?? '50';
  adapted.initial_layer_travel_speed = adapted.initial_layer_travel_speed ?? '100%';
  adapted.support_speed = adapted.support_speed ?? '150';
  adapted.support_interface_speed = adapted.support_interface_speed ?? '80';
  adapted.ironing_speed = adapted.ironing_speed ?? '30';
  adapted.small_perimeter_speed = adapted.small_perimeter_speed ?? '50%';
  adapted.scarf_joint_speed = adapted.scarf_joint_speed ?? '100%';
  adapted.scarf_joint_flow_ratio = adapted.scarf_joint_flow_ratio ?? '1';
  adapted.scarf_overhang_threshold = adapted.scarf_overhang_threshold ?? '40%';
  adapted.skirt_speed = adapted.skirt_speed ?? '50';
  adapted.travel_speed = adapted.travel_speed ?? '500';
  adapted.travel_speed_z = adapted.travel_speed_z ?? '0';
  adapted.wipe_speed = '50';
  adapted.role_based_wipe_speed = '1';
  adapted.min_resonance_avoidance_speed = adapted.min_resonance_avoidance_speed ?? '70';
  adapted.max_resonance_avoidance_speed = adapted.max_resonance_avoidance_speed ?? '120';
  adapted.enable_overhang_speed = adapted.enable_overhang_speed ?? '1';
  adapted.overhang_1_4_speed = adapted.overhang_1_4_speed ?? '0';
  adapted.overhang_2_4_speed = adapted.overhang_2_4_speed ?? '50';
  adapted.overhang_3_4_speed = adapted.overhang_3_4_speed ?? '30';
  adapted.overhang_4_4_speed = adapted.overhang_4_4_speed ?? '10';

  // Snapmaker U1 fan & cooling slowdown settings
  adapted.auxiliary_fan = '1';
  adapted.fan_speedup_overhangs = '1';
  adapted.fan_speedup_time = '0';
  adapted.fan_kickstart = '0';
  adapted.slow_down_layers = adapted.slow_down_layers ?? '0';
  adapted.slowdown_for_curled_perimeters = adapted.slowdown_for_curled_perimeters ?? '0';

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
  adapted.filament_long_retractions_when_cut = isNativeU1Source && Array.isArray(raw.filament_long_retractions_when_cut)
    ? resizeArrayTo4(raw.filament_long_retractions_when_cut, 'nil')
    : ['nil', 'nil', 'nil', 'nil'];
  adapted.filament_retraction_distances_when_cut = isNativeU1Source && Array.isArray(raw.filament_retraction_distances_when_cut)
    ? resizeArrayTo4(raw.filament_retraction_distances_when_cut, 'nil')
    : ['nil', 'nil', 'nil', 'nil'];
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

  // Native Snapmaker U1 per-extruder fan, cooling, speed & index arrays
  adapted.fan_min_speed = ['100', '100', '100', '100'];
  adapted.fan_max_speed = ['100', '100', '100', '100'];
  adapted.fan_cooling_layer_time = ['100', '100', '100', '100'];
  adapted.slow_down_layer_time = ['10', '10', '10', '10'];
  adapted.slow_down_for_layer_cooling = ['1', '1', '1', '1'];
  adapted.slow_down_min_speed = ['20', '20', '20', '20'];
  adapted.dont_slow_down_outer_wall = ['0', '0', '0', '0'];
  adapted.additional_cooling_fan_speed = ['100', '100', '100', '100'];
  adapted.during_print_exhaust_fan_speed = ['100', '100', '100', '100'];
  adapted.complete_print_exhaust_fan_speed = ['100', '100', '100', '100'];
  adapted.overhang_fan_speed = ['100', '100', '100', '100'];
  adapted.overhang_fan_threshold = ['50%', '50%', '50%', '50%'];
  adapted.enable_overhang_bridge_fan = ['1', '1', '1', '1'];
  adapted.close_fan_the_first_x_layers = ['1', '1', '1', '1'];
  adapted.full_fan_speed_layer = ['0', '0', '0', '0'];
  adapted.internal_bridge_fan_speed = ['-1', '-1', '-1', '-1'];
  adapted.ironing_fan_speed = ['-1', '-1', '-1', '-1'];
  adapted.support_material_interface_fan_speed = ['-1', '-1', '-1', '-1'];
  adapted.reduce_fan_stop_start_freq = ['1', '1', '1', '1'];
  adapted.retraction_speed = ['30', '30', '30', '30'];
  adapted.deretraction_speed = ['30', '30', '30', '30'];
  adapted.filament_max_volumetric_speed = ['21', '21', '21', '21'];
  adapted.filament_bridge_speed = ['25', '25', '25', '25'];
  adapted.filament_enable_overhang_speed = ['1', '1', '1', '1'];
  adapted.filament_overhang_1_4_speed = ['0', '0', '0', '0'];
  adapted.filament_overhang_2_4_speed = ['50', '50', '50', '50'];
  adapted.filament_overhang_3_4_speed = ['30', '30', '30', '30'];
  adapted.filament_overhang_4_4_speed = ['10', '10', '10', '10'];
  adapted.filament_overhang_totally_speed = ['10', '10', '10', '10'];
  adapted.filament_self_index = ['1', '2', '3', '4'];

  // 5. Preserve object-level overrides (e.g. per-object Fuzzy Skin on sculpted models)
  const cleanObjectOverrides: Record<string, string> = {};
  for (const [k, v] of Object.entries(objOverridesIn)) {
    if (!isAllowedObjectOverrideKey(k)) continue;
    cleanObjectOverrides[k] = sanitizeU1ProcessValue(k, v);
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
