# params
from .python.functions.params_loading import (
    load_experiment_params,
    resolve_probe_geom_path,
)
from .python.functions import config_loading

# utils
from .python.functions.utils import (
    update_status_cell,
    find_per_cond_inputs,
    get_metadata_mapping,
    detect_IR_crossings,
    load_ocr_map,
    load_dlc, 
    align_dlc_to_corrected,
    frame2sample_br_ns5_sync,
    frame2sample_br_ns2_sync,
    short_npz_name,
    
    list_intan_sessions,
    load_stim_detection, 
    save_recording,
    stim_npz_path_from_br_idx,
    butter_lowpass_pos_and_vel,
    butter_lowpass_pos_and_vel_3d,
    
    build_session_index_map,
    find_ns5_by_br_index, 
    find_ns2_by_br_index, 
    
    median_across_trials,
    variance_across_trials,
    extract_peristim_segments,
    detect_stim_channels_from_npz,
    baseline_zero_each_trial,
    aligned_stim_ms, 
    ua_title_from_meta,
    load_intan_aux,
    parse_intan_session_dtkey, 
    load_behavior_npz,
    
    dedup_peaks,
    bin_counts_around_stim,
    smooth_counts_gauss,
    parse_session_metadata_from_csv,
    intan_samples_to_br_ms,
    intan_samples_to_br_samples,
    intan_ms_to_br_ms,
    get_ua_spikesorting_paths,
)
# artifact correction
from .python.functions.artifact_correction import (
    IPCA_Artifact_Correction,
    Template,
    PerChannelIPCACorrectedRecording,
)
# intan
from .python.functions.intan_preproc import (
    reorder_recording_to_geometry,
    StimTriggerResult,
    extract_stim_npz,
    extract_intan_aux_streams_npz,
)    
# blackrock / UA
from .python.functions.br_preproc import (
    list_br_sessions,
    ua_excel_path,
    load_UA_mapping_from_excel,
    apply_ua_mapping_with_regions,
    extract_br_aux_streams_npz,
    load_electrode_mapping,
    get_region_grid,
    get_region_from_group_name,
    build_elec_to_data_idx,
    build_ua_array_probe,
    preprocess_ua_session_ns6,
)

# RSA
from .python.functions.rsa_utils import (
    run_rsa,
)

# impedance
from .python.functions.impedance_utils import (
    get_session_impedances,
)

# plotting
from .python.plotting.plotting import (
    stacked_heatmaps_plus_behv,
    sort_matrix_by_peak,
)

from .python.functions.subspace_detector import (
    subspace_detect_cfar,
    build_subspace_basis,
    filter_peaks_by_local_sigma,
)

from .python.functions.kinematics_utils import (
    strip_cam_prefix,
    simple_beh_labels,
    get_subset_indices,
    find_xy_indices_for_keypoint,
    value_at_ref_time,
    normalize_distance_trace,
    compute_normalized_distance_from_xy_3d,
    extract_normalized_distance,
    butterworth_filter,
    extract_xy_coordinates,
    compute_time_resolved_pairwise_variability,
    compute_trajectory_variability_from_xy_3d,
    median_from_trial_traces,
    mean_sd_from_trial_traces,
    mean_ci95_from_trial_traces,
    mean_ci95_trace_summary,
)

# pipeline hierarchy
from .python.functions.pipeline_hierarchy import (
    SCRIPT_STATUS_COLUMNS,
    COLUMN_DEPENDENCIES,
    get_script_column,
    parse_status_timestamp,
    get_all_ancestor_columns,
    load_session_status_row,
    validate_script_dependencies,
    prompt_dependency_warning,
    check_and_confirm_dependencies,
)


__all__ = [
    # params
    "load_experiment_params",
    "resolve_probe_geom_path",
    "config_loading",

    # utils
    "update_status_cell",
    "short_npz_name",
    "find_per_cond_inputs", 
    "get_metadata_mapping",
    "detect_IR_crossings",
    "load_ocr_map",
    "load_dlc", 
    "align_dlc_to_corrected",
    "frame2sample_br_ns5_sync",
    "frame2sample_br_ns2_sync",
    
    "list_intan_sessions",
    "load_stim_detection", 
    "save_recording",
    
    "load_intan_aux", 
    "load_behavior_npz",
    
    "median_across_trials",
    "variance_across_trials",
    "extract_peristim_segments",
    
    "detect_stim_channels_from_npz",
    "baseline_zero_each_trial",
    "aligned_stim_ms", 
    "ua_title_from_meta",
    "parse_intan_session_dtkey", 
    "build_session_index_map",
    "find_ns5_by_br_index", 
    "find_ns2_by_br_index", 
    
    "butter_lowpass_pos_and_vel",
    "butter_lowpass_pos_and_vel_3d",
    "dedup_peaks",
    "bin_counts_around_stim",
    "smooth_counts_gauss",
    "intan_samples_to_br_ms",
    "intan_samples_to_br_samples",
    "intan_ms_to_br_ms",
    
    # Impedance utils
    "get_session_impedances",
    
    # artifact correction
    "IPCA_Artifact_Correction",
    "Template",
    "PerChannelIPCACorrectedRecording",
    
    # BR/UA
    "list_br_sessions",
    "ua_excel_path",
    "extract_br_aux_streams_npz",
    "apply_ua_mapping_with_regions",
    "load_UA_mapping_from_excel",
    "load_electrode_mapping",
    "get_region_grid",
    "get_region_from_group_name",
    "build_elec_to_data_idx",
    "build_ua_array_probe",
    "preprocess_ua_session_ns6",
    "get_ua_spikesorting_paths",
    
    "stim_npz_path_from_br_idx",
    
    # subspace detection
    "subspace_detect_cfar",
    "build_subspace_basis",
    "filter_peaks_by_local_sigma",

    # Intan
    "extract_stim_npz",
    "extract_intan_aux_streams_npz",
    "reorder_recording_to_geometry",
    "StimTriggerResult",
    
    # plotting    
    "stacked_heatmaps_plus_behv",
    "sort_matrix_by_peak",
    
    # RSA
    "run_rsa",

    # kinematics utils
    "strip_cam_prefix",
    "simple_beh_labels",
    "get_subset_indices",
    "find_xy_indices_for_keypoint",
    "value_at_ref_time",
    "normalize_distance_trace",
    "compute_normalized_distance_from_xy_3d",
    "extract_normalized_distance",
    "butterworth_filter",
    "extract_xy_coordinates",
    "compute_time_resolved_pairwise_variability",
    "compute_trajectory_variability_from_xy_3d",
    "median_from_trial_traces",
    "mean_sd_from_trial_traces",
    "mean_ci95_from_trial_traces",
    "mean_ci95_trace_summary",

    # pipeline hierarchy
    "SCRIPT_STATUS_COLUMNS",
    "COLUMN_DEPENDENCIES",
    "get_script_column",
    "parse_status_timestamp",
    "get_all_ancestor_columns",
    "load_session_status_row",
    "validate_script_dependencies",
    "prompt_dependency_warning",
    "check_and_confirm_dependencies",
]
