"""
sort_nprw_kilosort4.py
======================

Full Session NPRW Preprocessing, Stim Artifact Blanking, Multi-Condition Concatenation,
DREDge Motion Estimation, and Kilosort4 Spike Sorting for the Intan 128-Channel Probe.

Key Pipeline Steps:
  1. Session Discovery & Dynamic Trial Validation:
     - Scan all recording blocks in session metadata (Control, Stim, At-Rest).
     - Verify valid trial count (n_trials > 0); DROP / IGNORE any empty/zero-trial conditions
       (e.g. BR 02 in NRR_RW022).
  2. NPRW Geometry Mapping & Stim Artifact Blanking (matching fastigial_sorting.ipynb):
     - Load 128-ch NPRW geometry and mapping from config/probes.
     - Read raw split Intan recordings, convert unsigned to signed, bandpass filter (300-10000 Hz, float32).
     - Apply local median common reference (CMR) with radii (30, 150) um.
     - Extract stim triggers and blank artifact windows [-20 ms, stim_dur + 20 ms] around pulses/trains.
     - Cache blanked recordings per session.
  3. Multi-Condition Concatenation & Motion Correction:
     - Concatenate all valid blanked sessions into rec_concat.
     - Record session_boundaries and sess_names in session_index.pkl.
     - Estimate motion using DREDge preset (spre.compute_motion) and interpolate motion.
     - Save motion-corrected recording (int16).
  4. Kilosort4 Spike Sorting & SpikeInterface GUI Curation:
     - Run Kilosort4 with internal drift correction disabled (do_correction=False).
     - Automated cleanup: remove duplicate spikes, remove excess spikes, remove redundant units.
     - Compute SortingAnalyzer with waveforms, templates, PCs, template_similarity, and quality metrics.
     - Manual curation performed natively in SpikeInterface GUI (`sigui <analyzer_pre_slay> --curation`).
     - Ingest saved `curation_data.json` into `sorting_curated` & `analyzer_manual`.
  5. Save Session Checkpoints:
     - Split continuous spike trains by session boundary and save spike_trains.npz / .mat
       per session under checkpoints/spikesorting/by_session/<sess_name>/NPRW/.
"""

from __future__ import annotations

import gc
import os
import sys
import json
import hashlib
import shutil
import pickle
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
from probeinterface import Probe

import spikeinterface as si
import spikeinterface.preprocessing as spre
import spikeinterface.extractors as se
import spikeinterface.sorters as ss
import spikeinterface.curation as scur
from spikeinterface.sortingcomponents.motion import interpolate_motion

# Add analysis repository root to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import RCP_analysis as rcp

try:
    from RCP_analysis.python.functions.config_loading import (
        PARAMS,
        OUT_BASE,
        INTAN_ROOT,
        METADATA_CSV,
        NPRW_AUX_DATA,
        NPRW_CKPT_ROOT,
        ALIGNED_CKPT_ROOT,
        PERI_ROOT,
        SESSION_LOC,
        REPO_ROOT,
    )
    CONFIG_LOADED = True
except Exception as _e:
    print(f"[sort_nprw] Warning: config_loading failed: {_e}")
    CONFIG_LOADED = False
    PARAMS = None
    OUT_BASE = None
    INTAN_ROOT = None
    METADATA_CSV = None
    NPRW_AUX_DATA = None
    NPRW_CKPT_ROOT = None
    ALIGNED_CKPT_ROOT = None
    PERI_ROOT = None
    SESSION_LOC = None
    REPO_ROOT = _REPO_ROOT

try:
    from RCP_analysis.python.functions.utils import (
        resolve_process_only,
        get_spikesorting_paths,
        update_status_cell,
    )
except Exception:
    def resolve_process_only(val=None, **kwargs):
        if val:
            return sorted(list(set(int(x) for x in val)))
        import os, json
        env_val = os.environ.get("RCP_PROCESS_ONLY")
        if env_val:
            try:
                parsed = json.loads(env_val)
                if isinstance(parsed, list) and len(parsed) > 0:
                    return sorted(list(set(int(x) for x in parsed)))
            except Exception:
                pass
        return None

    def get_spikesorting_paths(spikesorting_root, process_only=None):
        if process_only and len(process_only) > 0:
            tag = f"cond_{'_'.join(str(c) for c in sorted(process_only))}"
            return (
                tag,
                spikesorting_root / f"NPRW_concat_blanking_{tag}",
                spikesorting_root / f"NPRW_drift_{tag}",
                spikesorting_root / f"by_session_{tag}",
                spikesorting_root / f"PeriStim_sorted_{tag}",
            )
        return (
            "all",
            spikesorting_root / "NPRW_concat_blanking",
            spikesorting_root / "NPRW_drift",
            spikesorting_root / "by_session",
            spikesorting_root / "PeriStim_sorted",
        )


# =============================================================================
# Execution Mode Toggles & Quality Metric Defaults
# =============================================================================
# Set POSTPROCESS_ONLY = True to skip motion correction & Kilosort4 and ONLY run
# manual curation preparation/ingestion on the existing analyzer_pre_slay.
OVERWRITE: bool = False
POSTPROCESS_ONLY: bool = False
CURATION_MODE: str = "auto"   # "auto", "prepare", or "apply"
GOOD_ONLY: bool = False       # Keep only units marked 'good' (exclude MUA as well as noise)
LAUNCH_GUI: bool = False      # Launch SpikeInterface GUI automatically when curation is pending

# Quality metric filtering toggle & thresholds (used in postprocessing & CLI defaults)
# Set APPLY_QM_FILTER = False to disable automated threshold pruning and retain ALL candidate
# units in SpikeInterface GUI for 100% manual curation. Metrics remain visible in UnitListView.
APPLY_QM_FILTER: bool = False
MIN_FIRING_RATE: float = 0.1       # Minimum firing rate (Hz)
MIN_SNR: float = 2.5               # Minimum SNR (signal-to-noise ratio)
MAX_RP_CONTAMINATION: float = 0.3  # Maximum refractory period contamination (0.3 = 30%)


def _log(msg: str, tag: str = "sort_nprw") -> None:
    print(f"[{tag}] {msg}", flush=True)


def blank_session(
    rec: si.BaseRecording,
    stim_arrays: Dict[str, Any],
    fs: float,
    ms_before: float = 20.0,
    tail_ms: float = 20.0,
) -> si.BaseRecording:
    """
    Zero out stim artifact windows using this condition's local trigger indices.
    Matches fastigial_sorting.ipynb and NPRW_Intan_analysis_mf.py.
    """
    if not stim_arrays:
        return rec

    n_total = rec.get_num_samples()

    # 1. Check block bounds (multi-pulse trains)
    block_bounds = stim_arrays.get("block_bounds_samples")
    if block_bounds is not None and len(block_bounds) > 0:
        starts = np.asarray(block_bounds)[:, 0]
        ends = np.asarray(block_bounds)[:, 1]
        valid = (ends > starts) & (starts >= 0) & (starts < n_total)
        starts = starts[valid]
        ends = ends[valid]
        if starts.size > 0:
            dur_ms = (ends - starts) * 1000.0 / fs
            ms_after = float(dur_ms.max() + tail_ms)
            _log(f"Blanking {starts.size} stim blocks ([-{ms_before:.1f}, +{ms_after:.1f}] ms)")
            return si.preprocessing.remove_artifacts(
                rec,
                list_triggers=starts.tolist(),
                ms_before=ms_before,
                ms_after=ms_after,
                mode="zeros",
            )

    # 2. Check trigger pairs (single pulses or continuous / sig gen)
    trigger_pairs = stim_arrays.get("trigger_pairs")
    if trigger_pairs is not None and len(trigger_pairs) > 0:
        pulse_onsets = np.asarray(trigger_pairs)[:, 0]
        valid = (pulse_onsets >= 0) & (pulse_onsets < n_total)
        pulse_onsets = pulse_onsets[valid]
        if pulse_onsets.size > 0:
            _log(f"Blanking {pulse_onsets.size} individual stim pulses ([-{ms_before:.1f}, +{tail_ms:.1f}] ms)")
            return si.preprocessing.remove_artifacts(
                rec,
                list_triggers=pulse_onsets.tolist(),
                ms_before=ms_before,
                ms_after=tail_ms,
                mode="zeros",
            )

    return rec


def count_valid_trials_for_condition(
    sess_name: str,
    br_idx: int,
    out_base: Path,
) -> int:
    """
    Inspect existing checkpoints to count valid trials for a condition.
    Checks Aligned, PeriStim, and raw IR crossings.
    """
    trial_count = 0

    # Check PeriStim directories
    peri_dir = out_base / "checkpoints" / "PeriStim"
    if peri_dir.exists():
        cands = list(peri_dir.rglob(f"*__{sess_name}__BR_{br_idx:03d}*.npz"))
        if not cands:
            cands = list(peri_dir.rglob(f"*__BR_{br_idx:03d}*.npz"))
        for c in cands:
            if c.name.startswith("._"):
                continue
            try:
                npz = np.load(c, allow_pickle=True)
                if "event_ms" in npz and npz["event_ms"].size > 0:
                    trial_count = max(trial_count, int(npz["event_ms"].size))
                elif "trial_labels" in npz and npz["trial_labels"].size > 0:
                    trial_count = max(trial_count, int(npz["trial_labels"].size))
            except Exception:
                pass

    # Check Aligned directories
    if trial_count == 0:
        aligned_dir = out_base / "checkpoints" / "Aligned"
        if aligned_dir.exists():
            cands = list(aligned_dir.rglob(f"*__{sess_name}__*BR_{br_idx:03d}*.npz"))
            for c in cands:
                if c.name.startswith("._"):
                    continue
                try:
                    npz = np.load(c, allow_pickle=True)
                    if "ir_ms" in npz and npz["ir_ms"].size > 0:
                        trial_count = max(trial_count, int(npz["ir_ms"].size))
                    elif "stim_ms" in npz and npz["stim_ms"].size > 0:
                        trial_count = max(trial_count, int(npz["stim_ms"].size))
                except Exception:
                    pass

    # Check stim_stream.npz
    if trial_count == 0:
        stim_npz = out_base / "aux_data" / "NPRW" / f"{sess_name}_Intan_streams" / "stim_stream.npz"
        if stim_npz.exists():
            try:
                npz = np.load(stim_npz, allow_pickle=True)
                if "block_bounds_samples" in npz and npz["block_bounds_samples"].size > 0:
                    trial_count = max(trial_count, int(npz["block_bounds_samples"].shape[0]))
                elif "trigger_pairs" in npz and npz["trigger_pairs"].size > 0:
                    trial_count = max(trial_count, int(npz["trigger_pairs"].shape[0]))
            except Exception:
                pass

    return trial_count


def _find_sigui_curation_file(
    concat_ckpt: Path,
    curation_file: Optional[Path] = None,
) -> Optional[Path]:
    """Locate SpikeInterface GUI curation_data.json (or exported curation JSON) in concat_ckpt."""
    if curation_file is not None:
        cf = Path(curation_file)
        if cf.exists():
            return cf
        raise FileNotFoundError(f"Specified curation file not found: {cf}")

    candidates = [
        concat_ckpt / "analyzer_pre_slay" / "spikeinterface_gui" / "curation_data.json",
        concat_ckpt / "analyzer_qm_filtered" / "spikeinterface_gui" / "curation_data.json",
        concat_ckpt / "curation_data.json",
        concat_ckpt / "curation.json",
        concat_ckpt / "analyzer_pre_slay" / "curation_data.json",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _has_real_sigui_curation(curation_file: Optional[Path]) -> bool:
    """Return True if curation_data.json contains actual merges, removals, splits, or manual labels."""
    if curation_file is None or not curation_file.exists():
        return False
    try:
        data = json.loads(curation_file.read_text(encoding="utf-8"))
    except Exception:
        return False

    if data.get("merges") or data.get("removed") or data.get("splits"):
        return True
    for entry in data.get("manual_labels", []):
        labels_dict = entry.get("labels") or {}
        if any(bool(v) for v in labels_dict.values()):
            return True
    return False


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_SIGUI_LAYOUT_FILE = _REPO_ROOT / "scripts" / "nikita_scripts" / "spike_sorting" / "sigui_layout.json"


def _sigui_cmd(analyzer_folder: Path, curation: bool = True) -> str:
    """Format sigui launch command, including repo custom layout if present."""
    cmd = f'sigui "{analyzer_folder}"'
    if curation:
        cmd += " --curation"
    if _SIGUI_LAYOUT_FILE.exists():
        cmd += f' --layout-file "{_SIGUI_LAYOUT_FILE}"'
    return cmd


def _launch_sigui(analyzer_dir: Path, tag_lbl: str = "sort_nprw") -> int:
    """Launch SpikeInterface GUI with curation enabled and custom layout, waiting until closed."""
    args = [str(analyzer_dir), "--curation"]
    if _SIGUI_LAYOUT_FILE.exists():
        args.extend(["--layout-file", str(_SIGUI_LAYOUT_FILE)])

    sigui_exe = shutil.which("sigui")
    if sigui_exe:
        cmd = [sigui_exe, *args]
    else:
        cmd = [
            sys.executable,
            "-c",
            "import sys; from spikeinterface_gui.main import run_mainwindow_cli; "
            "sys.argv = ['sigui'] + sys.argv[1:]; run_mainwindow_cli()",
            *args,
        ]

    _log(f"Launching SpikeInterface GUI on: {analyzer_dir.name}", tag=tag_lbl)
    if _SIGUI_LAYOUT_FILE.exists():
        _log(f"Using layout: {_SIGUI_LAYOUT_FILE}", tag=tag_lbl)
    _log("Tip: Make your edits, click 'Save in analyzer', then close the window.", tag=tag_lbl)
    try:
        proc = subprocess.run(cmd, check=False)
        rc = int(proc.returncode)
    except Exception as e:
        _log(f"Could not launch sigui automatically: {e}", tag=tag_lbl)
        return 1
    if rc != 0:
        _log(f"SpikeInterface GUI exited with code {rc}.", tag=tag_lbl)
    return rc


def _post_sigui_report(concat_ckpt: Path, tag_lbl: str = "sort_nprw", probe_subdir: str = "NPRW") -> None:
    """Inspect curation_data.json after GUI closes and print next-step guidance."""
    post_action, post_json, _ = resolve_pending_curation(concat_ckpt)
    if post_action in ("apply_pre_slay", "apply_manual") and post_json is not None:
        rerun_hint = "sort_ua_arrays.py" if probe_subdir != "NPRW" else "spikeinterface_curation.py"
        seg_hint = "segment_ua_sorted_units_by_condition.py" if probe_subdir != "NPRW" else "segment_sorted_units_by_condition.py"
        _log("=" * 70, tag=tag_lbl)
        _log(f"Saved curation detected in: {post_json}", tag=tag_lbl)
        _log(f"Rerun {rerun_hint} to apply changes and inspect updated units, or run {seg_hint}.", tag=tag_lbl)
        _log("=" * 70, tag=tag_lbl)
    else:
        _log("GUI closed with no new saved curation edits.", tag=tag_lbl)


def _ensure_sigui_extensions(analyzer: si.SortingAnalyzer) -> None:
    """Ensure SortingAnalyzer has full SpikeInterface GUI extensions (correlograms, amplitudes, PCA, QM)."""
    n_jobs = PARAMS.parallel_jobs if PARAMS and hasattr(PARAMS, "parallel_jobs") else 7
    chunk = PARAMS.chunk if PARAMS and hasattr(PARAMS, "chunk") else "10s"
    si.set_global_job_kwargs(n_jobs=n_jobs, chunk_duration=chunk, progress_bar=True)

    has_rec = analyzer.has_recording()
    desired = [
        "random_spikes",
        "waveforms",
        "templates",
        "noise_levels",
        "spike_amplitudes",
        "principal_components",
        "unit_locations",
        "template_similarity",
        "correlograms",
        "isi_histograms",
        "quality_metrics",
    ]
    rec_required = {"random_spikes", "waveforms", "noise_levels", "spike_amplitudes", "principal_components"}

    def _ext_has_data(ext_name: str) -> bool:
        if not analyzer.has_extension(ext_name):
            return False
        try:
            ext_obj = analyzer.get_extension(ext_name)
            if ext_obj is None:
                return False
            if getattr(ext_obj, "run_info", None) is None:
                return False
            data_dict = getattr(ext_obj, "data", None)
            return bool(data_dict and len(data_dict) > 0)
        except Exception:
            return False

    missing = []
    for ext in desired:
        if _ext_has_data(ext):
            continue
        if analyzer.has_extension(ext):
            # Clean up incomplete/stub extension directory so SpikeInterface can recompute it cleanly
            try:
                analyzer.delete_extension(ext)
            except Exception:
                ext_dir = Path(analyzer.folder) / "extensions" / ext if getattr(analyzer, "folder", None) else None
                if ext_dir is not None and ext_dir.exists():
                    shutil.rmtree(ext_dir, ignore_errors=True)
        if (ext in rec_required) and not has_rec:
            continue
        missing.append(ext)

    if missing:
        _log(f"Computing missing SpikeInterface GUI extensions on analyzer: {missing}...")
        ext_params = {}
        if "principal_components" in missing:
            ext_params["principal_components"] = {"n_components": 3, "mode": "by_channel_local"}
        if "quality_metrics" in missing:
            ext_params["quality_metrics"] = {
                "metric_names": ["snr", "firing_rate", "rp_violation"],
                "metric_params": {"rp_violation": {"refractory_period_ms": 0.5}},
            }
        analyzer.compute(missing, extension_params=ext_params)


def prepare_for_manual_curation(
    concat_ckpt: Path,
    min_firing_rate: float = MIN_FIRING_RATE,
    min_snr: float = MIN_SNR,
    max_rp_contamination: float = MAX_RP_CONTAMINATION,
    apply_qm_filter: bool = APPLY_QM_FILTER,
    reset_applied: bool = False,
    launch_gui: bool = False,
    probe_subdir: str = "NPRW",
) -> Path:
    """
    Step 1 of Manual Curation (SpikeInterface GUI workflow):
      1. Load analyzer_pre_slay from concat_ckpt.
      2. If apply_qm_filter is True: filter units with Quality Metrics and save analyzer_qm_filtered.
         If False (default): retain all candidate units in analyzer_pre_slay for 100% manual curation.
      3. Ensure SpikeInterface GUI extensions (principal_components, template_similarity, quality_metrics) exist.
      4. Print instructions (or optionally launch) `sigui "<analyzer_folder>" --curation`.
    """
    tag_lbl = "sort_ua" if probe_subdir != "NPRW" else "sort_nprw"
    _log("=" * 70, tag=tag_lbl)
    if apply_qm_filter:
        _log("Step 1: Preparing Dataset for SpikeInterface GUI Curation (Quality Metric Filtering)", tag=tag_lbl)
    else:
        _log("Step 1: Preparing Full Dataset for SpikeInterface GUI Curation (All Candidate Units)", tag=tag_lbl)
    _log("=" * 70, tag=tag_lbl)

    analyzer_folder = concat_ckpt / "analyzer_pre_slay"
    if not analyzer_folder.exists():
        if (concat_ckpt / "analyzer_qm_filtered").exists():
            analyzer_folder = concat_ckpt / "analyzer_qm_filtered"
        elif (concat_ckpt / "sorting_pre_curation").exists():
            analyzer_folder = concat_ckpt / "sorting_pre_curation"
        elif (concat_ckpt / "sorting_curated").exists():
            analyzer_folder = concat_ckpt / "sorting_curated"
        else:
            raise FileNotFoundError(f"Cannot find analyzer_pre_slay at: {concat_ckpt}")

    _log(f"Loading SortingAnalyzer from: {analyzer_folder}...")
    analyzer_precuration = si.load_sorting_analyzer(analyzer_folder)

    if apply_qm_filter:
        _log(f"Applying QM filter (FR > {min_firing_rate} Hz, SNR > {min_snr}, RP contamination < {max_rp_contamination})...")
        if not analyzer_precuration.has_extension("quality_metrics"):
            _ensure_sigui_extensions(analyzer_precuration)
        qm_sess = analyzer_precuration.get_extension("quality_metrics").get_data()

        rp_col = None
        for cand in ["rp_contamination", "rp_violation", "rp_violations"]:
            if cand in qm_sess.columns:
                rp_col = cand
                break
        if rp_col is None:
            _log(f"Warning: No RP violation column found in QM dataframe ({list(qm_sess.columns)}). Skipping RP filter.")
            rp_mask = np.ones(len(qm_sess), dtype=bool)
        else:
            _log(f"Using '{rp_col}' for refractory period violation filtering.")
            rp_mask = qm_sess[rp_col] < max_rp_contamination

        fr_mask = qm_sess["firing_rate"] > min_firing_rate if "firing_rate" in qm_sess.columns else np.ones(len(qm_sess), dtype=bool)
        snr_mask = qm_sess["snr"] > min_snr if "snr" in qm_sess.columns else np.ones(len(qm_sess), dtype=bool)

        passing_mask = fr_mask & snr_mask & rp_mask
        passing = qm_sess[passing_mask].index.tolist()
        _log(f"QM Filtering complete: {len(passing)} / {len(qm_sess)} candidate units passed preliminary quality metrics.")

        analyzer_target = analyzer_precuration.select_units(passing)
        qm_folder = concat_ckpt / "analyzer_qm_filtered"
        if qm_folder.exists():
            shutil.rmtree(qm_folder, ignore_errors=True)
        analyzer_target = analyzer_target.save_as(folder=qm_folder, format="binary_folder")
        target_folder = qm_folder
    else:
        _log("Quality Metric filtering disabled (APPLY_QM_FILTER=False).")
        _log(f"Retaining all {len(analyzer_precuration.unit_ids)} candidate units in {analyzer_folder}.")
        analyzer_target = analyzer_precuration
        target_folder = analyzer_folder

    _ensure_sigui_extensions(analyzer_target)

    if reset_applied:
        for stale in [
            concat_ckpt / "sorting_curated",
            concat_ckpt / "analyzer_manual",
            concat_ckpt / ".curation_applied.json",
        ]:
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
            elif stale.exists():
                stale.unlink()

    _log("=" * 70, tag=tag_lbl)
    _log("SPIKEINTERFACE GUI CURATION READY!", tag=tag_lbl)
    _log(f"Analyzer folder: {target_folder} ({len(analyzer_target.unit_ids)} units)", tag=tag_lbl)
    _log("To launch SpikeInterface GUI (sigui) for manual curation, run in your terminal:", tag=tag_lbl)
    _log(f"  {_sigui_cmd(target_folder, curation=True)}", tag=tag_lbl)
    _log("In SpikeInterface GUI:", tag=tag_lbl)
    _log("  - Use 'spikeamplitude' & 'ndscatter' (PCA) + 'correlogram' to split/inspect units.", tag=tag_lbl)
    _log("  - Use 'merge' tab ('Calculate merges') or 'similarity' view to merge split units.", tag=tag_lbl)
    _log("  - Label units: 'G' (good), 'M' (MUA), 'N' (noise), or delete junk ('Ctrl+D').", tag=tag_lbl)
    _log("  - Click 'Save in analyzer' (or 'Export JSON') in the Curation panel when finished.", tag=tag_lbl)
    _log("After saving in SpikeInterface GUI, re-run VELES.", tag=tag_lbl)
    _log("=" * 70, tag=tag_lbl)

    if launch_gui:
        _launch_sigui(target_folder, tag_lbl=tag_lbl)
        _post_sigui_report(concat_ckpt, tag_lbl=tag_lbl, probe_subdir=probe_subdir)

    return target_folder


def export_for_manual_curation(
    concat_ckpt: Path,
    min_firing_rate: float = MIN_FIRING_RATE,
    min_snr: float = MIN_SNR,
    max_rp_contamination: float = MAX_RP_CONTAMINATION,
    phy_output_folder: Optional[Path] = None,
    apply_qm_filter: bool = APPLY_QM_FILTER,
    launch_gui: bool = False,
) -> Path:
    """Backward-compatible wrapper pointing to prepare_for_manual_curation (SpikeInterface GUI)."""
    return prepare_for_manual_curation(
        concat_ckpt=concat_ckpt,
        min_firing_rate=min_firing_rate,
        min_snr=min_snr,
        max_rp_contamination=max_rp_contamination,
        apply_qm_filter=apply_qm_filter,
        reset_applied=True,
        launch_gui=launch_gui,
    )


def apply_manual_curation(
    concat_ckpt: Path,
    curation_file: Optional[Path] = None,
    spikesorting_root: Optional[Path] = None,
    exclude_noise: bool = True,
    good_only: bool = False,
    by_session_dir: Optional[Path] = None,
    cond_tag: str = "all",
    apply_qm_filter: bool = APPLY_QM_FILTER,
    use_manual_base: bool = False,
    pre_slay_hash: Optional[str] = None,
    probe_subdir: str = "NPRW",
) -> Path:
    """
    Step 2 of Manual Curation (SpikeInterface GUI workflow):
      1. Locate and load `curation_data.json` saved by SpikeInterface GUI (`sigui`).
      2. Apply merges, deletions, splits, and quality labels via `spikeinterface.curation.apply_curation`.
      3. Filter out units labeled 'noise' (if exclude_noise=True) or keep only 'good' (if good_only=True).
      4. Save `sorting_curated` and `analyzer_manual` (with full GUI extensions) in `concat_ckpt`.
      5. Split continuous spike trains per session boundary into `by_session/<sess_name>/NPRW/spike_trains.npz` & `.mat`.
    """
    tag_lbl = "sort_ua" if probe_subdir != "NPRW" else "sort_nprw"
    _log("=" * 70, tag=tag_lbl)
    _log("Step 2: Ingesting SpikeInterface GUI Curation into Pipeline Checkpoints...", tag=tag_lbl)
    _log("=" * 70, tag=tag_lbl)

    if curation_file is not None:
        curation_json = Path(curation_file)
    elif use_manual_base and (concat_ckpt / "analyzer_manual" / "spikeinterface_gui" / "curation_data.json").exists():
        curation_json = concat_ckpt / "analyzer_manual" / "spikeinterface_gui" / "curation_data.json"
    else:
        curation_json = _find_sigui_curation_file(concat_ckpt, curation_file=curation_file)

    if curation_json is None or not curation_json.exists():
        raise FileNotFoundError(
            f"Cannot find SpikeInterface GUI curation_data.json in {concat_ckpt}. "
            f"Open `{_sigui_cmd(concat_ckpt / 'analyzer_pre_slay', curation=True)}` and click 'Save in analyzer'."
        )

    curation_sha = _file_sha256(curation_json)
    _log(f"Loading SpikeInterface curation from: {curation_json}")
    curation_dict = json.loads(curation_json.read_text(encoding="utf-8"))
    n_merges = len(curation_dict.get("merges", []))
    n_removed = len(curation_dict.get("removed", []))
    n_splits = len(curation_dict.get("splits", []))
    n_labeled = len(curation_dict.get("manual_labels", []))
    _log(f"Curation summary: {n_merges} merges, {n_removed} removed, {n_splits} splits, {n_labeled} labeled units.")

    # Resolve source SortingAnalyzer matching curation_json (pass 1: pre_slay; pass 2+: analyzer_manual)
    source_analyzer_folder = None
    if (use_manual_base or "analyzer_manual" in curation_json.parts) and (concat_ckpt / "analyzer_manual").exists():
        source_analyzer_folder = concat_ckpt / "analyzer_manual"
    elif "analyzer_qm_filtered" in curation_json.parts and (concat_ckpt / "analyzer_qm_filtered").exists():
        source_analyzer_folder = concat_ckpt / "analyzer_qm_filtered"
    elif (concat_ckpt / "analyzer_pre_slay").exists():
        source_analyzer_folder = concat_ckpt / "analyzer_pre_slay"
    elif (concat_ckpt / "analyzer_qm_filtered").exists():
        source_analyzer_folder = concat_ckpt / "analyzer_qm_filtered"

    if source_analyzer_folder is None:
        raise FileNotFoundError(f"Cannot find source SortingAnalyzer in: {concat_ckpt}")

    is_iterative_manual = source_analyzer_folder.name == "analyzer_manual"
    if is_iterative_manual:
        hist_dir = concat_ckpt / "curation_history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(curation_json, hist_dir / f"manual_pass_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    _log(f"Loading source SortingAnalyzer from: {source_analyzer_folder}...")
    source_analyzer = si.load_sorting_analyzer(source_analyzer_folder)
    base_sorting = source_analyzer.sorting
    _log(f"Pre-curation unit count: {len(base_sorting.unit_ids)}")

    # Apply SpikeInterface curation (labels -> removals -> merges -> splits)
    curated_sorting = scur.apply_curation(
        base_sorting,
        curation_dict,
        censor_ms=None,
        new_id_strategy="append",
        verbose=True,
    )

    # Filter based on 'quality' property if assigned in SpikeInterface GUI
    if "quality" in curated_sorting.get_property_keys():
        qualities = curated_sorting.get_property("quality")
        q_counts: Dict[str, int] = {}
        keep_ids = []
        for uid, q_val in zip(curated_sorting.unit_ids, qualities):
            q_str = str(q_val).strip().lower() if q_val is not None else ""
            label_key = q_str if q_str else "unlabeled"
            q_counts[label_key] = q_counts.get(label_key, 0) + 1

            if good_only:
                if q_str == "good":
                    keep_ids.append(uid)
            elif exclude_noise:
                if q_str != "noise":
                    keep_ids.append(uid)
            else:
                keep_ids.append(uid)

        _log(f"SpikeInterface quality labels after merges/removals: {q_counts}")
        if len(keep_ids) < len(curated_sorting.unit_ids):
            curated_sorting = curated_sorting.select_units(keep_ids)
            _log(
                f"Filtered by quality labels (good_only={good_only}, exclude_noise={exclude_noise}): "
                f"{len(keep_ids)} units retained."
            )

    n_curated_units = curated_sorting.get_num_units()
    _log(f"Final curated sorting has {n_curated_units} units.")

    # Save sorting_curated (stage via temp folder if source was inside concat_ckpt)
    curated_folder = concat_ckpt / "sorting_curated"
    curated_tmp = concat_ckpt / "sorting_curated_tmp"
    if curated_tmp.exists():
        shutil.rmtree(curated_tmp, ignore_errors=True)
    curated_sorting.save(folder=curated_tmp, overwrite=True)

    # Release source_analyzer recording reference check before staging analyzer_manual
    rec_obj = None
    for cand_rec_name in ("rec_corrected_saved", "rec_concat_saved"):
        cand_rec_path = concat_ckpt / cand_rec_name
        if cand_rec_path.exists():
            try:
                rec_obj = si.load(cand_rec_path)
                break
            except Exception:
                rec_obj = None

    if rec_obj is None:
        try:
            rec_obj = source_analyzer.recording
        except Exception:
            rec_obj = None

    # Release references to old analyzer_manual before swapping on Windows
    del source_analyzer, base_sorting
    gc.collect()

    if curated_folder.exists():
        shutil.rmtree(curated_folder, ignore_errors=True)
    shutil.move(str(curated_tmp), str(curated_folder))
    curated_sorting = si.load(curated_folder)
    _log(f"Saved curated SpikeInterface sorting -> {curated_folder}")

    manual_analyzer_folder = concat_ckpt / "analyzer_manual"
    manual_analyzer_tmp = concat_ckpt / "analyzer_manual_tmp"
    if manual_analyzer_tmp.exists():
        shutil.rmtree(manual_analyzer_tmp, ignore_errors=True)

    unit_chan_meta: Dict[str, Any] = {}
    if rec_obj is not None and n_curated_units > 0:
        try:
            _log(f"Computing SortingAnalyzer & full GUI views for curated units -> {manual_analyzer_folder}...")
            n_jobs = PARAMS.parallel_jobs if PARAMS and hasattr(PARAMS, "parallel_jobs") else 7
            chunk = PARAMS.chunk if PARAMS and hasattr(PARAMS, "chunk") else "10s"
            si.set_global_job_kwargs(n_jobs=n_jobs, chunk_duration=chunk, progress_bar=True)

            analyzer_manual = si.create_sorting_analyzer(
                curated_sorting,
                rec_obj,
                format="binary_folder",
                folder=manual_analyzer_tmp,
                overwrite=True,
            )
            _ensure_sigui_extensions(analyzer_manual)
            n_manual_units = len(analyzer_manual.unit_ids)
            # Extract per-unit peak channel metadata for downstream scripts (especially UA grids)
            try:
                if analyzer_manual.has_extension("templates"):
                    tpls = np.asarray(analyzer_manual.get_extension("templates").get_data())
                    ch_ids_an = [str(c) for c in analyzer_manual.channel_ids]
                    pk_ch_ids = []
                    for u_i in range(len(analyzer_manual.unit_ids)):
                        pk_i = int(np.argmax(np.ptp(tpls[u_i], axis=0)))
                        pk_ch_ids.append(ch_ids_an[pk_i] if pk_i < len(ch_ids_an) else "")
                    unit_chan_meta["unit_channel_ids"] = np.asarray(pk_ch_ids, dtype=object)
            except Exception:
                pass
            del analyzer_manual
            gc.collect()

            if manual_analyzer_folder.exists():
                shutil.rmtree(manual_analyzer_folder, ignore_errors=True)
            shutil.move(str(manual_analyzer_tmp), str(manual_analyzer_folder))
            _log(f"Saved analyzer_manual with {n_manual_units} units (correlograms, spike_amplitudes, PCA ready).")
        except Exception as e:
            _log(f"Note: Could not compute full analyzer_manual extensions: {e}")
    else:
        _log("Note: Recording object not found or 0 units; saved sorting_curated without analyzer_manual.")

    # Split continuous spike trains per session boundary
    session_index_file = concat_ckpt / "session_index.pkl"
    if session_index_file.exists():
        _log("Splitting manually curated spike trains per session...")
        with open(session_index_file, "rb") as f:
            s_idx = pickle.load(f)
        sess_names_kept = s_idx["sess_names"]
        session_boundaries = s_idx["session_boundaries"]
        fs = s_idx["fs"]

        extra_npz: Dict[str, Any] = {}
        extra_mat: Dict[str, Any] = {}
        if "unit_channel_ids" in unit_chan_meta:
            pk_chs = list(unit_chan_meta["unit_channel_ids"])
            extra_npz["unit_channel_ids"] = np.asarray(pk_chs, dtype=object)
            extra_mat["unit_channel_ids"] = np.asarray(pk_chs, dtype=object)
            chan_meta_lookup = s_idx.get("chan_meta", {})
            if chan_meta_lookup:
                elecs = [int(chan_meta_lookup.get(c, {}).get("electrode_id", -1)) for c in pk_chs]
                nsps = [int(chan_meta_lookup.get(c, {}).get("nsp_id", -1)) for c in pk_chs]
                extra_npz["unit_electrode_ids"] = np.asarray(elecs, dtype=np.int32)
                extra_npz["unit_nsp_ids"] = np.asarray(nsps, dtype=np.int32)
                extra_mat["unit_electrode_ids"] = np.asarray(elecs, dtype=np.int32)
                extra_mat["unit_nsp_ids"] = np.asarray(nsps, dtype=np.int32)
        for meta_k in ("array_name", "port"):
            if meta_k in s_idx and s_idx[meta_k] is not None:
                extra_npz[meta_k] = s_idx[meta_k]
                extra_mat[meta_k] = s_idx[meta_k]

        if spikesorting_root is None:
            spikesorting_root = concat_ckpt.parent
        if by_session_dir is None:
            by_session_dir = spikesorting_root / ("by_session" if cond_tag == "all" else f"by_session_{cond_tag}")

        for i, s_name in enumerate(sess_names_kept):
            t_start = int(session_boundaries[i])
            t_end = int(session_boundaries[i + 1])

            spike_trains = {}
            for uid in curated_sorting.unit_ids:
                st = curated_sorting.get_unit_spike_train(uid, segment_index=0)
                mask = (st >= t_start) & (st < t_end)
                spike_trains[str(uid)] = st[mask] - t_start

            out_sess_dir = by_session_dir / s_name / probe_subdir
            out_sess_dir.mkdir(parents=True, exist_ok=True)

            savemat(out_sess_dir / "spike_trains.mat", {f"unit_{k}": v for k, v in spike_trains.items()} | {"fs": fs} | extra_mat)
            np.savez(out_sess_dir / "spike_trains.npz", **{f"unit_{k}": v for k, v in spike_trains.items()}, fs=fs, **extra_npz)
            _log(f"  [{s_name}] Saved curated spike trains ({len(spike_trains)} units) -> {out_sess_dir}")

            if cond_tag != "all" and probe_subdir == "NPRW":
                main_sess_dir = spikesorting_root / "by_session" / s_name / probe_subdir
                main_sess_dir.mkdir(parents=True, exist_ok=True)
                np.savez(main_sess_dir / f"spike_trains_{cond_tag}.npz", **{f"unit_{k}": v for k, v in spike_trains.items()}, fs=fs, **extra_npz)
                savemat(main_sess_dir / f"spike_trains_{cond_tag}.mat", {f"unit_{k}": v for k, v in spike_trains.items()} | {"fs": fs} | extra_mat)
    else:
        _log(f"Warning: {session_index_file} not found; skipping session spike train splitting.")

    # Record applied curation fingerprint so unchanged re-runs skip recomputation
    if pre_slay_hash is None:
        pre_cand = _find_sigui_curation_file(concat_ckpt)
        pre_slay_hash = _file_sha256(pre_cand) if (pre_cand and pre_cand.exists()) else None
    applied_meta = {
        "curation_file": str(curation_json),
        "source": "analyzer_manual" if is_iterative_manual else "analyzer_pre_slay",
        "sha256": curation_sha,
        "pre_slay_sha256": curation_sha if not is_iterative_manual else pre_slay_hash,
        "manual_sha256": curation_sha if is_iterative_manual else None,
        "good_only": good_only,
        "exclude_noise": exclude_noise,
        "n_units": int(n_curated_units),
        "timestamp": datetime.now().isoformat(),
    }
    try:
        with open(concat_ckpt / ".curation_applied.json", "w") as f:
            json.dump(applied_meta, f, indent=2)
    except Exception as e:
        _log(f"Note writing .curation_applied.json: {e}")

    next_seg_script = "segment_ua_sorted_units_by_condition.py" if probe_subdir != "NPRW" else "segment_sorted_units_by_condition.py"
    _log("=" * 70, tag=tag_lbl)
    _log("Manual Curation Ingestion Completed Successfully!", tag=tag_lbl)
    if (concat_ckpt / "analyzer_manual").exists():
        _log("To inspect or refine your post-split/curated units in SpikeInterface GUI, run:", tag=tag_lbl)
        _log(f"  {_sigui_cmd(concat_ckpt / 'analyzer_manual', curation=True)}", tag=tag_lbl)
    _log(f"Next step: Enable {next_seg_script} and plot_units_reaching.py in VELES.", tag=tag_lbl)
    _log("=" * 70, tag=tag_lbl)
    return curated_folder


def resolve_pending_curation(
    concat_ckpt: Path,
    curation_file: Optional[Path] = None,
    good_only: bool = GOOD_ONLY,
) -> Tuple[str, Optional[Path], Optional[str]]:
    """
    Determine curation workflow state for concat_ckpt:
      Returns (action, curation_json_path, pre_slay_hash) where action is one of:
        - 'apply_pre_slay': new/changed pass-1 curation in analyzer_pre_slay / qm_filtered
        - 'apply_manual': new/changed follow-up curation in analyzer_manual
        - 'up_to_date': saved curations match .curation_applied.json and outputs exist
        - 'prepare': no real saved curation exists yet
    """
    found_curation = _find_sigui_curation_file(concat_ckpt, curation_file=curation_file)
    has_real_curation = _has_real_sigui_curation(found_curation)
    manual_analyzer_dir = concat_ckpt / "analyzer_manual"
    manual_curation_json = manual_analyzer_dir / "spikeinterface_gui" / "curation_data.json"
    has_manual_pass = _has_real_sigui_curation(manual_curation_json) and manual_analyzer_dir.exists()

    applied_marker = concat_ckpt / ".curation_applied.json"
    curated_exists = (concat_ckpt / "sorting_curated").exists()
    analyzer_manual_exists = manual_analyzer_dir.exists()
    prev: Dict[str, Any] = {}
    if applied_marker.exists():
        try:
            prev = json.loads(applied_marker.read_text(encoding="utf-8"))
        except Exception:
            prev = {}

    if has_real_curation and found_curation is not None:
        pre_hash = _file_sha256(found_curation)
        prev_pre_hash = prev.get("pre_slay_sha256") or (
            prev.get("sha256") if prev.get("source", "analyzer_pre_slay") == "analyzer_pre_slay" else None
        )
        pre_already_applied = (
            applied_marker.exists()
            and curated_exists
            and analyzer_manual_exists
            and prev_pre_hash == pre_hash
            and prev.get("good_only") == good_only
        )

        if pre_already_applied and has_manual_pass:
            manual_hash = _file_sha256(manual_curation_json)
            if manual_hash != prev.get("manual_sha256") or prev.get("good_only") != good_only:
                return "apply_manual", manual_curation_json, pre_hash

        if pre_already_applied:
            return "up_to_date", found_curation, pre_hash

        return "apply_pre_slay", found_curation, pre_hash

    if has_manual_pass:
        manual_hash = _file_sha256(manual_curation_json)
        if not (applied_marker.exists() and curated_exists and analyzer_manual_exists and manual_hash == prev.get("manual_sha256") and prev.get("good_only") == good_only):
            return "apply_manual", manual_curation_json, None
        return "up_to_date", manual_curation_json, None

    return "prepare", None, None


def postprocess_sorting(
    concat_ckpt: Path,
    spikesorting_root: Optional[Path] = None,
    min_firing_rate: float = MIN_FIRING_RATE,
    min_snr: float = MIN_SNR,
    max_rp_contamination: float = MAX_RP_CONTAMINATION,
    mode: str = "auto",  # 'auto', 'prepare'/'export', 'apply'
    curation_file: Optional[Path] = None,
    good_only: bool = False,
    by_session_dir: Optional[Path] = None,
    cond_tag: str = "all",
    apply_qm_filter: bool = APPLY_QM_FILTER,
    launch_gui: bool = False,
    probe_subdir: str = "NPRW",
) -> Path:
    """
    Manual curation post-processing workflow (SpikeInterface GUI):
      - mode='prepare' / 'export': prepare analyzer for SpikeInterface GUI curation.
      - mode='apply': ingest saved curation_data.json into pipeline checkpoints.
      - mode='auto':
          * If curation_data.json exists with manual curation actions:
              - Skip recomputation if already applied with identical hash & flags.
              - Otherwise ingest curation_data.json into sorting_curated & analyzer_manual.
          * Else:
              - Ensure analyzer extensions for SpikeInterface GUI exist and print `sigui` launch command.
    """
    if mode in ("export", "prepare"):
        return prepare_for_manual_curation(
            concat_ckpt=concat_ckpt,
            min_firing_rate=min_firing_rate,
            min_snr=min_snr,
            max_rp_contamination=max_rp_contamination,
            apply_qm_filter=apply_qm_filter,
            reset_applied=True,
            launch_gui=launch_gui,
            probe_subdir=probe_subdir,
        )
    elif mode == "apply":
        return apply_manual_curation(
            concat_ckpt=concat_ckpt,
            curation_file=curation_file,
            spikesorting_root=spikesorting_root,
            good_only=good_only,
            by_session_dir=by_session_dir,
            cond_tag=cond_tag,
            apply_qm_filter=apply_qm_filter,
            probe_subdir=probe_subdir,
        )
    else:
        action, cur_json, pre_hash = resolve_pending_curation(
            concat_ckpt=concat_ckpt,
            curation_file=curation_file,
            good_only=good_only,
        )
        manual_analyzer_dir = concat_ckpt / "analyzer_manual"

        tag_lbl = "sort_ua" if probe_subdir != "NPRW" else "sort_nprw"

        def _maybe_open_manual_gui() -> None:
            if not launch_gui:
                return
            if manual_analyzer_dir.exists():
                _launch_sigui(manual_analyzer_dir, tag_lbl=tag_lbl)
                _post_sigui_report(concat_ckpt, tag_lbl=tag_lbl, probe_subdir=probe_subdir)
            else:
                _log("analyzer_manual not found (e.g. 0 curated units retained); skipping GUI launch.", tag=tag_lbl)

        if action == "apply_manual" and cur_json is not None:
            _log(f"Detected second-pass SpikeInterface curation in: {cur_json}", tag=tag_lbl)
            _log("Applying iterative manual curation pass onto analyzer_manual...", tag=tag_lbl)
            res = apply_manual_curation(
                concat_ckpt=concat_ckpt,
                curation_file=cur_json,
                spikesorting_root=spikesorting_root,
                good_only=good_only,
                by_session_dir=by_session_dir,
                cond_tag=cond_tag,
                apply_qm_filter=apply_qm_filter,
                use_manual_base=True,
                pre_slay_hash=pre_hash,
                probe_subdir=probe_subdir,
            )
            _maybe_open_manual_gui()
            return res
        elif action == "apply_pre_slay" and cur_json is not None:
            _log(f"Detected SpikeInterface GUI curation in: {cur_json}", tag=tag_lbl)
            _log("Applying SpikeInterface curation to pipeline checkpoints...", tag=tag_lbl)
            res = apply_manual_curation(
                concat_ckpt=concat_ckpt,
                curation_file=cur_json,
                spikesorting_root=spikesorting_root,
                good_only=good_only,
                by_session_dir=by_session_dir,
                cond_tag=cond_tag,
                apply_qm_filter=apply_qm_filter,
                pre_slay_hash=pre_hash,
                probe_subdir=probe_subdir,
            )
            _maybe_open_manual_gui()
            return res
        elif action == "up_to_date" and cur_json is not None:
            _log(f"SpikeInterface curation already applied and up-to-date ({cur_json.name}).", tag=tag_lbl)
            try:
                an_manual = si.load_sorting_analyzer(manual_analyzer_dir)
                _ensure_sigui_extensions(an_manual)
                del an_manual
                gc.collect()
            except Exception as e:
                _log(f"Note checking analyzer_manual extensions: {e}", tag=tag_lbl)
            if launch_gui:
                _maybe_open_manual_gui()
            else:
                _log(f"Inspect or refine curated units with: {_sigui_cmd(manual_analyzer_dir, curation=True)}", tag=tag_lbl)
            return concat_ckpt / "sorting_curated"
        else:
            _log(f"No SpikeInterface GUI curation saved yet in {concat_ckpt}.", tag=tag_lbl)
            return prepare_for_manual_curation(
                concat_ckpt=concat_ckpt,
                min_firing_rate=min_firing_rate,
                min_snr=min_snr,
                max_rp_contamination=max_rp_contamination,
                apply_qm_filter=apply_qm_filter,
                reset_applied=False,
                launch_gui=launch_gui,
                probe_subdir=probe_subdir,
            )


def run_sort_nprw(
    session_loc: Optional[Path] = None,
    overwrite: bool = False,
    process_only: Optional[List[int]] = None,
    postprocess_only: Optional[bool] = None,
    curation_mode: str = "auto",  # 'auto', 'prepare'/'export', 'apply'
    curation_file: Optional[Path] = None,
    good_only: bool = False,
    min_firing_rate: float = MIN_FIRING_RATE,
    min_snr: float = MIN_SNR,
    max_rp_contamination: float = MAX_RP_CONTAMINATION,
    apply_qm_filter: bool = APPLY_QM_FILTER,
    launch_gui: bool = False,
) -> Path:
    """
    Execute end-to-end spike sorting with Kilosort4 on NPRW concatenated recordings.
    Supports concatenating only select conditions (PROCESS_ONLY) for dedicated comparison.
    """
    if postprocess_only is None:
        postprocess_only = POSTPROCESS_ONLY
    if session_loc is None:
        if SESSION_LOC is None:
            raise ValueError("SESSION_LOC must be provided or configured in params.yaml.")
        session_loc = Path(SESSION_LOC)

    # Resolve process_only from argument, environment (RCP_PROCESS_ONLY), or params
    process_only = resolve_process_only(process_only, params_obj=PARAMS)

    out_base = session_loc / "results"
    intan_root = session_loc / "Intan"
    nprw_aux_data = out_base / "aux_data" / "NPRW"
    nprw_ckpt_root = out_base / "checkpoints" / "NPRW"

    spikesorting_root = out_base / "checkpoints" / "spikesorting"
    blanked_dir = spikesorting_root / "NPRW_blanked_sessions"
    tag, concat_ckpt, drift_ckpt, by_session_dir, peri_sorted_dir = get_spikesorting_paths(spikesorting_root, process_only)

    spikesorting_root.mkdir(parents=True, exist_ok=True)
    blanked_dir.mkdir(parents=True, exist_ok=True)
    drift_ckpt.mkdir(parents=True, exist_ok=True)
    nprw_aux_data.mkdir(parents=True, exist_ok=True)
    concat_ckpt.parent.mkdir(parents=True, exist_ok=True)

    _log("=" * 70)
    _log(f"SPIKE SORTING SCOPE: [{tag}] ({'all conditions' if tag == 'all' else f'conditions: {process_only}'})")
    _log(f"Checkpoints directory: {concat_ckpt}")
    _log("=" * 70)

    has_existing = (
        (concat_ckpt / "analyzer_pre_slay").exists()
        or (concat_ckpt / "analyzer_qm_filtered").exists()
        or (concat_ckpt / "sorting_pre_curation").exists()
        or (concat_ckpt / "sorting_curated").exists()
        or (concat_ckpt / "folder_KS4").exists()
    )

    if (postprocess_only or not overwrite) and has_existing:
        _log(f"Existing sorting detected at {concat_ckpt} (overwrite={overwrite}).")
        _log(f"Running SpikeInterface manual curation workflow (mode='{curation_mode}') on: {concat_ckpt}")
        postprocess_sorting(
            concat_ckpt=concat_ckpt,
            spikesorting_root=spikesorting_root,
            min_firing_rate=min_firing_rate,
            min_snr=min_snr,
            max_rp_contamination=max_rp_contamination,
            mode=curation_mode,
            curation_file=curation_file,
            good_only=good_only,
            by_session_dir=by_session_dir,
            cond_tag=tag,
            apply_qm_filter=apply_qm_filter,
            launch_gui=launch_gui,
        )
        return concat_ckpt

    # 1. Clean previous sorting outputs if overwrite requested
    if overwrite and concat_ckpt.exists():
        _log(f"Clearing old sorting outputs at: {concat_ckpt}")
        shutil.rmtree(concat_ckpt, ignore_errors=True)
    concat_ckpt.mkdir(parents=True, exist_ok=True)

    # 2. Global job settings for SpikeInterface
    n_jobs = PARAMS.parallel_jobs if PARAMS and hasattr(PARAMS, "parallel_jobs") else -1
    chunk = PARAMS.chunk if PARAMS and hasattr(PARAMS, "chunk") else "4s"
    si.set_global_job_kwargs(n_jobs=n_jobs, chunk_duration=chunk, progress_bar=True)

    # 3. Probe geometry and channel mapping
    geom_path = rcp.resolve_probe_geom_path(PARAMS, REPO_ROOT, session_key=None) if PARAMS else None
    if geom_path is None or not Path(geom_path).exists():
        default_geom = REPO_ROOT / "config" / "probes" / "ImecPrimateStimRec128_BT_corrected_091525.mat"
        if default_geom.exists():
            geom_path = default_geom
        else:
            raise FileNotFoundError(f"Probe geometry .mat file not found at {geom_path}")

    _log(f"Loading NPRW probe geometry from: {geom_path}")
    mat_probe = loadmat(Path(geom_path))
    intan_geom = {"x": mat_probe["xcoords"].ravel(), "y": mat_probe["ycoords"].ravel()}
    if "chanMap0ind" not in mat_probe:
        raise ValueError("No 0-based chanmap (chanMap0ind) in .mat geometry file.")
    intan_probe_mapping = mat_probe["chanMap0ind"].ravel()

    nprw_probe = Probe(ndim=2)
    nprw_probe.set_contacts(
        positions=np.c_[intan_geom["x"], intan_geom["y"]],
        shapes="square",
        shape_params={"width": 12.0},
    )
    nprw_probe.set_device_channel_indices(intan_probe_mapping)

    # Parameters
    fs = 30000.0
    radii = (30.0, 150.0)
    artrmv_ms_before = 20.0
    artrmv_tail_ms = 20.0
    if PARAMS and hasattr(PARAMS, "probes") and "NPRW" in PARAMS.probes:
        cfg_p = PARAMS.probes["NPRW"]
        radii = (float(cfg_p.get("local_radius_inner", 30.0)), float(cfg_p.get("local_radius_outer", 150.0)))
    if PARAMS and hasattr(PARAMS, "NPRW_rate_est"):
        cfg_r = PARAMS.NPRW_rate_est
        artrmv_ms_before = float(cfg_r.get("remove_ms_before", 20.0))
        artrmv_tail_ms = float(cfg_r.get("remove_tail_ms_after", 20.0))

    intan_stream = "RHS2000 amplifier channel"
    stim_stream = "Stim channel"
    if PARAMS and hasattr(PARAMS, "probes") and "NPRW" in PARAMS.probes:
        intan_stream = PARAMS.probes["NPRW"].get("neural_data_stream", intan_stream)
        stim_stream = PARAMS.probes["NPRW"].get("stim_data_stream", stim_stream)

    # 4. Discover sessions from Intan folder & metadata
    sess_folders = rcp.list_intan_sessions(intan_root)
    if not sess_folders:
        raise FileNotFoundError(f"No Intan recording folders found in {intan_root}")
    sess_names = [s.name for s in sess_folders]

    # Load metadata mapping Intan_File <-> BR_File
    meta_csv = None
    if METADATA_CSV and Path(METADATA_CSV).exists():
        meta_csv = Path(METADATA_CSV)
    else:
        meta_cands = [f for f in (session_loc / "Metadata").glob("*metadata*.csv") if not f.name.startswith("._")]
        if meta_cands:
            meta_csv = meta_cands[0]

    intan2br = {}
    if meta_csv and meta_csv.exists():
        intan2br = rcp.get_metadata_mapping(meta_csv, "Intan_File", "BR_File")

    _, idx2sess = rcp.build_session_index_map(sess_names)
    sess2idx = {v: k for k, v in idx2sess.items()}

    # 5. Session Discovery & Dynamic Trial Validation
    # KEEP valid files (n_trials > 0); DROP empty/zero-trial conditions
    _log("Step 1: Validating trials across session recording blocks...")
    valid_sessions = []
    dropped_sessions = []

    for s_folder in sess_folders:
        s_name = s_folder.name
        i_idx = sess2idx.get(s_name, -1)
        br_idx_str = intan2br.get(i_idx) if i_idx >= 0 else None
        try:
            b_idx = int(br_idx_str) if br_idx_str is not None else -1
        except Exception:
            b_idx = -1

        # Check PROCESS_ONLY filter if provided
        if process_only is not None and len(process_only) > 0:
            if b_idx not in process_only and i_idx not in process_only:
                _log(f"  [EXCLUDE] {s_name} (BR_{b_idx:03d}): not in PROCESS_ONLY.")
                continue

        # Count trials
        n_trials = count_valid_trials_for_condition(s_name, b_idx, out_base)

        if n_trials == 0:
            # Check raw IR signal or stim stream if Aligned/PeriStim not generated yet
            stim_npz_path = nprw_aux_data / f"{s_name}_Intan_streams" / "stim_stream.npz"
            if stim_npz_path.exists():
                try:
                    loaded = np.load(stim_npz_path, allow_pickle=True)
                    if "block_bounds_samples" in loaded and loaded["block_bounds_samples"].size > 0:
                        n_trials = int(loaded["block_bounds_samples"].shape[0])
                except Exception:
                    pass

        if n_trials > 0:
            _log(f"  [KEEP] {s_name} (BR_{b_idx:03d}): {n_trials} valid trials detected.")
            valid_sessions.append((s_folder, b_idx, n_trials))
        else:
            _log(f"  [DROP] {s_name} (BR_{b_idx:03d}): 0 valid trials (empty block). Excluding from sorting.")
            dropped_sessions.append((s_folder, b_idx))

    if not valid_sessions:
        raise RuntimeError("No conditions with valid trials found for spike sorting.")

    _log(f"Session Validation Summary: {len(valid_sessions)} conditions kept, {len(dropped_sessions)} conditions dropped.")

    # 6. Preprocessing & Stim Artifact Blanking per Condition
    _log("Step 2: Preprocessing, CMR filtering, and stim artifact blanking...")
    for s_folder, b_idx, n_trials in valid_sessions:
        s_name = s_folder.name
        sess_save_path = blanked_dir / s_name

        if sess_save_path.exists() and not overwrite:
            _log(f"  [{s_name}] Blanked recording already cached at {sess_save_path}. Skipping preprocessing.")
            continue

        _log(f"  [{s_name}] Loading raw Intan neural stream '{intan_stream}'...")
        rec_raw = se.read_split_intan_files(s_folder, mode="concatenate", stream_name=intan_stream, use_names_as_ids=True)
        rec_raw = rec_raw.set_probe(nprw_probe)
        rec_raw = rcp.reorder_recording_to_geometry(rec_raw, intan_probe_mapping)
        rec_raw = spre.unsigned_to_signed(rec_raw)

        # Bandpass filter (300 - 10000 Hz, float32)
        rec_bp = spre.bandpass_filter(rec_raw, freq_min=300.0, freq_max=10000.0, dtype="float32")

        # Local median CMR
        rec_cmr = spre.common_reference(rec_bp, reference="local", operator="median", local_radius=radii)

        # Artifact blanking with stim_stream.npz
        stim_npz_path = nprw_aux_data / f"{s_name}_Intan_streams" / "stim_stream.npz"
        stim_arrays = None
        if stim_npz_path.exists():
            try:
                loaded = np.load(stim_npz_path, allow_pickle=True)
                stim_arrays = {k: loaded[k] for k in loaded.files if k != "meta"}
                _log(f"  [{s_name}] Loaded cached stim_stream.npz")
            except Exception as e:
                _log(f"  [{s_name}] Warning: could not load stim_stream.npz: {e}")

        if stim_arrays is None:
            try:
                stim_arrays = rcp.extract_stim_npz(
                    sess=s_folder,
                    out_dir=nprw_aux_data,
                    stim_stream_name=stim_stream,
                    chanmap_perm=intan_probe_mapping,
                )
            except Exception as e:
                _log(f"  [{s_name}] Warning: stim extraction failed or no stim stream: {e}")

        rec_blanked = blank_session(rec_cmr, stim_arrays, fs, ms_before=artrmv_ms_before, tail_ms=artrmv_tail_ms)

        # Save blanked session
        if sess_save_path.exists():
            shutil.rmtree(sess_save_path, ignore_errors=True)
        rec_blanked_saved = rec_blanked.save(folder=sess_save_path, overwrite=True)
        _log(f"  [{s_name}] Saved blanked session: duration={rec_blanked_saved.get_total_duration():.1f} s")

        del rec_raw, rec_bp, rec_cmr, rec_blanked, rec_blanked_saved, stim_arrays
        gc.collect()

    # 7. Concatenation
    _log("Step 3: Concatenating all valid blanked sessions...")
    per_session_recs = []
    sess_names_kept = []
    br_indices_kept = []

    for s_folder, b_idx, n_trials in valid_sessions:
        s_name = s_folder.name
        p = blanked_dir / s_name
        if not p.exists():
            raise FileNotFoundError(f"Blanked recording missing for {s_name} at {p}")
        per_session_recs.append(si.load(p))
        sess_names_kept.append(s_name)
        br_indices_kept.append(b_idx)

    rec_concat = si.concatenate_recordings(per_session_recs)
    session_boundaries = np.concatenate([[0], np.cumsum([r.get_num_samples() for r in per_session_recs])])

    _log(f"Concatenated {len(per_session_recs)} sessions. Total duration: {rec_concat.get_total_duration():.1f} s")

    # Save session index map
    sess_index_path = concat_ckpt / "session_index.pkl"
    with open(sess_index_path, "wb") as f:
        pickle.dump(
            {
                "session_boundaries": session_boundaries,
                "sess_names": sess_names_kept,
                "br_indices": br_indices_kept,
                "fs": fs,
            },
            f,
        )
    _log(f"Saved session index: {sess_index_path}")

    # 8. Motion Estimation & Drift Correction (DREDge)
    _log("Step 4: Estimating motion with DREDge preset (compute_motion)...")
    if drift_ckpt.exists() and overwrite:
        shutil.rmtree(drift_ckpt, ignore_errors=True)
    drift_ckpt.mkdir(parents=True, exist_ok=True)

    motion, motion_info = spre.compute_motion(
        rec_concat,
        preset="dredge",
        folder=drift_ckpt,
        output_motion_info=True,
        overwrite=True,
    )

    with open(concat_ckpt / "motion_info.pkl", "wb") as f:
        pickle.dump(motion_info, f)

    _log("Interpolating motion on concatenated recording...")
    interpolated_recording = interpolate_motion(
        recording=rec_concat,
        motion=motion_info["motion"],
        border_mode="force_extrapolate",
    )

    # Cast to int16 for Kilosort4 efficiency
    interpolated_recording_i16 = spre.astype(interpolated_recording, dtype="int16")
    rec_corrected_saved = interpolated_recording_i16.save(folder=concat_ckpt / "rec_corrected_saved", overwrite=True)
    _log(f"Motion-corrected recording cached: {concat_ckpt / 'rec_corrected_saved'}")

    # 9. Kilosort4 Spike Sorting
    _log("Step 5: Running Kilosort4 spike sorting (do_correction=False)...")
    ks4_folder = concat_ckpt / "folder_KS4"
    if ks4_folder.exists():
        shutil.rmtree(ks4_folder, ignore_errors=True)

    sorting = ss.run_sorter(
        sorter_name="kilosort4",
        recording=rec_corrected_saved,
        folder=ks4_folder,
        remove_existing_folder=True,
        do_correction=False,
    )
    _log(f"Raw Kilosort4 sorting produced {len(sorting.unit_ids)} units.")

    # 10. Automated Cleanup (Pre-Curation)
    _log("Step 6: Automated cleanup (removing duplicate, excess, and redundant spikes)...")
    sorting = scur.remove_duplicated_spikes(sorting)
    sorting = scur.remove_excess_spikes(sorting, rec_corrected_saved)
    sorting = scur.remove_redundant_units(sorting, align=False, remove_strategy="max_spikes")

    precuration_folder = concat_ckpt / "sorting_pre_curation"
    if precuration_folder.exists():
        shutil.rmtree(precuration_folder, ignore_errors=True)
    sorting.save(folder=precuration_folder, overwrite=True)
    sorting = si.load(precuration_folder)
    _log(f"Pre-curation sorting retained {len(sorting.unit_ids)} distinct candidate units.")

    # 11. SortingAnalyzer & Extensions for SpikeInterface GUI Curation
    _log("Step 7: Computing SortingAnalyzer & SpikeInterface GUI extensions (waveforms, PCs, similarity, QM)...")
    analyzer_folder = concat_ckpt / "analyzer_pre_slay"
    if analyzer_folder.exists():
        shutil.rmtree(analyzer_folder, ignore_errors=True)

    analyzer_precuration = si.create_sorting_analyzer(
        sorting,
        rec_corrected_saved,
        format="binary_folder",
        folder=analyzer_folder,
        overwrite=True,
    )
    analyzer_precuration.compute(
        [
            "random_spikes",
            "waveforms",
            "templates",
            "noise_levels",
            "spike_amplitudes",
            "unit_locations",
            "correlograms",
            "isi_histograms",
            "principal_components",
            "template_similarity",
            "quality_metrics",
        ],
        extension_params={
            "correlograms": {"bin_ms": 0.5},
            "principal_components": {"n_components": 3, "mode": "by_channel_local"},
            "quality_metrics": {
                "metric_names": ["snr", "firing_rate", "rp_violation"],
                "metric_params": {"rp_violation": {"refractory_period_ms": 0.5}},
            },
        },
    )

    # 12. Manual Curation Preparation (SpikeInterface GUI)
    curation_analyzer_folder = postprocess_sorting(
        concat_ckpt=concat_ckpt,
        spikesorting_root=spikesorting_root,
        min_firing_rate=min_firing_rate,
        min_snr=min_snr,
        max_rp_contamination=max_rp_contamination,
        mode="prepare",
        curation_file=curation_file,
        by_session_dir=by_session_dir,
        cond_tag=tag,
        apply_qm_filter=apply_qm_filter,
        launch_gui=launch_gui,
    )

    # Update pipeline status if available (only mark main sort_nprw done if running 'all')
    try:
        if tag == "all":
            update_status_cell(PARAMS.monkey, PARAMS.session, "sort_nprw", "done")
            _log("Updated data_status_reaching.csv: sort_nprw = done")
        else:
            _log(f"Spike sorting complete for subset [{tag}]. Main 'sort_nprw' status cell preserved.")
    except Exception as e:
        _log(f"Status update note: {e}")

    _log("=" * 70)
    _log("Kilosort4 Spike Sorting Pipeline Completed Successfully!")
    _log(f"Checkpoints exported to: {concat_ckpt}")
    _log(f"SpikeInterface GUI ready for manual curation on: {curation_analyzer_folder}")
    _log("=" * 70)
    return concat_ckpt


def main() -> None:
    """VELES entry point (no standalone CLI flags; configured via module constants and VELES env/PARAMS)."""
    proc_only = resolve_process_only(params_obj=PARAMS)

    run_sort_nprw(
        session_loc=None,
        overwrite=OVERWRITE,
        process_only=proc_only,
        postprocess_only=POSTPROCESS_ONLY,
        curation_mode=CURATION_MODE,
        curation_file=None,
        good_only=GOOD_ONLY,
        min_firing_rate=MIN_FIRING_RATE,
        min_snr=MIN_SNR,
        max_rp_contamination=MAX_RP_CONTAMINATION,
        apply_qm_filter=APPLY_QM_FILTER,
        launch_gui=LAUNCH_GUI,
    )


if __name__ == "__main__":
    main()

