"""
plot_units_reaching.py
======================

Characterization & Cross-Region Analysis of Sorted IntA (NPRW) and Cortical Utah Array Units
During Reaching (Monkey Nike)

All analyses and visualizations are centered on IR Beam Crossing (t = 0 ms),
identically to stimulation delivery trials and the rest of the VELES pipeline.

Key Visualizations Generated:
  1. Staggered Single-Unit Characterization Profiles (Target A vs Target B Separated):
     - Separate side-by-side columns for Target A (Left Reach) and Target B (Right Reach)
     - 4 Staggered Subplots per column (NO confusing dual-axis overlays!):
       * Row 1: Middle Finger Hand Forward Position (Normalized 0 to 1)
       * Row 2: Middle Finger 3D Tangential Speed (cm/s, Mean ± SEM)
       * Row 3: Spike Raster (Individual Reaching Trials, NO blank rows!)
       * Row 4: Instantaneous Firing Rate PSTH (Mean ± SEM in Hz with peak marked)
     - Individual per-target dedicated figures (target_A/ and target_B/) plus unified comparison.
     - Clear Blackrock Condition Header (e.g. Control BR_001 vs 400Hz 40p Stim BR_018).
  2. All-Units Population Overview Gallery:
     - Active modulated single-units displayed in a clean, legible multi-panel grid.
     - Sorted chronologically by response peak latency relative to IR crossing (t = 0).
     - Both Target A and Target B PSTH curves overlaid on each unit's panel.
  3. Population Peak Firing Time & Epoch Peaking Diagram:
     - Firing rate peak latency distribution relative to Peak Speed and Touch Endpoint.
     - Sorted population heatmap and epoch breakdown.
  4. Kinematic Encoding & Tuning Curves:
     - Cross-correlation analysis and speed/acceleration tuning curves.
  5. Population Patterns & State-Space Dynamics:
     - PCA state-space trajectories tracing reaching execution through neural space.
"""

from __future__ import annotations

import os
import re
import sys
import json
import argparse
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Sequence

# Ensure matplotlib cache directory is writable in sandbox / headless environments
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy import stats
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["axes.grid"] = False
matplotlib.rcParams["axes.spines.top"] = False
matplotlib.rcParams["axes.spines.right"] = False
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection

# -----------------------------------------------------------------------------
# VELES / RCP_analysis CONFIG INTEGRATION
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import RCP_analysis as rcp
except Exception:
    rcp = None

try:
    import spikeinterface as si
except Exception:
    si = None

try:
    import analysis_scripts.plot_3d_kinematics as p3d
except Exception:
    try:
        import plot_3d_kinematics as p3d
    except Exception:
        p3d = None

try:
    from analysis_scripts.population_modeling import run_population_modeling
except Exception:
    try:
        from population_modeling import run_population_modeling
    except Exception:
        run_population_modeling = None

try:
    import RCP_analysis.python.functions.config_loading as cfg
    from RCP_analysis.python.functions.config_loading import (
        PARAMS,
        OUT_BASE,
        PERI_ROOT,
        SESSION_LOC,
        METADATA_CSV,
    )
    CONFIG_LOADED = True
except Exception:
    CONFIG_LOADED = False
    PARAMS = None
    OUT_BASE = REPO_ROOT / "results"
    PERI_ROOT = OUT_BASE / "checkpoints" / "PeriStim"
    SESSION_LOC = None
    METADATA_CSV = None

# Check environment variables passed by VELES.py
loc_env = os.environ.get("RCP_LOCATION")
if loc_env:
    p_loc = Path(loc_env)
    if p_loc.is_absolute() and p_loc.exists():
        SESSION_LOC = p_loc
    elif PARAMS and hasattr(PARAMS, "data_root") and PARAMS.data_root:
        SESSION_LOC = (Path(PARAMS.data_root) / p_loc).resolve()
    elif SESSION_LOC is None:
        SESSION_LOC = (REPO_ROOT / p_loc).resolve()
    OUT_BASE = SESSION_LOC / "results"
    PERI_ROOT = OUT_BASE / "checkpoints" / "PeriStim"

# Respect PROCESS_ONLY from environment or params.yaml if available
try:
    from RCP_analysis.python.functions.utils import resolve_process_only, get_spikesorting_paths
    PROCESS_ONLY = resolve_process_only(params_obj=PARAMS) or []
except Exception:
    PROCESS_ONLY_ENV = os.environ.get("RCP_PROCESS_ONLY")
    if PROCESS_ONLY_ENV:
        try:
            PROCESS_ONLY = json.loads(PROCESS_ONLY_ENV)
        except Exception:
            PROCESS_ONLY = [int(x.strip()) for x in PROCESS_ONLY_ENV.split(",") if x.strip().isdigit()]
    elif PARAMS and hasattr(PARAMS, "preprocessing") and PARAMS.preprocessing.get("process_only"):
        PROCESS_ONLY = PARAMS.preprocessing.get("process_only")
    else:
        PROCESS_ONLY = []



# =============================================================================
# CONSTANTS & TIME WINDOWS (ALL CENTERED ON IR BEAM CROSSING t = 0)
# =============================================================================
WIN_PLOT_MS   = (-500.0, 500.0)
BIN_PSTH_MS   = 10.0   # Bin width in ms for PSTHs
SIGMA_PSTH_MS = 20.0   # Gaussian kernel std in ms (aligned with config/params.yaml)

# Pre-reach baseline / non-reaching window (excluding reach preparation, -800 to -650 ms)
NON_REACH_WIN_MS = (-800.0, -650.0)

# Pre-reach rest baseline window used for firing rate estimation (matching plot_firing_rates.py)
BASELINE_WIN_MS = (-800.0, -650.0)

# Reach execution window start (-200 ms relative to IR crossing t = 0 ms)
REACH_START_MS = -200.0

# Modulation Index threshold for classifying Reach-Modulated units (MI > 0.1)
REACH_MODULATION_THRESHOLD = 0.10

# Reach execution window fallback (centered around IR beam crossing and forward reach)
REACH_WIN_MS = (-200.0, 350.0)

# Population firing rate heatmap display mode (change this variable to switch modes):
#   "normalized_fr" : Min-max normalized firing rate [0, 1] per unit (GnBu colormap)
#   "z_score"       : Modulated z-score (std) relative to mean (RdBu_r colormap)
#   "delta_fr"      : Baseline-subtracted Δ firing rate in Hz (RdBu_r colormap)
HEATMAP_METRIC_MODE = "normalized_fr"

# Colors for reach directions
COLORS = {
    "Target A": "#1f77b4",  # Deep Royal Blue
    "Target B": "#d95f02",  # Vibrant Deep Amber / Orange
    "A": "#1f77b4",
    "B": "#d95f02",
}


# =============================================================================
# 1. KINEMATIC & SPIKE UTILITIES
# =============================================================================
def find_keypoint_indices(names: List[str], keypoint_base: str = "middle") -> Tuple[Optional[int], Optional[int]]:
    """
    Find column indices corresponding to keypoint_base_x and keypoint_base_y.
    Defaults to 'middle' (middle finger) matching plot_behavioral_rsa.py and plot_firing_rates.py.
    """
    clean_names = [str(n).lower().strip() for n in names]
    for base in [keypoint_base, "middle", "middle_finger", "wrist", "hand"]:
        x_name = f"{base}_x"
        y_name = f"{base}_y"
        idx_x = None
        idx_y = None
        for i, name in enumerate(clean_names):
            if name == x_name or name.endswith(f"_{x_name}"):
                idx_x = i
            elif name == y_name or name.endswith(f"_{y_name}"):
                idx_y = i
        if idx_x is not None and idx_y is not None:
            return idx_x, idx_y

    return None, None


def smooth_spike_train(
    spike_times_ms: Any,
    time_grid_ms: np.ndarray,
    sigma_ms: float = SIGMA_PSTH_MS,
) -> np.ndarray:
    """
    Gaussian-smoothed instantaneous firing rate (Hz) evaluated on time_grid_ms.
    Centered relative to IR beam crossing (t = 0 ms).
    Safely handles empty arrays or edge cases.
    """
    if len(time_grid_ms) == 0:
        return np.zeros(0)

    try:
        spk = np.atleast_1d(spike_times_ms).astype(float)
    except Exception:
        return np.zeros_like(time_grid_ms)

    if spk.size == 0 or not np.any(np.isfinite(spk)):
        return np.zeros_like(time_grid_ms)

    dt_s = (time_grid_ms[1] - time_grid_ms[0]) / 1000.0
    half_bin = 0.5 * (time_grid_ms[1] - time_grid_ms[0])
    bin_edges = np.append(time_grid_ms - half_bin, time_grid_ms[-1] + half_bin)

    counts, _ = np.histogram(spk, bins=bin_edges)
    rates_raw = counts / dt_s  # in Hz

    # Gaussian kernel smoothing
    k_half = int(np.ceil(3.5 * sigma_ms / (dt_s * 1000.0)))
    k_t = np.arange(-k_half, k_half + 1) * (dt_s * 1000.0)
    kernel = np.exp(-0.5 * (k_t / sigma_ms) ** 2)
    kernel /= np.sum(kernel)

    smoothed = np.convolve(rates_raw, kernel, mode="same")
    return smoothed


# =============================================================================
# 2. DATASET LOADER (REAL PREPROCESSED DATA & BLACKROCK CONDITIONS)
# =============================================================================
class IntAReachingDataset:
    """Container for single-unit IntA spike trains, kinematics, and target labels."""
    def __init__(
        self,
        t_beh_ms: np.ndarray,
        kinematics: Dict[str, np.ndarray],  # 'speed': (n_trials, n_t), 'dist': (n_trials, n_t), etc.
        target_labels: np.ndarray,          # 'A' or 'B'
        unit_spikes: Dict[int, List[np.ndarray]],  # unit_id -> list of spike time arrays per trial (in ms relative to IR crossing)
        unit_ids: List[int],
        condition_label: str = "Control Baseline",
        condition_type: str = "control_reach",
        br_indices: List[int] = None,
        session_name: str = "",
        is_sorted: bool = False,
        monkey: str = "Nike",
        stim_dur_ms: float = 0.0,
        blank_win_ms: Optional[Tuple[float, float]] = None,
        unit_waveforms: Optional[Dict[int, Dict[str, Any]]] = None,
        region_label: str = "IntA",
        trial_keys: Optional[List[Tuple[int, str, float, int]]] = None,
    ):
        self.t_beh_ms = t_beh_ms
        self.kinematics = kinematics
        self.target_labels = target_labels
        self.unit_spikes = unit_spikes
        self.unit_ids = unit_ids
        self.n_trials = len(target_labels)
        self.condition_label = condition_label
        self.condition_type = condition_type
        self.br_indices = br_indices or []
        self.session_name = session_name
        self.is_sorted = is_sorted
        self.monkey = monkey
        self.stim_dur_ms = stim_dur_ms
        self.blank_win_ms = blank_win_ms
        self.unit_waveforms = unit_waveforms if unit_waveforms is not None else {}
        self.region_label = region_label
        self.trial_keys = list(trial_keys) if trial_keys is not None else [
            (self.br_indices[0] if self.br_indices else -1, str(self.target_labels[i]), float(i), 0)
            for i in range(self.n_trials)
        ]

    def get_br_condition_tag(self) -> str:
        """Return standardized condition tag for filenames and directories (e.g. 'BR_018', 'all_controls')."""
        if self.br_indices:
            if len(self.br_indices) == 1:
                return f"BR_{self.br_indices[0]:03d}"
            elif len(self.br_indices) <= 3:
                return "BR_" + "_".join(f"{b:03d}" for b in sorted(self.br_indices))
            else:
                return f"BR_{self.br_indices[0]:03d}_to_{self.br_indices[-1]:03d}"
        if self.condition_type == "control_reach":
            return "all_controls"
        return "condition"

    def get_landmarks(self, target: Optional[str] = None) -> Tuple[float, float, float, float]:
        """
        Return (median_t_peak_accel, median_t_peak_speed, median_t_peak_decel, median_t_endpoint)
        specifically for the given target ('A' or 'B'), or global median if target is None or not found.
        """
        if target is not None and "target_landmarks" in self.kinematics:
            tgt_clean = str(target).upper().replace("TARGET_", "").replace("TARGET", "").strip()
            if tgt_clean in self.kinematics["target_landmarks"]:
                tl = self.kinematics["target_landmarks"][tgt_clean]
                return (
                    float(tl.get("median_t_peak_accel", 60.0)),
                    float(tl.get("median_t_peak_speed", 120.0)),
                    float(tl.get("median_t_peak_decel", 220.0)),
                    float(tl.get("median_t_endpoint", 350.0)),
                )

        return (
            float(self.kinematics.get("median_t_peak_accel", 60.0)),
            float(self.kinematics.get("median_t_peak_speed", 120.0)),
            float(self.kinematics.get("median_t_peak_decel", 220.0)),
            float(self.kinematics.get("median_t_endpoint", 350.0)),
        )

    def get_reach_start(self, target: Optional[str] = None) -> float:
        """Return condition- and target-specific reach onset latency (ms), defaulting to REACH_START_MS."""
        if target is not None and "target_landmarks" in self.kinematics:
            tgt_clean = str(target).upper().replace("TARGET_", "").replace("TARGET", "").strip()
            if tgt_clean in self.kinematics["target_landmarks"]:
                return float(self.kinematics["target_landmarks"][tgt_clean].get("median_t_reach_start", REACH_START_MS))
        return float(self.kinematics.get("median_t_reach_start", REACH_START_MS))

    def get_landmarks_for_trials(
        self,
        tr_indices: Sequence[int],
        target_fallback: Optional[str] = None,
    ) -> Tuple[float, float, float, float]:
        """
        Compute (median_t_peak_accel, median_t_peak_speed, median_t_peak_decel, median_t_endpoint)
        specifically for the specified subset of trials.
        """
        t_acc = self.kinematics.get("t_peak_accel_all")
        t_spd = self.kinematics.get("t_peak_speed_all")
        t_dec = self.kinematics.get("t_peak_decel_all")
        t_end = self.kinematics.get("t_endpoint_all")

        if t_acc is not None and t_spd is not None and t_dec is not None and t_end is not None:
            idx = np.asarray(tr_indices, int)
            idx = idx[(idx >= 0) & (idx < len(t_acc))]
            if len(idx) > 0:
                acc_val = float(np.nanmedian(t_acc[idx])) if np.any(np.isfinite(t_acc[idx])) else 60.0
                spd_val = float(np.nanmedian(t_spd[idx])) if np.any(np.isfinite(t_spd[idx])) else 120.0
                dec_val = float(np.nanmedian(t_dec[idx])) if np.any(np.isfinite(t_dec[idx])) else 220.0
                end_val = float(np.nanmedian(t_end[idx])) if np.any(np.isfinite(t_end[idx])) else 350.0
                return acc_val, spd_val, dec_val, end_val

        return self.get_landmarks(target_fallback)


_KINEMATICS_CACHE: Dict[Tuple[str, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = {}
_KINEMATICS_XYZ_CACHE: Dict[Tuple[str, int, str], Optional[np.ndarray]] = {}


# =============================================================================
# 2B. SORTINGANALYZER WAVEFORM & ELECTROPHYSIOLOGY EXTRACTOR
# =============================================================================
class UnitEphysExtractor:
    """
    Lazy, cached extractor for per-unit waveforms, multi-channel spatial probe footprints,
    quality metrics, and full-session ISI distributions from SpikeInterface SortingAnalyzer.
    """

    def __init__(
        self,
        sess_dir: Optional[Path] = None,
        cond_tag: str = "all",
        concat_candidates_override: Optional[List[Path]] = None,
    ):
        self.sess_dir = sess_dir
        self.cond_tag = cond_tag
        self.concat_candidates_override = concat_candidates_override
        self.analyzer = None
        self.analyzer_dir: Optional[Path] = None
        self._cache: Dict[int, Dict[str, Any]] = {}
        self._init_done = False

    def _find_and_load_analyzer(self) -> None:
        if self._init_done:
            return
        self._init_done = True
        if si is None or self.sess_dir is None:
            return

        if self.concat_candidates_override is not None:
            concat_candidates = list(self.concat_candidates_override)
        else:
            spk_sort_root = Path(self.sess_dir) / "results" / "checkpoints" / "spikesorting"
            if not spk_sort_root.exists():
                return

            concat_candidates = []
            if self.cond_tag and self.cond_tag != "all":
                concat_candidates.append(spk_sort_root / f"NPRW_concat_blanking_{self.cond_tag}")
            concat_candidates.append(spk_sort_root / "NPRW_concat_blanking")

        analyzer_names = ["analyzer_manual", "analyzer_pre_slay", "analyzer_qm_filtered", "analyzer_SLAy"]
        for c_dir in concat_candidates:
            if not c_dir.exists():
                continue
            for a_name in analyzer_names:
                a_dir = c_dir / a_name
                if a_dir.exists():
                    try:
                        self.analyzer = si.load_sorting_analyzer(a_dir)
                        self.analyzer_dir = a_dir
                        print(f"[IntA Analysis] Loaded SortingAnalyzer for waveforms from: {a_dir.parent.name}/{a_dir.name}")
                        return
                    except Exception as e:
                        print(f"[IntA Analysis] Note: Could not load SortingAnalyzer at {a_dir}: {e}")

    def get_unit_ephys(self, uid: int) -> Optional[Dict[str, Any]]:
        if uid in self._cache:
            return self._cache[uid]
        self._find_and_load_analyzer()
        if self.analyzer is None:
            return None

        an = self.analyzer
        # Match unit ID (handle int vs numpy scalar)
        uid_match = None
        for u in an.unit_ids:
            try:
                if int(u) == int(uid):
                    uid_match = u
                    break
            except Exception:
                if u == uid:
                    uid_match = u
                    break
        if uid_match is None:
            return None

        info: Dict[str, Any] = {"unit_id": int(uid)}
        fs_hz = float(an.sampling_frequency)
        info["fs_hz"] = fs_hz

        # Channel geometry
        try:
            all_locs = np.asarray(an.get_channel_locations(), float)
        except Exception:
            all_locs = None
        all_ch_ids = np.asarray(an.channel_ids)

        # Sparse channel indices for this unit
        if hasattr(an, "is_sparse") and an.is_sparse() and an.sparsity is not None:
            ch_indices = np.asarray(an.sparsity.unit_id_to_channel_indices[uid_match], int)
        else:
            ch_indices = np.arange(len(all_ch_ids), dtype=int)

        # Extract templates (average & std) and optional raw sample waveforms
        wf_ext = an.get_extension("waveforms") if an.has_extension("waveforms") else None
        tpl_ext = an.get_extension("templates") if an.has_extension("templates") else None

        mean_tpl = None  # (n_samples, n_ch_u)
        std_tpl = None
        raw_wf = None    # (n_spikes, n_samples, n_ch_u)

        if tpl_ext is not None:
            try:
                mean_tpl = np.asarray(tpl_ext.get_unit_template(uid_match, operator="average"), float)
            except Exception:
                mean_tpl = None
            try:
                std_tpl = np.asarray(tpl_ext.get_unit_template(uid_match, operator="std"), float)
            except Exception:
                std_tpl = None

        if wf_ext is not None:
            try:
                wf_u = np.asarray(wf_ext.get_waveforms_one_unit(uid_match, force_dense=False), float)
                if wf_u.ndim == 3 and wf_u.shape[0] > 0:
                    if mean_tpl is None:
                        mean_tpl = np.nanmean(wf_u, axis=0)
                    if std_tpl is None:
                        std_tpl = np.nanstd(wf_u, axis=0)
                    raw_wf = wf_u
            except Exception:
                pass

        if mean_tpl is not None and mean_tpl.ndim == 2 and mean_tpl.shape[1] > 0:
            # Guard against mismatch if templates are dense while ch_indices are sparse
            if mean_tpl.shape[1] == len(all_ch_ids) and len(ch_indices) < len(all_ch_ids):
                mean_u = mean_tpl[:, ch_indices]
                std_u = std_tpl[:, ch_indices] if (std_tpl is not None and std_tpl.shape[1] == len(all_ch_ids)) else None
            else:
                mean_u = mean_tpl
                std_u = std_tpl

            ptps = np.ptp(mean_u, axis=0)
            pk_local_idx = int(np.argmax(ptps))
            pk_global_idx = int(ch_indices[pk_local_idx]) if pk_local_idx < len(ch_indices) else pk_local_idx
            pk_ch_id = all_ch_ids[pk_global_idx] if pk_global_idx < len(all_ch_ids) else pk_global_idx

            mean_pk = mean_u[:, pk_local_idx]
            std_pk = std_u[:, pk_local_idx] if std_u is not None else np.zeros_like(mean_pk)

            n_samp = len(mean_pk)
            trough_idx = int(np.argmax(np.abs(mean_pk)))
            t_wf_ms = (np.arange(n_samp, dtype=float) - trough_idx) / fs_hz * 1000.0

            # Waveform shape metrics
            ptp_uv = float(np.ptp(mean_pk))
            min_idx = int(np.argmin(mean_pk))
            if min_idx < n_samp - 1:
                post_peak_idx = min_idx + int(np.argmax(mean_pk[min_idx:]))
                t2p_ms = float((post_peak_idx - min_idx) / fs_hz * 1000.0)
            else:
                t2p_ms = np.nan

            # Sample up to 50 individual spike waveforms on the peak channel
            wf_samples_pk = None
            if raw_wf is not None and raw_wf.shape[2] > pk_local_idx:
                n_keep = min(50, raw_wf.shape[0])
                step_w = max(1, raw_wf.shape[0] // n_keep)
                wf_samples_pk = raw_wf[::step_w, :, pk_local_idx][:n_keep]

            # Spatial probe footprint (up to 12 closest sparse channels)
            footprint: List[Dict[str, Any]] = []
            if all_locs is not None and len(ch_indices) > 0 and np.max(ch_indices) < len(all_locs):
                locs_u = all_locs[ch_indices]
                pk_loc = locs_u[pk_local_idx]
                dists = np.linalg.norm(locs_u - pk_loc, axis=1)
                top_order = np.argsort(dists)[: min(12, len(dists))]
                for loc_i in top_order:
                    g_idx = int(ch_indices[loc_i])
                    footprint.append({
                        "ch_id": all_ch_ids[g_idx] if g_idx < len(all_ch_ids) else g_idx,
                        "x_um": float(locs_u[loc_i, 0]),
                        "y_um": float(locs_u[loc_i, 1]),
                        "mean_wf": mean_u[:, loc_i],
                        "is_peak": bool(loc_i == pk_local_idx),
                    })

            info.update({
                "t_wf_ms": t_wf_ms,
                "wf_mean_pk": mean_pk,
                "wf_std_pk": std_pk,
                "wf_samples_pk": wf_samples_pk,
                "pk_ch_id": pk_ch_id,
                "ptp_uv": ptp_uv,
                "trough_to_peak_ms": t2p_ms,
                "footprint": footprint,
            })

        # Full-session ISI distribution from sorting object
        try:
            st = np.sort(np.asarray(an.sorting.get_unit_spike_train(uid_match, segment_index=0), dtype=np.int64))
            if st.size >= 2:
                isis_ms = np.diff(st) / fs_hz * 1000.0
                isis_pos = isis_ms[isis_ms > 0]
                if isis_pos.size > 0:
                    info["isis_ms"] = isis_pos
                    info["n_total_spikes"] = int(st.size)
                    info["isi_viol_pct"] = float(100.0 * np.sum(isis_pos < 2.0) / isis_pos.size)
                    info["median_isi_ms"] = float(np.median(isis_pos))
                    mean_isi = float(np.mean(isis_pos))
                    info["cv_isi"] = float(np.std(isis_pos) / mean_isi) if mean_isi > 0 else np.nan
                    dur_s = float((st[-1] - st[0]) / fs_hz)
                    info["session_fr_hz"] = float(st.size / dur_s) if dur_s > 0 else np.nan
        except Exception:
            pass

        # Quality metrics (SNR, Firing Rate, RP Violation)
        if an.has_extension("quality_metrics"):
            try:
                qm_df = an.get_extension("quality_metrics").get_data()
                if uid_match in qm_df.index:
                    row_q = qm_df.loc[uid_match]
                    if "snr" in row_q and np.isfinite(row_q["snr"]):
                        info["snr"] = float(row_q["snr"])
                    if "firing_rate" in row_q and np.isfinite(row_q["firing_rate"]):
                        info["qm_fr_hz"] = float(row_q["firing_rate"])
                    if "rp_violation" in row_q and np.isfinite(row_q["rp_violation"]):
                        info["rp_violation"] = float(row_q["rp_violation"])
            except Exception:
                pass

        self._cache[uid] = info
        return info

    def populate_dataset(self, dataset: IntAReachingDataset, unit_ids: Sequence[int]) -> None:
        if dataset is None:
            return
        for uid in unit_ids:
            ep = self.get_unit_ephys(int(uid))
            if ep is not None:
                dataset.unit_waveforms[int(uid)] = ep


def load_condition_kinematics(
    out_base: Path,
    sess_name: str,
    br_num: int,
    cand_file: Optional[Path] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load normalized forward distance [0 to 1] and 3D tangential speed (cm/s)
    for the middle finger keypoint.

    Attempts 3D DLC kinematics first via plot_3d_kinematics (process_single_trial_3d),
    providing calibrated, ground-truth physical 3D tangential velocity norm in cm/s:
        s_3d = sqrt(vx^2 + vy^2 + vz^2)
    Falls back gracefully to 2D Camera 1 / Camera 0 kinematics if 3D DLC is unavailable.
    """
    cache_key = (str(sess_name), int(br_num))
    if cand_file is None and cache_key in _KINEMATICS_CACHE:
        return _KINEMATICS_CACHE[cache_key]

    peri_dir = out_base / "checkpoints" / "PeriStim"
    cands: List[Path] = []
    if cand_file is not None and cand_file.exists():
        cands = [cand_file]
    elif peri_dir.exists():
        cands = list(peri_dir.rglob(f"*__{sess_name}__BR_{br_num:03d}*.npz"))
        if not cands:
            cands = list(peri_dir.rglob(f"*__BR_{br_num:03d}*.npz"))
        if not cands:
            peri_sorted_dir = out_base / "checkpoints" / "PeriStim_sorted"
            if peri_sorted_dir.exists():
                cands = list(peri_sorted_dir.rglob(f"*__{sess_name}__BR_{br_num:03d}*.npz"))
                if not cands:
                    cands = list(peri_sorted_dir.rglob(f"*__BR_{br_num:03d}*.npz"))

    if not cands:
        return None, None, None

    # Prefer unsplit condition file first (contains all reaching trials for the BR block)
    unsplit = [c for c in cands if not c.name.startswith("._") and "_target_" not in c.name.lower()]
    if unsplit:
        selected_file = unsplit[0]
    else:
        selected_file = next((c for c in cands if not c.name.startswith("._")), None)

    if selected_file is None:
        return None, None, None

    try:
        pdata = np.load(selected_file, allow_pickle=True)
        t_beh = np.asarray(pdata["beh_rel_t"], float) if "beh_rel_t" in pdata else None
        event_ms = np.asarray(pdata["event_ms"], float) if "event_ms" in pdata else None

        # ---------------------------------------------------------------------
        # 1. ATTEMPT 3D DLC KINEMATICS VIA plot_3d_kinematics
        # ---------------------------------------------------------------------
        if p3d is not None and event_ms is not None and len(event_ms) > 0:
            try:
                sess_dir = None
                if hasattr(p3d, "resolve_session_dir"):
                    try:
                        sess_dir = p3d.resolve_session_dir(sess_name, peri_dir)
                    except Exception:
                        sess_dir = None
                if sess_dir is None:
                    if SESSION_LOC and Path(SESSION_LOC).exists():
                        sess_dir = Path(SESSION_LOC)
                    elif out_base and out_base.parent.exists():
                        sess_dir = out_base.parent

                dlc_3d_dir = None
                if sess_dir is not None:
                    for sub in ["DLC_3D_new", "DLC_3D"]:
                        cand_d = sess_dir / "Video" / sub
                        if cand_d.exists():
                            dlc_3d_dir = cand_d
                            break
                        cand_d2 = sess_dir / sub
                        if cand_d2.exists():
                            dlc_3d_dir = cand_d2
                            break

                if dlc_3d_dir is None and out_base is not None:
                    for sub in ["DLC_3D_new", "DLC_3D"]:
                        cand_d = out_base.parent / "Video" / sub
                        if cand_d.exists():
                            dlc_3d_dir = cand_d
                            break

                if dlc_3d_dir is not None and dlc_3d_dir.exists():
                    vid_idx = br_num
                    if hasattr(p3d, "resolve_video_index_for_br"):
                        try:
                            vid_idx = p3d.resolve_video_index_for_br(br_num, metadata_csv=METADATA_CSV, peri_meta=pdata)
                        except Exception:
                            vid_idx = br_num

                    dlc_csv_path = None
                    if hasattr(p3d, "find_3d_dlc_csv"):
                        try:
                            dlc_csv_path = p3d.find_3d_dlc_csv(dlc_3d_dir, sess_name, vid_idx, br_num)
                        except Exception:
                            dlc_csv_path = None

                    if dlc_csv_path is not None and dlc_csv_path.exists():
                        df_dlc, bodyparts = p3d.load_dlc_3d_file(dlc_csv_path)
                        if df_dlc is not None:
                            frame_t_ms = None
                            if hasattr(p3d, "load_frame_timeline_ms"):
                                try:
                                    frame_t_ms = p3d.load_frame_timeline_ms(
                                        br_idx=br_num,
                                        vid_idx=vid_idx,
                                        session=sess_name,
                                        aligned_ckpt_root=out_base / "checkpoints" / "Aligned",
                                        behv_ckpt_root=out_base / "checkpoints" / "Behavior",
                                    )
                                except Exception:
                                    frame_t_ms = None

                            if frame_t_ms is None:
                                frame_t_ms = np.arange(len(df_dlc)) * 10.0

                            if t_beh is None:
                                t_beh = np.arange(-800.0, 801.0, 10.0)

                            pre_ms = float(t_beh[0])
                            post_ms = float(t_beh[-1])
                            step_ms = float(np.nanmedian(np.diff(t_beh))) if len(t_beh) > 1 else 10.0

                            rel_t, x_all, y_all, z_all, valid_mask = p3d.segment_condition_3d_reaches(
                                dlc_df=df_dlc,
                                frame_t_ms=frame_t_ms,
                                event_ms=event_ms,
                                keypoint="middle",
                                pre_zero_ms=pre_ms,
                                post_zero_ms=post_ms,
                                step_ms=step_ms,
                            )

                            # Rotate into monkey task frame [Lateral X, Forward Y, Vertical Height Z] (mm)
                            x_rot, y_rot, z_rot = x_all, y_all, z_all
                            try:
                                sess_lm = p3d.scan_session_landmarks(dlc_3d_dir) if hasattr(p3d, "scan_session_landmarks") else None
                                R_task, p_start = p3d.compute_task_rotation_matrix(dlc_df=df_dlc, session_landmarks=sess_lm)
                                pts_cam = np.stack([x_all, y_all, z_all], axis=0) - p_start.reshape(3, 1, 1)
                                pts_task = np.einsum("ji,jkl->ikl", R_task, pts_cam)
                                x_rot, y_rot, z_rot = pts_task[0], pts_task[1], pts_task[2]
                            except Exception:
                                pass

                            n_events = len(event_ms)
                            spd_3d_all = np.full((n_events, len(t_beh)), np.nan, dtype=float)
                            norm_dist_3d_all = np.full((n_events, len(t_beh)), np.nan, dtype=float)
                            xyz_3d_all = np.full((n_events, len(t_beh), 3), np.nan, dtype=float)

                            for tr_i in range(n_events):
                                x_tr = x_rot[tr_i]
                                y_tr = y_rot[tr_i]
                                z_tr = z_rot[tr_i]
                                if np.sum(np.isfinite(x_tr)) >= 3:
                                    proc = p3d.process_single_trial_3d(x_tr, y_tr, z_tr, rel_t, ref_time_ms=-600.0)
                                    spd_tang = proc["speed_tangential"]  # physical cm/s
                                    dist_sm = proc["dist_smooth"]        # mm
                                    xs = proc.get("x_smooth", x_tr)
                                    ys = proc.get("y_smooth", y_tr)
                                    zs = proc.get("z_smooth", z_tr)

                                    denom = np.nanmax(np.abs(dist_sm))
                                    norm_d = dist_sm / denom if denom > 0 and np.isfinite(denom) else np.zeros_like(dist_sm)

                                    if len(rel_t) == len(t_beh) and np.allclose(rel_t, t_beh, atol=1e-3):
                                        spd_3d_all[tr_i] = spd_tang
                                        norm_dist_3d_all[tr_i] = norm_d
                                        xyz_3d_all[tr_i, :, 0] = xs
                                        xyz_3d_all[tr_i, :, 1] = ys
                                        xyz_3d_all[tr_i, :, 2] = zs
                                    else:
                                        spd_3d_all[tr_i] = np.interp(t_beh, rel_t, spd_tang, left=np.nan, right=np.nan)
                                        norm_dist_3d_all[tr_i] = np.interp(t_beh, rel_t, norm_d, left=np.nan, right=np.nan)
                                        xyz_3d_all[tr_i, :, 0] = np.interp(t_beh, rel_t, xs, left=np.nan, right=np.nan)
                                        xyz_3d_all[tr_i, :, 1] = np.interp(t_beh, rel_t, ys, left=np.nan, right=np.nan)
                                        xyz_3d_all[tr_i, :, 2] = np.interp(t_beh, rel_t, zs, left=np.nan, right=np.nan)

                            if np.any(np.isfinite(spd_3d_all)):
                                _KINEMATICS_CACHE[cache_key] = (norm_dist_3d_all, spd_3d_all, t_beh)
                                _KINEMATICS_XYZ_CACHE[(str(sess_name), int(br_num), str(cand_file) if cand_file else "")] = xyz_3d_all
                                return norm_dist_3d_all, spd_3d_all, t_beh
            except Exception as e_3d:
                print(f"[IntA Analysis] Note: 3D kinematics extraction fell back for BR_{br_num:03d}: {e_3d}")

        # ---------------------------------------------------------------------
        # 2. FALLBACK: 2D CAMERA 1 / CAMERA 0 KINEMATICS
        # ---------------------------------------------------------------------
        cam_pos = pdata.get("beh_cam1_segs")
        cam_vel = pdata.get("beh_cam1_vel_segs")
        raw_names = pdata.get("beh_cam1_names")

        if cam_pos is None or (isinstance(cam_pos, np.ndarray) and cam_pos.size == 0):
            cam_pos = pdata.get("beh_cam0_segs")
            cam_vel = pdata.get("beh_cam0_vel_segs")
            raw_names = pdata.get("beh_cam0_names")

        if cam_pos is None or t_beh is None:
            return None, None, None

        names_list = [str(x) for x in np.asarray(raw_names).ravel()] if raw_names is not None else []
        beh_labels_raw = [rcp.strip_cam_prefix(n) for n in names_list] if rcp is not None else names_list
        keypoints_order = tuple(PARAMS.kinematics.get("keypoints", ("middle", "wrist"))) if (PARAMS and hasattr(PARAMS, "kinematics") and PARAMS.kinematics.get("keypoints")) else ("middle", "wrist")
        beh_labels_display = rcp.simple_beh_labels(beh_labels_raw, keypoints_order) if rcp is not None else beh_labels_raw

        norm_dist = None
        if rcp is not None:
            try:
                norm_dist = rcp.compute_normalized_distance_from_xy_3d(
                    cam_pos,
                    beh_labels_display,
                    t_beh,
                    keypoint="middle",
                    ref_time_ms=-600.0,
                    mode="max_abs",
                )
            except Exception:
                norm_dist = None

        if norm_dist is None and cam_pos.ndim == 3:
            idx_x, idx_y = find_keypoint_indices(names_list, "middle")
            if idx_x is None:
                idx_x, idx_y = 0, 1
            n_tr, _, n_t = cam_pos.shape
            norm_dist = np.full((n_tr, n_t), np.nan, dtype=float)
            for tr in range(n_tr):
                x = cam_pos[tr, idx_x, :]
                y = cam_pos[tr, idx_y, :]
                base_m = (t_beh >= -650.0) & (t_beh <= -550.0)
                x0 = np.nanmedian(x[base_m]) if np.any(base_m) else x[0]
                y0 = np.nanmedian(y[base_m]) if np.any(base_m) else y[0]
                d = np.sqrt((x - x0)**2 + (y - y0)**2)
                denom = np.nanmax(np.abs(d))
                norm_dist[tr] = d / denom if denom > 0 and np.isfinite(denom) else np.zeros_like(d)

        idx_x, idx_y = find_keypoint_indices(names_list, "middle")
        if idx_x is None and len(names_list) >= 2:
            idx_x, idx_y = 0, 1

        spd = None
        if cam_vel is not None and cam_vel.ndim == 3 and idx_x is not None and idx_y is not None:
            vx = cam_vel[:, idx_x, :]
            vy = cam_vel[:, idx_y, :]
            spd = np.sqrt(vx**2 + vy**2)
        elif norm_dist is not None:
            dt_s = np.nanmedian(np.diff(t_beh)) / 1000.0
            spd = np.abs(np.gradient(norm_dist, dt_s, axis=-1))

        _KINEMATICS_CACHE[cache_key] = (norm_dist, spd, t_beh)
        return norm_dist, spd, t_beh
    except Exception as e:
        print(f"[IntA Analysis] Note: Could not load PeriStim kinematics for BR_{br_num:03d}: {e}")
        return None, None, None


def load_precomputed_kinematic_landmarks(
    target_brs: Optional[List[int]] = None,
    is_control: bool = False,
    out_base: Optional[Path] = None,
    sess_dir: Optional[Path] = None,
    region_label: str = "IntA",
    verbose: bool = True,
) -> Optional[Dict[str, Dict[str, float]]]:
    """
    Search for reach_endpoints_and_landmarks_summary.csv generated upstream by plot_3d_kinematics.py.
    If found, extracts verified 3D physical touchscreen endpoints and kinematic milestones
    (peak acceleration, peak speed, peak deceleration, reach endpoint / touch duration)
    specifically for the evaluated condition and targets.
    """
    search_dirs = []
    if out_base is not None:
        search_dirs.extend([
            out_base / "figures" / "3d_kinematics",
            out_base / "3d_kinematics",
            out_base / "tables",
            out_base,
        ])
    if sess_dir is not None:
        search_dirs.extend([
            sess_dir / "results" / "figures" / "3d_kinematics",
            sess_dir / "results" / "tables",
            sess_dir / "results",
        ])
    search_dirs.extend([
        Path.cwd() / "results" / "figures" / "3d_kinematics",
        Path.cwd() / "results" / "tables",
        Path.cwd() / "results",
    ])

    found_csv: Optional[Path] = None
    for d in search_dirs:
        cand = Path(d) / "reach_endpoints_and_landmarks_summary.csv"
        if cand.exists() and cand.stat().st_size > 0:
            found_csv = cand
            break

    if found_csv is None:
        return None

    try:
        df = pd.read_csv(found_csv)
        if df.empty or "target" not in df.columns:
            return None

        # Filter strictly by condition (never fall back to unrelated conditions in stale CSVs)
        matched_df = pd.DataFrame()
        if target_brs and "br_idx" in df.columns:
            br_vals = pd.to_numeric(df["br_idx"], errors="coerce")
            matched_df = df[br_vals.isin([int(b) for b in target_brs])]
        elif is_control and "is_control" in df.columns:
            ctrl_mask = df["is_control"].astype(bool)
            if "cond_str" in df.columns:
                ctrl_mask = ctrl_mask | df["cond_str"].astype(str).str.contains("Control", case=False)
            matched_df = df[ctrl_mask]

        if matched_df.empty:
            return None

        landmarks_by_tgt: Dict[str, Dict[str, float]] = {}
        for tgt in ["A", "B"]:
            tgt_rows = matched_df[matched_df["target"].astype(str).str.upper() == tgt]
            if not tgt_rows.empty:
                lm_entry = {
                    "median_t_peak_accel": float(tgt_rows["median_t_peak_accel_ms"].median()),
                    "median_t_peak_speed": float(tgt_rows["median_t_peak_speed_ms"].median()),
                    "median_t_peak_decel": float(tgt_rows["median_t_peak_decel_ms"].median()),
                    "median_t_endpoint": float(tgt_rows["median_t_endpoint_ms"].median()),
                }
                if "median_t_reach_start_ms" in tgt_rows.columns and tgt_rows["median_t_reach_start_ms"].notna().any():
                    lm_entry["median_t_reach_start"] = float(tgt_rows["median_t_reach_start_ms"].median())
                landmarks_by_tgt[tgt] = lm_entry

        if landmarks_by_tgt:
            if verbose:
                print(f"[{region_label} Analysis] Loaded verified 3D kinematic milestones from {found_csv.name} (Prerequisite from plot_3d_kinematics.py)")
            return landmarks_by_tgt

    except Exception as e:
        print(f"[{region_label} Analysis] Warning: Could not parse {found_csv.name}: {e}")

    return None


def compute_trial_kinematic_landmarks(
    s_tr: np.ndarray,
    d_tr: np.ndarray,
    t_beh_ref: np.ndarray,
    y_tr: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, float, float]:
    """
    Compute key kinematic milestone latencies (ms) relative to IR crossing (t = 0 ms):
      0. Reach Start / Onset: forward movement onset prior to peak speed.
      1. Peak Acceleration: maximum acceleration (dv/dt) in [-120, t_peak_speed] ms.
      2. Peak Speed: maximum speed in [0, 450] ms.
      3. Peak Deceleration: maximum deceleration (-dv/dt) in [t_peak_speed, t_endpoint + 60] ms.
      4. Endpoint / Touch: peak forward-Y (or normalized distance) excursion in [100, 600] ms.
    """
    has_s = bool(s_tr is not None and np.any(np.isfinite(s_tr)))
    has_d = bool(d_tr is not None and np.any(np.isfinite(d_tr)))
    has_y = bool(y_tr is not None and np.any(np.isfinite(y_tr)))
    if not (has_s or has_d or has_y):
        return np.nan, np.nan, np.nan, np.nan, np.nan

    dt_s = float(np.nanmedian(np.diff(t_beh_ref))) / 1000.0 if len(t_beh_ref) > 1 else 0.010
    s_clean = np.nan_to_num(s_tr, nan=0.0) if has_s else np.zeros_like(t_beh_ref, dtype=float)
    acc_tr = np.gradient(s_clean, dt_s)

    # 1. Peak Speed
    spd_m = (t_beh_ref >= 0.0) & (t_beh_ref <= 450.0) & np.isfinite(s_tr)
    if has_s and np.any(spd_m):
        t_pk_spd = float(t_beh_ref[spd_m][np.nanargmax(s_tr[spd_m])])
        pk_spd_val = float(np.nanmax(s_tr[spd_m]))
    else:
        t_pk_spd = 120.0
        pk_spd_val = float(np.nanmax(s_tr)) if has_s else 0.0

    # 0. Reach Start (physical onset before peak speed; falls back to REACH_START_MS)
    t_reach_start = float(REACH_START_MS)
    pre_m = (t_beh_ref >= -350.0) & (t_beh_ref <= t_pk_spd)
    if has_s and np.any(pre_m) and pk_spd_val > 10.0:
        idx_pre = np.flatnonzero(pre_m)
        spd_thr = max(15.0, 0.12 * pk_spd_val)
        below = idx_pre[s_clean[idx_pre] <= spd_thr]
        if below.size > 0:
            t_reach_start = float(np.clip(t_beh_ref[below[-1]], -320.0, min(-40.0, t_pk_spd - 30.0)))
    elif has_d and np.any(pre_m):
        idx_pre = np.flatnonzero(pre_m & np.isfinite(d_tr))
        below = idx_pre[d_tr[idx_pre] <= 0.08]
        if below.size > 0:
            t_reach_start = float(np.clip(t_beh_ref[below[-1]], -320.0, min(-40.0, t_pk_spd - 30.0)))

    # 2. Peak Acceleration (forward reach onset before peak speed)
    acc_m = (t_beh_ref >= -120.0) & (t_beh_ref <= t_pk_spd) & np.isfinite(acc_tr)
    if has_s and np.any(acc_m):
        t_pk_acc = float(t_beh_ref[acc_m][np.nanargmax(acc_tr[acc_m])])
    else:
        t_pk_acc = max(0.0, t_pk_spd * 0.45)

    # 3. Touch Endpoint: prefer physical 3D Forward-Y peak in [100, 600] ms (matching plot_3d_kinematics.py)
    arr_y_m = (t_beh_ref >= 100.0) & (t_beh_ref <= 600.0) & (np.isfinite(y_tr) if has_y else False)
    arr_d_m = (t_beh_ref >= 100.0) & (t_beh_ref <= 500.0) & (np.isfinite(d_tr) if has_d else False)
    if has_y and np.any(arr_y_m):
        t_end = float(t_beh_ref[arr_y_m][np.nanargmax(y_tr[arr_y_m])])
    elif has_d and np.any(arr_d_m):
        t_end = float(t_beh_ref[arr_d_m][np.nanargmax(d_tr[arr_d_m])])
    else:
        t_end = max(350.0, t_pk_spd + 180.0)

    # 4. Peak Deceleration (slowing down between peak speed and touch endpoint)
    dec_m = (t_beh_ref >= t_pk_spd) & (t_beh_ref <= min(600.0, t_end + 60.0)) & np.isfinite(acc_tr)
    if has_s and np.any(dec_m):
        t_pk_dec = float(t_beh_ref[dec_m][np.nanargmin(acc_tr[dec_m])])
    else:
        t_pk_dec = t_pk_spd + (t_end - t_pk_spd) * 0.55

    return t_reach_start, t_pk_acc, t_pk_spd, t_pk_dec, t_end


def resolve_session_dir(session: str, peri_root: Optional[Path] = None) -> Optional[Path]:
    """
    Robustly locate the root session directory (e.g. '20260116_NRR_RW012').
    """
    if peri_root:
        p = Path(peri_root)
        for parent in [
            p.parents[2] if len(p.parents) > 2 else None,
            p.parents[1] if len(p.parents) > 1 else None,
            p.parent,
        ]:
            if parent is not None and parent.exists():
                if (parent / "Video").exists() or (parent / "results").exists() or (parent / "Metadata").exists() or (parent / "metadata").exists():
                    return parent

    if SESSION_LOC and session and session in str(SESSION_LOC) and Path(SESSION_LOC).exists():
        return Path(SESSION_LOC)

    roots_to_check: List[Path] = []
    if PARAMS and hasattr(PARAMS, "data_root"):
        roots_to_check.append(Path(PARAMS.data_root))
    roots_to_check.extend([
        Path(r"Y:\Current Project Databases - NHP\2025 Cerebellum prosthesis"),
        Path(r"\\cullenstor.win.ad.jhu.edu\data\Current Project Databases - NHP\2025 Cerebellum prosthesis"),
    ])

    for root in roots_to_check:
        if root.exists():
            for m in ["Nike", "Ada", "Bert"]:
                mdir = root / m
                if mdir.exists():
                    matches = [d for d in mdir.glob(f"*{session}*") if d.is_dir() and not d.name.startswith(".")]
                    if matches:
                        return matches[0]
    return None


def load_real_reaching_dataset(
    peri_dir: Optional[Path] = None,
    process_only: Optional[List[int]] = None,
    condition_filter: Optional[str] = None,
    all_controls: bool = False,
    session: Optional[str] = None,
    sess_dir: Optional[Path] = None,
    region_label: str = "IntA",
    verbose: bool = True,
) -> Optional[IntAReachingDataset]:
    """
    Load reaching data aligned to IR beam crossing (t = 0 ms).
    Searches both PeriStim_sorted and PeriStim, grouping by Blackrock Condition.
    """
    import pickle

    if session is None:
        session = os.environ.get("RCP_SESSION") or (PARAMS.session if PARAMS and hasattr(PARAMS, "session") else None)

    if sess_dir is None and session:
        sess_dir = resolve_session_dir(session, peri_root=peri_dir)

    out_base = (sess_dir / "results") if sess_dir else (OUT_BASE if OUT_BASE is not None else (REPO_ROOT / "results"))
    if peri_dir is None:
        cond_tag = f"cond_{'_'.join(str(c) for c in sorted(process_only))}" if (process_only and len(process_only) > 0) else "all"
        spk_sort_root = sess_dir / "results" / "checkpoints" / "spikesorting" if sess_dir else None
        if spk_sort_root and cond_tag != "all" and (spk_sort_root / f"PeriStim_sorted_{cond_tag}").exists():
            peri_dir = spk_sort_root / f"PeriStim_sorted_{cond_tag}"
        elif spk_sort_root and (spk_sort_root / "PeriStim_sorted").exists():
            peri_dir = spk_sort_root / "PeriStim_sorted"
        elif sess_dir and (sess_dir / "results" / "checkpoints" / "PeriStim").exists():
            peri_dir = sess_dir / "results" / "checkpoints" / "PeriStim"
        elif PERI_ROOT is not None and Path(PERI_ROOT).exists():
            peri_dir = Path(PERI_ROOT)
        else:
            peri_dir = out_base / "checkpoints" / "PeriStim"

    peri_sorted_root = peri_dir

    # 1. Parse Metadata CSV to map Blackrock files (BR_File) to condition parameters
    meta_by_br: Dict[int, Dict[str, Any]] = {}
    if sess_dir is None:
        sess_dir = SESSION_LOC if SESSION_LOC is not None else (peri_dir.parents[2] if len(peri_dir.parents) >= 3 else None)

    meta_csv = None
    if METADATA_CSV and Path(METADATA_CSV).exists():
        meta_csv = Path(METADATA_CSV)
    elif sess_dir and (sess_dir / "Metadata").exists():
        cands = [f for f in (sess_dir / "Metadata").glob("*metadata*.csv") if not f.name.startswith("._")]
        if cands:
            meta_csv = cands[0]
    elif sess_dir and (sess_dir / "metadata").exists():
        cands = [f for f in (sess_dir / "metadata").glob("*metadata*.csv") if not f.name.startswith("._")]
        if cands:
            meta_csv = cands[0]

    if meta_csv and meta_csv.exists():
        try:
            mdf = pd.read_csv(meta_csv, encoding="latin1")
            for _, r in mdf.iterrows():
                b_val = r.get("BR_File", r.get("br_idx", r.get("Condition")))
                if pd.notna(b_val):
                    try:
                        meta_by_br[int(b_val)] = r.to_dict()
                    except Exception:
                        pass
        except Exception as e:
            print(f"[IntA Analysis] Note: Could not parse metadata CSV: {e}")

    # 2. Determine target Blackrock condition(s)
    target_brs: Optional[List[int]] = None
    if process_only and len(process_only) > 0 and not all_controls:
        target_brs = [int(x) for x in process_only]
    elif condition_filter and condition_filter.isdigit():
        target_brs = [int(condition_filter)]

    # 3. Discover Candidate Checkpoint Files
    # Candidate search roots
    scan_roots = []
    if target_brs:
        # User specified particular BR conditions: scan both stim and control
        if peri_sorted_root.exists():
            scan_roots.extend([peri_sorted_root / "stim_reaches", peri_sorted_root / "control_reaches"])
        if peri_dir.exists():
            scan_roots.extend([peri_dir / "stim_reaches", peri_dir / "control_reaches"])
    else:
        # Default: load control reaches (baseline reach-only)
        if (peri_sorted_root / "control_reaches").exists():
            scan_roots.append(peri_sorted_root / "control_reaches")
        if (peri_dir / "control_reaches").exists():
            scan_roots.append(peri_dir / "control_reaches")

    discovered_files: List[Path] = []
    for s_root in scan_roots:
        if not s_root.exists():
            continue
        for f in sorted(list(s_root.rglob("*.npz"))):
            if f.name.startswith("._") or f in discovered_files:
                continue

            # Extract BR index from filename
            m = re.search(r"BR_(\d+)", f.name, re.IGNORECASE)
            b_num = int(m.group(1)) if m else -1

            if target_brs:
                if b_num in target_brs:
                    discovered_files.append(f)
            else:
                # Default control search: verify it's baseline
                is_ctrl = ("control" in str(f).lower() or
                           meta_by_br.get(b_num, {}).get("Notes", "").lower() in ("baseline", "control"))
                if is_ctrl:
                    discovered_files.append(f)

    if not discovered_files:
        print(f"[{region_label} Analysis] No candidate reach files found in {scan_roots} for target conditions: {target_brs}")
        return None

    # Prefer PeriStim_sorted files if available
    sorted_files = [f for f in discovered_files if "PeriStim_sorted" in str(f)]
    use_presegmented = (len(sorted_files) > 0)
    files_to_load = sorted_files if use_presegmented else discovered_files

    if verbose:
        print(f"[{region_label} Analysis] Selected {len(files_to_load)} files for condition evaluation "
              f"({'PeriStim_sorted true units' if use_presegmented else 'PeriStim checkpoints'}).")

    # 4. Construct Descriptive Condition Label & Stimulation Parameters
    def _get_meta(m_dict: Dict[str, Any], *keys: str) -> Any:
        if not m_dict:
            return None
        for k in keys:
            if k in m_dict and pd.notna(m_dict[k]) and str(m_dict[k]).strip() != "":
                return m_dict[k]
        low_map = {str(k).lower().strip(): v for k, v in m_dict.items()}
        for k in keys:
            lk = k.lower().strip()
            if lk in low_map and pd.notna(low_map[lk]) and str(low_map[lk]).strip() != "":
                return low_map[lk]
        return None

    found_brs = sorted(list(set([
        int(re.search(r"BR_(\d+)", f.name, re.IGNORECASE).group(1))
        for f in files_to_load if re.search(r"BR_(\d+)", f.name, re.IGNORECASE)
    ])))

    is_stim = any("stim_reaches" in str(f) for f in files_to_load)
    stim_dur_ms = 0.0

    if len(found_brs) == 1:
        b_idx = found_brs[0]
        meta = meta_by_br.get(b_idx, {})
        notes = str(_get_meta(meta, "Notes", "notes") or "").strip()
        freq = _get_meta(meta, "Stim_Frequency_Hz", "Frequency", "stim_freq_hz", "stim_freq")
        pulses = _get_meta(meta, "Pulses", "stim_pulse_count", "pulse_count", "num_pulses")
        dur = _get_meta(meta, "Stim_Duration_ms", "Duration", "stim_dur_nominal_ms", "stim_dur_ms", "duration_ms")

        # Parse stim duration
        if dur is not None and str(dur).lower().strip() not in ("cont", "continuous"):
            try:
                if float(dur) > 0:
                    stim_dur_ms = float(dur)
            except Exception:
                pass
        if stim_dur_ms <= 0.0 and pulses is not None and freq is not None:
            try:
                if float(freq) > 0 and float(pulses) > 0:
                    stim_dur_ms = float(pulses) * 1000.0 / float(freq)
            except Exception:
                pass

        if notes.lower() in ("baseline", "control") or (not freq and not pulses and not is_stim and stim_dur_ms <= 0):
            cond_label = f"Control Baseline Reaches [BR {b_idx:03d}] (Reach-Only, No Stimulation)"
            cond_type = "control_reach"
            stim_dur_ms = 0.0
        else:
            p_val = pulses
            if p_val is None and freq is not None and stim_dur_ms > 0:
                try:
                    p_val = int(round(float(freq) * stim_dur_ms / 1000.0))
                except Exception:
                    pass
            p_str = f"{int(p_val)} pulses" if p_val is not None else ""
            d_str = f"{float(dur):.1f} ms" if (dur is not None and str(dur).lower().strip() not in ("cont", "continuous")) else (f"{stim_dur_ms:.1f} ms" if stim_dur_ms > 0 else "")
            f_str = f"{float(freq):.0f} Hz" if freq is not None else ""
            specs = ", ".join([s for s in [f_str, p_str, d_str] if s])
            cond_label = f"Stimulation {specs} [BR {b_idx:03d}]"
            cond_type = "stim_reach"
    else:
        if is_stim:
            cond_label = f"Stimulation Reaches"
            cond_type = "stim_reach"
        else:
            br_str_list = ", ".join([f"BR_{b:03d}" for b in found_brs])
            cond_label = f"Control Baseline Reaches [{br_str_list}]"
            cond_type = "control_reach"

    if verbose:
        print(f"[{region_label} Analysis] Condition: {cond_label}")

    # 5. Load manual trial removal records
    manual_remove_csv = REPO_ROOT / "config" / "manual_trial_remove.csv"
    manual_drop_dict: Dict[Tuple[str, int], set] = {}
    if manual_remove_csv.exists():
        try:
            mdf = pd.read_csv(manual_remove_csv)
            for _, r in mdf.iterrows():
                s_fn = str(r["intan_filename"]).strip()
                br_idx_val = int(r["br_idx"]) if pd.notna(r["br_idx"]) else -1
                drop_str = str(r["trials_to_drop"]) if pd.notna(r["trials_to_drop"]) else ""
                drop_list = [int(x.strip()) for x in drop_str.replace(";", ",").split(",") if x.strip().isdigit()]
                manual_drop_dict[(s_fn, br_idx_val)] = set(drop_list)
        except Exception as e:
            print(f"[IntA Analysis] Note: Could not parse manual_trial_remove.csv: {e}")

    # 6. Load spike sorting alignment if using raw PeriStim
    sort_curated_dir = None
    session_index_file = None
    shifts_df = None

    if not use_presegmented:
        candidate_sort_dirs = [
            out_base / "checkpoints" / "spikesorting" / "NPRW_concat_blanking" / "analyzer_manual",
            out_base / "checkpoints" / "spikesorting" / "NPRW_concat_blanking" / "sorting_curated",
            out_base / "checkpoints" / "spikesorting" / "NPRW_concat_blanking" / "analyzer_SLAy",
        ]
        for cdir in candidate_sort_dirs:
            if cdir.exists() and (cdir.parent / "session_index.pkl").exists():
                sort_curated_dir = cdir
                session_index_file = cdir.parent / "session_index.pkl"
                break

        shifts_csv_file = sess_dir / "Metadata" / "br_to_intan_shifts.csv" if sess_dir else None
        if shifts_csv_file and shifts_csv_file.exists():
            try:
                shifts_df = pd.read_csv(shifts_csv_file)
            except Exception:
                pass

    sorting_obj = None
    sess_names = []
    session_boundaries = []
    if si is not None and sort_curated_dir and session_index_file and shifts_df is not None:
        try:
            if "analyzer" in sort_curated_dir.name.lower():
                analyzer_obj = si.load_sorting_analyzer(sort_curated_dir)
                sorting_obj = analyzer_obj.sorting
            else:
                sorting_obj = si.load(sort_curated_dir)
            with open(session_index_file, "rb") as f:
                idx_info = pickle.load(f)
            sess_names = list(idx_info.get("sess_names", []))
            session_boundaries = list(idx_info.get("session_boundaries", []))
            print(f"[IntA Analysis] Loaded Kilosort4 sorting: {len(sorting_obj.unit_ids)} units.")
        except Exception:
            sorting_obj = None

    # 7. Iterate through files and extract aligned trials
    all_speeds: List[np.ndarray] = []
    all_dists: List[np.ndarray] = []
    all_xyz: List[np.ndarray] = []
    has_any_xyz = False
    all_labels: List[str] = []
    all_t_reach_start: List[float] = []
    all_t_peak_accel: List[float] = []
    all_t_peak_speed: List[float] = []
    all_t_peak_decel: List[float] = []
    all_t_endpoint: List[float] = []
    all_trial_keys: List[Tuple[int, str, float, int]] = []
    _key_counts: Dict[Tuple[int, str, float], int] = {}
    unit_spikes_merged: Dict[int, List[np.ndarray]] = {}
    unit_ids_list: List[int] = []

    def _register_trial_key(br_i: int, tgt_s: str, ev_ms_v: float) -> Tuple[int, str, float, int]:
        base_k = (int(br_i), str(tgt_s).upper(), round(float(ev_ms_v), 2))
        occ = _key_counts.get(base_k, 0)
        _key_counts[base_k] = occ + 1
        return (*base_k, occ)
    t_beh_ref: Optional[np.ndarray] = None
    sess_name_ref = ""

    WIN_EXTRACT_MIN = -800.0
    WIN_EXTRACT_MAX =  800.0

    for f in files_to_load:
        try:
            data = np.load(f, allow_pickle=True)
            sess_name = str(data.get("sess", data.get("session_name", f.stem)))
            if not sess_name_ref:
                sess_name_ref = sess_name

            t_beh = np.asarray(data["beh_rel_t"], float) if "beh_rel_t" in data else np.arange(-800, 801, 10, float)
            if t_beh_ref is None:
                t_beh_ref = t_beh

            m_br = re.search(r"BR_(\d+)", f.stem, re.IGNORECASE)
            br_num = int(m_br.group(1)) if m_br else -1

            # Load ground-truth middle finger kinematics (3D tangential speed if available, fallback 2D)
            cond_dist, cond_spd, cond_t = load_condition_kinematics(out_base, sess_name, br_num, cand_file=f)
            cond_xyz = _KINEMATICS_XYZ_CACHE.get(
                (str(sess_name), int(br_num), str(f)),
                _KINEMATICS_XYZ_CACHE.get((str(sess_name), int(br_num), "")),
            )
            if cond_t is not None and t_beh_ref is None:
                t_beh_ref = cond_t

            # A. PRE-SEGMENTED SORTED FILES (PeriStim_sorted)
            if use_presegmented and "trial_spikes" in data:
                uids = np.asarray(data["unit_ids"], int)
                if not unit_ids_list:
                    unit_ids_list = list(uids)
                    for u in unit_ids_list:
                        unit_spikes_merged[u] = []

                spk_mat = data["trial_spikes"]  # shape: (n_trials, n_units)
                n_tr_file = spk_mat.shape[0]
                target_str = str(data.get("target", "A")).upper().replace("TARGET_", "")
                tr_idx_file = data.get("trial_indices", np.arange(n_tr_file))

                # Use ground-truth middle finger kinematics from 3D DLC / PeriStim
                if cond_dist is not None and cond_spd is not None:
                    if len(cond_dist) == n_tr_file:
                        norm_pos_file = cond_dist
                        spd_file = cond_spd
                    elif len(cond_dist) > np.max(tr_idx_file):
                        norm_pos_file = cond_dist[tr_idx_file]
                        spd_file = cond_spd[tr_idx_file]
                    else:
                        norm_pos_file = cond_dist[:n_tr_file]
                        spd_file = cond_spd[:n_tr_file]
                    if cond_t is not None:
                        t_beh_ref = cond_t
                elif "norm_pos" in data and len(data["norm_pos"]) == n_tr_file:
                    norm_pos_file = data["norm_pos"]
                    spd_file = data["speed"] if "speed" in data else np.zeros((n_tr_file, len(t_beh_ref)))
                else:
                    norm_pos_file = np.zeros((n_tr_file, len(t_beh_ref)))
                    spd_file = np.zeros((n_tr_file, len(t_beh_ref)))

                if cond_xyz is not None:
                    if len(cond_xyz) == n_tr_file:
                        xyz_file = cond_xyz
                    elif len(cond_xyz) > np.max(tr_idx_file):
                        xyz_file = cond_xyz[tr_idx_file]
                    else:
                        xyz_file = cond_xyz[:n_tr_file]
                    has_any_xyz = True
                else:
                    xyz_file = np.full((n_tr_file, len(t_beh_ref), 3), np.nan, dtype=float)

                ev_ms_file = np.asarray(data["event_ms"], float) if "event_ms" in data else np.arange(n_tr_file, dtype=float)
                for tr_i in range(n_tr_file):
                    all_labels.append(target_str)
                    all_speeds.append(spd_file[tr_i:tr_i+1])
                    all_dists.append(norm_pos_file[tr_i:tr_i+1])
                    all_xyz.append(xyz_file[tr_i:tr_i+1])
                    ev_val = float(ev_ms_file[tr_i]) if tr_i < len(ev_ms_file) else float(tr_i)
                    all_trial_keys.append(_register_trial_key(br_num, target_str, ev_val))

                    # Landmark calculations per trial
                    s_tr = spd_file[tr_i]
                    d_tr = norm_pos_file[tr_i]
                    y_tr = xyz_file[tr_i, :, 1] if xyz_file is not None else None
                    t_start, t_acc, t_spd, t_dec, t_end = compute_trial_kinematic_landmarks(s_tr, d_tr, t_beh_ref, y_tr=y_tr)
                    all_t_reach_start.append(t_start)
                    all_t_peak_accel.append(t_acc)
                    all_t_peak_speed.append(t_spd)
                    all_t_peak_decel.append(t_dec)
                    all_t_endpoint.append(t_end)

                    for u_idx, uid in enumerate(unit_ids_list):
                        spk_pts = spk_mat[tr_i, u_idx]
                        unit_spikes_merged[uid].append(np.asarray(spk_pts, float) if spk_pts is not None else np.zeros(0))

                continue

            # B. STANDARD PERISTIM FILES
            event_ms = np.asarray(data["event_ms"], float) if "event_ms" in data else np.zeros(0, float)
            vel_segs = data.get("beh_cam1_vel_segs", data.get("beh_cam0_vel_segs"))
            pos_segs = data.get("beh_cam1_segs", data.get("beh_cam0_segs"))
            names = [str(x) for x in data.get("beh_cam1_names", data.get("beh_cam0_names", []))]

            if event_ms.size == 0:
                continue
            n_tr = len(event_ms)

            # Filter out manual trial drops
            drops_for_file = set()
            for (m_sfn, m_b), drop_set in manual_drop_dict.items():
                if (m_sfn in f.stem or m_sfn == sess_name) and (m_b == br_num or m_b == -1):
                    drops_for_file.update(drop_set)

            valid_trial_indices = [i for i in range(n_tr) if i not in drops_for_file]
            if not valid_trial_indices:
                continue

            # Use ground-truth middle finger kinematics from 3D DLC / Camera 1
            if cond_dist is not None and cond_spd is not None and len(cond_dist) >= n_tr:
                dst_arr = cond_dist[valid_trial_indices]
                spd_arr = cond_spd[valid_trial_indices]
                if cond_t is not None:
                    t_beh_ref = cond_t
            elif cond_dist is not None and cond_spd is not None and len(cond_dist) == len(valid_trial_indices):
                dst_arr = cond_dist
                spd_arr = cond_spd
                if cond_t is not None:
                    t_beh_ref = cond_t
            else:
                idx_x, idx_y = find_keypoint_indices(names, "middle")
                if idx_x is None and len(names) >= 2:
                    idx_x, idx_y = 0, 1
                if vel_segs is not None and vel_segs.ndim == 3 and idx_x is not None and idx_y is not None:
                    vx = vel_segs[:, idx_x, :]
                    vy = vel_segs[:, idx_y, :]
                    spd_arr = np.sqrt(vx**2 + vy**2)[valid_trial_indices]
                else:
                    spd_arr = np.zeros((len(valid_trial_indices), len(t_beh)))
                dst_arr = np.zeros((len(valid_trial_indices), len(t_beh)))

            if cond_xyz is not None and len(cond_xyz) >= n_tr:
                xyz_arr_b = cond_xyz[valid_trial_indices]
                has_any_xyz = True
            elif cond_xyz is not None and len(cond_xyz) == len(valid_trial_indices):
                xyz_arr_b = cond_xyz
                has_any_xyz = True
            else:
                xyz_arr_b = np.full((len(valid_trial_indices), len(t_beh_ref), 3), np.nan, dtype=float)

            # Compute landmark times per valid trial
            for tr_local in range(len(spd_arr)):
                s_tr = spd_arr[tr_local]
                d_tr = dst_arr[tr_local]
                y_tr = xyz_arr_b[tr_local, :, 1] if xyz_arr_b is not None else None
                t_start, t_acc, t_spd, t_dec, t_end = compute_trial_kinematic_landmarks(s_tr, d_tr, t_beh_ref, y_tr=y_tr)
                all_t_reach_start.append(t_start)
                all_t_peak_accel.append(t_acc)
                all_t_peak_speed.append(t_spd)
                all_t_peak_decel.append(t_dec)
                all_t_endpoint.append(t_end)

            # Target labels
            if "trial_labels" in data and len(data["trial_labels"]) == n_tr:
                lbls = [str(data["trial_labels"][i]).upper() for i in valid_trial_indices]
            else:
                target_str = "A" if "target_a" in str(f).lower() else ("B" if "target_b" in str(f).lower() else "A")
                lbls = [target_str] * len(valid_trial_indices)

            for tr_local, tr_orig in enumerate(valid_trial_indices):
                ev_val = float(event_ms[tr_orig]) if tr_orig < len(event_ms) else float(tr_local)
                all_trial_keys.append(_register_trial_key(br_num, lbls[tr_local], ev_val))

            all_speeds.append(spd_arr)
            all_dists.append(dst_arr)
            all_xyz.append(xyz_arr_b)
            all_labels.extend(lbls)

            # Slicing spikes from sorting or MUA
            # Match session boundary for sorted spikes
            matched_row = shifts_df[shifts_df["br_idx"] == br_num] if shifts_df is not None and "br_idx" in shifts_df else []
            shift_samp = matched_row["shift_sample"].values[0] if len(matched_row) > 0 else 0.0

            matched_sname = None
            if sorting_obj is not None:
                for sn in sess_names:
                    if sn in f.stem:
                        matched_sname = sn
                        break

            if sorting_obj is not None and matched_sname and matched_sname in sess_names:
                s_idx = sess_names.index(matched_sname)
                t0, t1 = session_boundaries[s_idx], session_boundaries[s_idx + 1]
                fs_sort = float(sorting_obj.get_sampling_frequency())

                if not unit_ids_list:
                    unit_ids_list = [int(u) for u in sorting_obj.unit_ids]
                    for u in unit_ids_list:
                        unit_spikes_merged[u] = []

                for uid in unit_ids_list:
                    st = sorting_obj.get_unit_spike_train(uid)
                    st_sess = st[(st >= t0) & (st < t1)] - t0
                    if len(st_sess) > 0 and rcp is not None:
                        st_br_ms = rcp.intan_samples_to_br_ms(st_sess, shift_samp, fs_intan=fs_sort, ppm_correction=-13.951)
                    else:
                        st_br_ms = np.zeros(0, float)

                    for tr_orig in valid_trial_indices:
                        if tr_orig < len(event_ms):
                            ev = event_ms[tr_orig]
                            in_win = (st_br_ms >= ev + WIN_EXTRACT_MIN) & (st_br_ms <= ev + WIN_EXTRACT_MAX)
                            unit_spikes_merged[uid].append(st_br_ms[in_win] - ev)
                        else:
                            unit_spikes_merged[uid].append(np.zeros(0, float))

            elif "NPRW_peak_ms_dedup" in data:
                # Fallback to matched filter channel threshold crossings
                peaks_dict = data["NPRW_peak_ms_dedup"].item() if hasattr(data["NPRW_peak_ms_dedup"], "item") else data["NPRW_peak_ms_dedup"]
                if not unit_ids_list:
                    unit_ids_list = [int(k) for k in sorted(peaks_dict.keys(), key=lambda x: int(x))]
                    for u in unit_ids_list:
                        unit_spikes_merged[u] = []

                for uid in unit_ids_list:
                    all_spk = np.asarray(peaks_dict.get(uid, peaks_dict.get(str(uid), [])), float).ravel()
                    for tr_orig in valid_trial_indices:
                        if tr_orig < len(event_ms):
                            ev = event_ms[tr_orig]
                            in_win = (all_spk >= ev + WIN_EXTRACT_MIN) & (all_spk <= ev + WIN_EXTRACT_MAX)
                            unit_spikes_merged[uid].append(all_spk[in_win] - ev)
                        else:
                            unit_spikes_merged[uid].append(np.zeros(0, float))

        except Exception as e:
            print(f"[IntA Analysis] Warn: Error reading {f.name}: {e}")
            continue

    if not all_speeds or t_beh_ref is None or len(all_labels) == 0:
        print("[IntA Analysis] No valid trial segments extracted.")
        return None

    # Merge arrays
    merged_speeds = np.vstack(all_speeds)
    merged_dists = np.vstack(all_dists)
    merged_xyz = np.concatenate(all_xyz, axis=0) if (all_xyz and has_any_xyz) else None
    merged_labels = np.array(all_labels)

    t_start_arr = np.asarray(all_t_reach_start, float)
    t_acc_arr = np.asarray(all_t_peak_accel, float)
    t_spd_arr = np.asarray(all_t_peak_speed, float)
    t_dec_arr = np.asarray(all_t_peak_decel, float)
    t_end_arr = np.asarray(all_t_endpoint, float)

    target_landmarks: Dict[str, Dict[str, float]] = {}
    for tgt in ["A", "B"]:
        m_tgt = (merged_labels == tgt)
        if np.any(m_tgt):
            end_sub = t_end_arr[m_tgt]
            fin_end = np.isfinite(end_sub)
            clean_m = m_tgt.copy()
            if np.sum(fin_end) >= 3:
                init_med = float(np.nanmedian(end_sub[fin_end]))
                inliers = np.isfinite(t_end_arr) & (np.abs(t_end_arr - init_med) <= 150.0)
                if np.any(m_tgt & inliers):
                    clean_m = m_tgt & inliers
            rs_vals = t_start_arr[clean_m]
            ac_vals = t_acc_arr[clean_m]
            sp_vals = t_spd_arr[clean_m]
            dc_vals = t_dec_arr[clean_m]
            en_vals = t_end_arr[clean_m]
            target_landmarks[tgt] = {
                "median_t_reach_start": float(np.nanmedian(rs_vals)) if np.any(np.isfinite(rs_vals)) else float(REACH_START_MS),
                "median_t_peak_accel": float(np.nanmedian(ac_vals)) if np.any(np.isfinite(ac_vals)) else 60.0,
                "median_t_peak_speed": float(np.nanmedian(sp_vals)) if np.any(np.isfinite(sp_vals)) else 120.0,
                "median_t_peak_decel": float(np.nanmedian(dc_vals)) if np.any(np.isfinite(dc_vals)) else 220.0,
                "median_t_endpoint": float(np.nanmedian(en_vals)) if np.any(np.isfinite(en_vals)) else 350.0,
            }

    # Load upstream verified 3D milestones from plot_3d_kinematics ONLY if exact condition matches
    pre_landmarks = load_precomputed_kinematic_landmarks(
        target_brs=found_brs,
        is_control=(cond_type == "control_reach" or not is_stim),
        out_base=out_base,
        sess_dir=sess_dir,
        region_label=region_label,
        verbose=verbose,
    )
    if pre_landmarks:
        for tgt, lm in pre_landmarks.items():
            if tgt in target_landmarks or np.any(merged_labels == tgt):
                if "median_t_reach_start" not in lm and tgt in target_landmarks:
                    lm["median_t_reach_start"] = target_landmarks[tgt]["median_t_reach_start"]
                target_landmarks[tgt] = lm
                if verbose:
                    print(f"[{region_label} Analysis]   -> Applied verified 3D milestone for Target {tgt}: "
                          f"Reach Endpoint = {lm['median_t_endpoint']:.1f} ms | Peak Speed = {lm['median_t_peak_speed']:.1f} ms")

    # Global median fallbacks (average across available target landmarks if present)
    if target_landmarks:
        glob_start = float(np.mean([tl.get("median_t_reach_start", REACH_START_MS) for tl in target_landmarks.values()]))
        glob_acc = float(np.mean([tl["median_t_peak_accel"] for tl in target_landmarks.values()]))
        glob_spd = float(np.mean([tl["median_t_peak_speed"] for tl in target_landmarks.values()]))
        glob_dec = float(np.mean([tl["median_t_peak_decel"] for tl in target_landmarks.values()]))
        glob_end = float(np.mean([tl["median_t_endpoint"] for tl in target_landmarks.values()]))
    else:
        glob_start = float(np.nanmedian(t_start_arr)) if np.any(np.isfinite(t_start_arr)) else float(REACH_START_MS)
        glob_acc = float(np.nanmedian(t_acc_arr)) if np.any(np.isfinite(t_acc_arr)) else 60.0
        glob_spd = float(np.nanmedian(t_spd_arr)) if np.any(np.isfinite(t_spd_arr)) else 120.0
        glob_dec = float(np.nanmedian(t_dec_arr)) if np.any(np.isfinite(t_dec_arr)) else 220.0
        glob_end = float(np.nanmedian(t_end_arr)) if np.any(np.isfinite(t_end_arr)) else 350.0

    kinematics = {
        "speed": merged_speeds,
        "norm_pos": merged_dists,
        "dist": merged_dists,
        "xyz_3d": merged_xyz,
        "t_reach_start_all": t_start_arr,
        "t_peak_accel_all": t_acc_arr,
        "t_peak_speed_all": t_spd_arr,
        "t_peak_decel_all": t_dec_arr,
        "t_endpoint_all": t_end_arr,
        "target_landmarks": target_landmarks,
        "median_t_reach_start": glob_start,
        "median_t_peak_accel": glob_acc,
        "median_t_peak_speed": glob_spd,
        "median_t_peak_decel": glob_dec,
        "median_t_endpoint": glob_end,
    }

    n_A = int(np.sum(merged_labels == "A"))
    n_B = int(np.sum(merged_labels == "B"))
    if verbose:
        print(f"[{region_label} Analysis] Dataset Ready: {len(unit_ids_list)} {region_label} units across {len(merged_labels)} total reaches "
              f"(Target A: {n_A}, Target B: {n_B}) | Condition: {cond_label}")
        for tgt in ["A", "B"]:
            if tgt in target_landmarks:
                tl = target_landmarks[tgt]
                print(f"[{region_label} Analysis]   * Target {tgt} Kinematic Milestones: Peak Accel = {tl['median_t_peak_accel']:.1f} ms | "
                      f"Peak Speed = {tl['median_t_peak_speed']:.1f} ms | Peak Decel = {tl['median_t_peak_decel']:.1f} ms | "
                      f"Reach Endpoint = {tl['median_t_endpoint']:.1f} ms")
    else:
        print(f"[{region_label} Analysis] Loaded {cond_label}: {len(unit_ids_list)} {region_label} units, {len(merged_labels)} trials (A={n_A}, B={n_B})")

    is_ua_cortical = (
        str(region_label).strip().lower() != "inta"
        or any("ua_sorted_peristim" in f.name.lower() for f in files_to_load)
        or ("spikesorting_ua" in str(peri_dir).lower())
    )
    if cond_type == "stim_reach" or is_stim:
        if is_ua_cortical:
            # Utah cortical recordings use pulse-wise IPCA artifact removal rather than train-level blanking
            blank_win_ms = None
            if verbose:
                print(f"[{region_label} Analysis] Stimulation Condition: stim_dur={stim_dur_ms:.1f} ms | "
                      f"IPCA artifact-removed cortical data (no stim blanking or greyed-out window)")
        else:
            blank_win_ms = (-20.0, max(stim_dur_ms, 0.0) + 20.0)
            if verbose:
                print(f"[{region_label} Analysis] Stimulation Condition: stim_dur={stim_dur_ms:.1f} ms | "
                      f"Blanking Window = [{blank_win_ms[0]:.1f}, {blank_win_ms[1]:.1f}] ms (fully greyed out)")
    else:
        blank_win_ms = None

    return IntAReachingDataset(
        t_beh_ms=t_beh_ref,
        kinematics=kinematics,
        target_labels=merged_labels,
        unit_spikes=unit_spikes_merged,
        unit_ids=unit_ids_list,
        condition_label=cond_label,
        condition_type=cond_type,
        br_indices=found_brs,
        session_name=sess_name_ref,
        is_sorted=(sorting_obj is not None or use_presegmented),
        stim_dur_ms=stim_dur_ms,
        blank_win_ms=blank_win_ms,
        region_label=region_label,
        trial_keys=all_trial_keys,
    )


# =============================================================================
# 3. FIGURE 1: STAGGERED FORMATION & CLEAR TARGET A vs TARGET B SEPARATION
# =============================================================================
def _style_clean_axis(ax: plt.Axes) -> None:
    """Remove grids and top/right black box outlines (spines) for clean plotting."""
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _render_target_columns_4row(
    fig: plt.Figure,
    gs: gridspec.GridSpec,
    configs: List[Tuple[str, np.ndarray, np.ndarray, str, int]],
    dataset: IntAReachingDataset,
    trial_spikes: List[np.ndarray],
    med_t_peak_spd: float,
    med_t_endpoint: float,
    max_spd: float,
    max_fr: float,
    t_grid: np.ndarray,
    search_mask: np.ndarray,
    sub_t: np.ndarray,
    unit_stats: Optional[Dict[str, Any]] = None,
) -> None:
    """Helper to render 4 staggered rows (Position, Speed, Raster, PSTH) into given subplots."""
    norm_pos_all = dataset.kinematics.get("norm_pos", dataset.kinematics.get("dist"))
    spd_all = dataset.kinematics.get("speed")
    med_t_peak_accel = dataset.kinematics.get("median_t_peak_accel", 60.0)
    med_t_peak_decel = dataset.kinematics.get("median_t_peak_decel", 220.0)
    blank_win = dataset.blank_win_ms
    b0, b1 = blank_win if blank_win is not None else (None, None)

    for tgt_name, tr_group, mat_rate, col_color, col_idx in configs:
        n_tr_tgt = len(tr_group)
        is_first_col = (col_idx == 0)

        # Target-specific kinematics landmarks (NO averaging across different targets!)
        tgt_letter = "A" if "A" in tgt_name else ("B" if "B" in tgt_name else None)
        t_start_tgt = dataset.get_reach_start(tgt_letter)
        t_acc_tgt, t_spd_tgt, t_dec_tgt, t_end_tgt = dataset.get_landmarks_for_trials(tr_group, target_fallback=tgt_letter)

        # ---------------------------------------------------------------------
        # Row 1: Middle Finger Normalized Position [0–1] (Matching plot_firing_rates.py)
        # ---------------------------------------------------------------------
        ax_pos = fig.add_subplot(gs[0, col_idx])
        if norm_pos_all is not None and len(tr_group) > 0:
            pos_sub = norm_pos_all[tr_group]
            mean_p = np.nanmean(pos_sub, axis=0)
            # 95% CI or SEM band
            if rcp is not None:
                try:
                    c_mean, c_sd = rcp.mean_ci95_from_trial_traces(pos_sub)
                    sem_p = np.squeeze(c_sd)
                except Exception:
                    sem_p = np.nanstd(pos_sub, axis=0) / np.sqrt(max(len(pos_sub), 1))
            else:
                sem_p = np.nanstd(pos_sub, axis=0) / np.sqrt(max(len(pos_sub), 1))

            ax_pos.plot(dataset.t_beh_ms, mean_p, color=col_color, lw=2.4, label=f"Mean Position ({tgt_name})")
            ax_pos.fill_between(dataset.t_beh_ms, mean_p - sem_p, mean_p + sem_p, color=col_color, alpha=0.25)

        ax_pos.axvspan(t_start_tgt, t_end_tgt, color="mediumseagreen", alpha=0.08)
        ax_pos.axvline(t_start_tgt, color="gray", ls=":", lw=1.2, label=f"Reach Start ({t_start_tgt:.0f} ms)")
        is_stim_cond = (dataset.condition_type == "stim_reach" or dataset.stim_dur_ms > 0)
        ax_pos.axvline(0, color="red", ls="--", lw=1.5, label="Stim Onset (t=0)" if is_stim_cond else "IR Cross (t=0)")
        ax_pos.axvline(t_acc_tgt, color="#0072B2", ls=":", lw=1.5, label=f"Peak Accel ({t_acc_tgt:.0f} ms)")
        ax_pos.axvline(t_spd_tgt, color="#7570b3", ls=":", lw=1.6, label=f"Peak Spd ({t_spd_tgt:.0f} ms)")
        ax_pos.axvline(t_dec_tgt, color="#d95f02", ls=":", lw=1.5, label=f"Peak Decel ({t_dec_tgt:.0f} ms)")
        ax_pos.axvline(t_end_tgt, color="forestgreen", ls="-.", lw=1.5, label=f"Endpoint ({t_end_tgt:.0f} ms)")

        if blank_win is not None:
            ax_pos.axvspan(b0, b1, color="gray", alpha=0.35, zorder=5, label="Stim Blanking" if is_first_col else None)

        ax_pos.set_xlim(WIN_PLOT_MS)
        ax_pos.set_ylim(-0.1, 1.1)
        ax_pos.set_title(f"1. Middle Finger Normalized Position [0–1] | {tgt_name}", fontsize=12, fontweight="bold", pad=8)
        if is_first_col:
            ax_pos.set_ylabel("Norm. Position [0–1]", fontsize=11, fontweight="bold")
        ax_pos.legend(loc="upper left", frameon=False, fontsize=8.5)
        ax_pos.tick_params(labelbottom=False)
        _style_clean_axis(ax_pos)

        # ---------------------------------------------------------------------
        # Row 2: Middle Finger 3D Tangential Speed [cm/s]
        # ---------------------------------------------------------------------
        ax_spd = fig.add_subplot(gs[1, col_idx], sharex=ax_pos)
        if spd_all is not None and len(tr_group) > 0:
            spd_sub = spd_all[tr_group]
            mean_s = np.nanmean(spd_sub, axis=0)
            sem_s = np.nanstd(spd_sub, axis=0) / np.sqrt(max(len(spd_sub), 1))
            ax_spd.plot(dataset.t_beh_ms, mean_s, color=col_color, lw=2.4, label=f"Mean 3D Speed ({tgt_name})")
            ax_spd.fill_between(dataset.t_beh_ms, mean_s - sem_s, mean_s + sem_s, color=col_color, alpha=0.25)

        ax_spd.axvspan(t_start_tgt, t_end_tgt, color="mediumseagreen", alpha=0.08)
        ax_spd.axvline(t_start_tgt, color="gray", ls=":", lw=1.2)
        ax_spd.axvline(0, color="red", ls="--", lw=1.5)
        ax_spd.axvline(t_acc_tgt, color="#0072B2", ls=":", lw=1.5)
        ax_spd.axvline(t_spd_tgt, color="#7570b3", ls=":", lw=1.6)
        ax_spd.axvline(t_dec_tgt, color="#d95f02", ls=":", lw=1.5)
        ax_spd.axvline(t_end_tgt, color="forestgreen", ls="-.", lw=1.5)

        if blank_win is not None:
            ax_spd.axvspan(b0, b1, color="gray", alpha=0.35, zorder=5)

        ax_spd.set_xlim(WIN_PLOT_MS)
        ax_spd.set_ylim(0, max_spd)
        ax_spd.set_title(f"2. Middle Finger 3D Tangential Speed (cm/s) | {tgt_name}", fontsize=12, fontweight="bold", pad=8)
        if is_first_col:
            ax_spd.set_ylabel("3D Tangential Speed (cm/s)", fontsize=11, fontweight="bold")
        ax_spd.legend(loc="upper right", frameon=False, fontsize=8.5)
        ax_spd.tick_params(labelbottom=False)
        _style_clean_axis(ax_spd)

        # ---------------------------------------------------------------------
        # Row 3: Spike Raster (NO EMPTY TRIALS, 1 to N_valid)
        # ---------------------------------------------------------------------
        ax_rast = fig.add_subplot(gs[2, col_idx], sharex=ax_pos)
        for row_num, tr in enumerate(tr_group):
            spks = trial_spikes[tr]
            if isinstance(spks, (list, np.ndarray)) and len(spks) > 0:
                spks_arr = np.asarray(spks, float)
                if blank_win is not None:
                    in_win = spks_arr[(spks_arr >= WIN_PLOT_MS[0]) & (spks_arr <= WIN_PLOT_MS[1]) & ((spks_arr < b0) | (spks_arr > b1))]
                else:
                    in_win = spks_arr[(spks_arr >= WIN_PLOT_MS[0]) & (spks_arr <= WIN_PLOT_MS[1])]
                if len(in_win) > 0:
                    ax_rast.vlines(in_win, row_num + 0.6, row_num + 1.4, color=col_color, lw=1.3, alpha=0.9)

        ax_rast.axvspan(REACH_START_MS, t_end_tgt, color="mediumseagreen", alpha=0.08)
        ax_rast.axvline(REACH_START_MS, color="gray", ls=":", lw=1.2)
        ax_rast.axvline(0, color="red", ls="--", lw=1.5)
        ax_rast.axvline(t_acc_tgt, color="#0072B2", ls=":", lw=1.5)
        ax_rast.axvline(t_spd_tgt, color="#7570b3", ls=":", lw=1.6)
        ax_rast.axvline(t_dec_tgt, color="#d95f02", ls=":", lw=1.5)
        ax_rast.axvline(t_end_tgt, color="forestgreen", ls="-.", lw=1.5)

        if blank_win is not None:
            ax_rast.axvspan(b0, b1, color="gray", alpha=0.45, zorder=5)

        ax_rast.set_xlim(WIN_PLOT_MS)
        ax_rast.set_ylim(n_tr_tgt + 0.5, 0.5)  # Inverted so Trial 1 is at top
        ax_rast.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax_rast.set_title(f"3. Spike Raster (Individual Reaching Trials, n = {n_tr_tgt}) | {tgt_name}",
                          fontsize=12, fontweight="bold", pad=8)
        if is_first_col:
            ax_rast.set_ylabel("Trial Number (1 to N)", fontsize=11, fontweight="bold")
        ax_rast.tick_params(labelbottom=False)
        _style_clean_axis(ax_rast)

        # ---------------------------------------------------------------------
        # Row 4: Instantaneous Firing Rate PSTH (Mean ± SEM in Hz)
        # ---------------------------------------------------------------------
        ax_psth = fig.add_subplot(gs[3, col_idx], sharex=ax_pos)
        if len(mat_rate) > 0:
            m_r = np.nanmean(mat_rate, axis=0)
            s_r = np.nanstd(mat_rate, axis=0) / np.sqrt(max(len(mat_rate), 1))
            if blank_win is not None:
                mask_b = (t_grid >= b0) & (t_grid <= b1)
                m_r_plot = np.copy(m_r)
                s_r_plot = np.copy(s_r)
                m_r_plot[mask_b] = np.nan
                s_r_plot[mask_b] = np.nan
            else:
                m_r_plot = m_r
                s_r_plot = s_r

            ax_psth.plot(t_grid, m_r_plot, color=col_color, lw=2.6, label=f"PSTH ({tgt_name})")
            ax_psth.fill_between(t_grid, m_r_plot - s_r_plot, m_r_plot + s_r_plot, color=col_color, alpha=0.25)

            # Mark Peak Firing Rate
            if np.any(search_mask):
                sub_p = m_r[search_mask]
                pk_idx = np.argmax(sub_p)
                pk_t = float(sub_t[pk_idx])
                pk_val = float(sub_p[pk_idx])
                ax_psth.scatter(pk_t, pk_val, marker="*", s=160, color="crimson", zorder=6,
                                label=f"Peak: {pk_val:.1f} Hz ({pk_t:+.0f} ms)")
                ax_psth.annotate(f"Peak: {pk_val:.1f} Hz\n({pk_t:+.0f} ms)", (pk_t, pk_val),
                                 textcoords="offset points", xytext=(8, 4), fontsize=9, fontweight="bold", color="crimson")

        ax_psth.axvspan(t_start_tgt, t_end_tgt, color="mediumseagreen", alpha=0.10, label=f"Reach Epoch ([{t_start_tgt:.0f}, {t_end_tgt:.0f}] ms)")
        ax_psth.axvspan(NON_REACH_WIN_MS[0], NON_REACH_WIN_MS[1], color="lightgray", alpha=0.10, label=f"Non-Reach Base ([{NON_REACH_WIN_MS[0]:.0f}, {NON_REACH_WIN_MS[1]:.0f}] ms)")
        ax_psth.axvline(t_start_tgt, color="gray", ls=":", lw=1.2)
        ax_psth.axvline(0, color="red", ls="--", lw=1.5)
        ax_psth.axvline(t_acc_tgt, color="#0072B2", ls=":", lw=1.5)
        ax_psth.axvline(t_spd_tgt, color="#7570b3", ls=":", lw=1.6)
        ax_psth.axvline(t_dec_tgt, color="#d95f02", ls=":", lw=1.5)
        ax_psth.axvline(t_end_tgt, color="forestgreen", ls="-.", lw=1.5)

        if blank_win is not None:
            ax_psth.axvspan(b0, b1, color="gray", alpha=0.35, zorder=5, label=f"Stim Blanking ({b0:+.0f} to {b1:+.0f} ms)" if is_first_col else None)

        ax_psth.set_xlim(WIN_PLOT_MS)
        ax_psth.set_ylim(0, max_fr)
        ax_psth.set_title(f"4. Instantaneous Firing Rate (Mean ± SEM in Hz) | {tgt_name}", fontsize=12, fontweight="bold", pad=8)
        if is_first_col:
            ax_psth.set_ylabel("Firing Rate (Hz)", fontsize=11, fontweight="bold")
        ax_psth.set_xlabel("Time from IR Beam Crossing (ms)", fontsize=11, fontweight="bold")
        ax_psth.legend(loc="upper left", frameon=False, fontsize=8.5)
        _style_clean_axis(ax_psth)


def _render_unit_ephys_strip(
    fig: plt.Figure,
    gs_top: gridspec.GridSpecFromSubplotSpec,
    dataset: IntAReachingDataset,
    unit_id: int,
    trial_spikes: List[np.ndarray],
) -> None:
    """
    Render the 2-panel Single-Unit Electrophysiology & Waveform Characterization strip:
      0A: Peak-Channel Spike Waveform (individual traces + Mean ± SD)
      0B: Inter-Spike Interval (ISI) Histogram (0–50 ms)
    """
    ep = dataset.unit_waveforms.get(int(unit_id)) if hasattr(dataset, "unit_waveforms") else None

    # -------------------------------------------------------------------------
    # Panel 0A: Peak-Channel Spike Waveform
    # -------------------------------------------------------------------------
    ax_wf = fig.add_subplot(gs_top[0, 0])
    if ep is not None and "wf_mean_pk" in ep:
        t_wf = ep["t_wf_ms"]
        mean_pk = ep["wf_mean_pk"]
        std_pk = ep.get("wf_std_pk", np.zeros_like(mean_pk))
        raw_pk = ep.get("wf_samples_pk")
        pk_ch = ep.get("pk_ch_id", "?")

        if raw_pk is not None and raw_pk.ndim == 2 and raw_pk.shape[0] > 0:
            for r_i in range(raw_pk.shape[0]):
                ax_wf.plot(t_wf, raw_pk[r_i], color="#6c7a89", lw=0.65, alpha=0.18, zorder=1)
        ax_wf.fill_between(t_wf, mean_pk - std_pk, mean_pk + std_pk, color="#1f4e79", alpha=0.25, zorder=2, label="± SD")
        ax_wf.plot(t_wf, mean_pk, color="#1f4e79", lw=2.4, zorder=3, label="Mean Template")
        ax_wf.axhline(0.0, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax_wf.axvline(0.0, color="crimson", ls=":", lw=1.0, alpha=0.7)
        ax_wf.set_xlim(float(t_wf[0]), float(t_wf[-1]))
        ax_wf.set_title(f"0A. Spike Waveform (Ch {pk_ch})", fontsize=11.5, fontweight="bold", pad=6)
    else:
        ax_wf.text(
            0.5, 0.5, "Spike Waveform Unavailable\n(SortingAnalyzer not found)",
            transform=ax_wf.transAxes, ha="center", va="center", fontsize=9.5, color="#555555",
        )
        ax_wf.set_title("0A. Spike Waveform", fontsize=11.5, fontweight="bold", pad=6)
    ax_wf.set_xlabel("Time from Spike Extremum (ms)", fontsize=9.5, fontweight="bold")
    ax_wf.set_ylabel("Amplitude (µV)", fontsize=9.5, fontweight="bold")
    _style_clean_axis(ax_wf)

    # -------------------------------------------------------------------------
    # Panel 0B: Inter-Spike Interval (ISI) Distribution (0–50 ms)
    # -------------------------------------------------------------------------
    ax_isi = fig.add_subplot(gs_top[0, 1])
    isis_ms = ep.get("isis_ms") if ep is not None else None
    if isis_ms is None or len(isis_ms) == 0:
        # Fallback to trial-window spikes
        trial_isis = []
        for spk in trial_spikes:
            s_arr = np.sort(np.asarray(spk, float))
            s_arr = s_arr[np.isfinite(s_arr)]
            if s_arr.size >= 2:
                d = np.diff(s_arr)
                trial_isis.append(d[d > 0])
        if trial_isis:
            isis_ms = np.concatenate(trial_isis)

    if isis_ms is not None and len(isis_ms) > 0:
        bins = np.arange(0.0, 51.0, 1.0)
        isi_win = isis_ms[(isis_ms >= 0.0) & (isis_ms <= 50.0)]
        ax_isi.hist(isi_win, bins=bins, color="#3b6e8c", edgecolor="white", linewidth=0.5, alpha=0.88)
        ax_isi.axvline(2.0, color="crimson", ls="--", lw=1.4, label="2 ms Refractory")
        ax_isi.set_xlim(0.0, 50.0)
    else:
        ax_isi.text(
            0.5, 0.5, "Insufficient Spikes for ISI",
            transform=ax_isi.transAxes, ha="center", va="center", fontsize=9.5, color="#555555",
        )
    ax_isi.set_title("0B. ISI Distribution (0–50 ms)", fontsize=11.5, fontweight="bold", pad=6)
    ax_isi.set_xlabel("Inter-Spike Interval (ms)", fontsize=9.5, fontweight="bold")
    ax_isi.set_ylabel("Spike Count", fontsize=9.5, fontweight="bold")
    _style_clean_axis(ax_isi)


def plot_inta_single_unit_profile(
    dataset: IntAReachingDataset,
    unit_id: int,
    out_path: Path,
    br_tag: Optional[str] = None,
    unit_stats: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Figure 1: Single-Unit IntA Firing Profile Centered on IR Beam Crossing (t = 0 ms).
    Outputs directly into `out_path` (reach_modulated or non_reach_modulated folder):
      - Side-by-side Target A vs Target B comparison when both targets exist.
      - Single-target figure when only Target A or only Target B exists.
    Each with 4 staggered subplots per target:
      * Row 1: Middle Finger Normalized Position [0–1]
      * Row 2: Middle Finger Speed [cm/s]
      * Row 3: Spike Raster (Individual Reaching Trials, NO blank rows)
      * Row 4: Instantaneous Firing Rate PSTH [Hz] with Reach & Non-Reach epochs
    """
    if br_tag is None:
        br_tag = dataset.get_br_condition_tag()

    trial_spikes = dataset.unit_spikes.get(unit_id, [])
    if len(trial_spikes) == 0:
        return

    idx_A = np.flatnonzero(dataset.target_labels == "A")
    idx_B = np.flatnonzero(dataset.target_labels == "B")
    n_A, n_B = len(idx_A), len(idx_B)
    has_both = (n_A > 0 and n_B > 0)

    t_grid = np.arange(WIN_PLOT_MS[0], WIN_PLOT_MS[1] + 1.0, BIN_PSTH_MS)

    # Landmark times
    med_t_peak_spd = dataset.kinematics.get("median_t_peak_speed", 120.0)
    med_t_endpoint = dataset.kinematics.get("median_t_endpoint", 350.0)

    # Compute PSTHs per target
    rates_A = [smooth_spike_train(trial_spikes[tr], t_grid, sigma_ms=SIGMA_PSTH_MS) for tr in idx_A] if n_A > 0 else []
    rates_B = [smooth_spike_train(trial_spikes[tr], t_grid, sigma_ms=SIGMA_PSTH_MS) for tr in idx_B] if n_B > 0 else []
    mat_A = np.array(rates_A) if len(rates_A) > 0 else np.zeros((0, len(t_grid)))
    mat_B = np.array(rates_B) if len(rates_B) > 0 else np.zeros((0, len(t_grid)))

    # Global max speed and firing rate for shared Y-axis scaling
    spd_all = dataset.kinematics.get("speed")
    if spd_all is not None and spd_all.size > 0 and np.any(np.isfinite(spd_all)):
        p99 = float(np.nanpercentile(spd_all, 99))
        max_spd = p99 * 1.15 if p99 > 0 else 120.0
        if max_spd > 1.0:
            max_spd = max(max_spd, 50.0)
        else:
            max_spd = max(max_spd, 0.05)
    else:
        max_spd = 120.0

    all_rates = np.vstack([mat_A, mat_B]) if (len(mat_A) > 0 and len(mat_B) > 0) else (mat_A if len(mat_A) > 0 else mat_B)
    max_fr = float(np.nanmax(np.nanmean(all_rates, axis=0))) * 1.35 if len(all_rates) > 0 else 20.0
    max_fr = max(max_fr, 10.0)

    search_mask = (t_grid >= -150.0) & (t_grid <= 450.0)
    if dataset.blank_win_ms is not None:
        b0, b1 = dataset.blank_win_ms
        search_mask = search_mask & ((t_grid < b0) | (t_grid > b1))
    sub_t = t_grid[search_mask]

    unit_type_str = "Spike-Sorted Single Unit" if dataset.is_sorted else "Channel Contact MUA"
    base_dir = out_path if (out_path.is_dir() or out_path.suffix == "") else out_path.parent
    base_dir.mkdir(parents=True, exist_ok=True)

    # Batch and MI badge for title
    badge_str = ""
    if unit_stats:
        mi = unit_stats.get("reach_modulation_index", unit_stats.get("modulation_index"))
        is_rm = unit_stats.get("is_reach_modulated", (mi > REACH_MODULATION_THRESHOLD) if mi is not None else False)
        if mi is not None:
            tag = "Reach-Modulated" if is_rm else "Non-Reach-Modulated"
            badge_str = f" | {tag} [MI = {mi:+.2f}]"

    reg_lbl = getattr(dataset, "region_label", "IntA")
    reg_full = "Anterior Interposed Nucleus (IntA)" if reg_lbl == "IntA" else f"Utah Array ({reg_lbl})"

    # 1. SIDE-BY-SIDE TARGET A vs TARGET B COMPARISON (when both exist)
    if has_both:
        fig_comp = plt.figure(figsize=(16.5, 16.0))
        outer_comp = gridspec.GridSpec(2, 1, height_ratios=[0.95, 4.6], hspace=0.22, top=0.90)
        gs_top_comp = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer_comp[0], wspace=0.24)
        gs_comp = gridspec.GridSpecFromSubplotSpec(4, 2, subplot_spec=outer_comp[1], height_ratios=[1.0, 1.0, 1.4, 1.2], hspace=0.35, wspace=0.22)
        _render_unit_ephys_strip(fig_comp, gs_top_comp, dataset, unit_id, trial_spikes)
        configs = [("Target A", idx_A, mat_A, COLORS["A"], 0),
                   ("Target B", idx_B, mat_B, COLORS["B"], 1)]
        _render_target_columns_4row(
            fig_comp, gs_comp, configs,
            dataset, trial_spikes, med_t_peak_spd, med_t_endpoint, max_spd, max_fr,
            t_grid, search_mask, sub_t, unit_stats=unit_stats,
        )
        fig_comp.suptitle(
            f"{reg_full} | {unit_type_str} {unit_id:03d} [{br_tag}]{badge_str}\n"
            f"Condition: {dataset.condition_label} | Monkey: {dataset.monkey}\n"
            f"Centered on IR Beam Crossing (t = 0 ms) | Target A (n = {n_A}) vs Target B (n = {n_B})",
            fontsize=14, fontweight="bold", y=0.975,
        )
        comp_out = base_dir / f"{reg_lbl}_unit_{unit_id:03d}_{br_tag}_TargetA_vs_TargetB.png"
        fig_comp.savefig(comp_out, dpi=200, bbox_inches="tight")
        plt.close(fig_comp)

    # 2. SINGLE-TARGET FALLBACK WHEN ONLY TARGET A OR ONLY TARGET B EXISTS
    elif n_A > 0 or n_B > 0:
        tgt_only = "A" if n_A > 0 else "B"
        idx_only = idx_A if n_A > 0 else idx_B
        mat_only = mat_A if n_A > 0 else mat_B
        n_only = n_A if n_A > 0 else n_B
        fig_single = plt.figure(figsize=(11.5, 16.0))
        outer_s = gridspec.GridSpec(2, 1, height_ratios=[0.95, 4.6], hspace=0.22, top=0.90)
        gs_top_s = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer_s[0], wspace=0.26)
        gs_s = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer_s[1], height_ratios=[1.0, 1.0, 1.4, 1.2], hspace=0.35)
        _render_unit_ephys_strip(fig_single, gs_top_s, dataset, unit_id, trial_spikes)
        _render_target_columns_4row(
            fig_single, gs_s, [(f"Target {tgt_only}", idx_only, mat_only, COLORS[tgt_only], 0)],
            dataset, trial_spikes, med_t_peak_spd, med_t_endpoint, max_spd, max_fr,
            t_grid, search_mask, sub_t, unit_stats=unit_stats,
        )
        fig_single.suptitle(
            f"{reg_full} | {unit_type_str} {unit_id:03d} [{br_tag}]{badge_str}\n"
            f"Condition: {dataset.condition_label} | Monkey: {dataset.monkey}\n"
            f"Centered on IR Beam Crossing (t = 0 ms) | Target {tgt_only} (n = {n_only} Reaches)",
            fontsize=13, fontweight="bold", y=0.975,
        )
        tgt_out = base_dir / f"{reg_lbl}_unit_{unit_id:03d}_{br_tag}_Target{tgt_only}.png"
        fig_single.savefig(tgt_out, dpi=200, bbox_inches="tight")
        plt.close(fig_single)

    print(f"  [saved] {reg_lbl}_unit_{unit_id:03d}_{br_tag}")


# =============================================================================
# 4. FIGURE 2: PEAK FIRING TIME & POPULATION LATENCY DIAGRAM
# =============================================================================
def compute_inta_population_modulation_stats(dataset: IntAReachingDataset) -> pd.DataFrame:
    """
    Quantifies peak firing latency and reach modulation across all recorded IntA single units:
      - Aligned to IR Beam Crossing (t = 0 ms).
      - Reaching epoch: [-200 ms, reach_endpoint] for each individual condition.
      - Non-reaching / baseline epoch: [-800 ms, -650 ms] (excluding reach preparation).
      - Modulation Index (MI) = (FR_reach - FR_non_reach) / (FR_reach + FR_non_reach).
      - Reaching units classified with MI > 0.10:
          * Batch 1: 'reach_modulated' (MI > 0.10)
          * Batch 2: 'non_reach_modulated' (MI <= 0.10)
      - Peak firing time t_peak_ms determined in reach movement window [-150, 450] ms.
      - Classified into functional reach phases relative to Peak Speed and Endpoint.
      - Paired Wilcoxon signed-rank test across trials (non-reach vs reach).
      - Directional tuning test (Target A vs Target B).
    """
    records = []

    # Reaching window landmarks for each individual target
    t_end_A = dataset.get_landmarks("A")[3]
    t_end_B = dataset.get_landmarks("B")[3]
    med_t_peak_spd_A = dataset.get_landmarks("A")[1]
    med_t_peak_spd_B = dataset.get_landmarks("B")[1]
    med_t_peak_spd = float(dataset.kinematics.get("median_t_peak_speed", 120.0))
    med_t_endpoint = float(dataset.kinematics.get("median_t_endpoint", 350.0))
    reach_start_ms = REACH_START_MS  # -200.0 ms

    # Non-reaching baseline window (excluding reach preparation: -800 to -650 ms)
    non_reach_start_ms = NON_REACH_WIN_MS[0]  # -800.0 ms
    non_reach_end_ms = NON_REACH_WIN_MS[1]    # -650.0 ms
    non_reach_dur_s = (non_reach_end_ms - non_reach_start_ms) / 1000.0  # 0.15 s

    # Base dur compat (for [-800, -650] ms reference)
    base_dur_compat_s = (BASELINE_WIN_MS[1] - BASELINE_WIN_MS[0]) / 1000.0

    # Calculate effective reaching duration accounting for any stim blanking overlap per target
    blank_win = dataset.blank_win_ms
    b0, b1 = blank_win if blank_win is not None else (None, None)

    def _calc_reach_dur(end_ms: float) -> float:
        raw_s = (end_ms - reach_start_ms) / 1000.0
        if blank_win is not None:
            ov_start = max(reach_start_ms, b0)
            ov_end = min(end_ms, b1)
            ov_dur_s = max(0.0, (ov_end - ov_start) / 1000.0)
            return max(raw_s - ov_dur_s, 0.01)
        return max(raw_s, 0.01)

    reach_dur_A_s = _calc_reach_dur(t_end_A)
    reach_dur_B_s = _calc_reach_dur(t_end_B)
    reach_dur_s = _calc_reach_dur(med_t_endpoint)

    t_grid = np.arange(WIN_PLOT_MS[0], WIN_PLOT_MS[1] + 1.0, BIN_PSTH_MS)

    for uid in dataset.unit_ids:
        spikes = dataset.unit_spikes.get(uid, [])
        if len(spikes) == 0:
            continue

        non_reach_rates = []
        reach_rates = []
        base_compat_rates = []
        reach_rates_A, non_reach_rates_A = [], []
        reach_rates_B, non_reach_rates_B = [], []
        trial_psths = []
        psths_A = []
        psths_B = []

        for tr in range(dataset.n_trials):
            spks = np.asarray(spikes[tr], float) if tr < len(spikes) else np.zeros(0, float)
            target = dataset.target_labels[tr]
            t_end_tr = t_end_A if target == "A" else t_end_B
            reach_dur_tr_s = reach_dur_A_s if target == "A" else reach_dur_B_s

            # Non-reaching / baseline count [-800, -200] ms
            nr_cnt = np.sum((spks >= non_reach_start_ms) & (spks < non_reach_end_ms))
            r_nr = nr_cnt / non_reach_dur_s

            # Reaching count [-200, t_end_tr], excluding stim blanking if applicable
            if blank_win is not None:
                r_in = (spks >= reach_start_ms) & (spks <= t_end_tr) & ((spks < b0) | (spks > b1))
            else:
                r_in = (spks >= reach_start_ms) & (spks <= t_end_tr)
            r_cnt = np.sum(r_in)
            r_m = r_cnt / reach_dur_tr_s

            # Backward-compatible baseline [-800, -650] ms
            bc_cnt = np.sum((spks >= BASELINE_WIN_MS[0]) & (spks <= BASELINE_WIN_MS[1]))
            r_bc = bc_cnt / base_dur_compat_s

            non_reach_rates.append(r_nr)
            reach_rates.append(r_m)
            base_compat_rates.append(r_bc)

            tr_psth = smooth_spike_train(spks, t_grid, sigma_ms=SIGMA_PSTH_MS)
            trial_psths.append(tr_psth)

            if target == "A":
                reach_rates_A.append(r_m)
                non_reach_rates_A.append(r_nr)
                psths_A.append(tr_psth)
            else:
                reach_rates_B.append(r_m)
                non_reach_rates_B.append(r_nr)
                psths_B.append(tr_psth)

        non_reach_rates = np.array(non_reach_rates)
        reach_rates = np.array(reach_rates)
        base_compat_rates = np.array(base_compat_rates)

        mean_non_reach = float(np.mean(non_reach_rates)) if len(non_reach_rates) > 0 else 0.0
        mean_reach = float(np.mean(reach_rates)) if len(reach_rates) > 0 else 0.0
        mean_base = float(np.mean(base_compat_rates)) if len(base_compat_rates) > 0 else 0.0

        mean_reach_A = float(np.mean(reach_rates_A)) if len(reach_rates_A) > 0 else np.nan
        mean_nr_A = float(np.mean(non_reach_rates_A)) if len(non_reach_rates_A) > 0 else np.nan
        mean_reach_B = float(np.mean(reach_rates_B)) if len(reach_rates_B) > 0 else np.nan
        mean_nr_B = float(np.mean(non_reach_rates_B)) if len(non_reach_rates_B) > 0 else np.nan

        # Modulation Index: (Reach - Non-Reach) / (Reach + Non-Reach)
        mi = (mean_reach - mean_non_reach) / (mean_reach + mean_non_reach + 1e-6)
        is_reach = bool(mi > REACH_MODULATION_THRESHOLD)
        batch = "reach_modulated" if is_reach else "non_reach_modulated"

        # Target-specific MI
        mi_A = (mean_reach_A - mean_nr_A) / (mean_reach_A + mean_nr_A + 1e-6) if not np.isnan(mean_reach_A) else np.nan
        mi_B = (mean_reach_B - mean_nr_B) / (mean_reach_B + mean_nr_B + 1e-6) if not np.isnan(mean_reach_B) else np.nan

        # Mean PSTH to find peak firing time
        mean_psth = np.nanmean(trial_psths, axis=0) if len(trial_psths) > 0 else np.zeros_like(t_grid)
        search_mask = (t_grid >= -150.0) & (t_grid <= 450.0)
        if blank_win is not None:
            search_mask = search_mask & ((t_grid < b0) | (t_grid > b1))
        if np.any(search_mask):
            sub_t = t_grid[search_mask]
            sub_p = mean_psth[search_mask]
            max_idx = np.argmax(sub_p)
            t_peak = float(sub_t[max_idx])
            peak_val = float(sub_p[max_idx])
        else:
            t_peak = 0.0
            peak_val = mean_reach

        # Target-specific peak latencies
        def _calc_sub_peak(p_list):
            if len(p_list) == 0:
                return 0.0, 0.0
            m = np.nanmean(p_list, axis=0)
            if np.any(search_mask):
                st = t_grid[search_mask]
                sp = m[search_mask]
                idx = np.argmax(sp)
                return float(st[idx]), float(sp[idx])
            return 0.0, float(np.nanmax(m))

        t_peak_A, peak_val_A = _calc_sub_peak(psths_A)
        t_peak_B, peak_val_B = _calc_sub_peak(psths_B)

        # Functional reach phase classification
        if t_peak < 0.0:
            phase = "Pre-Crossing"
        elif t_peak < med_t_peak_spd:
            phase = "Acceleration"
        elif t_peak < med_t_endpoint:
            phase = "Deceleration / Pre-Endpoint"
        else:
            phase = "Post-Touch / Endpoint"

        # Paired Wilcoxon signed-rank test across trials (non-reach vs reach)
        diff = reach_rates - non_reach_rates
        if np.all(diff == 0) or len(diff) < 5:
            p_val = 1.0
        else:
            try:
                _, p_val = stats.wilcoxon(reach_rates, non_reach_rates, alternative="two-sided")
            except Exception:
                p_val = 1.0

        is_sig = (p_val < 0.05)
        if is_sig:
            cat = "Facilitated" if (mean_reach > mean_non_reach) else "Suppressed"
        else:
            cat = "Unmodulated"

        # Directional tuning test (Target A vs Target B)
        if len(reach_rates_A) >= 3 and len(reach_rates_B) >= 3:
            try:
                _, p_dir = stats.mannwhitneyu(reach_rates_A, reach_rates_B, alternative="two-sided")
            except Exception:
                p_dir = 1.0
        else:
            p_dir = 1.0
        is_dir = (p_dir < 0.05)

        records.append({
            "unit_id": uid,
            "modulation_batch": batch,
            "is_reach_modulated": is_reach,
            "reach_modulation_index": mi,
            "modulation_index": mi,
            "mean_reach_hz": mean_reach,
            "mean_non_reach_hz": mean_non_reach,
            "delta_hz": mean_reach - mean_non_reach,
            "reach_window_ms": f"[{reach_start_ms:.1f}, {med_t_endpoint:.1f}]",
            "non_reach_window_ms": f"[{non_reach_start_ms:.1f}, {non_reach_end_ms:.1f}]",
            "mean_reach_A_hz": mean_reach_A,
            "mean_non_reach_A_hz": mean_nr_A,
            "mi_target_A": mi_A,
            "mean_reach_B_hz": mean_reach_B,
            "mean_non_reach_B_hz": mean_nr_B,
            "mi_target_B": mi_B,
            "mean_baseline_hz": mean_base,
            "peak_fr_hz": peak_val,
            "t_peak_ms": t_peak,
            "t_peak_A_ms": t_peak_A,
            "peak_fr_A_hz": peak_val_A,
            "t_peak_B_ms": t_peak_B,
            "peak_fr_B_hz": peak_val_B,
            "t_endpoint_A_ms": t_end_A,
            "t_endpoint_B_ms": t_end_B,
            "reach_phase": phase,
            "category": cat,
            "p_val_modulation": p_val,
            "p_val_direction": p_dir,
            "is_directional": is_dir,
            "is_sorted": dataset.is_sorted,
            "condition_label": dataset.condition_label,
        })

    return pd.DataFrame(records)


def plot_inta_population_firing_rate_heatmap(
    dataset: IntAReachingDataset,
    out_path: Path,
    time_window_ms: Tuple[float, float] = (-500.0, 500.0),
    baseline_window_ms: Tuple[float, float] = (-800.0, -650.0),
    cmap: Optional[str] = None,
    z_score: Optional[bool] = None,
    metric_mode: Optional[str] = None,
    bin_ms: float = 10.0,
    sigma_ms: float = SIGMA_PSTH_MS,
    df_stats: Optional[pd.DataFrame] = None,
    filter_batch: Optional[str] = None,
) -> None:
    """
    Figure: Population Firing Rate Heatmap of IntA Single Units Over Time (-500 to 500 ms).
    - Supports 3 display modes controlled by `metric_mode` / global `HEATMAP_METRIC_MODE`:
        * 'normalized_fr': Min-max normalized firing rate [0, 1] per unit (GnBu colormap)
        * 'z_score': Modulated z-score (std) relative to mean (RdBu_r colormap)
        * 'delta_fr': Baseline-subtracted Δ firing rate in Hz (RdBu_r colormap)
    - Partitions units into Reach-Modulated (MI > 0.10) vs Non-Reach-Modulated (MI <= 0.10).
    - Within each batch, rows (units) sorted chronologically by response peak latency.
    - Includes aligned kinematic position and speed on top and landmark timing lines.
    - Handles Target A, Target B, and Combined reaching conditions.
    """
    if dataset is None or len(dataset.unit_ids) == 0 or dataset.n_trials == 0:
        return

    if metric_mode is not None:
        active_mode = str(metric_mode).strip().lower()
    elif z_score is not None:
        active_mode = "z_score" if z_score else "delta_fr"
    else:
        active_mode = str(HEATMAP_METRIC_MODE).strip().lower()
    if active_mode not in ("normalized_fr", "z_score", "delta_fr"):
        active_mode = "normalized_fr"

    if cmap is None:
        cmap = "GnBu" if active_mode == "normalized_fr" else "RdBu_r"

    if df_stats is None:
        df_stats = compute_inta_population_modulation_stats(dataset)

    uid_to_stats = {int(r["unit_id"]): r for _, r in df_stats.iterrows()}
    all_uids = [u for u in dataset.unit_ids if u in uid_to_stats]
    if len(all_uids) == 0:
        return

    # Evaluation time grid for Gaussian smoothing and baseline reference
    t_start = min(baseline_window_ms[0], time_window_ms[0])
    t_end = max(baseline_window_ms[1], time_window_ms[1])
    t_grid_full = np.arange(t_start, t_end + 1.0, bin_ms)
    base_mask = (t_grid_full >= baseline_window_ms[0]) & (t_grid_full <= baseline_window_ms[1])
    plot_mask = (t_grid_full >= time_window_ms[0]) & (t_grid_full <= time_window_ms[1])
    t_plot = t_grid_full[plot_mask]

    # Target groupings
    idx_A = np.flatnonzero(dataset.target_labels == "A")
    idx_B = np.flatnonzero(dataset.target_labels == "B")
    n_A, n_B = len(idx_A), len(idx_B)
    has_both = (n_A > 0 and n_B > 0)

    # Compute raw firing rates and baseline-subtracted firing rates for each unit in all_uids
    all_unit_fr_A, all_unit_fr_B, all_unit_fr_all = [], [], []
    all_unit_deltas_A, all_unit_deltas_B, all_unit_deltas_all = [], [], []

    for uid in all_uids:
        spk_list = dataset.unit_spikes.get(uid, [])
        tr_frs = []
        tr_deltas = []
        for tr in range(dataset.n_trials):
            spk = spk_list[tr] if tr < len(spk_list) else np.zeros(0, float)
            fr = smooth_spike_train(spk, t_grid_full, sigma_ms=sigma_ms)
            b_val = np.nanmean(fr[base_mask]) if np.any(base_mask) else 0.0
            tr_frs.append(fr)
            tr_deltas.append(fr - b_val)
        tr_frs = np.array(tr_frs)        # (n_trials, n_eval)
        tr_deltas = np.array(tr_deltas)  # (n_trials, n_eval)

        # Average per target
        if n_A > 0:
            all_unit_fr_A.append(np.nanmean(tr_frs[idx_A], axis=0)[plot_mask])
            all_unit_deltas_A.append(np.nanmean(tr_deltas[idx_A], axis=0)[plot_mask])
        if n_B > 0:
            all_unit_fr_B.append(np.nanmean(tr_frs[idx_B], axis=0)[plot_mask])
            all_unit_deltas_B.append(np.nanmean(tr_deltas[idx_B], axis=0)[plot_mask])
        all_unit_fr_all.append(np.nanmean(tr_frs, axis=0)[plot_mask])
        all_unit_deltas_all.append(np.nanmean(tr_deltas, axis=0)[plot_mask])

    fr_all_raw = np.array(all_unit_fr_all)
    fr_A_raw = np.array(all_unit_fr_A) if n_A > 0 else fr_all_raw
    fr_B_raw = np.array(all_unit_fr_B) if n_B > 0 else fr_all_raw

    mat_all_raw = np.array(all_unit_deltas_all)  # (n_uids, n_time_plot)
    mat_A_raw = np.array(all_unit_deltas_A) if n_A > 0 else mat_all_raw
    mat_B_raw = np.array(all_unit_deltas_B) if n_B > 0 else mat_all_raw

    blank_win = dataset.blank_win_ms
    b0, b1 = blank_win if blank_win is not None else (None, None)

    # Peak search mask in reach epoch [-200, 400] ms
    search_m = (t_plot >= -200.0) & (t_plot <= 400.0)
    if blank_win is not None:
        search_m = search_m & ((t_plot < b0) | (t_plot > b1))
    if not np.any(search_m):
        search_m = (t_plot >= -200.0) & (t_plot <= 400.0)

    # Find peak latency for Target A
    sort_base_A = mat_A_raw if (n_A > 0 and mat_A_raw.shape[0] > 0) else mat_all_raw
    if np.any(search_m):
        peak_idx_A = np.argmax(sort_base_A[:, search_m], axis=1)
        all_peak_times_A = t_plot[search_m][peak_idx_A]
    else:
        peak_idx_A = np.argmax(sort_base_A, axis=1)
        all_peak_times_A = t_plot[peak_idx_A]
    uid_to_peak_time_A = {all_uids[i]: all_peak_times_A[i] for i in range(len(all_uids))}

    # Find peak latency for Target B
    sort_base_B = mat_B_raw if (n_B > 0 and mat_B_raw.shape[0] > 0) else mat_all_raw
    if np.any(search_m):
        peak_idx_B = np.argmax(sort_base_B[:, search_m], axis=1)
        all_peak_times_B = t_plot[search_m][peak_idx_B]
    else:
        peak_idx_B = np.argmax(sort_base_B, axis=1)
        all_peak_times_B = t_plot[peak_idx_B]
    uid_to_peak_time_B = {all_uids[i]: all_peak_times_B[i] for i in range(len(all_uids))}

    # Partition available units into Reach vs Non-Reach batches
    reach_uids = [u for u in all_uids if uid_to_stats[u].get("is_reach_modulated", False)]
    non_reach_uids = [u for u in all_uids if not uid_to_stats[u].get("is_reach_modulated", False)]

    # Sort each batch chronologically by Target A peak latency
    sorted_reach_uids_A = sorted(reach_uids, key=lambda u: uid_to_peak_time_A[u])
    sorted_non_reach_uids_A = sorted(non_reach_uids, key=lambda u: uid_to_peak_time_A[u])

    # Sort each batch chronologically by Target B peak latency
    sorted_reach_uids_B = sorted(reach_uids, key=lambda u: uid_to_peak_time_B[u])
    sorted_non_reach_uids_B = sorted(non_reach_uids, key=lambda u: uid_to_peak_time_B[u])

    # Determine final unit ordering and batch boundary based on filter_batch
    if filter_batch == "reach_modulated":
        sorted_uids_A = sorted_reach_uids_A
        sorted_uids_B = sorted_reach_uids_B
        batch_boundary = None
        title_batch_str = f"Reach-Modulated Units (MI > {REACH_MODULATION_THRESHOLD:.2f}, n = {len(sorted_uids_A)})"
    elif filter_batch == "non_reach_modulated":
        sorted_uids_A = sorted_non_reach_uids_A
        sorted_uids_B = sorted_non_reach_uids_B
        batch_boundary = None
        title_batch_str = f"Non-Reach-Modulated Units (MI <= {REACH_MODULATION_THRESHOLD:.2f}, n = {len(sorted_uids_A)})"
    else:
        sorted_uids_A = sorted_reach_uids_A + sorted_non_reach_uids_A
        sorted_uids_B = sorted_reach_uids_B + sorted_non_reach_uids_B
        batch_boundary = len(sorted_reach_uids_A)
        title_batch_str = f"Split into 2 Batches: Top = Reach-Modulated (n={len(sorted_reach_uids_A)}) | Bottom = Non-Reach (n={len(sorted_non_reach_uids_A)})"

    if len(sorted_uids_A) == 0:
        return

    uid_to_idx = {u: i for i, u in enumerate(all_uids)}
    ordered_indices_A = [uid_to_idx[u] for u in sorted_uids_A]
    ordered_indices_B = [uid_to_idx[u] for u in sorted_uids_B]
    n_units = len(sorted_uids_A)

    blank_cols = ((t_plot >= b0) & (t_plot <= b1)) if blank_win is not None else None

    # Normalized firing rate, modulated z-score, or delta firing rate scale
    if active_mode == "normalized_fr":
        def _minmax_joint(m_a: np.ndarray, m_b: np.ndarray, m_all: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            out_a = np.zeros_like(m_a, dtype=float)
            out_b = np.zeros_like(m_b, dtype=float)
            out_all = np.zeros_like(m_all, dtype=float)
            for row_i in range(m_all.shape[0]):
                if has_both:
                    va = m_a[row_i][~blank_cols] if blank_cols is not None else m_a[row_i]
                    vb = m_b[row_i][~blank_cols] if blank_cols is not None else m_b[row_i]
                    vals = np.concatenate([va, vb])
                else:
                    vals = m_all[row_i][~blank_cols] if blank_cols is not None else m_all[row_i]
                fin = vals[np.isfinite(vals)]
                if fin.size == 0:
                    continue
                r_min = float(np.min(fin))
                r_max = float(np.max(fin))
                denom = r_max - r_min
                if denom > 1e-6:
                    out_a[row_i] = (m_a[row_i] - r_min) / denom
                    out_b[row_i] = (m_b[row_i] - r_min) / denom
                    out_all[row_i] = (m_all[row_i] - r_min) / denom
            return out_a, out_b, out_all

        mat_A_disp_ordA, mat_B_disp_ordA, mat_all_disp_A = _minmax_joint(
            fr_A_raw[ordered_indices_A], fr_B_raw[ordered_indices_A], fr_all_raw[ordered_indices_A]
        )
        mat_A_disp_ordB, mat_B_disp_ordB, mat_all_disp_B = _minmax_joint(
            fr_A_raw[ordered_indices_B], fr_B_raw[ordered_indices_B], fr_all_raw[ordered_indices_B]
        )
        vmin, vmax = 0.0, 1.0
        cb_label = "Normalized Firing Rate [0–1]"
        metric_name = "Normalized Firing Rate"
    elif active_mode == "z_score":
        def _zscore_mat(m: np.ndarray) -> np.ndarray:
            ref_m = m[:, ~blank_cols] if blank_cols is not None else m
            mu = np.nanmean(ref_m, axis=1, keepdims=True)
            sig = np.clip(np.nanstd(ref_m, axis=1, keepdims=True), 1e-3, None)
            return (m - mu) / sig

        mat_all_disp_A = _zscore_mat(mat_all_raw[ordered_indices_A])
        mat_A_disp_ordA = _zscore_mat(mat_A_raw[ordered_indices_A]) if n_A > 0 else mat_all_disp_A
        mat_B_disp_ordA = _zscore_mat(mat_B_raw[ordered_indices_A]) if n_B > 0 else mat_all_disp_A

        mat_all_disp_B = _zscore_mat(mat_all_raw[ordered_indices_B])
        mat_A_disp_ordB = _zscore_mat(mat_A_raw[ordered_indices_B]) if n_A > 0 else mat_all_disp_B
        mat_B_disp_ordB = _zscore_mat(mat_B_raw[ordered_indices_B]) if n_B > 0 else mat_all_disp_B

        vmin, vmax = -2.5, 2.5
        cb_label = "Modulation z-score (std)"
        metric_name = "Normalized Modulation (z-score)"
    else:
        vlim = float(np.nanpercentile(np.abs(np.concatenate([mat_A_raw, mat_B_raw] if has_both else [mat_all_raw])), 98))
        vlim = max(vlim, 1.0)
        vmin, vmax = -vlim, vlim
        cb_label = f"Δ Firing Rate (Hz) vs [{baseline_window_ms[0]:.0f}, {baseline_window_ms[1]:.0f}] ms"
        metric_name = "Δ Firing Rate (Hz)"

        mat_all_disp_A = mat_all_raw[ordered_indices_A]
        mat_A_disp_ordA = mat_A_raw[ordered_indices_A] if n_A > 0 else mat_all_disp_A
        mat_B_disp_ordA = mat_B_raw[ordered_indices_A] if n_B > 0 else mat_all_disp_A

        mat_all_disp_B = mat_all_raw[ordered_indices_B]
        mat_A_disp_ordB = mat_A_raw[ordered_indices_B] if n_A > 0 else mat_all_disp_B
        mat_B_disp_ordB = mat_B_raw[ordered_indices_B] if n_B > 0 else mat_all_disp_B

    if blank_cols is not None:
        for m in [mat_all_disp_A, mat_A_disp_ordA, mat_B_disp_ordA,
                  mat_all_disp_B, mat_A_disp_ordB, mat_B_disp_ordB]:
            m[:, blank_cols] = np.nan

    # Target-specific Landmarks & Kinematics
    norm_pos_all = dataset.kinematics.get("norm_pos", dataset.kinematics.get("dist"))
    spd_all = dataset.kinematics.get("speed")

    t_start_A = dataset.get_reach_start("A")
    t_start_B = dataset.get_reach_start("B")
    t_acc_A, t_spd_A, t_dec_A, t_end_A = dataset.get_landmarks("A")
    t_acc_B, t_spd_B, t_dec_B, t_end_B = dataset.get_landmarks("B")

    max_spd_pop = None
    if spd_all is not None and spd_all.size > 0 and np.any(np.isfinite(spd_all)):
        p99_pop = float(np.nanpercentile(spd_all, 99))
        max_spd_pop = p99_pop * 1.15 if p99_pop > 0 else 120.0
        if max_spd_pop > 1.0:
            max_spd_pop = max(max_spd_pop, 50.0)
        else:
            max_spd_pop = max(max_spd_pop, 0.05)

    # Upper-quartile (75th percentile) recruitment envelope across units in this batch:
    # highlights moments where an active sub-ensemble (~top 25% of units) bursts simultaneously
    # instead of letting quiet units average down localized peak activity.
    def _pop_p75_only(mat: np.ndarray) -> np.ndarray:
        if mat is None or mat.size == 0:
            return np.full_like(t_plot, np.nan)
        n_fin = np.sum(np.isfinite(mat), axis=0)
        p_v = np.full(mat.shape[1], np.nan, dtype=float)
        valid_cols = n_fin > 0
        if np.any(valid_cols):
            p_v[valid_cols] = np.nanpercentile(mat[:, valid_cols], 75, axis=0)
        return p_v

    pop_m_A = _pop_p75_only(mat_A_disp_ordA)
    pop_m_B = _pop_p75_only(mat_B_disp_ordB)
    pop_m_all = _pop_p75_only(mat_all_disp_A)

    # Color scale for kinematic trace coloring: share heatmap vmin/vmax for z_score/delta_fr,
    # or exact [vmin, vmax] = [0, 1] matching Normalized Firing Rate colorbar directly
    pop_norm_obj = Normalize(vmin=vmin, vmax=vmax)

    def _plot_colored_kin_trace(
        ax: plt.Axes,
        y_mean: np.ndarray,
        y_sem: np.ndarray,
        pop_m: np.ndarray,
        label_str: str,
        clip_zero: bool = False,
    ) -> Optional[Line2D]:
        """Plot Position or Speed trace colored directly by Mean Population Firing Rate (GnBu)."""
        ax.set_facecolor("#f7f9fb")
        tb = np.asarray(dataset.t_beh_ms, dtype=float)
        fin_y = np.isfinite(y_mean)
        if np.sum(fin_y) < 2:
            return None

        if np.any(np.isfinite(y_sem)):
            lo_y = y_mean - np.nan_to_num(y_sem, nan=0.0)
            hi_y = y_mean + np.nan_to_num(y_sem, nan=0.0)
            if clip_zero:
                lo_y = np.maximum(0.0, lo_y)
            ax.fill_between(tb, lo_y, hi_y, where=fin_y, color="#778899", alpha=0.22, lw=0, zorder=2)

        t_fine = np.arange(float(time_window_ms[0]), float(time_window_ms[1]) + 0.5, 2.0)
        y_fine = np.interp(t_fine, tb[fin_y], y_mean[fin_y])

        fin_p = np.isfinite(pop_m)
        if np.sum(fin_p) >= 2:
            p_fine = np.interp(t_fine, t_plot[fin_p], pop_m[fin_p])
        else:
            p_fine = np.zeros_like(t_fine)

        mid_t = 0.5 * (t_fine[:-1] + t_fine[1:])
        mid_p = 0.5 * (p_fine[:-1] + p_fine[1:])
        in_blank = ((mid_t >= b0) & (mid_t <= b1)) if blank_win is not None else np.zeros(len(mid_t), dtype=bool)
        active = ~in_blank

        pts = np.column_stack([t_fine, y_fine]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)

        if np.any(active):
            lc_out = LineCollection(segs[active], colors="#222222", linewidths=5.2, capstyle="round", alpha=0.88, zorder=3)
            ax.add_collection(lc_out)
            lc = LineCollection(segs[active], cmap=cmap_obj, norm=pop_norm_obj, linewidths=3.4, capstyle="round", zorder=4)
            lc.set_array(mid_p[active])
            ax.add_collection(lc)
        if np.any(in_blank):
            lc_b = LineCollection(segs[in_blank], colors="#666666", linewidths=2.2, linestyles=":", alpha=0.85, zorder=3)
            ax.add_collection(lc_b)

        return Line2D([0], [0], color="#08589e", lw=3.2, label=label_str)

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="gray")

    def _draw_col_landmarks(ax, t_start, t_acc, t_spd, t_dec, t_end, is_first_col=False, show_labels=False):
        """Draws milestone timing lines and reach epoch shading strictly per-target."""
        ax.axvspan(t_start, t_end, color="mediumseagreen", alpha=0.08)
        if show_labels:
            ax.axvline(t_start, color="gray", ls=":", lw=1.2, label=f"Reach Start ({t_start:.0f} ms)")
            is_stim_cond = (dataset.condition_type == "stim_reach" or dataset.stim_dur_ms > 0)
            ax.axvline(0, color="red", ls="--", lw=1.5, label="Stim Onset (t=0)" if is_stim_cond else "IR Cross (t=0)")
            ax.axvline(t_acc, color="#0072B2", ls=":", lw=1.5, label=f"Peak Accel ({t_acc:.0f} ms)")
            ax.axvline(t_spd, color="#7570b3", ls=":", lw=1.6, label=f"Peak Speed ({t_spd:.0f} ms)")
            ax.axvline(t_dec, color="#d95f02", ls=":", lw=1.5, label=f"Peak Decel ({t_dec:.0f} ms)")
            ax.axvline(t_end, color="forestgreen", ls="-.", lw=1.5, label=f"Touch Endpoint ({t_end:.0f} ms)")
        else:
            ax.axvline(t_start, color="gray", ls=":", lw=1.2)
            ax.axvline(0, color="red", ls="--", lw=1.5)
            ax.axvline(t_acc, color="#0072B2", ls=":", lw=1.5)
            ax.axvline(t_spd, color="#7570b3", ls=":", lw=1.6)
            ax.axvline(t_dec, color="#d95f02", ls=":", lw=1.5)
            ax.axvline(t_end, color="forestgreen", ls="-.", lw=1.5)
        if blank_win is not None:
            ax.axvspan(b0, b1, color="gray", alpha=0.35, zorder=5, label="Stim Blanking" if (is_first_col and show_labels) else None)

    step = 1 if n_units <= 45 else (2 if n_units <= 70 else 5)
    y_ticks = np.arange(0, n_units, step)
    im_ref = None

    # =========================================================================
    # CASE 1: DUAL-TARGET CONDITION (4 Rows: Pos, Spd, Order A Group, Order B Group)
    # =========================================================================
    if has_both:
        fig = plt.figure(figsize=(17.5, 18.0))
        gs = gridspec.GridSpec(
            4, 2,
            height_ratios=[0.95, 0.95, 3.4, 3.4],
            hspace=0.22, wspace=0.14,
            left=0.08, right=0.895, top=0.93, bottom=0.04
        )

        col_defs = [
            (0, "Target A (Left Reaches)", idx_A, COLORS.get("Target A", "#1f77b4"), t_start_A, t_acc_A, t_spd_A, t_dec_A, t_end_A, pop_m_A),
            (1, "Target B (Right Reaches)", idx_B, COLORS.get("Target B", "#d95f02"), t_start_B, t_acc_B, t_spd_B, t_dec_B, t_end_B, pop_m_B),
        ]

        # ---------------------------------------------------------------------
        # Row 0: Normalized Position [0-1] Colored by Mean Population Firing Rate
        # ---------------------------------------------------------------------
        for c_idx, title_c, tr_grp, col_c, t_st, t_acc, t_spd, t_dec, t_end, p_m in col_defs:
            ax_pos = fig.add_subplot(gs[0, c_idx])
            pos_ln = None
            if norm_pos_all is not None and len(tr_grp) > 0:
                pos_sub = norm_pos_all[tr_grp]
                m_p = np.nanmean(pos_sub, axis=0)
                s_p = np.nanstd(pos_sub, axis=0) / np.sqrt(max(len(pos_sub), 1))
                pos_ln = _plot_colored_kin_trace(ax_pos, m_p, s_p, p_m, f"Mean Pos (n={len(tr_grp)}; color=Pop P75 FR)")

            _draw_col_landmarks(ax_pos, t_st, t_acc, t_spd, t_dec, t_end, is_first_col=(c_idx == 0), show_labels=True)
            ax_pos.set_xlim(time_window_ms)
            ax_pos.set_ylim(-0.08, 1.08)
            ax_pos.set_title(f"1. Forward Hand Position (Color = Pop. P75 FR) | {title_c}", fontsize=11.5, fontweight="bold", pad=8)
            if c_idx == 0:
                ax_pos.set_ylabel("Norm. Position [0–1]", fontsize=10.5, fontweight="bold")
            handles, labels = ax_pos.get_legend_handles_labels()
            if pos_ln is not None:
                handles = [pos_ln] + handles
                labels = [pos_ln.get_label()] + labels
            ax_pos.legend(handles, labels, loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=7.2, ncol=2)
            ax_pos.tick_params(labelbottom=False)
            _style_clean_axis(ax_pos)

        # ---------------------------------------------------------------------
        # Row 1: 3D Tangential Speed (cm/s) Colored by Mean Population Firing Rate
        # ---------------------------------------------------------------------
        for c_idx, title_c, tr_grp, col_c, t_st, t_acc, t_spd, t_dec, t_end, p_m in col_defs:
            ax_spd = fig.add_subplot(gs[1, c_idx])
            spd_ln = None
            if spd_all is not None and len(tr_grp) > 0:
                spd_sub = spd_all[tr_grp]
                m_s = np.nanmean(spd_sub, axis=0)
                s_s = np.nanstd(spd_sub, axis=0) / np.sqrt(max(len(spd_sub), 1))
                spd_ln = _plot_colored_kin_trace(ax_spd, m_s, s_s, p_m, f"Mean Speed (n={len(tr_grp)}; color=Pop P75 FR)", clip_zero=True)

            _draw_col_landmarks(ax_spd, t_st, t_acc, t_spd, t_dec, t_end, is_first_col=(c_idx == 0), show_labels=False)
            ax_spd.set_xlim(time_window_ms)
            if max_spd_pop is not None and max_spd_pop > 0:
                ax_spd.set_ylim(0, max_spd_pop)
            ax_spd.set_title(f"2. 3D Tangential Speed (Color = Pop. P75 FR) | {title_c}", fontsize=11.5, fontweight="bold", pad=8)
            if c_idx == 0:
                ax_spd.set_ylabel("3D Speed (cm/s)", fontsize=10.5, fontweight="bold")
            if spd_ln is not None:
                ax_spd.legend(handles=[spd_ln], loc="upper right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=7.8)
            ax_spd.tick_params(labelbottom=False)
            _style_clean_axis(ax_spd)

        # ---------------------------------------------------------------------
        # Row 2: Subplot Group 1 (Population Heatmap Ordered by Target A)
        # ---------------------------------------------------------------------
        # Col 0: Target A (Sorted by A)
        ax_hm2_0 = fig.add_subplot(gs[2, 0])
        im0 = ax_hm2_0.imshow(
            mat_A_disp_ordA,
            extent=[time_window_ms[0], time_window_ms[1], n_units - 0.5, -0.5],
            cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest",
        )
        if im_ref is None:
            im_ref = im0
        _draw_col_landmarks(ax_hm2_0, t_start_A, t_acc_A, t_spd_A, t_dec_A, t_end_A, is_first_col=True, show_labels=False)
        if batch_boundary is not None and 0 < batch_boundary < n_units:
            ax_hm2_0.axhline(batch_boundary - 0.5, color="black", lw=2.8, zorder=8)
            ax_hm2_0.axhline(batch_boundary - 0.5, color="gold", ls="--", lw=1.8, zorder=9)
        ax_hm2_0.set_xlim(time_window_ms)
        ax_hm2_0.set_ylim(n_units - 0.5, -0.5)
        ax_hm2_0.set_yticks(y_ticks)
        ax_hm2_0.set_yticklabels([f"u{sorted_uids_A[i]:03d}" for i in y_ticks], fontsize=7.5 if n_units > 30 else 8.5)
        reg_lbl_hm = getattr(dataset, "region_label", "IntA")
        ax_hm2_0.set_ylabel(f"{reg_lbl_hm} Unit (sorted by Target A peak latency)", fontsize=10.5, fontweight="bold")
        ax_hm2_0.set_title("3A. Group 1: Ordered by Target A | Target A (Left Reach)", fontsize=12, fontweight="bold", pad=8)
        ax_hm2_0.tick_params(labelbottom=False)
        _style_clean_axis(ax_hm2_0)

        # Col 1: Target B in Target A Unit Order
        ax_hm2_1 = fig.add_subplot(gs[2, 1])
        ax_hm2_1.imshow(
            mat_B_disp_ordA,
            extent=[time_window_ms[0], time_window_ms[1], n_units - 0.5, -0.5],
            cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest",
        )
        _draw_col_landmarks(ax_hm2_1, t_start_B, t_acc_B, t_spd_B, t_dec_B, t_end_B, is_first_col=False, show_labels=False)
        if batch_boundary is not None and 0 < batch_boundary < n_units:
            ax_hm2_1.axhline(batch_boundary - 0.5, color="black", lw=2.8, zorder=8)
            ax_hm2_1.axhline(batch_boundary - 0.5, color="gold", ls="--", lw=1.8, zorder=9)
            n_rm = batch_boundary
            n_nr = n_units - batch_boundary
            ax_hm2_1.text(
                time_window_ms[1] - 12, (n_rm - 1) / 2.0,
                f"Reach-Modulated (n={n_rm})", color="#1b4d3e", fontsize=8.0,
                fontweight="bold", ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#e8f5e9", edgecolor="#2e7d32", alpha=0.88, lw=1.0),
            )
            ax_hm2_1.text(
                time_window_ms[1] - 12, n_rm + (n_nr - 1) / 2.0,
                f"Non-Reach (n={n_nr})", color="#333333", fontsize=8.0,
                fontweight="bold", ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f5f5", edgecolor="#888888", alpha=0.88, lw=1.0),
            )
        ax_hm2_1.set_xlim(time_window_ms)
        ax_hm2_1.set_ylim(n_units - 0.5, -0.5)
        ax_hm2_1.tick_params(labelleft=False, labelbottom=False)
        ax_hm2_1.set_title("3B. Group 1: Ordered by Target A | Target B in Target A Order", fontsize=12, fontweight="bold", pad=8)
        _style_clean_axis(ax_hm2_1)

        # ---------------------------------------------------------------------
        # Row 3: Subplot Group 2 (Population Heatmap Ordered by Target B)
        # ---------------------------------------------------------------------
        # Col 0: Target A in Target B Unit Order
        ax_hm3_0 = fig.add_subplot(gs[3, 0])
        ax_hm3_0.imshow(
            mat_A_disp_ordB,
            extent=[time_window_ms[0], time_window_ms[1], n_units - 0.5, -0.5],
            cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest",
        )
        _draw_col_landmarks(ax_hm3_0, t_start_A, t_acc_A, t_spd_A, t_dec_A, t_end_A, is_first_col=True, show_labels=False)
        if batch_boundary is not None and 0 < batch_boundary < n_units:
            ax_hm3_0.axhline(batch_boundary - 0.5, color="black", lw=2.8, zorder=8)
            ax_hm3_0.axhline(batch_boundary - 0.5, color="gold", ls="--", lw=1.8, zorder=9)
        ax_hm3_0.set_xlim(time_window_ms)
        ax_hm3_0.set_ylim(n_units - 0.5, -0.5)
        ax_hm3_0.set_yticks(y_ticks)
        ax_hm3_0.set_yticklabels([f"u{sorted_uids_B[i]:03d}" for i in y_ticks], fontsize=7.5 if n_units > 30 else 8.5)
        ax_hm3_0.set_ylabel(f"{reg_lbl_hm} Unit (sorted by Target B peak latency)", fontsize=10.5, fontweight="bold")
        ax_hm3_0.set_title("4A. Group 2: Ordered by Target B | Target A in Target B Order", fontsize=12, fontweight="bold", pad=8)
        ax_hm3_0.set_xlabel("Time from IR Beam Crossing (ms)", fontsize=11, fontweight="bold")
        _style_clean_axis(ax_hm3_0)

        # Col 1: Target B (Sorted by B)
        ax_hm3_1 = fig.add_subplot(gs[3, 1])
        ax_hm3_1.imshow(
            mat_B_disp_ordB,
            extent=[time_window_ms[0], time_window_ms[1], n_units - 0.5, -0.5],
            cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest",
        )
        _draw_col_landmarks(ax_hm3_1, t_start_B, t_acc_B, t_spd_B, t_dec_B, t_end_B, is_first_col=False, show_labels=False)
        if batch_boundary is not None and 0 < batch_boundary < n_units:
            ax_hm3_1.axhline(batch_boundary - 0.5, color="black", lw=2.8, zorder=8)
            ax_hm3_1.axhline(batch_boundary - 0.5, color="gold", ls="--", lw=1.8, zorder=9)
            n_rm = batch_boundary
            n_nr = n_units - batch_boundary
            ax_hm3_1.text(
                time_window_ms[1] - 12, (n_rm - 1) / 2.0,
                f"Reach-Modulated (n={n_rm})", color="#1b4d3e", fontsize=8.0,
                fontweight="bold", ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#e8f5e9", edgecolor="#2e7d32", alpha=0.88, lw=1.0),
            )
            ax_hm3_1.text(
                time_window_ms[1] - 12, n_rm + (n_nr - 1) / 2.0,
                f"Non-Reach (n={n_nr})", color="#333333", fontsize=8.0,
                fontweight="bold", ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f5f5", edgecolor="#888888", alpha=0.88, lw=1.0),
            )
        ax_hm3_1.set_xlim(time_window_ms)
        ax_hm3_1.set_ylim(n_units - 0.5, -0.5)
        ax_hm3_1.tick_params(labelleft=False)
        ax_hm3_1.set_title("4B. Group 2: Ordered by Target B | Target B (Right Reach)", fontsize=12, fontweight="bold", pad=8)
        ax_hm3_1.set_xlabel("Time from IR Beam Crossing (ms)", fontsize=11, fontweight="bold")
        _style_clean_axis(ax_hm3_1)

        # Colorbar spanning Kinematic Traces & Heatmap Groups 1 & 2
        cbar_ax = fig.add_axes([0.915, 0.05, 0.018, 0.85])
        cbar = fig.colorbar(im_ref, cax=cbar_ax)
        cbar.set_label(cb_label, fontsize=11, fontweight="bold")

    # =========================================================================
    # CASE 2: SINGLE-TARGET CONDITION (3 Rows: Colored Pos, Colored Spd, Heatmap)
    # =========================================================================
    else:
        tgt_letter = "A" if n_A > 0 else ("B" if n_B > 0 else None)
        tgt_name = "Target A (Left Reach)" if n_A > 0 else ("Target B (Right Reach)" if n_B > 0 else "All Reaches")
        col_color = COLORS.get("Target A" if n_A > 0 else "Target B", "#1f77b4")
        disp_mat = mat_A_disp_ordA if n_A > 0 else (mat_B_disp_ordB if n_B > 0 else mat_all_disp_A)
        tr_indices = idx_A if n_A > 0 else (idx_B if n_B > 0 else np.arange(dataset.n_trials))
        sorted_uids = sorted_uids_A if n_A > 0 else sorted_uids_B
        t_start = dataset.get_reach_start(tgt_letter)
        t_acc, t_spd, t_dec, t_end = dataset.get_landmarks(tgt_letter)
        p_m_s = _pop_p75_only(disp_mat)

        fig = plt.figure(figsize=(11.5, 12.0))
        gs = gridspec.GridSpec(
            3, 1,
            height_ratios=[1.05, 1.05, 3.7],
            hspace=0.22,
            left=0.10, right=0.87, top=0.88, bottom=0.07
        )

        # Row 1: Normalized Position Colored by Pop P75 Firing Rate
        ax_pos = fig.add_subplot(gs[0, 0])
        pos_ln_c = None
        if norm_pos_all is not None and len(tr_indices) > 0:
            pos_sub = norm_pos_all[tr_indices]
            m_p = np.nanmean(pos_sub, axis=0)
            s_p = np.nanstd(pos_sub, axis=0) / np.sqrt(max(len(pos_sub), 1))
            pos_ln_c = _plot_colored_kin_trace(ax_pos, m_p, s_p, p_m_s, f"Mean Pos (n={len(tr_indices)}; color=Pop P75 FR)")
        _draw_col_landmarks(ax_pos, t_start, t_acc, t_spd, t_dec, t_end, is_first_col=True, show_labels=True)
        ax_pos.set_xlim(time_window_ms)
        ax_pos.set_ylim(-0.08, 1.08)
        ax_pos.set_title(f"1. Forward Hand Position (Color = Pop. P75 FR) | {tgt_name}", fontsize=12.0, fontweight="bold", pad=8)
        ax_pos.set_ylabel("Norm. Position [0–1]", fontsize=10.5, fontweight="bold")
        handles_c, labels_c = ax_pos.get_legend_handles_labels()
        if pos_ln_c is not None:
            handles_c = [pos_ln_c] + handles_c
            labels_c = [pos_ln_c.get_label()] + labels_c
        ax_pos.legend(handles_c, labels_c, loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=7.5, ncol=3)
        ax_pos.tick_params(labelbottom=False)
        _style_clean_axis(ax_pos)

        # Row 2: Speed Colored by Mean Population Firing Rate
        ax_spd = fig.add_subplot(gs[1, 0], sharex=ax_pos)
        spd_ln_c = None
        if spd_all is not None and len(tr_indices) > 0:
            spd_sub = spd_all[tr_indices]
            m_s = np.nanmean(spd_sub, axis=0)
            s_s = np.nanstd(spd_sub, axis=0) / np.sqrt(max(len(spd_sub), 1))
            spd_ln_c = _plot_colored_kin_trace(ax_spd, m_s, s_s, p_m_s, f"Mean Speed (n={len(tr_indices)}; color=Pop P75 FR)", clip_zero=True)
        _draw_col_landmarks(ax_spd, t_start, t_acc, t_spd, t_dec, t_end, is_first_col=True, show_labels=False)
        ax_spd.set_xlim(time_window_ms)
        if max_spd_pop is not None and max_spd_pop > 0:
            ax_spd.set_ylim(0, max_spd_pop)
        ax_spd.set_ylabel("3D Tangential Speed (cm/s)", fontsize=10.5, fontweight="bold")
        ax_spd.set_title(f"2. 3D Tangential Speed (Color = Pop. P75 FR) | {tgt_name}", fontsize=12.0, fontweight="bold", pad=8)
        if spd_ln_c is not None:
            ax_spd.legend(handles=[spd_ln_c], loc="upper right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=8.0)
        ax_spd.tick_params(labelbottom=False)
        _style_clean_axis(ax_spd)

        # Row 3: Heatmap
        ax_hm = fig.add_subplot(gs[2, 0], sharex=ax_pos)
        im = ax_hm.imshow(
            disp_mat,
            extent=[time_window_ms[0], time_window_ms[1], n_units - 0.5, -0.5],
            cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest",
        )
        im_ref = im
        _draw_col_landmarks(ax_hm, t_start, t_acc, t_spd, t_dec, t_end, is_first_col=True, show_labels=False)
        if batch_boundary is not None and 0 < batch_boundary < n_units:
            ax_hm.axhline(batch_boundary - 0.5, color="black", lw=3.0, zorder=8)
            ax_hm.axhline(batch_boundary - 0.5, color="gold", ls="--", lw=2.0, zorder=9)
            n_rm = batch_boundary
            n_nr = n_units - batch_boundary
            ax_hm.text(
                time_window_ms[1] - 12, (n_rm - 1) / 2.0,
                f"Reach-Modulated (n={n_rm})", color="#1b4d3e", fontsize=8.5,
                fontweight="bold", ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#e8f5e9", edgecolor="#2e7d32", alpha=0.85, lw=1.0),
            )
            ax_hm.text(
                time_window_ms[1] - 12, n_rm + (n_nr - 1) / 2.0,
                f"Non-Reach (n={n_nr})", color="#333333", fontsize=8.5,
                fontweight="bold", ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f5f5", edgecolor="#888888", alpha=0.85, lw=1.0),
            )
        ax_hm.set_xlim(time_window_ms)
        ax_hm.set_ylim(n_units - 0.5, -0.5)
        ax_hm.set_xlabel("Time from IR Beam Crossing (ms)", fontsize=11, fontweight="bold")
        sort_lbl = "Target A" if n_A > 0 else ("Target B" if n_B > 0 else "All Reaches")
        reg_lbl_hm = getattr(dataset, "region_label", "IntA")
        ax_hm.set_ylabel(f"{reg_lbl_hm} Unit (sorted by {sort_lbl} peak response latency)", fontsize=11, fontweight="bold")
        ax_hm.set_yticks(y_ticks)
        ax_hm.set_yticklabels([f"u{sorted_uids[i]:03d}" for i in y_ticks], fontsize=7.5 if n_units > 30 else 8.5)
        _style_clean_axis(ax_hm)

        cbar_ax = fig.add_axes([0.90, 0.08, 0.02, 0.78])
        cbar = fig.colorbar(im_ref, cax=cbar_ax)
        cbar.set_label(cb_label, fontsize=11, fontweight="bold")

    # Consolidated Single Header
    cond_title = dataset.condition_label
    br_tag = dataset.get_br_condition_tag()
    if len(cond_title) > 65:
        cond_title = cond_title[:62] + "..."
    blank_str = f" | Stim Blanking: [{b0:+.0f}, {b1:+.0f}] ms" if blank_win is not None else ""
    reg_lbl_hm = getattr(dataset, "region_label", "IntA")
    fig.suptitle(
        f"{reg_lbl_hm} Population Firing Rates ({metric_name}) [{br_tag}] | Monkey {dataset.monkey}\n"
        f"{cond_title} | n = {n_units} units{blank_str}\n"
        f"{title_batch_str} | Pre-Reach Baseline Reference: [{baseline_window_ms[0]:.0f}, {baseline_window_ms[1]:.0f}] ms",
        fontsize=12.5,
        fontweight="bold",
        y=0.985 if has_both else 0.965,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  [saved] Population Firing Rate Heatmap -> {out_path.name}")


def _align_trials_to_timebase(
    src_t: np.ndarray,
    src_mat: np.ndarray,
    ref_t: np.ndarray,
) -> np.ndarray:
    """Interpolate a (n_trials, n_t) array onto ref_t if time grids differ."""
    if src_mat is None or src_mat.size == 0:
        return np.empty((0, len(ref_t)), dtype=float)
    if len(src_t) == len(ref_t) and np.allclose(src_t, ref_t, atol=1e-6):
        return np.asarray(src_mat, dtype=float)
    out = np.full((src_mat.shape[0], len(ref_t)), np.nan, dtype=float)
    for i in range(src_mat.shape[0]):
        row = np.asarray(src_mat[i], dtype=float)
        valid = np.isfinite(row) & np.isfinite(src_t)
        if np.sum(valid) >= 2:
            out[i] = np.interp(ref_t, src_t[valid], row[valid], left=np.nan, right=np.nan)
    return out


def plot_inta_speed_comparison(
    ctrl_dataset: IntAReachingDataset,
    stim_datasets: Sequence[IntAReachingDataset],
    out_path: Path,
    time_window_ms: Tuple[float, float] = WIN_PLOT_MS,
) -> None:
    """
    Compare 3D tangential reach speed between Control and Stimulation condition(s):
      - Row 1: 3D Tangential Speed (cm/s, Mean +/- SEM) for Control and Stim condition(s).
      - Row 2: Speed Difference (Delta Speed = Control - Stim, cm/s) with propagated +/- SEM,
               y = 0 reference line, pointwise Welch's t-test significance (p < 0.05),
               and peak braking / acceleration summary.
    """
    if ctrl_dataset is None or not stim_datasets:
        return

    ctrl_spd_all = ctrl_dataset.kinematics.get("speed")
    ctrl_t = np.asarray(ctrl_dataset.t_beh_ms, dtype=float)
    if ctrl_spd_all is None or ctrl_spd_all.size == 0 or ctrl_t.size == 0:
        return

    t_mask = (ctrl_t >= time_window_ms[0]) & (ctrl_t <= time_window_ms[1])
    if not np.any(t_mask):
        return
    t_sub = ctrl_t[t_mask]

    # Discover whether Target A, Target B, or both have trials
    def _has_target(tgt: str) -> bool:
        if np.any(ctrl_dataset.target_labels == tgt):
            for sds in stim_datasets:
                if np.any(sds.target_labels == tgt) and sds.kinematics.get("speed") is not None:
                    return True
        return False

    has_A = _has_target("A")
    has_B = _has_target("B")
    has_both = has_A and has_B

    if has_both:
        col_defs = [
            (0, "Target A (Left Reaches)", "A"),
            (1, "Target B (Right Reaches)", "B"),
        ]
    elif has_A or has_B:
        tgt_only = "A" if has_A else "B"
        lbl_only = "Target A (Left Reaches)" if has_A else "Target B (Right Reaches)"
        col_defs = [(0, lbl_only, tgt_only)]
    else:
        col_defs = [(0, "All Reaches", None)]

    n_cols = len(col_defs)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=n_cols,
        figsize=(16.5 if n_cols == 2 else 10.5, 9.5),
        sharex="col",
        squeeze=False,
    )

    stim_palette = ["#0072B2", "#E69F00", "#56B4E9", "#CC79A7", "#D55E00", "#009E73"]
    if len(stim_datasets) > len(stim_palette):
        cmap_s = plt.get_cmap("viridis")
        stim_colors = [
            cmap_s(0.10 + 0.75 * (i / max(len(stim_datasets) - 1, 1)))
            for i in range(len(stim_datasets))
        ]
    else:
        stim_colors = stim_palette[:len(stim_datasets)]

    ctrl_tag = ctrl_dataset.get_br_condition_tag()

    def _clean_short_label(ds: IntAReachingDataset) -> str:
        lbl = ds.condition_label
        if len(lbl) > 36:
            lbl = lbl[:33] + "..."
        return f"{lbl} [{ds.get_br_condition_tag()}]"

    global_spd_max = 0.0
    global_diff_abs = 5.0

    for c_idx, col_title, tgt in col_defs:
        ax_spd = axes[0, c_idx]
        ax_diff = axes[1, c_idx]

        idx_ctrl = np.flatnonzero(ctrl_dataset.target_labels == tgt) if tgt is not None else np.arange(ctrl_dataset.n_trials)
        if len(idx_ctrl) == 0:
            continue

        ctrl_mat = np.asarray(ctrl_spd_all[idx_ctrl], dtype=float)[:, t_mask]
        n_ctrl_valid = np.sum(np.isfinite(ctrl_mat), axis=0)
        m_ctrl = np.nanmean(ctrl_mat, axis=0)
        sd_ctrl = np.nanstd(ctrl_mat, axis=0, ddof=1) if len(idx_ctrl) > 1 else np.zeros_like(m_ctrl)
        sem_ctrl = np.where(n_ctrl_valid > 0, sd_ctrl / np.sqrt(np.maximum(n_ctrl_valid, 1)), np.nan)

        if np.any(np.isfinite(m_ctrl)):
            global_spd_max = max(global_spd_max, float(np.nanmax(m_ctrl + np.nan_to_num(sem_ctrl, nan=0.0))))

        # Plot Control Mean +/- SEM
        ctrl_lbl = f"Control [{ctrl_tag}] (n={len(idx_ctrl)})"
        ax_spd.plot(t_sub, m_ctrl, color="#222222", lw=2.6, ls="--", zorder=5, label=ctrl_lbl)
        valid_c = np.isfinite(m_ctrl) & np.isfinite(sem_ctrl)
        if np.any(valid_c):
            ax_spd.fill_between(
                t_sub,
                np.maximum(0.0, m_ctrl - sem_ctrl),
                m_ctrl + sem_ctrl,
                where=valid_c,
                color="#222222",
                alpha=0.14,
                lw=0,
            )

        t_acc_c, t_spd_c, t_dec_c, t_end_c = ctrl_dataset.get_landmarks_for_trials(idx_ctrl, target_fallback=tgt)

        # Plot each Stim condition & Control - Stim difference
        sig_masks: List[Tuple[str, Any, np.ndarray]] = []

        for s_i, stim_ds in enumerate(stim_datasets):
            stim_spd_raw = stim_ds.kinematics.get("speed")
            if stim_spd_raw is None or stim_spd_raw.size == 0:
                continue
            idx_stim = np.flatnonzero(stim_ds.target_labels == tgt) if tgt is not None else np.arange(stim_ds.n_trials)
            if len(idx_stim) == 0:
                continue

            stim_aligned_full = _align_trials_to_timebase(
                np.asarray(stim_ds.t_beh_ms, dtype=float),
                np.asarray(stim_spd_raw[idx_stim], dtype=float),
                ctrl_t,
            )
            stim_mat = stim_aligned_full[:, t_mask]
            n_stim_valid = np.sum(np.isfinite(stim_mat), axis=0)
            m_stim = np.nanmean(stim_mat, axis=0)
            sd_stim = np.nanstd(stim_mat, axis=0, ddof=1) if len(idx_stim) > 1 else np.zeros_like(m_stim)
            sem_stim = np.where(n_stim_valid > 0, sd_stim / np.sqrt(np.maximum(n_stim_valid, 1)), np.nan)

            if np.any(np.isfinite(m_stim)):
                global_spd_max = max(global_spd_max, float(np.nanmax(m_stim + np.nan_to_num(sem_stim, nan=0.0))))

            s_col = stim_colors[s_i]
            s_lbl = f"{_clean_short_label(stim_ds)} (n={len(idx_stim)})"
            ax_spd.plot(t_sub, m_stim, color=s_col, lw=2.3, zorder=4, label=s_lbl)
            valid_s = np.isfinite(m_stim) & np.isfinite(sem_stim)
            if np.any(valid_s):
                ax_spd.fill_between(
                    t_sub,
                    np.maximum(0.0, m_stim - sem_stim),
                    m_stim + sem_stim,
                    where=valid_s,
                    color=s_col,
                    alpha=0.20,
                    lw=0,
                )

            # Control - Stim difference & propagated SEM
            diff_m = m_ctrl - m_stim
            diff_sem = np.sqrt(np.square(sem_ctrl) + np.square(sem_stim))
            valid_d = np.isfinite(diff_m) & np.isfinite(diff_sem)

            if np.any(valid_d):
                global_diff_abs = max(
                    global_diff_abs,
                    float(np.nanmax(np.abs(diff_m[valid_d]) + np.nan_to_num(diff_sem[valid_d], nan=0.0))),
                )

            diff_lbl = f"Control − {stim_ds.get_br_condition_tag()}"
            ax_diff.plot(t_sub, diff_m, color=s_col, lw=2.4, zorder=4, label=diff_lbl)
            if np.any(valid_d):
                ax_diff.fill_between(
                    t_sub,
                    diff_m - diff_sem,
                    diff_m + diff_sem,
                    where=valid_d,
                    color=s_col,
                    alpha=0.22,
                    lw=0,
                )

            # Pointwise Welch's t-test (Control vs Stim)
            p_vals = np.ones(len(t_sub), dtype=float)
            for j in range(len(t_sub)):
                c_col = ctrl_mat[:, j]
                s_col_vals = stim_mat[:, j]
                c_col = c_col[np.isfinite(c_col)]
                s_col_vals = s_col_vals[np.isfinite(s_col_vals)]
                if len(c_col) >= 3 and len(s_col_vals) >= 3:
                    try:
                        _, p_j = stats.ttest_ind(c_col, s_col_vals, equal_var=False)
                        if np.isfinite(p_j):
                            p_vals[j] = float(p_j)
                    except Exception:
                        pass
            sig_mask = (p_vals < 0.05) & valid_d
            sig_masks.append((stim_ds.get_br_condition_tag(), s_col, sig_mask))

        # Landmarks & stim train duration shading (when 1 stim condition)
        for ax in (ax_spd, ax_diff):
            ax.axvspan(ctrl_dataset.get_reach_start(tgt), t_end_c, color="mediumseagreen", alpha=0.07)
            ax.axvline(0, color="red", ls="--", lw=1.5, label="Stim / IR Onset (t=0)" if ax is ax_spd else None)
            ax.axvline(t_spd_c, color="#7570b3", ls=":", lw=1.4, label=f"Ctrl Peak Spd ({t_spd_c:.0f} ms)" if ax is ax_spd else None)
            ax.axvline(t_end_c, color="forestgreen", ls="-.", lw=1.4, label=f"Ctrl Endpoint ({t_end_c:.0f} ms)" if ax is ax_spd else None)
            if len(stim_datasets) == 1 and stim_datasets[0].stim_dur_ms > 0:
                sdur = stim_datasets[0].stim_dur_ms
                ax.axvspan(
                    0.0, sdur, color="gold", alpha=0.16, zorder=1,
                    label=f"Stim Train ({sdur:.0f} ms)" if ax is ax_spd else None,
                )

        ax_spd.set_xlim(time_window_ms)
        ax_spd.set_title(f"1. 3D Tangential Speed (Control vs. Stim) | {col_title}", fontsize=11.5, fontweight="bold", pad=8)
        if c_idx == 0:
            ax_spd.set_ylabel("3D Tangential Speed (cm/s)", fontsize=10.5, fontweight="bold")
        ax_spd.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", fontsize=8.0)
        ax_spd.tick_params(labelbottom=False)
        _style_clean_axis(ax_spd)

        # Row 2 formatting
        ax_diff.axhline(0.0, color="#333333", ls="--", lw=1.3, zorder=2)
        ax_diff.set_xlim(time_window_ms)
        ax_diff.set_title(f"2. Speed Difference (Control − Stim) | {col_title}", fontsize=11.5, fontweight="bold", pad=8)
        if c_idx == 0:
            ax_diff.set_ylabel("Δ Speed (Ctrl − Stim, cm/s)", fontsize=10.5, fontweight="bold")
        ax_diff.set_xlabel("Time from IR Beam Crossing / Stim Onset (ms)", fontsize=10.5, fontweight="bold")
        ax_diff.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", fontsize=8.0)
        _style_clean_axis(ax_diff)

        # Store per-column metadata for unified Y limits & significance bars
        ax_diff._sig_masks = sig_masks  # type: ignore[attr-defined]

    # Apply consistent Y-axis limits across target columns & draw significance strips
    y_spd_top = max(global_spd_max * 1.15, 25.0)
    y_diff_lim = max(global_diff_abs * 1.30, 10.0)
    for c_idx, _, _ in col_defs:
        ax_spd = axes[0, c_idx]
        ax_diff = axes[1, c_idx]
        ax_spd.set_ylim(0.0, y_spd_top)
        ax_diff.set_ylim(-y_diff_lim, y_diff_lim)

        sig_masks = getattr(ax_diff, "_sig_masks", [])
        n_active_sig = sum(1 for _, _, m in sig_masks if np.any(m))
        active_idx = 0
        for _, col_sig, mask_sig in sig_masks:
            if np.any(mask_sig):
                y_bar = -y_diff_lim * (0.95 - active_idx * 0.045)
                t_sig = t_sub[mask_sig]
                dt_bin = float(np.median(np.diff(t_sub))) if len(t_sub) > 1 else 10.0
                for ts in t_sig:
                    ax_diff.plot([ts - 0.45 * dt_bin, ts + 0.45 * dt_bin], [y_bar, y_bar], color=col_sig, lw=3.0, solid_capstyle="butt")
                active_idx += 1

        bottom_offset = 0.03 + (n_active_sig * 0.028 if n_active_sig > 0 else 0.0)
        if n_active_sig > 0:
            ax_diff.text(
                0.015, bottom_offset, "Bottom bar: p < 0.05 (Welch t-test)",
                transform=ax_diff.transAxes, fontsize=7.6, color="#444444", va="bottom", ha="left",
            )
            neg_lbl_y = bottom_offset + 0.055
        else:
            neg_lbl_y = 0.04

        ax_diff.text(
            0.015, 0.96, "+ (> 0): Stim slowed reach",
            transform=ax_diff.transAxes, fontsize=8.0, fontweight="bold",
            color="#444444", va="top", ha="left",
        )
        ax_diff.text(
            0.015, neg_lbl_y, "− (< 0): Stim faster than Control",
            transform=ax_diff.transAxes, fontsize=8.0, fontweight="bold",
            color="#444444", va="bottom", ha="left",
        )

    stim_tags_str = ", ".join(ds.get_br_condition_tag() for ds in stim_datasets)
    fig.suptitle(
        f"Reaching Speed Comparison: Control [{ctrl_tag}] vs. Stim [{stim_tags_str}] | {ctrl_dataset.session_name or ctrl_dataset.monkey}\n"
        f"Top: 3D Tangential Speed (Mean ± SEM) | Bottom: Control − Stim Difference (Mean ± Propagated SEM)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] Speed Comparison (Control vs Stim) -> {out_path.name}")


def plot_inta_3d_path_population_overlay(
    dataset: IntAReachingDataset,
    out_path: Path,
    df_stats: Optional[pd.DataFrame] = None,
    baseline_window_ms: Tuple[float, float] = BASELINE_WIN_MS,
) -> None:
    """
    Overlay IntA unit population activity onto the median 3D reach trajectory (Task Frame, mm):
      - Separate figure per condition (Control vs Stim each plotted cleanly on its own path).
      - Side-by-side Target A (Left Reaches) and Target B (Right Reaches) columns when both exist.
      - 4 Rows per Target:
          * Row 0: Isometric 3D Trajectory (Lateral X, Forward Reach Y, Vertical Height Z in mm)
          * Row 1: Top-Down Projection (Lateral X vs Forward Reach Y, mm) — tight 1:1 metric framing
          * Row 2: Side / Sagittal Projection (Forward Reach Y vs Vertical Height Z, mm)
          * Row 3: Spatial Peak Recruitment Density (% of units peaking vs Forward Reach Y, mm)
      - Visual encoding:
          * Color Ribbon = Mean Normalized Firing Rate [0-1] across Reach-Modulated units (GnBu colormap)
          * Dark outer casing + variable ribbon thickness driven by local unit peak recruitment density
          * Blanking window rendered subtly as a thin dotted gray line with Stim On / Off markers
      - Output: PNG only.
    """
    xyz_all = dataset.kinematics.get("xyz_3d")
    if xyz_all is None or xyz_all.size == 0 or not np.any(np.isfinite(xyz_all)):
        print(f"  [skip] 3D path population overlay ({dataset.get_br_condition_tag()}): no 3D DLC coordinates available.")
        return

    if len(dataset.unit_ids) == 0:
        return

    if df_stats is None:
        df_stats = compute_inta_population_modulation_stats(dataset)

    idx_A = np.flatnonzero(dataset.target_labels == "A")
    idx_B = np.flatnonzero(dataset.target_labels == "B")

    def _has_finite_xyz(idxs: np.ndarray) -> bool:
        return len(idxs) > 0 and np.any(np.isfinite(xyz_all[idxs]))

    has_A = _has_finite_xyz(idx_A)
    has_B = _has_finite_xyz(idx_B)
    has_both = has_A and has_B

    if has_both:
        col_defs = [
            (0, "Target A (Left Reaches)", "A", idx_A),
            (1, "Target B (Right Reaches)", "B", idx_B),
        ]
    elif has_A or has_B:
        tgt_only = "A" if has_A else "B"
        idx_only = idx_A if has_A else idx_B
        lbl_only = "Target A (Left Reaches)" if has_A else "Target B (Right Reaches)"
        col_defs = [(0, lbl_only, tgt_only, idx_only)]
    else:
        col_defs = [(0, "All Reaches", None, np.arange(dataset.n_trials))]

    # Select Reach-Modulated batch (fall back to all active units if none exceed threshold)
    rm_rows = df_stats[df_stats["is_reach_modulated"] == True]
    if len(rm_rows) > 0:
        pop_uids = [int(u) for u in rm_rows["unit_id"].tolist()]
        batch_label = f"Reach-Modulated (n={len(pop_uids)} units, MI > {REACH_MODULATION_THRESHOLD:.1f})"
    else:
        act_rows = df_stats[df_stats["peak_fr_hz"] >= 1.0]
        pop_uids = [int(u) for u in (act_rows["unit_id"].tolist() if len(act_rows) > 0 else df_stats["unit_id"].tolist())]
        batch_label = f"Active Population (n={len(pop_uids)} units; 0 units > MI threshold)"

    t_beh = np.asarray(dataset.t_beh_ms, dtype=float)
    blank_win = dataset.blank_win_ms
    b0, b1 = blank_win if blank_win is not None else (None, None)

    t_grid = np.arange(-460.0, 460.0 + 1.0, BIN_PSTH_MS)
    ref_mask = (t_grid >= -450.0) & (t_grid <= 450.0)
    if blank_win is not None:
        ref_mask = ref_mask & ((t_grid < b0) | (t_grid > b1))

    def _compute_target_payload(tr_idx: np.ndarray, t_path_max: float):
        """Return fine median 3D path, normalized population FR ribbon, and spatial recruitment density."""
        xyz_sub = xyz_all[tr_idx]  # (n_tr, n_t_beh, 3)
        win_beh_range = (t_beh >= REACH_START_MS) & (t_beh <= t_path_max)
        # Filter out flat/untracked trials before computing median trajectory
        moving_rows = []
        for r_i in range(xyz_sub.shape[0]):
            seg_r = xyz_sub[r_i, win_beh_range, :]
            fin_r = np.all(np.isfinite(seg_r), axis=1)
            if np.sum(fin_r) >= 3:
                span_max = float(np.max(np.ptp(seg_r[fin_r], axis=0)))
                if span_max >= 1.0:
                    moving_rows.append(xyz_sub[r_i])
        n_tracked_3d = len(moving_rows)
        if n_tracked_3d == 0:
            return None
        xyz_med = np.nanmedian(np.stack(moving_rows, axis=0), axis=0)  # (n_t_beh, 3)

        win_mask_beh = (t_beh >= REACH_START_MS) & (t_beh <= t_path_max) & np.all(np.isfinite(xyz_med), axis=1)
        if np.sum(win_mask_beh) < 3:
            return None

        t_win_beh = t_beh[win_mask_beh]
        xyz_win = xyz_med[win_mask_beh]

        unit_norm_list = []
        peak_t_list: List[float] = []
        peak_y_list: List[float] = []

        for uid in pop_uids:
            tr_spikes = dataset.unit_spikes.get(uid, [])
            if not tr_spikes:
                continue
            rates_tr = [smooth_spike_train(tr_spikes[tr], t_grid, sigma_ms=SIGMA_PSTH_MS) for tr in tr_idx if tr < len(tr_spikes)]
            if not rates_tr:
                continue
            mean_fr = np.nanmean(np.asarray(rates_tr, dtype=float), axis=0)

            # Min-max normalize firing rate [0, 1] across valid peri-reach range (matching heatmap normalized_fr)
            ref_vals = mean_fr[ref_mask] if np.any(ref_mask) else mean_fr
            fin_ref = ref_vals[np.isfinite(ref_vals)]
            if fin_ref.size == 0:
                continue
            fr_min = float(np.min(fin_ref))
            fr_max = float(np.max(fin_ref))
            denom = fr_max - fr_min
            if denom <= 1e-6:
                continue
            norm_curve = np.clip((mean_fr - fr_min) / denom, 0.0, 1.0)
            unit_norm_list.append(norm_curve)

            # Unit peak timing & Forward-Y position along median reach path (excluding blanking)
            pk_search = (t_grid >= float(t_win_beh[0])) & (t_grid <= float(t_win_beh[-1]))
            if blank_win is not None:
                pk_search = pk_search & ((t_grid < b0) | (t_grid > b1))
            if np.any(pk_search) and fr_max >= 2.0:
                sub_t = t_grid[pk_search]
                sub_fr = mean_fr[pk_search]
                t_pk = float(sub_t[int(np.nanargmax(sub_fr))])
                y_pk = float(np.interp(t_pk, t_win_beh, xyz_win[:, 1]))
                peak_t_list.append(t_pk)
                peak_y_list.append(y_pk)

        if not unit_norm_list:
            return None

        pop_norm_grid = np.nanmean(np.vstack(unit_norm_list), axis=0)

        # Smooth 2 ms trajectory grid for ribbon rendering
        t_fine = np.arange(float(t_win_beh[0]), float(t_win_beh[-1]) + 0.5, 2.0)
        x_fine = np.interp(t_fine, t_win_beh, xyz_win[:, 0])
        y_fine = np.interp(t_fine, t_win_beh, xyz_win[:, 1])
        z_fine = np.interp(t_fine, t_win_beh, xyz_win[:, 2])
        pop_norm_fine = np.interp(t_fine, t_grid, pop_norm_grid)

        # Temporal peak recruitment density along path (Gaussian KDE sigma=22 ms) for ribbon swelling
        if peak_t_list:
            pk_t_arr = np.asarray(peak_t_list, dtype=float)
            dens_t = np.mean(np.exp(-0.5 * ((t_fine[:, None] - pk_t_arr[None, :]) / 22.0) ** 2), axis=1)
            d_max = float(np.max(dens_t))
            dens_norm_fine = dens_t / d_max if d_max > 1e-6 else np.zeros_like(dens_t)
        else:
            dens_norm_fine = np.zeros_like(t_fine)

        # Trial snippets clipped to exact path window for faint context
        trials_win = []
        for k_tr in range(xyz_sub.shape[0]):
            tr_arr = xyz_sub[k_tr, win_mask_beh, :]
            if np.sum(np.all(np.isfinite(tr_arr), axis=1)) >= 3:
                trials_win.append(tr_arr)

        return {
            "t_win_beh": t_win_beh,
            "xyz_win": xyz_win,
            "t_fine": t_fine,
            "x_fine": x_fine,
            "y_fine": y_fine,
            "z_fine": z_fine,
            "pop_norm_fine": pop_norm_fine,
            "dens_norm_fine": dens_norm_fine,
            "peak_y_arr": np.asarray(peak_y_list, dtype=float),
            "peak_t_arr": np.asarray(peak_t_list, dtype=float),
            "trials_win": trials_win,
            "n_tracked_3d": n_tracked_3d,
        }

    # Precompute target payloads & dynamic range for GnBu colorbar
    payloads: Dict[int, Dict[str, Any]] = {}
    active_col_defs = []
    all_active_vals = []
    for _, col_title, tgt, tr_idx in col_defs:
        t_acc, t_spd, t_dec, t_end = dataset.get_landmarks_for_trials(tr_idx, target_fallback=tgt)
        t_path_max = float(min(max(t_end + 120.0, 260.0), 450.0))
        pay = _compute_target_payload(tr_idx, t_path_max=t_path_max)
        if pay is not None:
            new_idx = len(active_col_defs)
            active_col_defs.append((new_idx, col_title, tgt, tr_idx))
            pay["landmarks"] = (t_acc, t_spd, t_dec, t_end)
            payloads[new_idx] = pay
            vals = pay["pop_norm_fine"]
            if blank_win is not None:
                mt = pay["t_fine"]
                vals = vals[(mt < b0) | (mt > b1)]
            fin = vals[np.isfinite(vals)]
            if fin.size > 0:
                all_active_vals.append(fin)
    col_defs = active_col_defs

    if not payloads:
        print(f"  [skip] 3D path population overlay ({dataset.get_br_condition_tag()}): insufficient finite 3D/neural data.")
        return

    if all_active_vals:
        concat_v = np.concatenate(all_active_vals)
        v_lo = max(0.0, round(float(np.nanpercentile(concat_v, 2)) - 0.03, 2))
        v_hi = min(1.0, round(float(np.nanpercentile(concat_v, 99)) + 0.03, 2))
        if v_hi - v_lo < 0.15:
            v_lo, v_hi = 0.0, 1.0
    else:
        v_lo, v_hi = 0.0, 1.0

    norm = Normalize(vmin=v_lo, vmax=v_hi)
    cmap_obj = plt.get_cmap("GnBu")

    n_cols = len(col_defs)
    fig = plt.figure(figsize=(15.5 if n_cols == 2 else 9.5, 16.5))
    gs = gridspec.GridSpec(
        4, n_cols,
        height_ratios=[1.45, 1.05, 0.95, 0.55],
        hspace=0.30,
        wspace=0.22 if n_cols == 2 else 0.14,
        left=0.07, right=0.87, top=0.855, bottom=0.055,
    )

    def _compute_tight_bounds(arrays: Sequence[np.ndarray], pad_mm: float = 20.0, min_span: float = 80.0) -> Tuple[float, float]:
        pts = np.concatenate([a[np.isfinite(a)] for a in arrays if a.size > 0])
        if pts.size == 0:
            return -50.0, 50.0
        lo, hi = float(np.min(pts)) - pad_mm, float(np.max(pts)) + pad_mm
        span = hi - lo
        if span < min_span:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - 0.5 * min_span, mid + 0.5 * min_span
        return lo, hi

    def _draw_ribbon(ax, x_arr, y_arr, pay, is_3d=False, z_arr=None):
        """Draw dark-outlined GnBu ribbon (variable width from peak recruitment) with subtle dotted blanking."""
        t_f = pay["t_fine"]
        pop_v = pay["pop_norm_fine"]
        dens_v = pay["dens_norm_fine"]

        mid_t = 0.5 * (t_f[:-1] + t_f[1:])
        mid_val = 0.5 * (pop_v[:-1] + pop_v[1:])
        mid_dens = 0.5 * (dens_v[:-1] + dens_v[1:])

        if blank_win is not None:
            in_blank = (mid_t >= b0) & (mid_t <= b1)
        else:
            in_blank = np.zeros(len(mid_t), dtype=bool)
        active_seg = ~in_blank

        core_w = 4.2 + 5.0 * mid_dens
        outer_w = core_w + 2.4

        if is_3d and z_arr is not None:
            core_3d = 3.2 + 3.6 * mid_dens
            outer_3d = core_3d + 2.0
            pts = np.column_stack([x_arr, y_arr, z_arr]).reshape(-1, 1, 3)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            if np.any(active_seg):
                lc_out = Line3DCollection(segs[active_seg], colors="#222222", linewidths=outer_3d[active_seg], capstyle="round", alpha=0.85, zorder=3)
                ax.add_collection3d(lc_out)
                lc = Line3DCollection(segs[active_seg], cmap=cmap_obj, norm=norm, linewidths=core_3d[active_seg], capstyle="round", zorder=4)
                lc.set_array(mid_val[active_seg])
                ax.add_collection3d(lc)
            if np.any(in_blank):
                lc_b = Line3DCollection(segs[in_blank], colors="#777777", linewidths=2.0, linestyles="dotted", alpha=0.85, zorder=3)
                ax.add_collection3d(lc_b)
        else:
            pts = np.column_stack([x_arr, y_arr]).reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            if np.any(active_seg):
                lc_out = LineCollection(segs[active_seg], colors="#222222", linewidths=outer_w[active_seg], capstyle="round", alpha=0.85, zorder=3)
                ax.add_collection(lc_out)
                lc = LineCollection(segs[active_seg], cmap=cmap_obj, norm=norm, linewidths=core_w[active_seg], capstyle="round", zorder=4)
                lc.set_array(mid_val[active_seg])
                ax.add_collection(lc)
            if np.any(in_blank):
                lc_b = LineCollection(segs[in_blank], colors="#777777", linewidths=2.2, linestyles="dotted", alpha=0.85, zorder=3)
                ax.add_collection(lc_b)

    for c_idx, col_title, tgt, tr_idx in col_defs:
        if c_idx not in payloads:
            continue
        pay = payloads[c_idx]
        t_f = pay["t_fine"]
        xf, yf, zf = pay["x_fine"], pay["y_fine"], pay["z_fine"]
        t_acc, t_spd, t_dec, t_end = pay["landmarks"]

        # Tight bounds anchored cleanly to the median reach trajectory
        x_lo, x_hi = _compute_tight_bounds([xf], pad_mm=22.0, min_span=90.0)
        y_lo, y_hi = _compute_tight_bounds([yf], pad_mm=20.0, min_span=120.0)
        z_lo, z_hi = _compute_tight_bounds([zf], pad_mm=20.0, min_span=90.0)

        lm_specs = [
            ("Start (-200 ms)", float(t_f[0]), "s", "#222222", 52),
            ("t=0 (IR / Stim)", 0.0, "D", "crimson", 64),
            ("Peak Speed", float(t_spd), "^", "#7570b3", 72),
            ("Endpoint", float(t_end), "*", "forestgreen", 130),
        ]

        # ---------------------------------------------------------------------
        # Row 0: 3D Median Trajectory (tight box, proportional aspect)
        # ---------------------------------------------------------------------
        ax3d = fig.add_subplot(gs[0, c_idx], projection="3d")
        for tr_arr in pay["trials_win"]:
            fin = np.all(np.isfinite(tr_arr), axis=1)
            ax3d.plot(tr_arr[fin, 0], tr_arr[fin, 1], tr_arr[fin, 2], color="#888888", alpha=0.18, lw=0.75, zorder=1)

        _draw_ribbon(ax3d, xf, yf, pay, is_3d=True, z_arr=zf)

        for _, t_lm, mk, col_lm, sz_lm in lm_specs:
            if float(t_f[0]) <= t_lm <= float(t_f[-1]):
                xl = float(np.interp(t_lm, t_f, xf))
                yl = float(np.interp(t_lm, t_f, yf))
                zl = float(np.interp(t_lm, t_f, zf))
                ax3d.scatter([xl], [yl], [zl], marker=mk, s=sz_lm, color=col_lm, edgecolor="white", linewidth=0.8, depthshade=False, zorder=8)

        if blank_win is not None and dataset.stim_dur_ms > 0:
            t_off = float(dataset.stim_dur_ms)
            if float(t_f[0]) <= t_off <= float(t_f[-1]):
                ax3d.scatter(
                    [float(np.interp(t_off, t_f, xf))],
                    [float(np.interp(t_off, t_f, yf))],
                    [float(np.interp(t_off, t_f, zf))],
                    marker="o", s=58, facecolors="none", edgecolors="#d95f02", linewidths=1.8, depthshade=False, zorder=8,
                )

        ax3d.set_xlim(x_lo, x_hi)
        ax3d.set_ylim(y_lo, y_hi)
        ax3d.set_zlim(z_lo, z_hi)
        ax3d.set_box_aspect((max(x_hi - x_lo, 1.0), max(y_hi - y_lo, 1.0), max(z_hi - z_lo, 1.0)))
        ax3d.view_init(elev=22, azim=-58)
        n_3d_tr = int(pay.get("n_tracked_3d", len(tr_idx)))
        tr_sub_txt = f"n={len(tr_idx)} reaches" if n_3d_tr == len(tr_idx) else f"n={len(tr_idx)} reaches; 3D path from {n_3d_tr} tracked"
        ax3d.set_title(f"1. 3D Median Path & Population Activity | {col_title}\n({tr_sub_txt})", fontsize=11.0, fontweight="bold", pad=8)
        ax3d.set_xlabel("Lateral X (mm)", fontsize=8.8, labelpad=4)
        ax3d.set_ylabel("Forward Y (mm)", fontsize=8.8, labelpad=4)
        ax3d.set_zlabel("Height Z (mm)", fontsize=8.8, labelpad=4)
        ax3d.tick_params(labelsize=7.8)

        # ---------------------------------------------------------------------
        # Row 1: Top-Down View (X-Y, tight equal box so reach fills the panel!)
        # ---------------------------------------------------------------------
        ax_xy = fig.add_subplot(gs[1, c_idx])
        ax_xy.set_facecolor("#f7f9fb")
        for tr_arr in pay["trials_win"]:
            fin = np.all(np.isfinite(tr_arr), axis=1)
            ax_xy.plot(tr_arr[fin, 0], tr_arr[fin, 1], color="#888888", alpha=0.22, lw=0.8, zorder=1)

        _draw_ribbon(ax_xy, xf, yf, pay, is_3d=False)

        for _, t_lm, mk, col_lm, sz_lm in lm_specs:
            if float(t_f[0]) <= t_lm <= float(t_f[-1]):
                xl = float(np.interp(t_lm, t_f, xf))
                yl = float(np.interp(t_lm, t_f, yf))
                ax_xy.scatter([xl], [yl], marker=mk, s=sz_lm, color=col_lm, edgecolor="white", linewidth=0.8, zorder=8)

        if blank_win is not None and dataset.stim_dur_ms > 0:
            t_off = float(dataset.stim_dur_ms)
            if float(t_f[0]) <= t_off <= float(t_f[-1]):
                ax_xy.scatter(
                    [float(np.interp(t_off, t_f, xf))],
                    [float(np.interp(t_off, t_f, yf))],
                    marker="o", s=65, facecolors="none", edgecolors="#d95f02", linewidths=2.0, zorder=8,
                )

        # Symmetric padding around reach in X-Y with 1:1 box scaling
        xy_span = max(x_hi - x_lo, y_hi - y_lo)
        x_mid, y_mid = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
        ax_xy.set_xlim(x_mid - 0.5 * xy_span, x_mid + 0.5 * xy_span)
        ax_xy.set_ylim(y_mid - 0.5 * xy_span, y_mid + 0.5 * xy_span)
        ax_xy.set_aspect("equal", adjustable="box")
        ax_xy.set_title(f"2. Top-Down View (X–Y, 1:1 mm) | {col_title}", fontsize=10.8, fontweight="bold", pad=6)
        ax_xy.set_xlabel("Lateral X (mm)", fontsize=9.5, fontweight="bold")
        if c_idx == 0:
            ax_xy.set_ylabel("Forward Reach Y (mm)", fontsize=9.5, fontweight="bold")
        _style_clean_axis(ax_xy)

        # ---------------------------------------------------------------------
        # Row 2: Side / Sagittal View (Y-Z, tight equal box)
        # ---------------------------------------------------------------------
        ax_yz = fig.add_subplot(gs[2, c_idx])
        ax_yz.set_facecolor("#f7f9fb")
        for tr_arr in pay["trials_win"]:
            fin = np.all(np.isfinite(tr_arr), axis=1)
            ax_yz.plot(tr_arr[fin, 1], tr_arr[fin, 2], color="#888888", alpha=0.22, lw=0.8, zorder=1)

        _draw_ribbon(ax_yz, yf, zf, pay, is_3d=False)

        for _, t_lm, mk, col_lm, sz_lm in lm_specs:
            if float(t_f[0]) <= t_lm <= float(t_f[-1]):
                yl = float(np.interp(t_lm, t_f, yf))
                zl = float(np.interp(t_lm, t_f, zf))
                ax_yz.scatter([yl], [zl], marker=mk, s=sz_lm, color=col_lm, edgecolor="white", linewidth=0.8, zorder=8)

        if blank_win is not None and dataset.stim_dur_ms > 0:
            t_off = float(dataset.stim_dur_ms)
            if float(t_f[0]) <= t_off <= float(t_f[-1]):
                ax_yz.scatter(
                    [float(np.interp(t_off, t_f, yf))],
                    [float(np.interp(t_off, t_f, zf))],
                    marker="o", s=65, facecolors="none", edgecolors="#d95f02", linewidths=2.0, zorder=8,
                )

        ax_yz.set_xlim(y_lo, y_hi)
        ax_yz.set_ylim(z_lo, z_hi)
        ax_yz.set_aspect("equal", adjustable="box")
        ax_yz.set_title(f"3. Side / Sagittal View (Y–Z, 1:1 mm) | {col_title}", fontsize=10.8, fontweight="bold", pad=6)
        ax_yz.set_xlabel("Forward Reach Y (mm)", fontsize=9.5, fontweight="bold")
        if c_idx == 0:
            ax_yz.set_ylabel("Vertical Height Z (mm)", fontsize=9.5, fontweight="bold")
        _style_clean_axis(ax_yz)

        # ---------------------------------------------------------------------
        # Row 3: Spatial Peak Recruitment Density (% of units peaking vs Forward Y)
        # ---------------------------------------------------------------------
        ax_dens = fig.add_subplot(gs[3, c_idx])
        pk_y = pay["peak_y_arr"]
        y_grid = np.linspace(y_lo, y_hi, 180)
        if pk_y.size > 0:
            # Smooth Gaussian histogram (% of units peaking within +/- 15 mm window along Forward Y)
            bin_edges = np.linspace(y_lo, y_hi, 19)
            counts, edges = np.histogram(pk_y, bins=bin_edges)
            pct = (counts / max(len(pk_y), 1)) * 100.0
            bin_w = float(edges[1] - edges[0])
            ax_dens.bar(
                0.5 * (edges[:-1] + edges[1:]), pct, width=bin_w * 0.85,
                color="#7bccc4", edgecolor="#08589e", alpha=0.65, lw=0.9, zorder=2,
                label=f"Peak Location Hist (n={len(pk_y)} units)",
            )
            # Smooth KDE overlay
            kde_vals = np.mean(np.exp(-0.5 * ((y_grid[:, None] - pk_y[None, :]) / 14.0) ** 2), axis=1)
            if np.max(kde_vals) > 0 and np.max(pct) > 0:
                kde_scaled = kde_vals * (np.max(pct) / np.max(kde_vals)) * 0.95
                ax_dens.plot(y_grid, kde_scaled, color="#084081", lw=2.0, zorder=3)

        # Landmark vertical lines mapped to Forward Y (mm)
        for lbl_lm, t_lm, _, col_lm, _ in lm_specs[1:]:
            if float(t_f[0]) <= t_lm <= float(t_f[-1]):
                yl = float(np.interp(t_lm, t_f, yf))
                ls_lm = "--" if "t=0" in lbl_lm else (":" if "Peak" in lbl_lm else "-.")
                ax_dens.axvline(yl, color=col_lm, ls=ls_lm, lw=1.4, zorder=4)

        if blank_win is not None:
            yb0 = float(np.interp(np.clip(b0, t_f[0], t_f[-1]), t_f, yf))
            yb1 = float(np.interp(np.clip(b1, t_f[0], t_f[-1]), t_f, yf))
            if abs(yb1 - yb0) > 1.0:
                ax_dens.axvspan(min(yb0, yb1), max(yb0, yb1), color="gray", alpha=0.16, zorder=1, label="Stim Blanking Span")

        ax_dens.set_xlim(y_lo, y_hi)
        ax_dens.set_ylim(bottom=0.0)
        ax_dens.set_title(f"4. Peak Recruitment Along Forward Y | {col_title}", fontsize=10.4, fontweight="bold", pad=5)
        ax_dens.set_xlabel("Forward Reach Y (mm)", fontsize=9.5, fontweight="bold")
        if c_idx == 0:
            ax_dens.set_ylabel("% Units Peaking", fontsize=9.2, fontweight="bold")
        ax_dens.legend(loc="upper left", frameon=False, fontsize=7.8)
        _style_clean_axis(ax_dens)

    # Shared Colorbar (Mean Normalized Firing Rate, GnBu)
    cbar_ax = fig.add_axes([0.895, 0.22, 0.018, 0.58])
    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(
        f"Mean Normalized Firing Rate [0–1]\n{batch_label}",
        fontsize=10.0,
        fontweight="bold",
    )

    # Unified Marker Legend below suptitle
    legend_handles = [
        Line2D([0], [0], color="#888888", alpha=0.45, lw=1.2, label="Individual Trials"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#222222", markersize=7, label="Start (-200 ms)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="crimson", markersize=7.5, label="t=0 (IR / Stim On)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#7570b3", markersize=8, label="Peak Speed"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="forestgreen", markersize=11, label="Reach Endpoint"),
        Line2D([0], [0], color="#08589e", lw=4.0, label="Ribbon Width ~ Peak Density"),
    ]
    if blank_win is not None:
        legend_handles.append(
            Line2D([0], [0], color="#777777", ls=":", lw=2.4, label=f"Blanked [{b0:+.0f}, {b1:+.0f}] ms")
        )
        if dataset.stim_dur_ms > 0:
            legend_handles.append(
                Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#d95f02", markeredgewidth=2.0, markersize=7.5, label=f"Stim Off (+{dataset.stim_dur_ms:.0f} ms)")
            )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.47, 0.922),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )

    br_tag = dataset.get_br_condition_tag()
    cond_title = dataset.condition_label
    if len(cond_title) > 70:
        cond_title = cond_title[:67] + "..."
    fig.suptitle(
        f"IntA Population Activity Along Median 3D Reach Path [{br_tag}] | {dataset.monkey}\n"
        f"{cond_title} | Color Ribbon (GnBu): Mean Norm. FR | Width & Bottom Panel: Unit Peak Recruitment",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] 3D Path Population Overlay (PNG only) -> {out_path.name}")


# 8. MAIN PIPELINE & CLI
# =============================================================================
def _str_to_bool(val: Any) -> bool:
    """Parse flexible CLI boolean values such as True/False, 1/0, yes/no."""
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {val!r}.")


def _resolve_units_arg(raw_units: Any) -> Tuple[bool, Optional[List[int]]]:
    """
    Resolve --units into (plot_units_flag, explicit_unit_ids).
    Supports '--units False'/'True' as well as integer lists like '--units 0 1 12'.
    """
    if raw_units is None:
        return True, None
    if isinstance(raw_units, bool):
        return raw_units, None
    vals = list(raw_units)
    if len(vals) == 0:
        return True, None
    if len(vals) == 1:
        tok = str(vals[0]).strip().lower()
        if tok in ("true", "t", "yes", "y", "on"):
            return True, None
        if tok in ("false", "f", "no", "n", "off"):
            return False, None
    try:
        return True, [int(u) for u in vals]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Expected True/False or integer unit IDs for --units, got {vals!r}.") from e


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-Unit IntA Reaching Characterization (Monkey Nike, NPRW Probe)"
    )
    parser.add_argument(
        "--data_dir", "--data-dir", dest="data_dir", type=Path, default=None,
        help="Path to peri_stim checkpoint directory (defaults to PERI_ROOT from config)."
    )
    parser.add_argument(
        "--out_dir", "--out-dir", dest="out_dir", type=Path, default=None,
        help="Directory to save generated IntA figures and statistics (defaults to results/figures/sorted_IntA)."
    )
    parser.add_argument(
        "--units", nargs="*", default=None,
        help="Unit profile & heatmap plotting toggle ('True'/'False') or specific integer unit IDs (default: True)."
    )
    parser.add_argument(
        "--speeds", type=_str_to_bool, nargs="?", const=True, default=True,
        help="Generate Control vs Stim speed comparison plots ('True'/'False', default: True)."
    )
    parser.add_argument(
        "--model", type=_str_to_bool, nargs="?", const=True, default=True,
        help="Master toggle for population modeling (Kalman + dPCA, default: True)."
    )
    parser.add_argument(
        "--kalman", type=_str_to_bool, nargs="?", const=True, default=None,
        help="Run Kalman Filter decoding ('True'/'False', defaults to --model)."
    )
    parser.add_argument(
        "--dpca", "--dPCA", dest="dpca", type=_str_to_bool, nargs="?", const=True, default=None,
        help="Run baseline-aligned dPCA ('True'/'False', defaults to --model)."
    )
    parser.add_argument(
        "--comparison", type=_str_to_bool, nargs="?", const=True, default=True,
        help="Generate cross-condition binned peak-time comparison plot ('True'/'False', default: True)."
    )
    parser.add_argument(
        "--br_idx", "--br-idx", dest="br_idx", type=int, nargs="*", default=None,
        help="Specific Blackrock condition index or indices to evaluate (e.g. --br_idx 1 or --br_idx 18)."
    )
    parser.add_argument(
        "--all_controls", "--all-controls", dest="all_controls", action="store_true", default=False,
        help="Load all control reaches across the entire session to maximize statistical power."
    )
    parser.add_argument(
        "--session", type=str, default=None,
        help="Session name (e.g. NRR_RW012 or NRR_RW022)."
    )
    parser.add_argument(
        "--heatmap_metric", "--heatmap-metric", dest="heatmap_metric", type=str,
        choices=["normalized_fr", "z_score", "delta_fr"], default=None,
        help=f"Population heatmap firing rate scaling (default: {HEATMAP_METRIC_MODE})."
    )
    parser.add_argument(
        "--ua_arrays", "--ua-arrays", dest="ua_arrays", type=str, nargs="*", default=None,
        help="Optional sorted Utah arrays to also plot (defaults to any present in PeriStim_sorted_UA)."
    )
    parser.add_argument(
        "--region", dest="region", type=str, choices=["both", "inta", "cortical"], default=None,
        help="Neural region(s) to plot: 'inta' (NPRW), 'cortical' (Utah arrays), or 'both' (default)."
    )
    return parser.parse_args()


def plot_condition_peak_time_comparison(
    datasets_by_br: Dict[int, IntAReachingDataset],
    stats_by_br: Dict[int, pd.DataFrame],
    out_path: Path,
    region_label: str = "IntA",
    min_peak_fr_hz: float = 2.0,
    bin_ms: float = 40.0,
) -> None:
    """
    Compare population neural modulation across conditions (X-axis = conditions, Control first)
    using clear X-Y bar charts:
      1) Mean ± SEM Non-Reach Baseline vs Reach/Stim Firing Rate (Hz)
      2) Mean ± SEM Unit Peak Firing Latency (ms rel. t = 0) with individual units
      3) % Units Facilitated vs Suppressed vs Unmodulated (Wilcoxon p < 0.05)
    """
    _ = bin_ms  # preserved for backward call compatibility
    if len(datasets_by_br) < 2 or not stats_by_br:
        return

    valid_brs = [b for b in sorted(datasets_by_br.keys()) if b in stats_by_br and not stats_by_br[b].empty]
    if len(valid_brs) < 2:
        return

    ctrl_brs = [
        b for b in valid_brs
        if datasets_by_br[b].condition_type == "control_reach"
        or "control" in datasets_by_br[b].condition_label.lower()
    ]
    ref_br = ctrl_brs[0] if ctrl_brs else valid_brs[0]
    ordered_brs = [ref_br] + [b for b in valid_brs if b != ref_br]

    max_fr_by_uid: Dict[int, float] = {}
    for b in ordered_brs:
        for _, r in stats_by_br[b].iterrows():
            uid = int(r["unit_id"])
            pfr = float(r.get("peak_fr_hz", 0.0))
            max_fr_by_uid[uid] = max(max_fr_by_uid.get(uid, 0.0), pfr)

    active_uids = {u for u, mfr in max_fr_by_uid.items() if mfr >= min_peak_fr_hz}
    if not active_uids:
        active_uids = set(max_fr_by_uid.keys())
    if not active_uids:
        return

    x_labels: List[str] = []
    base_means, base_sems = [], []
    reach_means, reach_sems = [], []
    tpeak_means, tpeak_sems, tpeak_pts = [], [], []
    frac_fac, frac_unmod, frac_sup = [], [], []
    cnt_labels: List[Tuple[int, int, int]] = []

    for b in ordered_brs:
        ds_b = datasets_by_br[b]
        df_b = stats_by_br[b]
        sub = df_b[df_b["unit_id"].astype(int).isin(active_uids)].copy()
        if sub.empty:
            sub = df_b.copy()

        b_vals = sub.get("mean_non_reach_hz", pd.Series(dtype=float)).dropna().to_numpy(dtype=float)
        r_vals = sub.get("mean_reach_hz", pd.Series(dtype=float)).dropna().to_numpy(dtype=float)
        tp_vals = sub.get("t_peak_ms", pd.Series(dtype=float)).dropna().to_numpy(dtype=float)

        base_means.append(float(np.mean(b_vals)) if b_vals.size else 0.0)
        base_sems.append(float(np.std(b_vals, ddof=1) / np.sqrt(b_vals.size)) if b_vals.size > 1 else 0.0)
        reach_means.append(float(np.mean(r_vals)) if r_vals.size else 0.0)
        reach_sems.append(float(np.std(r_vals, ddof=1) / np.sqrt(r_vals.size)) if r_vals.size > 1 else 0.0)
        tpeak_means.append(float(np.mean(tp_vals)) if tp_vals.size else 0.0)
        tpeak_sems.append(float(np.std(tp_vals, ddof=1) / np.sqrt(tp_vals.size)) if tp_vals.size > 1 else 0.0)
        tpeak_pts.append(tp_vals)

        cats = sub.get("category", pd.Series(["Unmodulated"] * len(sub))).astype(str)
        n_tot = max(len(sub), 1)
        n_f = int((cats == "Facilitated").sum())
        n_s = int((cats == "Suppressed").sum())
        n_u = max(len(sub) - n_f - n_s, 0)
        frac_fac.append(100.0 * n_f / n_tot)
        frac_sup.append(100.0 * n_s / n_tot)
        frac_unmod.append(100.0 * n_u / n_tot)
        cnt_labels.append((n_f, n_u, n_s))

        lbl_short = ds_b.condition_label
        if len(lbl_short) > 18:
            lbl_short = lbl_short[:15] + "..."
        x_labels.append(f"{ds_b.get_br_condition_tag()}\n{lbl_short}")

    n_conds = len(ordered_brs)
    xs = np.arange(n_conds, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(max(15.5, 2.1 * n_conds + 7.5), 5.2))
    ax_fr, ax_tp, ax_cat = axes

    # Panel 1: Non-Reach Baseline vs Reach/Stim Firing Rate (Mean ± SEM)
    bw = 0.36
    ax_fr.bar(xs - bw / 2, base_means, yerr=base_sems, capsize=3, width=bw, color="#9aa5b1", edgecolor="#222222", lw=0.7, label="Baseline [-800, -650 ms]")
    ax_fr.bar(xs + bw / 2, reach_means, yerr=reach_sems, capsize=3, width=bw, color="#0072B2", edgecolor="#222222", lw=0.7, label="Reach / Stim Window")
    ax_fr.set_xticks(xs)
    ax_fr.set_xticklabels(x_labels, fontsize=8.5, fontweight="bold", rotation=15 if n_conds > 4 else 0)
    ax_fr.set_ylabel("Firing Rate (Hz, Mean ± SEM)", fontsize=10.0, fontweight="bold")
    ax_fr.set_title("1. Population Firing Rate by Condition", fontsize=11.0, fontweight="bold", pad=8)
    ax_fr.legend(loc="upper left", frameon=False, fontsize=8.5)
    _style_clean_axis(ax_fr)

    # Panel 2: Mean Peak Latency rel. t = 0 ms
    bar_cols = ["#2d3748" if b == ref_br else "#0072B2" for b in ordered_brs]
    ax_tp.bar(xs, tpeak_means, yerr=tpeak_sems, capsize=3, width=0.56, color=bar_cols, alpha=0.78, edgecolor="#222222", lw=0.8)
    rng = np.random.default_rng(42)
    for xi, pts in enumerate(tpeak_pts):
        if pts.size > 0:
            jitter = rng.uniform(-0.14, 0.14, size=pts.size)
            ax_tp.scatter(np.full_like(pts, xi) + jitter, pts, s=16, color="#1a202c", alpha=0.45, edgecolors="none", zorder=4)
    ax_tp.axhline(0.0, color="#D55E00", ls="--", lw=1.4, alpha=0.85)
    ax_tp.set_xticks(xs)
    ax_tp.set_xticklabels(x_labels, fontsize=8.5, fontweight="bold", rotation=15 if n_conds > 4 else 0)
    ax_tp.set_ylabel("Peak Firing Latency rel. t = 0 (ms)", fontsize=10.0, fontweight="bold")
    ax_tp.set_title("2. Mean Peak Firing Time (Mean ± SEM + Units)", fontsize=11.0, fontweight="bold", pad=8)
    _style_clean_axis(ax_tp)

    # Panel 3: % Facilitated / Unmodulated / Suppressed Units (Okabe-Ito Blue vs Vermilion)
    f_arr = np.asarray(frac_fac, dtype=float)
    u_arr = np.asarray(frac_unmod, dtype=float)
    s_arr = np.asarray(frac_sup, dtype=float)
    ax_cat.bar(xs, f_arr, width=0.58, color="#0072B2", edgecolor="#222222", lw=0.7, label="Facilitated (p<0.05)")
    ax_cat.bar(xs, u_arr, bottom=f_arr, width=0.58, color="#cbd5e0", edgecolor="#222222", lw=0.7, label="Unmodulated")
    ax_cat.bar(xs, s_arr, bottom=f_arr + u_arr, width=0.58, color="#D55E00", edgecolor="#222222", lw=0.7, label="Suppressed (p<0.05)")
    for xi, (nf, nu, ns) in enumerate(cnt_labels):
        if f_arr[xi] >= 8.0:
            ax_cat.text(xi, f_arr[xi] * 0.5, f"{nf}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if u_arr[xi] >= 8.0:
            ax_cat.text(xi, f_arr[xi] + u_arr[xi] * 0.5, f"{nu}", ha="center", va="center", color="#1a202c", fontsize=8.5, fontweight="bold")
        if s_arr[xi] >= 8.0:
            ax_cat.text(xi, f_arr[xi] + u_arr[xi] + s_arr[xi] * 0.5, f"{ns}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax_cat.set_ylim(0.0, 108.0)
    ax_cat.set_xticks(xs)
    ax_cat.set_xticklabels(x_labels, fontsize=8.5, fontweight="bold", rotation=15 if n_conds > 4 else 0)
    ax_cat.set_ylabel("Units (% of Active Population)", fontsize=10.0, fontweight="bold")
    ax_cat.set_title("3. Population Modulation Composition", fontsize=11.0, fontweight="bold", pad=8)
    ax_cat.legend(loc="upper right", frameon=False, fontsize=8.0)
    _style_clean_axis(ax_cat)

    fig.suptitle(
        f"{region_label} Cross-Condition Population Comparison (n = {len(active_uids)} active units)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] Cross-Condition Population Comparison Bar Plot -> {out_path.name}")


def _smooth_1d_finite(arr: np.ndarray, dt_ms: float, sigma_ms: float = 20.0) -> np.ndarray:
    """Apply normalized 1D Gaussian smoothing over finite samples without NaN smearing."""
    arr_f = np.asarray(arr, dtype=float)
    fin = np.isfinite(arr_f)
    if np.sum(fin) < 3 or sigma_ms <= 0 or dt_ms <= 0:
        return arr_f
    k_half = max(1, int(np.ceil(3.0 * sigma_ms / dt_ms)))
    kt = np.arange(-k_half, k_half + 1, dtype=float) * dt_ms
    kern = np.exp(-0.5 * (kt / sigma_ms) ** 2)
    kern /= np.sum(kern)
    vals = np.where(fin, arr_f, 0.0)
    wts = np.where(fin, 1.0, 0.0)
    num = np.convolve(vals, kern, mode="same")
    den = np.convolve(wts, kern, mode="same")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)


def _compute_smoothed_accel(spd_tr: np.ndarray, t_beh_ms: np.ndarray) -> np.ndarray:
    """Compute tangential acceleration (cm/s^2) from lightly smoothed speed."""
    if len(t_beh_ms) < 5 or not np.any(np.isfinite(spd_tr)):
        return np.full(len(t_beh_ms), np.nan, dtype=float)
    dt_ms = float(np.nanmedian(np.diff(t_beh_ms)))
    dt_s = max(dt_ms / 1000.0, 1e-4)
    spd_sm = _smooth_1d_finite(spd_tr, dt_ms=dt_ms, sigma_ms=20.0)
    return np.gradient(spd_sm, dt_s)


def _extract_region_trial_tensors(
    datasets: Sequence[IntAReachingDataset],
    t_bins: np.ndarray,
    sigma_ms: float = SIGMA_PSTH_MS,
) -> Tuple[List[Tuple[int, str, float, int]], Dict[Tuple[int, str, float, int], Dict[str, Any]]]:
    """
    Convert per-condition IntAReachingDataset objects into trial-keyed neural tensors (T, n_units)
    and interpolated behavioral targets (position, speed, acceleration) plus condition metadata.
    """
    ordered_keys: List[Tuple[int, str, float, int]] = []
    trial_map: Dict[Tuple[int, str, float, int], Dict[str, Any]] = {}
    if not datasets:
        return ordered_keys, trial_map

    all_uids = sorted({int(u) for ds in datasets for u in ds.unit_ids})
    if not all_uids:
        return ordered_keys, trial_map

    n_t = len(t_bins)
    n_u = len(all_uids)
    total_spikes_per_u = np.zeros(n_u, dtype=int)
    raw_rows: List[Tuple[Tuple[int, str, float, int], np.ndarray, Dict[str, Any]]] = []

    for ds in datasets:
        tb = np.asarray(ds.t_beh_ms, dtype=float)
        pos_all = ds.kinematics.get("norm_pos", ds.kinematics.get("dist"))
        spd_all = ds.kinematics.get("speed")
        if pos_all is None or spd_all is None or len(tb) < 2:
            continue

        is_ctrl_ds = (ds.condition_type == "control_reach") or ("control" in ds.condition_label.lower())
        cond_br = int(ds.br_indices[0]) if ds.br_indices else -1
        cond_tag = ds.get_br_condition_tag()

        for tr_i in range(ds.n_trials):
            t_key = ds.trial_keys[tr_i] if tr_i < len(ds.trial_keys) else (
                cond_br, str(ds.target_labels[tr_i]), float(tr_i), 0
            )
            p_tr = np.asarray(pos_all[tr_i], dtype=float)
            s_tr = np.asarray(spd_all[tr_i], dtype=float)
            a_tr = _compute_smoothed_accel(s_tr, tb)

            def _interp_fin(vec: np.ndarray) -> Optional[np.ndarray]:
                fin = np.isfinite(vec) & np.isfinite(tb)
                if np.sum(fin) < 2:
                    return None
                yv = np.interp(t_bins, tb[fin], vec[fin], left=np.nan, right=np.nan)
                return yv if np.sum(np.isfinite(yv)) >= int(0.8 * n_t) else None

            y_p = _interp_fin(p_tr)
            y_s = _interp_fin(s_tr)
            if y_p is None or y_s is None:
                continue
            y_a = _interp_fin(a_tr)
            if y_a is None:
                y_a = np.full(n_t, np.nan, dtype=float)

            x_tr = np.zeros((n_t, n_u), dtype=float)
            for u_idx, uid in enumerate(all_uids):
                spks_list = ds.unit_spikes.get(uid, [])
                if tr_i < len(spks_list):
                    sp = np.asarray(spks_list[tr_i], dtype=float)
                    total_spikes_per_u[u_idx] += int(np.sum((sp >= t_bins[0]) & (sp <= t_bins[-1])))
                    x_tr[:, u_idx] = smooth_spike_train(sp, t_bins, sigma_ms=sigma_ms)

            raw_rows.append((t_key, x_tr, {
                "position": y_p,
                "speed": y_s,
                "acceleration": y_a,
                "cond_br": cond_br,
                "cond_tag": cond_tag,
                "cond_label": ds.condition_label,
                "is_control": is_ctrl_ds,
            }))

    keep_u = total_spikes_per_u >= 5
    if not np.any(keep_u):
        keep_u = np.ones(n_u, dtype=bool)

    for t_key, x_tr, meta_row in raw_rows:
        if t_key not in trial_map:
            ordered_keys.append(t_key)
        meta_row["X"] = x_tr[:, keep_u]
        trial_map[t_key] = meta_row

    return ordered_keys, trial_map


def _run_reaching_analysis_pipeline(
    session: str,
    sess_dir: Optional[Path],
    eval_brs: Optional[List[int]],
    cond_tag: str,
    peri_dir: Optional[Path],
    out_root: Path,
    ephys_extractor: UnitEphysExtractor,
    args: argparse.Namespace,
    region_label: str = "IntA",
    ctrl_fallback_peri_dir: Optional[Path] = None,
    run_speed_comparison: bool = True,
) -> Tuple[bool, List[IntAReachingDataset]]:
    """Execute full single/multi-condition reach modulation + heatmap + speed analysis for one sorted region.
    Returns (speed_plotted, loaded_datasets).
    """
    out_root.mkdir(parents=True, exist_ok=True)
    heatmap_metric = args.heatmap_metric or HEATMAP_METRIC_MODE
    plot_units, explicit_unit_ids = _resolve_units_arg(getattr(args, "units", None))
    plot_speeds = bool(getattr(args, "speeds", True))
    plot_comparison = bool(getattr(args, "comparison", True))
    speed_plotted = False
    loaded_datasets: List[IntAReachingDataset] = []

    # =========================================================================
    # CASE A: SINGLE CONDITION (OR DEFAULT ALL CONTROLS)
    # =========================================================================
    need_stats = bool(plot_units or plot_comparison)
    if not eval_brs or len(eval_brs) <= 1:
        dataset = load_real_reaching_dataset(
            peri_dir=peri_dir,
            process_only=eval_brs,
            all_controls=args.all_controls,
            session=session,
            sess_dir=sess_dir,
            region_label=region_label,
            verbose=plot_units,
        )

        if dataset is None or len(dataset.unit_ids) == 0:
            print(f"\n[{region_label} Analysis] No reaching data available to process.")
            print(f"[{region_label} Analysis] Please verify checkpoints in {peri_dir}.")
            return False, []
        dataset.region_label = region_label
        loaded_datasets.append(dataset)

        br_tag = dataset.get_br_condition_tag()
        cond_dir = out_root / br_tag

        # 1. Population Modulation Statistics (only needed when plotting units)
        if plot_units:
            cond_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[{region_label} Analysis] Active Condition Tag: {br_tag}")
            print(f"\n[{region_label} Analysis] Step 1: Quantifying reach modulation fraction and statistics for [{br_tag}]...")
            df_stats = compute_inta_population_modulation_stats(dataset)

            csv_path_cond = cond_dir / f"{region_label}_unit_modulation_stats_{br_tag}.csv"
            csv_path_root = out_root / f"{region_label}_unit_modulation_stats_{br_tag}.csv"
            df_stats.to_csv(csv_path_cond, index=False)
            df_stats.to_csv(csv_path_root, index=False)
            df_stats.to_csv(out_root / f"{region_label}_unit_modulation_stats.csv", index=False)
            print(f"  [saved] Statistics exported to: {csv_path_cond.name}")

            phase_counts = df_stats["reach_phase"].value_counts()
            n_tot = len(df_stats)
            n_reach_mod = int(df_stats["is_reach_modulated"].sum())
            n_non_reach = n_tot - n_reach_mod
            med_ep_val = dataset.kinematics.get("median_t_endpoint", 350.0)

            print("---------------------------------------------------------------------------")
            print(f"  Total {region_label} Units Analyzed: {n_tot}")
            print(f"  Condition Evaluated: {dataset.condition_label} [{br_tag}]")
            print(f"  Reach Period: [{REACH_START_MS:.1f}, {med_ep_val:.1f}] ms | Non-Reach Base: [{NON_REACH_WIN_MS[0]:.1f}, {NON_REACH_WIN_MS[1]:.1f}] ms")
            print(f"  Modulation Index (MI) Split Threshold: > {REACH_MODULATION_THRESHOLD:.2f}")
            print(f"  - Reach-Modulated Units (MI > 0.1):     {n_reach_mod:3d}/{n_tot} ({n_reach_mod/max(n_tot,1)*100:5.1f}%)")
            print(f"  - Non-Reach-Modulated Units (MI <= 0.1): {n_non_reach:3d}/{n_tot} ({n_non_reach/max(n_tot,1)*100:5.1f}%)")
            print("  Reaching Epoch Peaking Breakdown (relative to Peak Speed & Endpoint):")
            for ph in ["Pre-Crossing", "Acceleration", "Deceleration / Pre-Endpoint", "Post-Touch / Endpoint"]:
                cnt = phase_counts.get(ph, 0)
                print(f"  - {ph:28s}: {cnt:3d} ({cnt/max(n_tot,1)*100:5.1f}%)")
            dir_cnt = int(df_stats["is_directional"].sum())
            print(f"  - Directionally Tuned (Target A vs B): {dir_cnt}/{n_tot} ({dir_cnt/max(n_tot,1)*100:.1f}%)")
            print("---------------------------------------------------------------------------")
        else:
            df_stats = pd.DataFrame()
            print(f"[{region_label} Analysis] Skipping unit stats, profiles & heatmaps for [{br_tag}] (--units False).")

        # 2 & 3. Single-Unit Profiles and Population Firing Rate Heatmaps
        if plot_units:
            print(f"\n[{region_label} Analysis] Step 2: Generating single-unit profiles for [{br_tag}] (split into Reach vs Non-Reach batches)...")
            single_dir = cond_dir / "single_unit_profiles"
            batch_reach_dir = single_dir / "reach_modulated"
            batch_non_reach_dir = single_dir / "non_reach_modulated"
            batch_reach_dir.mkdir(parents=True, exist_ok=True)
            batch_non_reach_dir.mkdir(parents=True, exist_ok=True)

            if explicit_unit_ids is not None and len(explicit_unit_ids) > 0:
                units_to_plot = explicit_unit_ids
            else:
                active_uids = df_stats[df_stats["peak_fr_hz"] >= 2.0]["unit_id"].tolist()
                units_to_plot = active_uids if active_uids else dataset.unit_ids

            uid_to_stats = {int(r["unit_id"]): r.to_dict() for _, r in df_stats.iterrows()}
            ephys_extractor.populate_dataset(dataset, units_to_plot)
            for uid in units_to_plot:
                u_stat = uid_to_stats.get(uid, {})
                is_reach = u_stat.get("is_reach_modulated", False)
                dest_dir = batch_reach_dir if is_reach else batch_non_reach_dir
                plot_inta_single_unit_profile(dataset, uid, dest_dir, br_tag=br_tag, unit_stats=u_stat)

            print(f"\n[{region_label} Analysis] Step 3: Generating separate population heatmaps (with FR overlaid on kinematics) for [{br_tag}] (mode={heatmap_metric})...")

            if n_reach_mod > 0:
                hm_reach_png = cond_dir / f"figure_{region_label}_population_firing_rate_heatmap_reach_modulated_{br_tag}.png"
                plot_inta_population_firing_rate_heatmap(dataset, hm_reach_png, metric_mode=heatmap_metric, df_stats=df_stats, filter_batch="reach_modulated")
                try:
                    shutil.copy2(hm_reach_png, out_root / hm_reach_png.name)
                except Exception:
                    pass

            if n_non_reach > 0:
                hm_non_reach_png = cond_dir / f"figure_{region_label}_population_firing_rate_heatmap_non_reach_modulated_{br_tag}.png"
                plot_inta_population_firing_rate_heatmap(dataset, hm_non_reach_png, metric_mode=heatmap_metric, df_stats=df_stats, filter_batch="non_reach_modulated")
                try:
                    shutil.copy2(hm_non_reach_png, out_root / hm_non_reach_png.name)
                except Exception:
                    pass

        # 4. If single condition is a Stim condition, compare speed against baseline Control
        if plot_speeds and run_speed_comparison and dataset.condition_type == "stim_reach":
            print(f"\n[{region_label} Analysis] Step 4: Generating Control vs Stim Speed Comparison for [{br_tag}]...")
            ctrl_ds = load_real_reaching_dataset(
                peri_dir=peri_dir,
                process_only=None,
                all_controls=True,
                session=session,
                sess_dir=sess_dir,
                region_label=region_label,
                verbose=False,
            )
            if (ctrl_ds is None or ctrl_ds.kinematics.get("speed") is None) and (region_label == "IntA" or ctrl_fallback_peri_dir is not None):
                ctrl_ds = load_real_reaching_dataset(
                    peri_dir=ctrl_fallback_peri_dir,
                    process_only=None,
                    all_controls=True,
                    session=session,
                    sess_dir=sess_dir,
                    region_label=region_label,
                    verbose=False,
                )
            if ctrl_ds is not None and ctrl_ds.kinematics.get("speed") is not None:
                cond_dir.mkdir(parents=True, exist_ok=True)
                spd_comp_cond = cond_dir / f"figure_{region_label}_speed_comparison_{br_tag}_vs_control.png"
                plot_inta_speed_comparison(ctrl_ds, [dataset], spd_comp_cond)
                speed_plotted = True
                try:
                    shutil.copy2(spd_comp_cond, out_root / spd_comp_cond.name)
                except Exception:
                    pass
            else:
                print(f"[{region_label} Analysis]   Note: No baseline control condition found for Control − Stim speed comparison.")
        elif dataset.condition_type == "stim_reach" and not plot_speeds:
            print(f"\n[{region_label} Analysis] Step 4: Skipping speed comparison (--speeds False).")
        elif dataset.condition_type == "stim_reach" and not run_speed_comparison:
            print(f"\n[{region_label} Analysis] Step 4: Skipping duplicate speed comparison (already generated in this run).")

    # =========================================================================
    # CASE B: MULTIPLE CONDITIONS (INDIVIDUAL CONDITION ANALYSES)
    # =========================================================================
    else:
        print(f"\n[{region_label} Analysis] Loading {len(eval_brs)} conditions {eval_brs}...")
        if not plot_units:
            print(f"[{region_label} Analysis] Skipping per-condition unit stats/CSVs, profiles & heatmaps (--units False).")

        datasets_by_br: Dict[int, IntAReachingDataset] = {}
        stats_by_br: Dict[int, pd.DataFrame] = {}
        cond_dirs_by_br: Dict[int, Path] = {}

        for b_idx in eval_brs:
            if plot_units:
                print("\n" + "=" * 75)
                print(f"[{region_label} Analysis] >>> Loading and analyzing Condition BR_{b_idx:03d} individually...")
                print("=" * 75)

            ds_cond = load_real_reaching_dataset(
                peri_dir=peri_dir,
                process_only=[b_idx],
                all_controls=False,
                session=session,
                sess_dir=sess_dir,
                region_label=region_label,
                verbose=plot_units,
            )

            if ds_cond is None or len(ds_cond.unit_ids) == 0 or ds_cond.n_trials == 0:
                print(f"[{region_label} Analysis] Skipping BR_{b_idx:03d}: no valid trials or units found.")
                continue
            ds_cond.region_label = region_label
            loaded_datasets.append(ds_cond)

            br_tag = ds_cond.get_br_condition_tag()
            cond_dir = out_root / br_tag
            datasets_by_br[b_idx] = ds_cond
            cond_dirs_by_br[b_idx] = cond_dir

            # 1. Condition Statistics (compute only if plotting units OR cross-condition bar comparison)
            if need_stats:
                df_stats = compute_inta_population_modulation_stats(ds_cond)
                stats_by_br[b_idx] = df_stats
                if plot_units:
                    cond_dir.mkdir(parents=True, exist_ok=True)
                    print(f"\n[{region_label} Analysis] Step 1: Quantifying reach modulation fraction and statistics for [{br_tag}]...")
                    csv_path_cond = cond_dir / f"{region_label}_unit_modulation_stats_{br_tag}.csv"
                    df_stats.to_csv(csv_path_cond, index=False)
                    print(f"  [saved] Statistics exported to: {csv_path_cond.name}")
                    n_tot_c = len(df_stats)
                    n_reach_c = int(df_stats["is_reach_modulated"].sum())
                    n_non_c = n_tot_c - n_reach_c
                    print(f"  [{br_tag}] Reach-Modulated Units (MI > 0.1): {n_reach_c}/{n_tot_c} | Non-Reach: {n_non_c}/{n_tot_c}")
            else:
                df_stats = pd.DataFrame()

            # 2 & 3. Condition Single-Unit Profiles and Heatmaps
            if plot_units:
                active_in_cond = df_stats[df_stats["peak_fr_hz"] >= 2.0]["unit_id"].tolist()
                n_reach_c = int(df_stats["is_reach_modulated"].sum())
                n_non_c = len(df_stats) - n_reach_c
                print(f"\n[{region_label} Analysis] Step 2: Generating single-unit profiles for [{br_tag}] (split into Reach vs Non-Reach batches)...")
                single_dir = cond_dir / "single_unit_profiles"
                batch_reach_dir = single_dir / "reach_modulated"
                batch_non_reach_dir = single_dir / "non_reach_modulated"
                batch_reach_dir.mkdir(parents=True, exist_ok=True)
                batch_non_reach_dir.mkdir(parents=True, exist_ok=True)

                if explicit_unit_ids is not None and len(explicit_unit_ids) > 0:
                    units_to_plot = explicit_unit_ids
                else:
                    units_to_plot = active_in_cond if active_in_cond else ds_cond.unit_ids

                uid_to_stats = {int(r["unit_id"]): r.to_dict() for _, r in df_stats.iterrows()}
                ephys_extractor.populate_dataset(ds_cond, units_to_plot)
                for uid in units_to_plot:
                    u_stat = uid_to_stats.get(uid, {})
                    is_reach = u_stat.get("is_reach_modulated", False)
                    dest_dir = batch_reach_dir if is_reach else batch_non_reach_dir
                    plot_inta_single_unit_profile(dataset=ds_cond, uid=uid, out_dir=dest_dir, br_tag=br_tag, unit_stats=u_stat)

                print(f"\n[{region_label} Analysis] Step 3: Generating separate population heatmaps (with FR overlaid on kinematics) for [{br_tag}] (mode={heatmap_metric})...")

                if n_reach_c > 0:
                    hm_r_png = cond_dir / f"figure_{region_label}_population_firing_rate_heatmap_reach_modulated_{br_tag}.png"
                    plot_inta_population_firing_rate_heatmap(ds_cond, hm_r_png, metric_mode=heatmap_metric, df_stats=df_stats, filter_batch="reach_modulated")

                if n_non_c > 0:
                    hm_nr_png = cond_dir / f"figure_{region_label}_population_firing_rate_heatmap_non_reach_modulated_{br_tag}.png"
                    plot_inta_population_firing_rate_heatmap(ds_cond, hm_nr_png, metric_mode=heatmap_metric, df_stats=df_stats, filter_batch="non_reach_modulated")

        # 4. Cross-Condition Peak Time Comparison across shared sorted units
        if plot_comparison and len(datasets_by_br) >= 2 and stats_by_br:
            print(f"\n[{region_label} Analysis] Generating Cross-Condition Population Comparison Bar Plot...")
            pk_cmp_png = out_root / f"figure_{region_label}_peak_time_comparison_{cond_tag}.png"
            plot_condition_peak_time_comparison(
                datasets_by_br=datasets_by_br,
                stats_by_br=stats_by_br,
                out_path=pk_cmp_png,
                region_label=region_label,
            )
        elif not plot_comparison and len(datasets_by_br) >= 2:
            print(f"[{region_label} Analysis] Skipping cross-condition comparison (--comparison False).")

        # 5. Cross-Condition Speed Comparison (generated once per run)
        if plot_speeds and run_speed_comparison and datasets_by_br:
            ctrl_candidates = [
                ds for _, ds in datasets_by_br.items()
                if ds.condition_type == "control_reach" or "control" in ds.condition_label.lower()
            ]
            stim_candidates = [
                (b_i, ds) for b_i, ds in datasets_by_br.items()
                if ds not in ctrl_candidates and ds.kinematics.get("speed") is not None
            ]

            ctrl_ds_ref = ctrl_candidates[0] if ctrl_candidates else None
            if ctrl_ds_ref is None and stim_candidates:
                ctrl_ds_ref = load_real_reaching_dataset(
                    peri_dir=peri_dir,
                    process_only=None,
                    all_controls=True,
                    session=session,
                    sess_dir=sess_dir,
                    region_label=region_label,
                    verbose=False,
                )
                if (ctrl_ds_ref is None or ctrl_ds_ref.kinematics.get("speed") is None) and (region_label == "IntA" or ctrl_fallback_peri_dir is not None):
                    ctrl_ds_ref = load_real_reaching_dataset(
                        peri_dir=ctrl_fallback_peri_dir,
                        process_only=None,
                        all_controls=True,
                        session=session,
                        sess_dir=sess_dir,
                        region_label=region_label,
                        verbose=False,
                    )

            if ctrl_ds_ref is not None and stim_candidates:
                print(f"\n[{region_label} Analysis] Step 4: Generating Control vs Stim Speed Comparison (with Control − Stim difference panel)...")
                all_stim_ds = [ds for _, ds in stim_candidates]
                comp_png_all = out_root / f"figure_{region_label}_speed_comparison_{cond_tag}.png"
                plot_inta_speed_comparison(ctrl_ds_ref, all_stim_ds, comp_png_all)
                speed_plotted = True

                ctrl_tag_ref = ctrl_ds_ref.get_br_condition_tag()
                for b_i, s_ds in stim_candidates:
                    s_tag = s_ds.get_br_condition_tag()
                    cond_dirs_by_br[b_i].mkdir(parents=True, exist_ok=True)
                    pair_png = cond_dirs_by_br[b_i] / f"figure_{region_label}_speed_comparison_{s_tag}_vs_{ctrl_tag_ref}.png"
                    plot_inta_speed_comparison(ctrl_ds_ref, [s_ds], pair_png)
        elif datasets_by_br and not plot_speeds:
            print(f"[{region_label} Analysis] Skipping speed comparison (--speeds False).")
        elif datasets_by_br and not run_speed_comparison:
            print(f"[{region_label} Analysis] Skipping duplicate speed comparison (already generated in this run).")

    return speed_plotted, loaded_datasets


def main():
    args = parse_arguments()

    session = args.session or os.environ.get("RCP_SESSION") or (PARAMS.session if PARAMS and hasattr(PARAMS, "session") else "NRR_RW012")
    sess_dir = resolve_session_dir(session=session, peri_root=args.data_dir) if session else None

    # Determine Blackrock condition filter
    eval_brs = args.br_idx or (resolve_process_only(params_obj=PARAMS) if "resolve_process_only" in globals() else PROCESS_ONLY)
    if eval_brs:
        try:
            eval_brs = sorted(list(set(int(x) for x in eval_brs)))
        except Exception:
            eval_brs = []

    region_mode = (args.region or os.environ.get("RCP_REACHING_TARGET") or "both").strip().lower()
    if region_mode not in ("both", "inta", "cortical"):
        raise ValueError(f"Invalid --region / RCP_REACHING_TARGET {region_mode!r}; expected 'inta', 'cortical', or 'both'.")
    run_inta = region_mode in ("both", "inta")
    run_cortical = region_mode in ("both", "cortical")
    print(f"[Reaching Analysis] Target scope: region={region_mode} (IntA={run_inta}, Cortical UA={run_cortical})")

    cond_tag = f"cond_{'_'.join(str(c) for c in eval_brs)}" if eval_brs else "all"
    speed_done = False
    generated_dirs: List[Path] = []
    inta_datasets_loaded: List[IntAReachingDataset] = []
    ua_datasets_by_array: Dict[str, List[IntAReachingDataset]] = {}

    # 1. Run IntA (NPRW) Analysis
    if run_inta:
        peri_dir = args.data_dir
        if peri_dir is None and sess_dir is not None:
            spk_sort_root = sess_dir / "results" / "checkpoints" / "spikesorting"
            if cond_tag != "all" and (spk_sort_root / f"PeriStim_sorted_{cond_tag}").exists():
                peri_dir = spk_sort_root / f"PeriStim_sorted_{cond_tag}"
                print(f"[IntA Analysis] Using condition-scoped PeriStim directory: {peri_dir.name}")
            elif (spk_sort_root / "PeriStim_sorted").exists():
                peri_dir = spk_sort_root / "PeriStim_sorted"
            elif (sess_dir / "results" / "checkpoints" / "PeriStim").exists():
                peri_dir = sess_dir / "results" / "checkpoints" / "PeriStim"

        if args.out_dir is not None:
            out_root = Path(args.out_dir)
        elif sess_dir and (sess_dir / "results").exists():
            out_root = sess_dir / "results" / "figures" / "sorted_IntA"
        elif OUT_BASE is not None:
            out_root = OUT_BASE / "figures" / "sorted_IntA"
        else:
            out_root = REPO_ROOT / "results" / "figures" / "sorted_IntA"

        if cond_tag != "all" and args.out_dir is None:
            out_root = out_root / cond_tag

        ephys_extractor = UnitEphysExtractor(sess_dir=sess_dir, cond_tag=cond_tag)
        did_speed, ds_inta_list = _run_reaching_analysis_pipeline(
            session=session,
            sess_dir=sess_dir,
            eval_brs=eval_brs,
            cond_tag=cond_tag,
            peri_dir=peri_dir,
            out_root=out_root,
            ephys_extractor=ephys_extractor,
            args=args,
            region_label="IntA",
            run_speed_comparison=not speed_done,
        )
        speed_done = speed_done or did_speed
        inta_datasets_loaded.extend(ds_inta_list)
        generated_dirs.append(out_root)

        for old_name in [
            "figure_all_units_gallery.png",
            "figure2_IntA_peak_firing_time_diagram.png",
            "figure3_IntA_kinematic_encoding_summary.png",
            "figure4_IntA_population_patterns_and_dynamics.png",
        ]:
            old_f = out_root / old_name
            if old_f.exists():
                try:
                    old_f.unlink()
                    print(f"  [removed] {old_name}")
                except Exception:
                    pass

    # 2. Run Sorted Utah Array (Cortical UA) Analysis
    if run_cortical and args.data_dir is None and sess_dir is not None:
        ua_sort_root = sess_dir / "results" / "checkpoints" / "spikesorting_ua"
        if ua_sort_root.exists():
            ua_peri_base = None
            if cond_tag != "all" and (ua_sort_root / f"PeriStim_sorted_UA_{cond_tag}").exists():
                ua_peri_base = ua_sort_root / f"PeriStim_sorted_UA_{cond_tag}"
            elif (ua_sort_root / "PeriStim_sorted_UA").exists():
                ua_peri_base = ua_sort_root / "PeriStim_sorted_UA"

            if ua_peri_base is not None:
                ua_peri_all_base = (ua_sort_root / "PeriStim_sorted_UA") if (ua_sort_root / "PeriStim_sorted_UA").exists() else None
                requested_arrays = args.ua_arrays
                if not requested_arrays and os.environ.get("RCP_UA_ARRAYS"):
                    requested_arrays = [a.strip() for a in os.environ["RCP_UA_ARRAYS"].replace(";", ",").split(",") if a.strip()]

                avail_array_dirs = [d for d in sorted(ua_peri_base.iterdir()) if d.is_dir() and not d.name.startswith(".")]
                if requested_arrays:
                    req_low = {a.lower() for a in requested_arrays}
                    if "all" not in req_low:
                        avail_array_dirs = [d for d in avail_array_dirs if d.name.lower() in req_low]

                for arr_dir in avail_array_dirs:
                    arr_name = arr_dir.name
                    ua_out_root = (
                        Path(args.out_dir) / f"UA_{arr_name}"
                        if args.out_dir is not None
                        else sess_dir / "results" / "figures" / "sorted_UA" / arr_name / (cond_tag if cond_tag != "all" else "")
                    )
                    ua_concat_cands: List[Path] = []
                    for port in ("A", "B"):
                        if cond_tag != "all":
                            ua_concat_cands.append(ua_sort_root / f"UA_{arr_name}_port{port}_{cond_tag}")
                        ua_concat_cands.append(ua_sort_root / f"UA_{arr_name}_port{port}")
                    ua_extractor = UnitEphysExtractor(
                        sess_dir=sess_dir,
                        cond_tag=cond_tag,
                        concat_candidates_override=ua_concat_cands,
                    )
                    ua_fallback_dir = (ua_peri_all_base / arr_name) if (ua_peri_all_base and (ua_peri_all_base / arr_name).exists()) else None
                    print(f"\n[{arr_name} Analysis] Detected sorted UA checkpoints -> {arr_dir}")
                    did_speed, ds_ua_list = _run_reaching_analysis_pipeline(
                        session=session,
                        sess_dir=sess_dir,
                        eval_brs=eval_brs,
                        cond_tag=cond_tag,
                        peri_dir=arr_dir,
                        out_root=ua_out_root,
                        ephys_extractor=ua_extractor,
                        args=args,
                        region_label=arr_name,
                        ctrl_fallback_peri_dir=ua_fallback_dir,
                        run_speed_comparison=not speed_done,
                    )
                    speed_done = speed_done or did_speed
                    if ds_ua_list:
                        ua_datasets_by_array[arr_name] = ds_ua_list
                    generated_dirs.append(ua_out_root)
            elif region_mode == "cortical":
                print(f"[Cortical Analysis] No PeriStim_sorted_UA directory found under {ua_sort_root}.")
        elif region_mode == "cortical":
            print(f"[Cortical Analysis] Utah array spikesorting directory not found: {ua_sort_root}")

    # 3. Population Modeling (Kalman Filter Decoding & Baseline-Aligned dPCA)
    model_default = bool(getattr(args, "model", True))
    run_kalman = model_default if getattr(args, "kalman", None) is None else bool(args.kalman)
    run_dpca = model_default if getattr(args, "dpca", None) is None else bool(args.dpca)
    if (run_kalman or run_dpca) and (inta_datasets_loaded or ua_datasets_by_array):
        if run_population_modeling is not None:
            run_population_modeling(
                inta_datasets=inta_datasets_loaded,
                ua_datasets_by_array=ua_datasets_by_array,
                out_dirs=generated_dirs,
                extract_tensors_fn=_extract_region_trial_tensors,
                smooth_fn=smooth_spike_train,
                cond_tag=cond_tag,
                session_label=session or "",
                run_kalman=run_kalman,
                run_dpca=run_dpca,
            )
    elif not (run_kalman or run_dpca):
        print("[Population Modeling] Skipping Kalman and dPCA (--kalman False / --dPCA False).")

    print("\n" + "=" * 80)
    print(" REACHING ANALYSIS COMPLETED SUCCESSFULLY!")
    for gd in generated_dirs:
        print(f" View figures in: {gd}")
    print("=" * 80)


if __name__ == "__main__":
    main()
