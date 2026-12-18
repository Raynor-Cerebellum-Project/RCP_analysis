"""
sort_ua_arrays.py
=================

Per-Array Utah Array (Blackrock .ns6) Spike Sorting Pipeline using Tridesclous 2
and Iterative SpikeInterface GUI (`sigui`) Manual Curation.

Key Design & Equivalence Guarantees:
  1. Exact Stim Artifact Removal Parity:
     - Reuses cached `results/checkpoints/UA/pp__<sess.name>__NS6` produced by
       `UA_BR_analysis_ssmf.py` / `UA_BR_analysis_mf.py` whenever present.
     - If not cached yet, runs `rcp.preprocess_ua_session_ns6(...)` using the exact
       same PPM-corrected Intan->Blackrock pulse mapping, calibrated per-channel lags
       (`channel_lags_portA/B.csv`), region-wise IPCA (rank=10), and 300 Hz high-pass filter.
  2. Proper Per-Array & Per-Port Geometry (400 um Utah Grid):
     - Reads `config/electrode_port_mapping_<Monkey>.csv` (Nike & Ada aware).
     - Excludes shorted/high-impedance electrodes from `<session_loc>/Impedances/`
       and intermittent crackling contacts (`p99.99 > GLITCH_P9999_UV`).
     - Groups concatenated conditions by `(ua_port, array_name)` because Port A (NSP 1-128)
       and Port B (NSP 129-256) record disjoint halves of each 8x8 array.
     - Attaches exact 2D 400 um pitch coordinates via `probeinterface.Probe`.
  3. Per-Array Median CMR & Tridesclous 2 Sorting:
     - Bandpass filters using `params.yaml` (`300-10000 Hz`, float32).
     - Applies per-array median Common Reference (`USE_CMR=True`) and clips extreme
       non-neural bursts (`CLIP_BURST_UV=250.0 uV`) so movement/chewing outliers do not
       corrupt SVD/PCA features.
     - Runs `tridesclous2` (`apply_preprocessing=False`, `apply_motion_correction=False`).
  4. VELES Scoped Concatenation & Iterative SpikeInterface GUI Curation:
     - Processes `M1i` by default (`SMA`, `PMd`, `M1s` selectable via `--arrays`,
       `RCP_UA_ARRAYS`, or `params.yaml` under `probes.UA.arrays_to_sort`).
     - Respects `PROCESS_ONLY` scopes (`UA_<array>_port<port>[_cond_...]`).
     - Retains ALL candidate clusters for manual curation (`APPLY_QM_FILTER=False`).
     - Reuses iterative `analyzer_pre_slay` -> `analyzer_manual` -> `by_session*` splitting.
"""

from __future__ import annotations

import os
import sys
import gc
import json
import pickle
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import spikeinterface as si
import spikeinterface.preprocessing as spre
import spikeinterface.sorters as ss
import spikeinterface.curation as scur

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import RCP_analysis as rcp
try:
    from RCP_analysis.python.functions.config_loading import (
        PARAMS,
        MONKEY,
        SESSION_LOC,
        OUT_BASE,
        BR_ROOT,
        METADATA_CSV,
        METADATA_ROOT,
        NPRW_AUX_DATA,
        UA_CKPT_ROOT,
        SPIKESORTING_CKPT_ROOT,
        REPO_ROOT,
    )
except Exception as _e:
    print(f"[sort_ua] Warning: config_loading failed: {_e}")
    PARAMS = None
    MONKEY = None
    SESSION_LOC = None
    OUT_BASE = None
    BR_ROOT = None
    METADATA_CSV = None
    METADATA_ROOT = None
    NPRW_AUX_DATA = None
    UA_CKPT_ROOT = None
    SPIKESORTING_CKPT_ROOT = None
    REPO_ROOT = _REPO_ROOT
from RCP_analysis.python.functions.utils import (
    resolve_process_only,
    get_ua_spikesorting_paths,
    update_status_cell,
)
from preprocessing_scripts.sort_nprw_kilosort4 import (
    _ensure_sigui_extensions,
    count_valid_trials_for_condition,
    postprocess_sorting,
)

# =============================================================================
# CONFIGURATION
# =============================================================================
ALL_UA_ARRAYS: Tuple[str, ...] = ("SMA", "PMd", "M1i", "M1s")
DEFAULT_UA_ARRAYS: List[str] = ["M1i"]

OVERWRITE: bool = False
APPLY_QM_FILTER: bool = False
LAUNCH_GUI: bool = True
GOOD_ONLY: bool = False

PITCH_UM: float = 400.0
BP_LOW_HZ: float = float(getattr(PARAMS, "highpass_hz", 300.0)) if PARAMS is not None else 300.0
BP_HIGH_HZ: float = float(getattr(PARAMS, "lowpass_hz", 10000.0)) if PARAMS is not None else 10000.0
USE_CMR: bool = True
GLITCH_P9999_UV: float = 800.0  # Drop intermittent crackling contacts (e.g. UAe181: >1400 uV p99.99 despite 288 kOhm Z)
CLIP_BURST_UV: float = 250.0    # Clip rare non-neural movement/chewing transients so SVD/PCA is uncorrupted
# =============================================================================


def _log(msg: str) -> None:
    print(f"[sort_ua] {msg}", flush=True)


def resolve_ua_arrays(
    cli_arrays: Optional[List[str]] = None,
    params_obj: Any = None,
) -> List[str]:
    """
    Resolve which Utah arrays to process, honoring priority:
      1. Explicit CLI `--arrays`
      2. Env var `RCP_UA_ARRAYS` (comma-separated or JSON list)
      3. `PARAMS.probes['UA']['arrays_to_sort']`
      4. `DEFAULT_UA_ARRAYS` (['M1i'])
    """
    canonical = {a.lower(): a for a in ALL_UA_ARRAYS}

    def _normalize(vals: List[str]) -> List[str]:
        out: List[str] = []
        for v in vals:
            key = str(v).strip()
            if not key:
                continue
            if key.lower() == "all":
                return list(ALL_UA_ARRAYS)
            if key.lower() not in canonical:
                raise ValueError(f"Unknown Utah array {key!r}. Valid options: {list(ALL_UA_ARRAYS)} or 'all'.")
            norm = canonical[key.lower()]
            if norm not in out:
                out.append(norm)
        return out

    if cli_arrays:
        res = _normalize(cli_arrays)
        if res:
            return res

    env_val = os.environ.get("RCP_UA_ARRAYS", "").strip()
    if env_val:
        try:
            parsed = json.loads(env_val)
            if isinstance(parsed, list):
                res = _normalize([str(x) for x in parsed])
                if res:
                    return res
        except Exception:
            pass
        res = _normalize(env_val.replace(";", ",").split(","))
        if res:
            return res

    if params_obj is not None and hasattr(params_obj, "probes") and "UA" in (params_obj.probes or {}):
        cfg_arr = params_obj.probes["UA"].get("arrays_to_sort")
        if isinstance(cfg_arr, str):
            res = _normalize([cfg_arr])
            if res:
                return res
        elif isinstance(cfg_arr, (list, tuple)) and len(cfg_arr) > 0:
            res = _normalize([str(x) for x in cfg_arr])
            if res:
                return res

    return list(DEFAULT_UA_ARRAYS)


def _build_tdc2_params(n_jobs: int, chunk_duration: str) -> Dict[str, Any]:
    """
    Configure Tridesclous 2 for sparse 400 um Utah arrays (bandpass + median CMR applied upstream).
    """
    tdc2_params = ss.get_default_sorter_params("tridesclous2")
    tdc2_params["apply_preprocessing"] = False
    tdc2_params["apply_motion_correction"] = False
    tdc2_params["detect_threshold"] = 5.0
    tdc2_params["min_firing_rate"] = 0.05
    tdc2_params["job_kwargs"] = {"n_jobs": n_jobs, "chunk_duration": chunk_duration}
    return tdc2_params


def _detect_crackling_channels(
    rec_pp,
    candidate_ch_ids: List[str],
    p9999_thresh_uv: float = GLITCH_P9999_UV,
) -> List[str]:
    """
    Identify intermittent crackling/popping contacts that passed baseline impedance
    testing (e.g. 288 kOhm at 1 kHz) yet emit >800 uV glitches during recording.
    """
    if not candidate_ch_ids or p9999_thresh_uv <= 0:
        return []
    rec_sub = rec_pp.select_channels(candidate_ch_ids)
    n_s = rec_sub.get_num_samples()
    win = min(n_s, int(60.0 * rec_sub.get_sampling_frequency()))
    if win <= 0:
        return []
    tr_uv = rec_sub.get_traces(start_frame=0, end_frame=win, return_in_uV=True)
    if rec_sub.get_num_channels() >= 3:
        tr_uv = tr_uv - np.median(tr_uv, axis=1, keepdims=True)
    p9999 = np.percentile(np.abs(tr_uv), 99.99, axis=0)
    bad_glitch = [ch for ch, val in zip(candidate_ch_ids, p9999) if float(val) > p9999_thresh_uv]
    return bad_glitch


def run_sort_ua(
    session_loc: Optional[Path] = None,
    arrays: Optional[List[str]] = None,
    process_only: Optional[List[int]] = None,
    overwrite: bool = OVERWRITE,
    curation_mode: str = "auto",
    curation_file: Optional[Path] = None,
    apply_qm_filter: bool = APPLY_QM_FILTER,
    launch_gui: bool = LAUNCH_GUI,
) -> List[Path]:
    """
    Execute per-array Utah Array spike sorting across valid Blackrock conditions.
    """
    sess_dir = Path(session_loc).resolve() if session_loc else SESSION_LOC
    if sess_dir is None:
        raise ValueError("SESSION_LOC is not configured. Run via VELES or provide --session-dir.")

    monkey = os.environ.get("RCP_MONKEY") or MONKEY or "Nike"
    br_root = sess_dir / "Blackrock"
    out_base = sess_dir / "results"
    meta_root = sess_dir / "Metadata"
    nprw_aux_data = out_base / "aux_data" / "NPRW"
    ua_ckpt_out = out_base / "checkpoints" / "UA"
    spikesorting_ua_root = out_base / "checkpoints" / "spikesorting_ua"
    shift_csv = meta_root / "br_to_intan_shifts.csv"

    metadata_csv = METADATA_CSV if (METADATA_CSV and Path(METADATA_CSV).exists()) else None
    if metadata_csv is None and meta_root.exists():
        cands = [f for f in meta_root.glob("*metadata*.csv") if not f.name.startswith("._")]
        if cands:
            metadata_csv = cands[0]

    target_arrays = resolve_ua_arrays(cli_arrays=arrays, params_obj=PARAMS)
    env_launch = os.environ.get("RCP_UA_NO_GUI", "0") != "1"
    effective_launch_gui = bool(launch_gui and env_launch and (curation_mode in ("auto", "prepare")))
    n_jobs = PARAMS.parallel_jobs if PARAMS and hasattr(PARAMS, "parallel_jobs") else 7
    chunk_dur = PARAMS.chunk if PARAMS and hasattr(PARAMS, "chunk") else "4s"
    si.set_global_job_kwargs(n_jobs=n_jobs, chunk_duration=chunk_dur, progress_bar=True)

    ua_xls = rcp.ua_excel_path(REPO_ROOT, PARAMS.probes) if (PARAMS and hasattr(PARAMS, "probes")) else None
    ua_map = rcp.load_UA_mapping_from_excel(ua_xls) if ua_xls else None

    if not br_root.exists():
        raise FileNotFoundError(f"Blackrock directory not found: {br_root}")

    br_sessions = rcp.list_br_sessions(br_root)
    br_to_intan_name = rcp.get_metadata_mapping(metadata_csv, "BR_File", "Intan_FileName")
    br_to_port = rcp.get_metadata_mapping(metadata_csv, "BR_File", "UA_port")

    _log("=" * 72)
    _log(f"UTAH ARRAY SPIKE SORTING | Monkey: {monkey} | Arrays: {target_arrays}")
    _log(f"Scope: {'all' if not process_only else process_only} | Sorter: tridesclous2 ({'Median CMR' if USE_CMR else 'No CMR'})")
    _log(f"Checkpoints root: {spikesorting_ua_root}")
    _log("=" * 72)

    # 1. Discover valid Blackrock sessions and group by UA port ('A' / 'B')
    sessions_by_port: Dict[str, List[Tuple[Path, int, int]]] = {}
    for s_path in br_sessions:
        try:
            br_idx = int(s_path.name.split("_")[-1])
        except Exception:
            continue

        if process_only and len(process_only) > 0 and br_idx not in process_only:
            continue

        intan_name = br_to_intan_name.get(br_idx, s_path.name)
        n_trials = count_valid_trials_for_condition(intan_name, br_idx, out_base)
        if n_trials <= 0:
            _log(f"  [DROP] {s_path.name} (BR_{br_idx:03d}): 0 valid trials detected. Excluding.")
            continue

        raw_port = str(br_to_port.get(br_idx, "A")).strip().upper()
        ua_port = "B" if "B" in raw_port else "A"
        sessions_by_port.setdefault(ua_port, []).append((s_path, br_idx, n_trials))
        _log(f"  [KEEP] {s_path.name} (BR_{br_idx:03d}, Port {ua_port}): {n_trials} valid trials.")

    if not sessions_by_port:
        raise RuntimeError("No valid Blackrock conditions found for the requested scope.")

    completed_ckpts: List[Path] = []
    any_all_scope_done = False

    # 2. Sort per (port, array_name) so channel sets match cleanly across concatenated conditions
    for port in sorted(sessions_by_port.keys()):
        port_sessions = sessions_by_port[port]
        bad_elecs = rcp.get_session_impedances(sess_dir, utah_port=port).get("utah", set())
        if bad_elecs:
            _log(f"[Port {port}] Excluding {len(bad_elecs)} bad-impedance electrodes: {sorted(bad_elecs)}")

        # Preload / ensure artifact-corrected pp__<sess>__NS6 once per condition in this port
        pp_recs: Dict[str, Tuple[Any, int]] = {}

        for array_name in target_arrays:
            tag, scope_key, concat_ckpt, by_session_dir, _ = get_ua_spikesorting_paths(
                spikesorting_ua_root, array_name, port=port, process_only=process_only
            )
            concat_ckpt.mkdir(parents=True, exist_ok=True)
            if tag == "all":
                any_all_scope_done = True

            _log("-" * 72)
            _log(f"TARGET SCOPE: {scope_key} [{tag}] -> {concat_ckpt}")
            _log("-" * 72)

            has_existing = (
                (concat_ckpt / "analyzer_pre_slay").exists()
                or (concat_ckpt / "analyzer_qm_filtered").exists()
                or (concat_ckpt / "analyzer_manual").exists()
                or (concat_ckpt / "sorting_pre_curation").exists()
            )
            if has_existing and not overwrite:
                if not (
                    (concat_ckpt / "analyzer_pre_slay").exists()
                    or (concat_ckpt / "analyzer_qm_filtered").exists()
                    or (concat_ckpt / "analyzer_manual").exists()
                ):
                    _log(f"[{scope_key}] Existing sorting at {concat_ckpt} has 0 candidate units (overwrite=False); skipping.")
                    completed_ckpts.append(concat_ckpt)
                    continue
                _log(f"Existing sorting found at {concat_ckpt} (overwrite=False). Running curation workflow...")
                postprocess_sorting(
                    concat_ckpt=concat_ckpt,
                    spikesorting_root=spikesorting_ua_root,
                    mode=curation_mode,
                    curation_file=curation_file,
                    good_only=GOOD_ONLY,
                    by_session_dir=by_session_dir,
                    cond_tag=tag,
                    apply_qm_filter=apply_qm_filter,
                    launch_gui=effective_launch_gui,
                    probe_subdir=array_name,
                )
                completed_ckpts.append(concat_ckpt)
                continue

            # Load or generate exact IPCA-cleaned continuous recordings for each session
            if not pp_recs:
                for s_path, br_idx, _ in port_sessions:
                    if ua_map is None and not (ua_ckpt_out / f"pp__{s_path.name}__NS6").exists():
                        raise FileNotFoundError(
                            f"UA mapping Excel missing and cached {ua_ckpt_out / f'pp__{s_path.name}__NS6'} does not exist."
                        )
                    rec_pp, _ = rcp.preprocess_ua_session_ns6(
                        sess=s_path,
                        br_idx=br_idx,
                        ua_map=ua_map,
                        metadata_csv=metadata_csv,
                        shift_csv=shift_csv,
                        nprw_aux_data=nprw_aux_data,
                        ua_ckpt_out=ua_ckpt_out,
                        repo_root=REPO_ROOT,
                        monkey=monkey,
                        params_obj=PARAMS,
                        overwrite=overwrite,
                    )
                    pp_recs[s_path.name] = (rec_pp, br_idx)

            # Determine shared valid channels belonging to this array on this port
            ref_rec = pp_recs[port_sessions[0][0].name][0]
            ref_ch_ids = [str(c) for c in ref_rec.get_channel_ids()]
            probe_all, arr_ch_ids, chan_meta = rcp.build_ua_array_probe(
                repo_root=REPO_ROOT,
                monkey=monkey,
                array_name=array_name,
                channel_ids_present=ref_ch_ids,
                port=port,
                pitch_um=PITCH_UM,
            )
            del probe_all

            # Filter out bad-impedance channels and ensure every condition contains all remaining channels
            common_set = set.intersection(*(
                set(str(c) for c in pp_recs[s_path.name][0].get_channel_ids())
                for s_path, _, _ in port_sessions
            ))
            kept_ch_ids = [
                ch for ch in arr_ch_ids
                if (ch in common_set) and (chan_meta[ch]["electrode_id"] not in bad_elecs)
            ]
            if not kept_ch_ids:
                _log(f"[{scope_key}] No valid channels remaining after impedance/port filtering; skipping.")
                continue

            glitch_chs = _detect_crackling_channels(ref_rec, kept_ch_ids, p9999_thresh_uv=GLITCH_P9999_UV)
            if glitch_chs:
                _log(f"[{scope_key}] Excluding {len(glitch_chs)} crackling/glitch channel(s) (p99.99 > {GLITCH_P9999_UV:.0f} uV): {glitch_chs}")
                kept_ch_ids = [ch for ch in kept_ch_ids if ch not in set(glitch_chs)]
            if not kept_ch_ids:
                _log(f"[{scope_key}] No valid channels remaining after glitch filtering; skipping.")
                continue

            array_probe, kept_ch_ids, chan_meta = rcp.build_ua_array_probe(
                repo_root=REPO_ROOT,
                monkey=monkey,
                array_name=array_name,
                channel_ids_present=kept_ch_ids,
                port=port,
                pitch_um=PITCH_UM,
            )
            fs_ua = float(ref_rec.get_sampling_frequency())
            hi_hz = min(BP_HIGH_HZ, fs_ua * 0.45)
            _log(f"[{scope_key}] Selected {len(kept_ch_ids)} good channels (400 um pitch, BP {BP_LOW_HZ:.0f}-{hi_hz:.0f} Hz, {'Median CMR' if USE_CMR else 'No CMR'}).")

            per_sess_slices = []
            sess_names_kept: List[str] = []
            br_indices_kept: List[int] = []

            for s_path, br_idx, _ in port_sessions:
                rec_pp = pp_recs[s_path.name][0]
                rec_arr = rec_pp.select_channels(kept_ch_ids)
                rec_arr = rec_arr.set_probe(array_probe)
                rec_proc = spre.bandpass_filter(rec_arr, freq_min=BP_LOW_HZ, freq_max=hi_hz, dtype="float32")
                if USE_CMR and len(kept_ch_ids) >= 3:
                    rec_proc = spre.common_reference(rec_proc, reference="global", operator="median")
                if CLIP_BURST_UV and CLIP_BURST_UV > 0:
                    gains = np.asarray(rec_proc.get_channel_gains(), dtype=float)
                    med_gain = float(np.median(gains[gains > 0])) if np.any(gains > 0) else 1.0
                    clip_native = float(CLIP_BURST_UV / med_gain)
                    rec_proc = spre.clip(rec_proc, a_min=-clip_native, a_max=clip_native)
                per_sess_slices.append(rec_proc)
                sess_names_kept.append(s_path.name)
                br_indices_kept.append(br_idx)

            rec_concat = si.concatenate_recordings(per_sess_slices)
            rec_concat.annotate(is_filtered=True)
            session_boundaries = np.concatenate([[0], np.cumsum([r.get_num_samples() for r in per_sess_slices])])

            _log(f"[{scope_key}] Concatenated {len(per_sess_slices)} conditions: total duration = {rec_concat.get_total_duration():.1f} s")

            rec_saved_dir = concat_ckpt / "rec_concat_saved"
            if rec_saved_dir.exists():
                shutil.rmtree(rec_saved_dir, ignore_errors=True)
            rec_concat_saved = rec_concat.save(folder=rec_saved_dir, overwrite=True)

            sess_index_path = concat_ckpt / "session_index.pkl"
            with open(sess_index_path, "wb") as f:
                pickle.dump(
                    {
                        "session_boundaries": session_boundaries,
                        "sess_names": sess_names_kept,
                        "br_indices": br_indices_kept,
                        "fs": fs_ua,
                        "array_name": array_name,
                        "port": port,
                        "chan_meta": chan_meta,
                    },
                    f,
                )

            # Run Tridesclous 2 (per-channel SVD/PCA + template matching, no axial drift interpolation)
            tdc2_folder = concat_ckpt / "folder_TDC2"
            if tdc2_folder.exists():
                shutil.rmtree(tdc2_folder, ignore_errors=True)

            tdc2_params = _build_tdc2_params(n_jobs=n_jobs, chunk_duration=chunk_dur)
            _log(f"[{scope_key}] Running tridesclous2 (apply_preprocessing=False, apply_motion_correction=False)...")
            sorting = ss.run_sorter(
                sorter_name="tridesclous2",
                recording=rec_concat_saved,
                folder=tdc2_folder,
                remove_existing_folder=True,
                verbose=True,
                **tdc2_params,
            )
            _log(f"[{scope_key}] Raw tridesclous2 sorting produced {len(sorting.unit_ids)} units.")

            if sorting.get_num_units() > 0:
                sorting = scur.remove_duplicated_spikes(sorting)
                sorting = scur.remove_excess_spikes(sorting, rec_concat_saved)
                sorting = scur.remove_redundant_units(sorting, align=False, remove_strategy="max_spikes")

            precuration_folder = concat_ckpt / "sorting_pre_curation"
            if precuration_folder.exists():
                shutil.rmtree(precuration_folder, ignore_errors=True)
            sorting.save(folder=precuration_folder, overwrite=True)
            sorting = si.load(precuration_folder)
            _log(f"[{scope_key}] Pre-curation retained {len(sorting.unit_ids)} candidate units.")

            analyzer_folder = concat_ckpt / "analyzer_pre_slay"
            if analyzer_folder.exists():
                shutil.rmtree(analyzer_folder, ignore_errors=True)

            if sorting.get_num_units() > 0:
                analyzer_pre = si.create_sorting_analyzer(
                    sorting,
                    rec_concat_saved,
                    format="binary_folder",
                    folder=analyzer_folder,
                    overwrite=True,
                )
                analyzer_pre.compute(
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
                del analyzer_pre
                gc.collect()

                postprocess_sorting(
                    concat_ckpt=concat_ckpt,
                    spikesorting_root=spikesorting_ua_root,
                    mode="prepare",
                    curation_file=curation_file,
                    good_only=GOOD_ONLY,
                    by_session_dir=by_session_dir,
                    cond_tag=tag,
                    apply_qm_filter=apply_qm_filter,
                    launch_gui=effective_launch_gui,
                    probe_subdir=array_name,
                )
            else:
                _log(f"[{scope_key}] 0 units found; skipping SortingAnalyzer creation.")

            completed_ckpts.append(concat_ckpt)

    if any_all_scope_done and completed_ckpts:
        try:
            update_status_cell(monkey, PARAMS.session, "sort_ua", "done")
            _log("Updated data_status_reaching.csv: sort_ua = done")
        except Exception as e:
            _log(f"Status update note: {e}")

    return completed_ckpts


def main() -> None:
    parser = argparse.ArgumentParser(description="Sort Utah Array recordings per array using Tridesclous 2.")
    parser.add_argument("--session-dir", type=str, default=None, help="Session directory override.")
    parser.add_argument("--arrays", nargs="*", default=None, help="Arrays to sort (e.g. M1i SMA PMd M1s, or 'all').")
    parser.add_argument("--process-only", nargs="*", type=int, default=None, help="BR indices to sort.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run sorting even if checkpoints exist.")
    args = parser.parse_args()

    proc_only = resolve_process_only(args.process_only, params_obj=PARAMS)
    run_sort_ua(
        session_loc=Path(args.session_dir) if args.session_dir else None,
        arrays=args.arrays,
        process_only=proc_only,
        overwrite=bool(args.overwrite or OVERWRITE),
    )


if __name__ == "__main__":
    main()
