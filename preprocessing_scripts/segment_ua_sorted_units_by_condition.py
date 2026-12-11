"""
segment_ua_sorted_units_by_condition.py
=======================================

Segments SpyKING Circus 2 sorted Utah Array single units (per array, e.g. M1i)
by fine-grained experimental condition and target on the native Blackrock ms timeline.
Reuses shared condition stream discovery and export helpers from
`segment_sorted_units_by_condition.py` and `RCP_analysis` utilities.
"""

from __future__ import annotations

import os
import sys
import json
import pickle
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import spikeinterface as si
import spikeinterface.curation as scur

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import RCP_analysis as rcp
try:
    from RCP_analysis.python.functions.config_loading import PARAMS, MONKEY, METADATA_CSV, SESSION_LOC, REPO_ROOT
except Exception:
    PARAMS = MONKEY = METADATA_CSV = SESSION_LOC = None
    REPO_ROOT = _REPO_ROOT

from RCP_analysis.python.functions.utils import (
    resolve_process_only,
    get_ua_spikesorting_paths,
    update_status_cell,
)
from preprocessing_scripts.segment_sorted_units_by_condition import (
    load_manual_remove_trials,
    discover_trial_streams_for_condition,
    export_segmented_condition_trials,
)
from preprocessing_scripts.sort_ua_arrays import resolve_ua_arrays


def _log(msg: str) -> None:
    print(f"[segment_ua] {msg}", flush=True)


def _load_curated_ua_sorting(
    concat_ckpt: Path,
    by_session_dir: Path,
    spikesorting_ua_root: Path,
    first_sess_name: str,
    array_name: str,
) -> Tuple[Optional[Any], np.ndarray]:
    """Load curated UA sorting from analyzer_manual, sorting_curated, or pending GUI JSON."""
    manual_analyzer = concat_ckpt / "analyzer_manual"
    curated_folder = concat_ckpt / "sorting_curated"
    precuration_analyzer = concat_ckpt / "analyzer_pre_slay"
    sigui_json = precuration_analyzer / "spikeinterface_gui" / "curation_data.json"

    if manual_analyzer.exists():
        an = si.load_sorting_analyzer(manual_analyzer)
        return an.sorting, np.asarray(an.sorting.unit_ids)
    if curated_folder.exists():
        s = si.load(curated_folder)
        return s, np.asarray(s.unit_ids)
    if sigui_json.exists() and precuration_analyzer.exists():
        try:
            cur_dict = json.loads(sigui_json.read_text(encoding="utf-8"))
            if (
                cur_dict.get("merges")
                or cur_dict.get("removed")
                or cur_dict.get("splits")
                or any(bool((e.get("labels") or {}).values()) for e in cur_dict.get("manual_labels", []))
            ):
                an_pre = si.load_sorting_analyzer(precuration_analyzer)
                s = scur.apply_curation(an_pre.sorting, cur_dict, censor_ms=None, new_id_strategy="append")
                if "quality" in s.get_property_keys():
                    keep = [u for u, q in zip(s.unit_ids, s.get_property("quality")) if str(q).strip().lower() != "noise"]
                    s = s.select_units(keep)
                return s, np.asarray(s.unit_ids)
        except Exception as e:
            _log(f"Note reading sigui curation JSON: {e}")

    if precuration_analyzer.exists():
        _log(f"MANUAL CURATION PENDING for {concat_ckpt.name} (run ua_spikeinterface_curation.py).")
        return None, np.empty(0, dtype=int)

    for cand in (
        by_session_dir / first_sess_name / array_name / "spike_trains.npz",
        spikesorting_ua_root / "by_session" / first_sess_name / array_name / "spike_trains.npz",
    ):
        if cand.exists():
            npz_spk = np.load(cand, allow_pickle=True)
            unit_keys = [k for k in npz_spk.files if k.startswith("unit_") and k[5:].isdigit()]
            return None, np.array(sorted(int(k[5:]) for k in unit_keys), dtype=int)

    return None, np.empty(0, dtype=int)


def _extract_unit_channel_metadata(
    concat_ckpt: Path,
    unit_ids: np.ndarray,
    chan_meta_lookup: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Resolve peak channel_id, ElectrodeID, and NSP_ID per curated unit ID."""
    n_u = len(unit_ids)
    ch_ids_out = np.full(n_u, "", dtype=object)
    elecs_out = np.full(n_u, -1, dtype=np.int32)
    nsps_out = np.full(n_u, -1, dtype=np.int32)

    for an_name in ("analyzer_manual", "analyzer_pre_slay"):
        an_dir = concat_ckpt / an_name
        if not an_dir.exists():
            continue
        try:
            an = si.load_sorting_analyzer(an_dir)
            if not an.has_extension("templates"):
                continue
            tpls = np.asarray(an.get_extension("templates").get_data())
            an_chs = [str(c) for c in an.channel_ids]
            uid_to_idx = {str(u): idx for idx, u in enumerate(an.unit_ids)}
            for i, uid in enumerate(unit_ids):
                u_idx = uid_to_idx.get(str(uid))
                if u_idx is None:
                    continue
                pk_idx = int(np.argmax(np.ptp(tpls[u_idx], axis=0)))
                ch_str = an_chs[pk_idx] if pk_idx < len(an_chs) else ""
                ch_ids_out[i] = ch_str
                if ch_str in chan_meta_lookup:
                    elecs_out[i] = int(chan_meta_lookup[ch_str].get("electrode_id", -1))
                    nsps_out[i] = int(chan_meta_lookup[ch_str].get("nsp_id", -1))
            break
        except Exception:
            continue

    return {"unit_channel_ids": ch_ids_out, "unit_electrode_ids": elecs_out, "unit_nsp_ids": nsps_out}


def run_ua_segmentation(
    session_loc: Optional[Path] = None,
    arrays: Optional[List[str]] = None,
    process_only: Optional[List[int]] = None,
    time_window_ms: Tuple[float, float] = (-500.0, 500.0),
) -> Path:
    """Segment sorted Utah Array units per condition and reach target."""
    sess_dir = Path(session_loc).resolve() if session_loc else SESSION_LOC
    if sess_dir is None:
        raise ValueError("SESSION_LOC could not be resolved.")

    monkey = os.environ.get("RCP_MONKEY") or MONKEY or "Nike"
    out_base = sess_dir / "results"
    spikesorting_ua_root = out_base / "checkpoints" / "spikesorting_ua"
    target_arrays = resolve_ua_arrays(cli_arrays=arrays, params_obj=PARAMS)

    proc_only = process_only if (process_only and len(process_only) > 0) else None
    tag, _, _, _, peri_sorted_root = get_ua_spikesorting_paths(
        spikesorting_ua_root, target_arrays[0], port=None, process_only=proc_only
    )

    _log("=" * 72)
    _log(f"UTAH ARRAY SEGMENTATION | Arrays: {target_arrays} | Scope: [{tag}]")
    _log(f"Output Root: {peri_sorted_root}")
    _log("=" * 72)

    meta_csv = METADATA_CSV if (METADATA_CSV and Path(METADATA_CSV).exists()) else None
    if meta_csv is None and (sess_dir / "Metadata").exists():
        cands = [f for f in (sess_dir / "Metadata").glob("*metadata*.csv") if not f.name.startswith("._")]
        if cands:
            meta_csv = cands[0]

    br_to_intan = rcp.get_metadata_mapping(meta_csv, "BR_File", "Intan_FileName") if meta_csv else {}
    meta_rows: Dict[int, Dict[str, Any]] = {}
    if meta_csv and meta_csv.exists():
        try:
            df_m = pd.read_csv(meta_csv, encoding="latin1")
            for _, r in df_m.iterrows():
                b_val = r.get("BR_File", r.get("br_idx"))
                if pd.notna(b_val):
                    try:
                        meta_rows[int(float(b_val))] = r.to_dict()
                    except Exception:
                        pass
        except Exception as e:
            _log(f"Warning reading metadata CSV: {e}")

    manual_drops = load_manual_remove_trials(REPO_ROOT / "config" / "manual_trial_remove.csv")
    total_files_exported = 0

    for array_name in target_arrays:
        for port in ("A", "B"):
            _, scope_key, concat_ckpt, by_session_dir, peri_out_base = get_ua_spikesorting_paths(
                spikesorting_ua_root, array_name, port=port, process_only=proc_only
            )
            sess_index_file = concat_ckpt / "session_index.pkl"
            if not sess_index_file.exists():
                continue

            with open(sess_index_file, "rb") as f:
                sess_index = pickle.load(f)

            session_boundaries = sess_index["session_boundaries"]
            sess_names = sess_index["sess_names"]
            br_indices = sess_index["br_indices"]
            fs_ua = float(sess_index.get("fs", 30000.0))
            chan_meta_lookup = sess_index.get("chan_meta", {})

            sorting, unit_ids = _load_curated_ua_sorting(
                concat_ckpt, by_session_dir, spikesorting_ua_root, sess_names[0], array_name
            )
            if len(unit_ids) == 0:
                continue

            unit_ch_meta = _extract_unit_channel_metadata(concat_ckpt, unit_ids, chan_meta_lookup)
            _log(f"[{scope_key}] Tracking {len(unit_ids)} curated {array_name} units across {len(sess_names)} conditions.")

            array_peri_root = peri_out_base / array_name
            array_peri_root.mkdir(parents=True, exist_ok=True)

            extra_npz = {
                **unit_ch_meta,
                "ua_array": array_name,
                "ua_port": port,
            }
            extra_mat = {
                "unit_electrode_ids": unit_ch_meta["unit_electrode_ids"].astype(np.int32),
                "unit_nsp_ids": unit_ch_meta["unit_nsp_ids"].astype(np.int32),
                "ua_array": array_name,
                "ua_port": port,
            }

            for i, (s_name, b_idx) in enumerate(zip(sess_names, br_indices)):
                if proc_only is not None and b_idx not in proc_only:
                    continue

                t_start, t_end = int(session_boundaries[i]), int(session_boundaries[i + 1])

                session_spike_br_ms: Dict[int, np.ndarray] = {}
                if sorting is not None:
                    for uid in unit_ids:
                        st = sorting.get_unit_spike_train(uid, segment_index=0)
                        samps = st[(st >= t_start) & (st < t_end)] - t_start
                        session_spike_br_ms[int(uid)] = samps.astype(float) / fs_ua * 1000.0
                else:
                    spk_file = by_session_dir / s_name / array_name / "spike_trains.npz"
                    if not spk_file.exists():
                        spk_file = spikesorting_ua_root / "by_session" / s_name / array_name / "spike_trains.npz"
                    npz_spk = np.load(spk_file, allow_pickle=True)
                    for uid in unit_ids:
                        samps = np.asarray(npz_spk[f"unit_{uid}"], float) if f"unit_{uid}" in npz_spk else np.zeros(0)
                        session_spike_br_ms[int(uid)] = samps / fs_ua * 1000.0

                intan_name = br_to_intan.get(b_idx, s_name)
                streams = discover_trial_streams_for_condition(out_base, intan_name, b_idx)
                if not streams:
                    _log(f"  [{s_name}] BR_{b_idx:03d}: No event timestamps found; skipping.")
                    continue

                drops = set()
                drops.update(manual_drops.get((intan_name, b_idx), set()))
                drops.update(manual_drops.get((s_name, b_idx), set()))

                total_files_exported += export_segmented_condition_trials(
                    streams_to_process=streams,
                    session_spike_br_ms=session_spike_br_ms,
                    unit_ids=unit_ids,
                    row_meta=meta_rows.get(b_idx, {}),
                    drops=drops,
                    peri_sorted_root=array_peri_root,
                    s_name=s_name,
                    b_idx=b_idx,
                    time_window_ms=time_window_ms,
                    fs_hz=fs_ua,
                    file_prefix=f"ua_sorted_peristim__{array_name}",
                    fs_key="fs_ua",
                    extra_npz_fields={**extra_npz, "session_name": intan_name, "br_session_name": s_name},
                    extra_mat_fields={**extra_mat, "session_name": intan_name, "br_session_name": s_name},
                )

    if tag == "all" and total_files_exported > 0:
        try:
            update_status_cell(monkey, PARAMS.session, "segment_ua", "done")
            _log("Updated data_status_reaching.csv: segment_ua = done")
        except Exception as e:
            _log(f"Status update note: {e}")

    _log("=" * 72)
    _log(f"Utah Array Segmentation Complete: {total_files_exported} files exported to {peri_sorted_root}")
    _log("=" * 72)
    return peri_sorted_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment sorted Utah Array units by condition and target.")
    parser.add_argument("--session-dir", type=str, default=None, help="Path to session directory.")
    parser.add_argument("--arrays", nargs="*", default=None, help="Arrays to segment (default: M1i).")
    parser.add_argument("--process-only", nargs="*", type=int, default=None, help="BR indices to process exclusively.")
    parser.add_argument("--win-min", type=float, default=-500.0, help="Window start ms relative to event.")
    parser.add_argument("--win-max", type=float, default=500.0, help="Window end ms relative to event.")
    args = parser.parse_args()

    proc_only = resolve_process_only(args.process_only, params_obj=PARAMS)
    run_ua_segmentation(
        session_loc=Path(args.session_dir) if args.session_dir else None,
        arrays=args.arrays,
        process_only=proc_only,
        time_window_ms=(args.win_min, args.win_max),
    )


if __name__ == "__main__":
    main()
