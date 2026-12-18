"""
ua_spikeinterface_curation.py
=============================

VELES-driven iterative manual curation helper for Utah Array SpyKING Circus 2 outputs
using SpikeInterface GUI (`sigui`).

Workflow:
  1. Resolves active session, `PROCESS_ONLY` scope, and target arrays (default: `M1i`).
  2. Discovers matching `(port, array)` sorting folders under
     `results/checkpoints/spikesorting_ua/UA_<array>_port<port>[_cond_...]`.
     If none exist yet, runs `sort_ua_arrays.py` first.
  3. For each array scope:
     - Applies any pending `Save in analyzer` curation edits via `sort_ua_arrays.py`
       so cleaned units (`analyzer_manual` + `sorting_curated` + `by_session*`) are rebuilt.
     - Ensures full GUI extensions (`correlograms`, `spike_amplitudes`, `principal_components`).
     - Launches `sigui` with `--curation` and `sigui_layout.json`.
     - Reports post-close save status cleanly.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path
from typing import List

import spikeinterface as si

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

try:
    from RCP_analysis.python.functions.config_loading import PARAMS, SESSION_LOC
except Exception:
    PARAMS = None
    SESSION_LOC = None
from RCP_analysis.python.functions.utils import get_ua_spikesorting_paths, resolve_process_only
from preprocessing_scripts.sort_nprw_kilosort4 import (
    _ensure_sigui_extensions,
    resolve_pending_curation,
)
from preprocessing_scripts.spikeinterface_curation import _launch_sigui, _pick_target_analyzer
from preprocessing_scripts.sort_ua_arrays import resolve_ua_arrays

SORT_UA_SCRIPT = _SCRIPT_DIR / "sort_ua_arrays.py"


def _log(msg: str) -> None:
    print(f"[ua_spikeinterface_curation] {msg}", flush=True)


def _run_sort_ua(arrays: List[str]) -> None:
    """Invoke sort_ua_arrays.py under current VELES environment."""
    _log(f"Running {SORT_UA_SCRIPT.name} for arrays={arrays}...")
    env = os.environ.copy()
    env["RCP_UA_ARRAYS"] = ",".join(arrays)
    env["RCP_UA_NO_GUI"] = "1"
    subprocess.run(
        [sys.executable, str(SORT_UA_SCRIPT)],
        check=True,
        cwd=str(_REPO_ROOT),
        env=env,
    )


def _discover_array_ckpts(spikesorting_ua_root: Path, array_name: str, proc_only) -> List[Path]:
    """Find matching UA_<array>_portA/B[_cond_...] sorting directories for the requested scope."""
    found: List[Path] = []
    for port in ("A", "B"):
        _, _, cand, _, _ = get_ua_spikesorting_paths(
            spikesorting_ua_root, array_name, port=port, process_only=proc_only
        )
        if cand.exists() and (_pick_target_analyzer(cand) is not None):
            found.append(cand)
    return found


def main() -> None:
    if SESSION_LOC is None:
        raise ValueError("SESSION_LOC must be configured via VELES (params.yaml / RCP_LOCATION).")

    session_loc = Path(SESSION_LOC)
    proc_only = resolve_process_only(params_obj=PARAMS)
    target_arrays = resolve_ua_arrays(params_obj=PARAMS)
    spikesorting_ua_root = session_loc / "results" / "checkpoints" / "spikesorting_ua"
    tag, _, _, _, _ = get_ua_spikesorting_paths(spikesorting_ua_root, target_arrays[0], process_only=proc_only)

    _log("=" * 72)
    _log(f"UA CURATION | Arrays: {target_arrays} | Scope: [{tag}]")
    _log("=" * 72)

    # 1. Run initial UA sorting if any requested array has no checkpoints yet
    missing_arrays = [a for a in target_arrays if not _discover_array_ckpts(spikesorting_ua_root, a, proc_only)]
    if missing_arrays:
        _log(f"No existing sorting found for {missing_arrays} [{tag}]. Running {SORT_UA_SCRIPT.name} first...")
        _run_sort_ua(missing_arrays)

    # 2. Curate each discovered (array, port) analyzer sequentially
    for array_name in target_arrays:
        ckpts = _discover_array_ckpts(spikesorting_ua_root, array_name, proc_only)
        if not ckpts:
            _log(f"Skipping {array_name}: no valid SortingAnalyzer created.")
            continue

        for concat_ckpt in ckpts:
            action, cur_json, _ = resolve_pending_curation(concat_ckpt)
            if action in ("apply_pre_slay", "apply_manual") and cur_json is not None:
                _log(f"[{concat_ckpt.name}] Applying pending curation ({action}) before opening GUI...")
                _run_sort_ua([array_name])

            target_analyzer = _pick_target_analyzer(concat_ckpt)
            if target_analyzer is None:
                _log(f"[{concat_ckpt.name}] Target analyzer missing after curation apply; skipping.")
                continue

            an = si.load_sorting_analyzer(target_analyzer)
            _ensure_sigui_extensions(an)
            n_units = len(an.unit_ids)
            del an
            gc.collect()

            _log(f"Opening {concat_ckpt.name} / {target_analyzer.name} ({n_units} units) in SpikeInterface GUI...")
            rc = _launch_sigui(target_analyzer)
            if rc != 0:
                _log(f"SpikeInterface GUI exited with code {rc} for {concat_ckpt.name}.")

            post_action, post_json, _ = resolve_pending_curation(concat_ckpt)
            if post_action in ("apply_pre_slay", "apply_manual") and post_json is not None:
                _log(f"[{concat_ckpt.name}] Saved edits detected in: {post_json}")
                _log("Rerun VELES with ua_spikeinterface_curation.py to apply & inspect cleaned units, or run segment_ua_sorted_units_by_condition.py.")
            else:
                _log(f"[{concat_ckpt.name}] GUI closed with no new saved curation edits.")


if __name__ == "__main__":
    main()
