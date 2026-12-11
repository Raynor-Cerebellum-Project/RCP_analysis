"""
spikeinterface_curation.py
==========================

VELES-driven iterative manual curation helper for SpikeInterface GUI (`sigui`).

Workflow:
  1. Resolves the active session and `PROCESS_ONLY` condition scope from VELES.
  2. If no initial Kilosort4 sorting exists for that scope, runs `sort_nprw_kilosort4.py` first.
  3. If unapplied curation changes were saved (`Save in analyzer` in either `analyzer_pre_slay`
     or `analyzer_manual`), automatically runs `sort_nprw_kilosort4.py` to apply them and
     rebuild cleaned units (`analyzer_manual` + `sorting_curated` + `by_session*`).
  4. Ensures full GUI extensions (`correlograms`, `spike_amplitudes`, `principal_components`, etc.)
     exist on the target analyzer (`analyzer_manual` if present, otherwise `analyzer_pre_slay`).
  5. Opens `sigui` with `--curation` and the custom layout (`sigui_layout.json`).
  6. After you save and close the GUI, re-running this script via VELES applies your edits
     and immediately reopens the GUI on the updated cleaned units for further merging/splitting.
"""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import spikeinterface as si

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from preprocessing_scripts.sort_nprw_kilosort4 import (  # noqa: E402
    PARAMS,
    SESSION_LOC,
    _SIGUI_LAYOUT_FILE,
    _ensure_sigui_extensions,
    get_spikesorting_paths,
    resolve_pending_curation,
    resolve_process_only,
)

SORT_SCRIPT = _SCRIPT_DIR / "sort_nprw_kilosort4.py"


def _log(msg: str) -> None:
    print(f"[spikeinterface_curation] {msg}", flush=True)


def _run_sort_nprw() -> None:
    """Invoke sort_nprw_kilosort4.py with current VELES environment context."""
    _log(f"Running {SORT_SCRIPT.name}...")
    subprocess.run(
        [sys.executable, str(SORT_SCRIPT)],
        check=True,
        cwd=str(_REPO_ROOT),
        env=os.environ.copy(),
    )


def _pick_target_analyzer(concat_ckpt: Path) -> Optional[Path]:
    """Return analyzer_manual if curated units exist, else analyzer_pre_slay (or analyzer_qm_filtered)."""
    for name in ("analyzer_manual", "analyzer_pre_slay", "analyzer_qm_filtered"):
        cand = concat_ckpt / name
        if cand.exists():
            return cand
    return None


def _launch_sigui(analyzer_dir: Path) -> int:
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

    _log(f"Launching SpikeInterface GUI on: {analyzer_dir.name}")
    if _SIGUI_LAYOUT_FILE.exists():
        _log(f"Using layout: {_SIGUI_LAYOUT_FILE}")
    _log("Tip: Make your edits, click 'Save in analyzer', then close the window.")
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def main() -> None:
    if SESSION_LOC is None:
        raise ValueError("SESSION_LOC must be configured via VELES (params.yaml / RCP_LOCATION).")

    session_loc = Path(SESSION_LOC)
    proc_only = resolve_process_only(params_obj=PARAMS)
    spikesorting_root = session_loc / "results" / "checkpoints" / "spikesorting"
    tag, concat_ckpt, _, _, _ = get_spikesorting_paths(spikesorting_root, process_only=proc_only)

    _log("=" * 70)
    _log(f"SCOPE: [{tag}] ({'all conditions' if tag == 'all' else f'conditions: {proc_only}'})")
    _log(f"Checkpoints: {concat_ckpt}")
    _log("=" * 70)

    # 1. Run initial spike sorting if not yet created for this scope
    target_analyzer = _pick_target_analyzer(concat_ckpt)
    if target_analyzer is None:
        _log(f"No existing sorting found for scope [{tag}]. Running {SORT_SCRIPT.name} first...")
        _run_sort_nprw()
        target_analyzer = _pick_target_analyzer(concat_ckpt)
        if target_analyzer is None:
            raise FileNotFoundError(f"Expected SortingAnalyzer not found in {concat_ckpt} after running {SORT_SCRIPT.name}.")

    # 2. If saved curation changes have not yet been applied, run sort_nprw_kilosort4.py to rebuild clean units
    action, cur_json, _ = resolve_pending_curation(concat_ckpt)
    if action in ("apply_pre_slay", "apply_manual") and cur_json is not None:
        _log(f"Detected unapplied curation changes ({action}: {cur_json.name}).")
        _log("Applying curation and rebuilding cleaned units before opening GUI...")
        _run_sort_nprw()
        target_analyzer = _pick_target_analyzer(concat_ckpt)
        if target_analyzer is None:
            raise FileNotFoundError(f"Target analyzer missing in {concat_ckpt} after curation apply.")

    # 3. Ensure all GUI extensions (correlograms, spike_amplitudes, PCA, etc.) are valid on target analyzer
    an = si.load_sorting_analyzer(target_analyzer)
    _ensure_sigui_extensions(an)
    n_units = len(an.unit_ids)
    del an
    gc.collect()

    _log(f"Opening {target_analyzer.name} ({n_units} units) in SpikeInterface GUI...")
    rc = _launch_sigui(target_analyzer)
    if rc != 0:
        _log(f"SpikeInterface GUI exited with code {rc}.")

    # 4. Report next action based on whether user saved changes before closing
    post_action, post_json, _ = resolve_pending_curation(concat_ckpt)
    if post_action in ("apply_pre_slay", "apply_manual") and post_json is not None:
        _log("=" * 70)
        _log(f"Saved curation detected in: {post_json}")
        _log("Next:")
        _log("  - To apply these changes and continue curating cleaned units, rerun VELES with spikeinterface_curation.py.")
        _log("  - Or enable sort_nprw_kilosort4.py / segment_sorted_units_by_condition.py to segment and plot.")
        _log("=" * 70)
    else:
        _log("GUI closed with no new saved curation edits.")


if __name__ == "__main__":
    main()
