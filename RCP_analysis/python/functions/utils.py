from pathlib import Path
from typing import Any, Optional, List, Tuple
import pandas as pd, numpy as np
import json, csv, re
import spikeinterface as si
import spikeinterface.extractors as se
from scipy.signal import butter, filtfilt

def short_npz_name(path: Path) -> str:
    """
    Shorten a peristim NPZ filename for logging: drop the leading
    'peristim__<session>__' prefix, keep from 'BR_' onward (e.g.
    'peristim__NRR_RW022_260311_135426__BR_001_target_A.npz' -> 'BR_001_target_A.npz').
    Falls back to the full filename if no 'BR_' segment is found.
    """
    parts = path.name.split("__")
    return next((p for p in parts if "BR_" in p), path.name)

def update_status_cell(
    csv_path: Path,
    row_id: str,
    column: str,
    value: str,
    id_column: str,
) -> None:
    """
    data_status.csv, set the cell at (row where id_column == row_id,
    `column`) to `value`, and write the file back in place.

    row_id:  value in the ID column identifying the row, e.g. "NRR_RW011"
    column:  header name of the cell to update, e.g. "Peristim traces extracted"
    value:   new cell contents, e.g. "Completed"

    Raises KeyError if `column` isn't a header, LookupError if no row matches row_id.
    """
    csv_path = Path(csv_path)

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if fieldnames is None:
        raise ValueError(f"{csv_path} has no header row")
    if column not in fieldnames:
        raise KeyError(
            f"column {column!r} not found; available columns: {fieldnames}"
        )
    if id_column not in fieldnames:
        raise KeyError(f"id column {id_column!r} not found in {csv_path}")

    matched = [r for r in rows if r[id_column] == row_id]
    if not matched:
        raise LookupError(f"no row with {id_column}={row_id!r} in {csv_path}")
    if len(matched) > 1:
        raise LookupError(
            f"{len(matched)} rows match {id_column}={row_id!r}; expected exactly one"
        )

    matched[0][column] = value

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        
# Building OCR and DLC dictionary for mapping
def _parse_condition_cam(path: Path):
    """
    Take in names such as:
      NRR_RW007_001_[date]_Cam-0_ocr.csv
      NRR_RW007_001_[date]_Cam-1DLC_Resnet50_....csv
    and outputs the condition ID, camera #, and DLC or OCR file
    """
    name = path.name
    if "_Cam-" not in name: # If not from a camera, ignore files
        return None, None

    cond_id, after = name.split("_Cam-", 1) # Get condition ID
    if not after:
        return None, None

    cam_char = after[0] # Get camera
    if cam_char not in "0123456789": # won't have more than 10 cameras I guess
        return None, None
    return cond_id, int(cam_char)

def find_per_cond_inputs(video_root: Path) -> dict[str, dict]:
    """
    Scan VIDEO_ROOT/DLC for OCR/DLC files and keep newest file.
    Return conditions that have both cams for both 'ocr' and 'dlc'
    """
    per: dict[str, dict] = {}  # cond -> {'ocr': {cam: Path}, 'dlc': {cam: Path}}
    for subdir, csv_type in (("DLC", "dlc"), ("OCR", "ocr")):
        root = video_root / subdir
        if not root.is_dir():
            continue
        for path in root.rglob("NRR_*_Cam-*.csv"):
            cond_id, cam_num = _parse_condition_cam(path)
            if not cond_id or cam_num is None:
                continue
            bucket = per.setdefault(cond_id, {"ocr": {}, "dlc": {}})
            prev = bucket[csv_type].get(cam_num)
            if prev is None or path.stat().st_mtime > prev.stat().st_mtime:
                bucket[csv_type][cam_num] = path

    required = {0, 1}
    return {
        cond: d for cond, d in per.items()
        if set(d["ocr"]) >= required and set(d["dlc"]) >= required
    }

def get_metadata_mapping(meta_csv: Path, field1: str, field2: str) -> dict[int, str]:
    """
    field1 -> field2 mapping.
    - keys are int
    - values are stripped strings (no casting)
    """
    if meta_csv is None or not Path(meta_csv).exists():
        print(f"[get_metadata_mapping] Warning: Metadata file not found at '{meta_csv}'. Returning empty mapping.")
        return {}
    with meta_csv.open(encoding="utf-8-sig", newline="") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames:
            raise ValueError(f"{meta_csv.name}: missing header row")

        mapping: dict[int, str] = {}
        for row in rdr:
            try:
                k_raw = (row.get(field1) or "").strip()
                v_raw = (row.get(field2) or "").strip()
                if k_raw == "" or v_raw == "":
                    continue
                k = int(k_raw)
            except Exception:
                continue

            mapping[k] = v_raw

        return mapping

def detect_IR_crossings(x: np.ndarray, fs: float | None, refractory_sec: float = 0.0005) -> np.ndarray:
    x = np.asarray(x, float).ravel()
    if x.size == 0:
        return np.array([], np.int64)

    # fill NaNs without changing indexing
    if not np.isfinite(x).all():
        med = np.nanmedian(x)
        x = np.nan_to_num(x, nan=med)

    lo, hi = float(np.min(x)), float(np.max(x))
    thr = 0.5 * (lo + hi)
    b = (x > thr).astype(np.int8)

    db = np.diff(b, prepend=b[0])
    edges = np.flatnonzero(db == -1)

    if edges.size == 0:
        return edges.astype(np.int64)

    refr = max(1, int(round(refractory_sec * fs))) if (fs and fs > 0) else 1
    keep = [edges[0]]
    for e in edges[1:]:
        if e - keep[-1] >= refr:
            keep.append(e)
    return np.asarray(keep, np.int64)

# OCR / DLC
def load_ocr_map(ocr_csv: Path) -> pd.DataFrame:
    """
    Load OCR file
    """
    df = pd.read_csv(ocr_csv)
    col_avi = "AVI_framenum"
    col_ocr = "OCR_framenum"
    col_cor = "CORRECTED_framenum"

    out = df[[col_avi, col_ocr, col_cor]].copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    last = out.dropna().tail(1)
    
    if last.empty:
        raise ValueError(f"{ocr_csv} has no valid OCR rows.")
    last_ocr = int(last[col_ocr].iloc[0])
    last_cor = int(last[col_cor].iloc[0])
    if last_ocr != last_cor:
        print(f"[warn] {ocr_csv.name}: last OCR_framenum ({last_ocr}) != CORRECTED_framenum ({last_cor}); continuing.")
        
    return out

def load_dlc(dlc_csv: Path) -> pd.DataFrame:
    """
        Load DLC file. If the first column is 'frame' (in any header
        level), use it as the AVI_framenum index; otherwise use 0..N-1.
        Columns are flattened and cast to numeric where possible. TODO
    """
    df = pd.read_csv(dlc_csv, header=[0, 1, 2])

    # Detect a 'frame' first column (any header level says 'frame')
    first = df.columns[0]
    levels = [first] if not isinstance(first, tuple) else list(first)
    levels_lc = [str(x).strip().lower() for x in levels]

    if any(x == "frame" for x in levels_lc):
        frame_col = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        df = df.drop(columns=[df.columns[0]])
        idx = pd.Index(np.rint(frame_col.values).astype("Int64"), name="AVI_framenum")
    else:
        # Drop DLC “scorer/index” style column if present
        first0 = str(levels[0]).lower()
        if first0 in ("scorer", "index", ""):
            df = df.drop(columns=[df.columns[0]])
        idx = pd.RangeIndex(len(df), name="AVI_framenum")

    # Flatten multi-index columns
    flat_cols = []
    for col in df.columns.values:
        if isinstance(col, tuple):
            parts = [str(x) for x in col if str(x) != "nan"]
        else:
            parts = [str(col)]
        flat_cols.append("_".join(parts).strip())
    df.columns = flat_cols

    # Numeric where possible
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df.index = idx
    return df

def align_dlc_to_corrected(dlc_df: pd.DataFrame, ocr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Map DLC rows (indexed by AVI_framenum) into a DataFrame indexed by
    CORRECTED_framenum. Dropped frames become NaNs. TODO
    """
    # Round to nearest int when constructing mapping; NaNs are dropped
    map_df = ocr_df.dropna(subset=["AVI_framenum", "CORRECTED_framenum"]).copy()
    map_df["AVI_framenum"] = np.rint(map_df["AVI_framenum"].to_numpy()).astype(int)
    map_df["CORRECTED_framenum"] = np.rint(map_df["CORRECTED_framenum"].to_numpy()).astype(int)

    avi_to_corr = dict(zip(map_df["AVI_framenum"].values, map_df["CORRECTED_framenum"].values))

    max_corr = int(np.rint(ocr_df["CORRECTED_framenum"].dropna().max()))
    out = pd.DataFrame(
        index=pd.RangeIndex(0, max_corr + 1, name="CORRECTED_framenum"),
        columns=dlc_df.columns,
        dtype=float,
    )

    # place DLC rows at corrected positions
    # dlc_df.index is AVI_framenum (nullable int); coerce to ints where present
    for avi, row in dlc_df.iterrows():
        if pd.isna(avi):
            continue
        avi_int = int(np.rint(float(avi)))
        corr = avi_to_corr.get(avi_int)
        if corr is not None:
            out.loc[corr] = row.values

    return out

def frame2sample_br_ns5_sync(
    n_corrected: int,
    ns_path: Path,
    sync_chan: int,
):
    """
    Read Blackrock NS5, detect rising edges on,
    and return sample indices corresponding to the frames.

    Returns:
    samples: (n_corrected,) int32
    """
    # Load sync channel
    rec = se.read_blackrock(str(ns_path), stream_id="5")
    ch_ids = list(rec.get_channel_ids())  # typically ints
    if sync_chan not in ch_ids:
        raise KeyError(f"Channel id {sync_chan} not found in {ns_path.name}. First few: {ch_ids[:8]}")
    sig = rec.get_traces(channel_ids=[sync_chan]).astype(np.float32).squeeze()

    # --- rising-edge detection with hysteresis
    if sig.size == 0:
        raise RuntimeError("Empty sync signal.")
    # downsampled stats for thresholds
    step = max(1, sig.size // 20000)
    ds = sig[::step]
    lo = 0.5 * (ds.min() + ds.max())
    hi = 0.5 * (lo + ds.max())

    edges = []
    high = False
    for i, v in enumerate(sig):
        if not high and v >= hi:
            edges.append(i)
            high = True
        elif high and v <= lo:
            high = False

    edges = np.asarray(edges, dtype=np.int32)
    if edges.size < n_corrected:
        print(
            f"[warn] NS5 rising edges ({edges.size}) fewer than corrected frames ({n_corrected}); "
            f"truncating to {edges.size} frames."
        )
        return edges

    samples = edges[:n_corrected]
    return samples

def frame2sample_br_ns2_sync(
    n_corrected: int,
    ns_path: Path,
    sync_chan: int,
):
    """
    Read Blackrock NS2, detect rising edges on `sync_chan`,
    and return sample indices corresponding to the frames.

    Parameters
    ----------
    n_corrected : int
        Number of corrected frames (length of the desired mapping).
    ns_path : Path
        Path to the .ns2 file.
    sync_chan : int
        Channel id in the NS2 file carrying the VOG sync signal.

    Returns
    -------
    samples : (n_corrected,) int32
        Sample indices of the rising edges, one per corrected frame.
    """
    # Load sync channel from NS2 (LFP) stream
    rec = se.read_blackrock(str(ns_path), stream_name="nsx2", all_annotations=True)

    ch_ids = list(rec.get_channel_ids())  # typically ints
    if sync_chan not in ch_ids:
        raise KeyError(
            f"Channel id {sync_chan} not found in {ns_path.name}. "
            f"First few: {ch_ids[:8]}"
        )

    sig = rec.get_traces(channel_ids=[sync_chan]).astype(np.float32).squeeze()

    # --- rising-edge detection with hysteresis (same logic as ns5 version) ---
    if sig.size == 0:
        raise RuntimeError("Empty sync signal.")

    # downsampled stats for thresholds
    step = max(1, sig.size // 20000)
    ds = sig[::step]
    lo = 0.5 * (ds.min() + ds.max())
    hi = 0.5 * (lo + ds.max())

    edges = []
    high = False
    for i, v in enumerate(sig):
        if not high and v >= hi:
            edges.append(i)
            high = True
        elif high and v <= lo:
            high = False

    edges = np.asarray(edges, dtype=np.int32)
    if edges.size < n_corrected:
        raise RuntimeError(
            f"NS2 rising edges ({edges.size}) fewer than corrected frames ({n_corrected})."
        )

    samples = edges[:n_corrected]
    return samples

_CAM_IN_NAME_RE = re.compile(r"Cam[-_]?([01])", re.IGNORECASE)

def _is_ns5_col(name: str) -> bool:
    # accept 'ns5_sample', 'ns5sample', and variants like 'ns5_sample_15'
    return re.fullmatch(r"(?:ns5[_ ]?sample)(?:_\d+)?", str(name).strip().lower()) is not None

def _flatten_cols_mi(mi: pd.MultiIndex) -> list[str]:
    """
    Flatten possibly-messy MultiIndex columns:
    - Drop 'nan' / 'Unnamed.*' levels
    - Join remaining parts with '_'
    - Normalize any ns5-sample-like column to 'ns5_sample'
    """
    flat = []
    for tup in mi.values:
        parts = [str(x) for x in tup if str(x).lower() not in ("nan", "none") and not str(x).startswith("Unnamed")]
        if not parts:
            parts = [""]
        name = "_".join(p.strip() for p in parts if p.strip())
        # Normalize ns5 column variants (e.g., "ns5_sample_15" -> "ns5_sample")
        if _is_ns5_col(name):
            name = "ns5_sample"
        flat.append(name)
    return flat

def _read_behavior_csv_robust(csv_path: Path, num_cam: int) -> tuple[pd.DataFrame, str]:
    """
    If num_cam > 1, read as a 2-level header (for both-cam CSVs).
    Else read as a single header (for single-cam CSVs).
    Always normalize any ns5* columns to 'ns5_sample'.
    """
    if num_cam not in (1, 2):
        raise ValueError("num_cam must be 1 or 2")

    if num_cam > 1:
        # Two-camera/both-cams format
        df = pd.read_csv(csv_path, header=[0, 1], index_col=0)
        df.columns = _flatten_cols_mi(df.columns)  # uses your helper to clean MI and ns5 variants
    else:
        # Single-camera format
        df = pd.read_csv(csv_path, header=0, index_col=0)
        # normalize column names to strings then collapse ns5 variants
        cols = []
        for c in df.columns:
            name = str(c)
            if _is_ns5_col(name):  # e.g., 'ns5_sample_15' => 'ns5_sample'
                name = "ns5_sample"
            cols.append(name)
        df.columns = cols

    # Ensure we have a usable ns5 column and standardize its name
    ns5_col = next((c for c in ("ns5_sample", "cam0_ns5_sample", "cam1_ns5_sample") if c in df.columns), None)
    if ns5_col is None:
        # fallback: accept any column matching the pattern
        for c in df.columns:
            if _is_ns5_col(c):
                ns5_col = c
                break
    if ns5_col is None:
        raise ValueError(f"{csv_path.name} missing ns5_sample column")

    if ns5_col != "ns5_sample":
        df = df.rename(columns={ns5_col: "ns5_sample"})
        ns5_col = "ns5_sample"

    return df, ns5_col

def load_behavior_npz(csv_path: Path, num_cam: int):
    """
    Reads aligned behavior CSV and returns:
      ns5_sample: (N,) int64
      cam0: (N, D0) float32, cam0_cols: list[str]
      cam1: (N, D1) float32, cam1_cols: list[str]

    num_cam: 1 or 2. Function is tolerant to files that only include one cam even when num_cam=2.
    """
    if num_cam not in (1, 2):
        raise ValueError("num_cam must be 1 or 2")

    df, ns5_col = _read_behavior_csv_robust(csv_path, num_cam)

    # Final ns5 normalization (guards against odd headers)
    if ns5_col is None:
        ns5_col = next((c for c in ("ns5_sample", "cam0_ns5_sample", "cam1_ns5_sample") if c in df.columns), None)
    if ns5_col is None:
        raise ValueError(f"{csv_path.name} missing ns5_sample column")

    ns5_sample = pd.to_numeric(df[ns5_col], errors="coerce").to_numpy()
    ns5_sample = np.rint(ns5_sample).astype(np.int64)

    # If columns are already prefixed, use them directly.
    has_cam0_pref = any(c.startswith("cam0_") for c in df.columns)
    has_cam1_pref = any(c.startswith("cam1_") for c in df.columns)

    if has_cam0_pref or has_cam1_pref:
        cam0_cols = [c for c in df.columns if c.startswith("cam0_") and c != "cam0_ns5_sample"]
        cam1_cols = [c for c in df.columns if c.startswith("cam1_") and c != "cam1_ns5_sample"]

        cam0 = df[cam0_cols].to_numpy(dtype=np.float32) if cam0_cols else np.zeros((len(df), 0), np.float32)
        cam1 = df[cam1_cols].to_numpy(dtype=np.float32) if cam1_cols else np.zeros((len(df), 0), np.float32)

        if num_cam == 1 and cam0.shape[1] and cam1.shape[1]:
            print(f"[warn] {csv_path.name} contains cam0_ and cam1_ columns but num_cam=1; returning both.")
        return ns5_sample, cam0, cam0_cols, cam1, cam1_cols

    # Otherwise, assume single-cam style: everything except the ns5 col are this cam’s features.
    feat_cols = [c for c in df.columns if c != ns5_col]

    if num_cam == 2:
        # Try to infer cam from filename; if absent, assume cam0.
        m = _CAM_IN_NAME_RE.search(csv_path.name)
        inferred_cam = int(m.group(1)) if m else 0

        if inferred_cam == 0:
            cam0_cols = feat_cols
            cam1_cols = []
            cam0 = df[cam0_cols].to_numpy(dtype=np.float32) if cam0_cols else np.zeros((len(df), 0), np.float32)
            cam1 = np.zeros((len(df), 0), np.float32)
        else:
            cam0_cols = []
            cam1_cols = feat_cols
            cam0 = np.zeros((len(df), 0), np.float32)
            cam1 = df[cam1_cols].to_numpy(dtype=np.float32) if cam1_cols else np.zeros((len(df), 0), np.float32)

        return ns5_sample, cam0, cam0_cols, cam1, cam1_cols

    # num_cam == 1
    cam0_cols = feat_cols
    cam1_cols = []
    cam0 = df[cam0_cols].to_numpy(dtype=np.float32) if cam0_cols else np.zeros((len(df), 0), np.float32)
    cam1 = np.zeros((len(df), 0), np.float32)
    return ns5_sample, cam0, cam0_cols, cam1, cam1_cols

# ---------- Intan utils ----------
def list_intan_sessions(root: Path) -> list[Path]:
    root = Path(root)
    return sorted([p for p in root.iterdir() if p.is_dir()])

def save_recording(rec: si.BaseRecording, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec.save(folder=out_dir, overwrite=True)

def load_intan_aux(npz_path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    aux_file = np.load(npz_path, allow_pickle=True, mmap_mode="r")

    # meta / fs
    if "meta" in aux_file.files:
        meta = json.loads(str(aux_file["meta"]))
    else:
        raise RuntimeError(f"No 'meta' in {npz_path}")
    
    if "aux_traces" not in aux_file.files:
        raise RuntimeError(f"No 'aux_traces' in {npz_path}")

    aux_signal = aux_file["aux_traces"] # (n_channels, n_samples)
    if aux_signal.ndim != 2:
        raise RuntimeError(f"'aux_traces' in {npz_path} is not 2D, got shape {aux_signal.shape}")
    if aux_signal.shape[0] < 2:
        aux_signal = np.vstack([aux_signal, np.zeros_like(aux_signal)])

    triangle_sync_signal  = aux_signal[0] # TODO Make these channels customizable?
    br_template_signal = aux_signal[1]
    return triangle_sync_signal, br_template_signal, float(meta["fs_hz"])

# Analysis / alignment

def extract_peristim_segments(
    rate_hz: np.ndarray,
    counts: np.ndarray | None,
    t_ms: np.ndarray,
    stim_ms: np.ndarray,
    win_ms: tuple[float, float] = (-800.0, 1200.0),
    min_trials: int = 1,
):
    """
    Return:
      rate_segments   : (n_trials, n_ch, n_twin)
      count_segments  : (n_trials, n_ch, n_twin) or None if counts is None
      rel_time_ms     : (n_twin,)
      stim_ms_valid   : (n_trials,) subset of stim_ms that produced valid segments

    Skips triggers whose window falls outside t_ms or whose slice length
    doesn't match the expected window length.
    """
    rate_hz = np.asarray(rate_hz, float)
    if rate_hz.ndim != 2:
        raise ValueError(f"rate_hz must be (n_ch, T); got shape {rate_hz.shape}")

    if counts is not None:
        counts = np.asarray(counts)
        if counts.shape != rate_hz.shape:
            raise ValueError(
                f"counts must have same shape as rate_hz; "
                f"got rate_hz {rate_hz.shape}, counts {counts.shape}"
            )

    t_ms = np.asarray(t_ms, float).ravel()
    stim_ms = np.asarray(stim_ms, float).ravel()
    if t_ms.size < 2:
        raise ValueError("t_ms must have length >= 2")

    t_min, t_max = float(t_ms[0]), float(t_ms[-1])
    seg_len_ms = win_ms[1] - win_ms[0]

    # Assume uniform binning for rates:
    dt = float(np.nanmedian(np.diff(t_ms)))  # ms per bin
    n_twin = int(round(seg_len_ms / dt))
    rel_time_ms = np.arange(n_twin, dtype=float) * dt + win_ms[0]

    rate_segments: list[np.ndarray] = []
    count_segments: list[np.ndarray] = [] if counts is not None else []
    stim_valid: list[float] = []

    for s in stim_ms:
        start_ms = s + win_ms[0]
        end_ms   = s + win_ms[1]

        # skip partial windows
        if start_ms < t_min or end_ms > t_max:
            continue

        # slice indices on t_ms
        i0 = int(np.searchsorted(t_ms, start_ms, side="left"))
        i1 = int(np.searchsorted(t_ms, end_ms,   side="left"))

        seg_rate = rate_hz[:, i0:i1]  # (n_ch, maybe n_twin)

        # Safety: ensure equal length
        if seg_rate.shape[1] != n_twin:
            continue

        if counts is not None:
            seg_counts = counts[:, i0:i1]
            # paranoid check
            if seg_counts.shape[1] != n_twin:
                continue
            count_segments.append(seg_counts)

        rate_segments.append(seg_rate)
        stim_valid.append(s)

    kept = len(rate_segments)
    if kept < min_trials:
        raise RuntimeError(
            f"Only {kept} peri-stim segments available (min_trials={min_trials})."
        )

    rate_segments_arr = np.stack(rate_segments, axis=0)  # (n_trials, n_ch, n_twin)
    if counts is not None:
        count_segments_arr = np.stack(count_segments, axis=0)
    else:
        count_segments_arr = None

    stim_ms_valid = np.asarray(stim_valid, dtype=float)  # (n_trials,)
    return rate_segments_arr, count_segments_arr, rel_time_ms, stim_ms_valid

def baseline_zero_each_trial(
    segments: np.ndarray,
    rel_time_ms: np.ndarray,
    normalize_first_ms: float = 200.0,
):
    """
    For each trial & channel, subtract the mean over the first `normalize_first_ms`
    of the segment (i.e., from window start to start+normalize_first_ms).
    segments: (n_trials, n_ch, n_twin)
    """
    t0 = rel_time_ms[0]
    mask = (rel_time_ms >= t0) & (rel_time_ms < t0 + normalize_first_ms)
    if mask.sum() < 1:
        raise ValueError("Baseline window has 0 bins — check your timebase and dt.")
    base = np.nanmean(segments[:, :, mask], axis=2, keepdims=True)  # (n_trials, n_ch, 1)
    return segments - base # TODO This is subtracting baseline, can try using FRtrial = FR trial/(FR baseline + 1)

def median_across_trials(zeroed_segments: np.ndarray) -> np.ndarray:
    """
    Median across trials per channel×time, ignoring NaNs.
    If a (ch, t) bin is all-NaN across trials, the result stays NaN.
    Input:  (n_trials, n_ch, n_t)  ->  (n_ch, n_t)
    """
    z = np.asarray(zeroed_segments, dtype=float)
    med = np.ma.median(np.ma.masked_invalid(z), axis=0).filled(np.nan)
    return med

def variance_across_trials(zeroed_segments: np.ndarray) -> np.ndarray:
    """
    Variance across trials per channel×time, ignoring NaNs.
    If a (ch, t) bin is all-NaN across trials, the result stays NaN.
    Input:  (n_trials, n_ch, n_t)  ->  (n_ch, n_t)
    """
    z = np.asarray(zeroed_segments, dtype=float)
    var = np.ma.var(np.ma.masked_invalid(z), axis=0).filled(np.nan)
    return var

# Stim
def load_stim_detection(npz_path: Path) -> dict[str, np.ndarray]:
    """
    Required fields:
      - trigger_pairs         : (n_pulses, 2) [start, end] in Intan index space
      - block_bounds_samples  : (n_blocks, 2) [start, end] in Intan index space
      - pulse_sizes           : (n_pulses,)
    Optional:
      - active_channels       : (n_active,)
    """
    with np.load(npz_path, allow_pickle=False) as z:
        required = ("trigger_pairs", "block_bounds_samples", "pulse_sizes")
        missing = [k for k in required if k not in z.files]
        if missing:
            raise KeyError(f"{npz_path} missing required keys: {missing}")

        active = z.get("active_channels")
        active_channels = (np.asarray(active, dtype=np.int32)
                           if active is not None else np.empty(0, dtype=np.int32))

        trigger_pairs = np.asarray(z["trigger_pairs"], dtype=np.int64)
        block_bounds_samples = np.asarray(z["block_bounds_samples"], dtype=np.int64)
        pulse_sizes = np.asarray(z["pulse_sizes"], dtype=np.int32)

        if "pulses_per_block" in z.files:
            pulses_per_block = np.asarray(z["pulses_per_block"], dtype=np.int32)
        elif block_bounds_samples.size and trigger_pairs.size:
            t_starts = trigger_pairs[:, 0]
            b_starts = block_bounds_samples[:, 0]
            b_ends = block_bounds_samples[:, 1]
            pulses_per_block = np.array([np.sum((t_starts >= s) & (t_starts <= e)) for s, e in zip(b_starts, b_ends)], dtype=np.int32)
        else:
            pulses_per_block = np.empty(0, dtype=np.int32)

    return {
        "active_channels": active_channels,
        "trigger_pairs": trigger_pairs,
        "block_bounds_samples": block_bounds_samples,
        "pulse_sizes": pulse_sizes,
        "pulses_per_block": pulses_per_block,
    }

def stim_npz_path_from_br_idx(
    br_idx: int,
    mapping_csv: Path,        # CSV with Intan_File, BR_File
    nprw_aux_root: Path,
) -> Path | None:
    """
    Given a BR_File index (br_idx), return the corresponding
    stim_stream.npz path for the matching Intan session, or None
    if anything cannot be resolved.
    """

    # Map BR_File to Intan_File using metadata
    if not mapping_csv.exists():
        print(f"[WARN] mapping CSV not found: {mapping_csv}")
        return None, None
    br_to_intan = get_metadata_mapping(mapping_csv, "BR_File", "Intan_File")
    if br_idx not in br_to_intan:
        print(f"[WARN] BR {br_idx:03d} not in mapping CSV.")
        return None, None
    intan_idx = int(br_to_intan[br_idx])

    # Get session name from Intan_streams folders
    stream_dirs = sorted(
        d for d in nprw_aux_root.glob("*_Intan_streams") if d.is_dir()
    )
    if not stream_dirs:
        print(f"[WARN] No *_Intan_streams dirs under {nprw_aux_root}")
        return None, None

    # Strip the suffix to get session names
    suffix = "_Intan_streams"
    sessions = [
        d.name[:-len(suffix)]
        for d in stream_dirs
        if d.name.endswith(suffix)
    ]

    # Intan_File is 1-based
    if not (1 <= intan_idx <= len(sessions)):
        print(f"[WARN] Intan_File {intan_idx} out of range for {len(sessions)} sessions.")
        return None, None

    session = sessions[intan_idx - 1]

    stim_npz_path = nprw_aux_root / f"{session}_Intan_streams" / "stim_stream.npz"
    return stim_npz_path, session

def detect_stim_channels_from_npz(
    stim_npz_path: Path,
    eps: float = 1e-12,
    min_edges: int = 1,
) -> np.ndarray:
    """
    Return GEOMETRY-ORDERED indices of stimulated channels by counting 0→nonzero
    rising edges over the full 'stim_traces' array stored in the NPZ.
    NaN-safe: ignores channels with no finite data.
    """
    stim_npz_path = Path(stim_npz_path)
    if not stim_npz_path.exists():
        return np.array([], dtype=int)

    with np.load(stim_npz_path, allow_pickle=False) as z:
        if "stim_traces" not in z:
            return np.array([], dtype=int)

        X = np.asarray(z["stim_traces"], dtype=float)  # (n_channels, n_samples)
        if X.ndim != 2 or X.shape[1] < 2:
            return np.array([], dtype=int)

        # keep only channels that have any finite data
        row_has_data = np.isfinite(X).any(axis=1)
        if not row_has_data.any():
            return np.array([], dtype=int)

        Xv = X[row_has_data]  # valid rows view

        # robust per-row threshold: midpoint between 5th & 95th percentiles
        with np.errstate(all="ignore", invalid="ignore"):
            p5  = np.nanpercentile(Xv, 5,  axis=1)
            p95 = np.nanpercentile(Xv, 95, axis=1)
        thr = 0.5 * (p5 + p95)

        # rising-edge count above per-row threshold
        above  = Xv > (thr[:, None] + eps)             # (ch_valid, T)
        rising = above[:, 1:] & (~above[:, :-1])       # transitions
        counts = rising.sum(axis=1)

        active_valid = np.flatnonzero(counts >= int(min_edges))

        # map back to original channel indices
        idx_map = np.flatnonzero(row_has_data)
        active = idx_map[active_valid]

        # geometry order is already respected if upstream wrote order='geometry'
        return np.unique(active).astype(int)

# Other func
def aligned_stim_ms(stim_ms_abs: np.ndarray, meta: dict) -> np.ndarray:
    """
    Convert absolute Intan stim times (ms) into the aligned timebase used in the
    combined file:
      intan_t_ms_aligned = intan_t_ms - t0_intan_ms
    where t0_intan_ms = shift_sample * 1000 / fs_intan
    """
    if stim_ms_abs.size == 0:
        return stim_ms_abs
    if "shift_ms" in meta:
        return stim_ms_abs - float(meta["shift_ms"])
    # fallback if some files only had shift_sample
    if "shift_sample" in meta:
        fs_intan = float(meta.get("fs_intan", 30000.0))
        return stim_ms_abs - (float(meta["shift_sample"]) * 1000.0 / fs_intan)
    return stim_ms_abs  # nothing to do

def ua_title_from_meta(meta: dict) -> str:
    """
    Build Utah array title from metadata.
    """
    if "br_idx" in meta and meta["br_idx"] is not None:
        return f"Blackrock / UA: NRR_RW_001_{int(meta['br_idx']):03d}"
    return "Utah/BR"

def parse_intan_session_dtkey(session: str) -> int:
    m = re.search(r"(\d{6})_(\d{6})$", session)
    if not m:
        return int("9"*12)
    return int(m.group(1) + m.group(2))

def build_session_index_map(intan_sessions: list[str]) -> tuple[dict[str,int], dict[int,str]]:
    ordered = sorted(intan_sessions, key=parse_intan_session_dtkey)
    return ({sess: i+1 for i, sess in enumerate(ordered)},
            {i+1: s for i, s in enumerate(ordered)})
    
def find_ns5_by_br_index(br_root: Path, br_idx: int) -> Path | None:
    """
    Locate an .ns5 file whose stem ends with the 3-digit BR index, e.g.:

        br_idx = 1   -> token '001' -> matches '*001.ns5'

    If multiple matches exist, prefer:
      1. Newest modification time
      2. Largest size
    """
    token = f"{br_idx:03d}"
    # Only files like '...001.ns5'
    hits = [p for p in br_root.rglob("*.ns5") if p.stem.endswith(token)]
    if not hits:
        print(f"[warn] No NS5 file ending with {token}.ns5 under {br_root}")
        return None

    hits.sort(key=lambda p: (p.stat().st_mtime, p.stat().st_size), reverse=True)
    return hits[0]

def find_ns2_by_br_index(br_root: Path, br_idx: int) -> Path | None:
    """
    Locate an .ns2 file whose *stem* ends with the 3-digit BR index, e.g.:

        br_idx = 1   -> token '001' -> matches '*001.ns2'

    If multiple matches exist, prefer:
      1. Newest modification time
      2. Largest size
    """
    token = f"{br_idx:03d}"
    # Only files like '...001.ns2'
    hits = [p for p in br_root.rglob("*.ns2") if p.stem.endswith(token)]
    if not hits:
        print(f"[warn] No NS2 file ending with {token}.ns2 under {br_root}")
        return None

    hits.sort(key=lambda p: (p.stat().st_mtime, p.stat().st_size), reverse=True)
    return hits[0]

# 
def _butter_lowpass_ba(cutoff_hz: float, fs_hz: float, order: int = 3):
    nyq = 0.5 * fs_hz
    Wn = min(max(cutoff_hz / nyq, 1e-6), 0.999999)  # clamp into (0,1)
    return butter(order, Wn=Wn, btype="low")

def _filtfilt_nanaware(x: np.ndarray, b, a) -> np.ndarray:
    """
    Filter 1D array with NaNs:
    - keep a mask of NaN samples
    - fill with column median
    - filtfilt
    - put NaNs back
    """
    out = x.astype(float, copy=True)
    mask = ~np.isfinite(out)
    if mask.all():
        return out  # all NaNs → return as is
    fill_val = np.nanmedian(out)
    out[mask] = fill_val
    out = filtfilt(b, a, out, method="gust")
    out[mask] = np.nan
    return out

def _central_diff_ms(x: np.ndarray, dt_ms: float) -> np.ndarray:
    """
    Central difference derivative along time for 1D array.
    Respects NaNs: any side that is NaN → derivative set to NaN there.
    """
    T = x.size
    if T < 2:
        return np.full_like(x, np.nan, dtype=float)
    v = np.full_like(x, np.nan, dtype=float)
    # interior
    valid_mid = np.isfinite(x[2:]) & np.isfinite(x[:-2])
    v[1:-1][valid_mid] = (x[2:][valid_mid] - x[:-2][valid_mid]) / (2.0 * dt_ms)
    # edges (1-sided)
    if np.isfinite(x[1]) and np.isfinite(x[0]):
        v[0] = (x[1] - x[0]) / dt_ms
    if np.isfinite(x[-1]) and np.isfinite(x[-2]):
        v[-1] = (x[-1] - x[-2]) / dt_ms
    return v

def butter_lowpass_pos_and_vel(TxD, t_ms, cutoff_hz=10.0, order=3):
    if TxD is None or TxD.size == 0 or t_ms.size < 3:
        Z = np.zeros_like(TxD) if isinstance(TxD, np.ndarray) else np.zeros((0,0), float)
        return Z, Z, t_ms
    TxD = np.asarray(TxD, float); t_ms = np.asarray(t_ms, float)
    dt_ms = float(np.nanmedian(np.diff(t_ms)))
    if not np.isfinite(dt_ms) or dt_ms <= 0:
        return TxD.astype(float), np.full_like(TxD, np.nan, float), t_ms
    fs_hz = 1000.0 / dt_ms
    b, a = _butter_lowpass_ba(cutoff_hz, fs_hz, order)

    pos_filt = np.empty_like(TxD, float)
    for d in range(TxD.shape[1] if TxD.ndim == 2 else 1):
        col = TxD[:, d] if TxD.ndim == 2 else TxD
        # filtfilt needs enough samples; if too few, skip filtering
        if col.size < max(3*max(len(a), len(b)), 9):
            xf = col.astype(float)
        else:
            xf = _filtfilt_nanaware(col, b, a)
        if TxD.ndim == 2:
            pos_filt[:, d] = xf
        else:
            pos_filt = xf
    vel = np.empty_like(pos_filt, float)
    for d in range(pos_filt.shape[1] if pos_filt.ndim == 2 else 1):
        col = pos_filt[:, d] if pos_filt.ndim == 2 else pos_filt
        vcol = _central_diff_ms(col, dt_ms)
        if pos_filt.ndim == 2:
            vel[:, d] = vcol
        else:
            vel = vcol
    return pos_filt, vel, t_ms

def butter_lowpass_pos_and_vel_3d(NKT, t_ms, cutoff_hz=10.0, order=3):
    if NKT is None or NKT.size == 0 or t_ms.size < 3:
        Z = np.asarray(NKT, float) if isinstance(NKT, np.ndarray) else np.zeros((0,0,0), float)
        return Z, Z, t_ms
    NKT = np.asarray(NKT, float)
    dt_ms = float(np.nanmedian(np.diff(t_ms)))
    if not np.isfinite(dt_ms) or dt_ms <= 0:
        return NKT.astype(float), np.full_like(NKT, np.nan, float), t_ms
    fs_hz = 1000.0 / dt_ms
    b, a = _butter_lowpass_ba(cutoff_hz, fs_hz, order)
    N, K, T = NKT.shape
    pos_f = np.empty_like(NKT, float)
    vel   = np.empty_like(NKT, float)
    min_len = max(3*max(len(a), len(b)), 9)
    for i in range(N):
        for k in range(K):
            x = NKT[i, k, :]
            xf = x.astype(float) if x.size < min_len else _filtfilt_nanaware(x, b, a)
            pos_f[i, k, :] = xf
            vel[i, k, :]   = _central_diff_ms(xf, dt_ms)
    return pos_f, vel, t_ms

# Firing rate estimation
def dedup_peaks(
    peaks: dict[int, np.ndarray],
    amps: dict[int, np.ndarray],
    dedup_ms: float = 0.5,
    max_cluster_ms: float = 1.0,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:

    """Deduplicate peaks per (segment, channel), keeping strongest within short windows"""
    peaks_dedup = {}
    amps_dedup = {}
    for ch in peaks:
        t_ch = peaks[ch]
        a_ch = amps[ch]
        num_peaks = len(t_ch)
        if num_peaks == 0:
            peaks_dedup[ch] = t_ch
            amps_dedup[ch]  = a_ch
            continue

        keep = np.zeros(num_peaks, dtype = bool)
        cluster_start = 0 # index counter
        for i in range(1, num_peaks):
            isi = t_ch[i] - t_ch[i - 1]
            if isi > dedup_ms or (t_ch[i] - t_ch[cluster_start]) > max_cluster_ms: # If isi violation or cluster too big has to be between 0.5ms (ISI violation) or max threshold: 1 ms (could be another MUA)
                best = cluster_start + np.argmax(np.abs(a_ch[cluster_start: i])) # Find max and give index
                keep[best] = True # Keep this spike
                cluster_start = i

        # finalize last cluster
        best = cluster_start + np.argmax(a_ch[cluster_start: num_peaks])
        keep[best] = True
        peaks_dedup[ch] = peaks[ch][np.argwhere(keep == True).flatten()]
        amps_dedup[ch] = amps[ch][np.argwhere(keep == True).flatten()]
    return peaks_dedup, amps_dedup

def bin_counts_around_stim(
    peaks_ms: dict[int, np.ndarray],
    bin_ms: float,
    stim_times_ms: np.ndarray,
    art_before_ms: float,
    art_after_ms: float,
    win_ms: tuple[float, float] = [-600, 600],
    step_ms: float | None = None,
):
    """
    Bin spike counts around each stimulation event.

    If step_ms is None, behaves exactly as before: contiguous, non-overlapping
    bins of width bin_ms. If step_ms < bin_ms, windows of width bin_ms slide
    by step_ms and overlap (sliding window). If step_ms > bin_ms, windows are
    spaced out with gaps (rarely useful, but supported for completeness).
    """
    window_start_ms, window_end_ms = float(win_ms[0]), float(win_ms[1])
    if step_ms is None:
        step_ms = bin_ms
    half = bin_ms / 2.0

    if peaks_ms is None:
        peaks_ms = {}

    stim_times_ms = np.asarray(stim_times_ms, float).ravel()

    # Build window centers on each side of the artifact gap, stepping by step_ms.
    # Left side: centers walk backward from just outside -art_before_ms.
    left_centers_ms: list[float] = []
    c = -art_before_ms - half
    while c - half >= window_start_ms:
        left_centers_ms.append(c)
        c -= step_ms
    left_centers_ms = np.array(left_centers_ms[::-1])

    # Right side: centers walk forward from just outside art_after_ms.
    right_centers_ms: list[float] = []
    c = art_after_ms + half
    while c + half <= window_end_ms:
        right_centers_ms.append(c)
        c += step_ms
    right_centers_ms = np.array(right_centers_ms)

    bin_centers_ms = np.concatenate([left_centers_ms, right_centers_ms])
    bin_widths_ms  = np.full(bin_centers_ms.size, bin_ms, dtype=float)
    n_bins = bin_centers_ms.size
    n_left_bins = left_centers_ms.size

    # Precompute window [start, end] per bin
    win_starts_ms = bin_centers_ms - half
    win_ends_ms   = bin_centers_ms + half

    n_trials = len(stim_times_ms)
    ch_keys = sorted(peaks_ms.keys())
    n_channels = len(ch_keys)

    # counts[trial_index, channel_index, bin_index]
    counts = np.zeros((n_trials, n_channels, n_bins), float)

    for trial_index, stim_time_ms in enumerate(stim_times_ms):
        trial_window_start_ms = stim_time_ms + window_start_ms
        trial_window_end_ms   = stim_time_ms + window_end_ms
        for ch_i, ch_id in enumerate(ch_keys):
            spike_times_ms = np.asarray(peaks_ms[ch_id], float).ravel()
            if spike_times_ms.size == 0:
                continue

            in_window_mask = (
                (spike_times_ms >= trial_window_start_ms) &
                (spike_times_ms <= trial_window_end_ms)
            )
            if not in_window_mask.any():
                continue

            spike_times_rel_ms = spike_times_ms[in_window_mask] - stim_time_ms

            # For each bin, count spikes that fall in [win_start, win_end).
            # Sliding windows can overlap, so this is an explicit per-bin
            # search rather than a single searchsorted pass.
            if n_bins == 0:
                continue

            # Vectorized: for each spike, find which bins contain it.
            # (spike >= win_starts) & (spike < win_ends), broadcast over bins.
            in_bin = (
                (spike_times_rel_ms[:, None] >= win_starts_ms[None, :]) &
                (spike_times_rel_ms[:, None] < win_ends_ms[None, :])
            )
            counts[trial_index, ch_i] += in_bin.sum(axis=0).astype(float)

    return counts, bin_centers_ms, bin_widths_ms, n_left_bins


def _smooth_segment(seg_counts, seg_widths_ms, seg_centers, sigma_ms):
    L = seg_centers.size
    if L == 0 or sigma_ms <= 0:
        return seg_counts.copy()

    dt_sec = np.clip(seg_widths_ms / 1000.0, 1e-12, None)

    # convert counts -> rates
    rates = seg_counts / dt_sec[None, None, :]

    diff = seg_centers[:, None] - seg_centers[None, :]
    W = np.exp(-(diff**2) / (2.0 * sigma_ms**2))

    out = np.full_like(rates, np.nan)

    for tr in range(rates.shape[0]):
        for ch in range(rates.shape[1]):
            r = rates[tr, ch]
            valid = np.isfinite(r)
            if not valid.any():
                continue
            r_valid = np.where(valid, r, 0.0)
            num = r_valid @ W.T
            den = (valid.astype(float) @ W.T).clip(1e-12, None)
            out[tr, ch] = num / den

    return out


def smooth_counts_gauss(
    counts: np.ndarray,
    bin_widths_ms: np.ndarray,
    bin_centers_ms: np.ndarray,
    sigma_ms: float,
    left_bins: int,
) -> np.ndarray:
    """
    Smooth spike counts -> firing rates (Hz) separately on left and right sides
    of the stim-blank gap, using a Gaussian in ms (NaN-aware at the per-bin level).
    """
    if counts is None or np.size(counts) == 0:
        return np.asarray(counts, float)

    gap_bin = int(left_bins)
    gap_bin = max(0, min(gap_bin, counts.shape[-1]))

    left_counts   = counts[:, :, :gap_bin]
    right_counts  = counts[:, :, gap_bin:]
    left_centers  = bin_centers_ms[:gap_bin]
    right_centers = bin_centers_ms[gap_bin:]
    left_widths   = bin_widths_ms[:gap_bin]
    right_widths  = bin_widths_ms[gap_bin:]

    left_sm  = _smooth_segment(left_counts,  left_widths,  left_centers,  sigma_ms)
    right_sm = _smooth_segment(right_counts, right_widths, right_centers, sigma_ms)

    out = np.full_like(counts, np.nan, dtype=float)
    out[:, :, :gap_bin] = left_sm
    out[:, :, gap_bin:] = right_sm
    return out


def parse_session_metadata_from_csv(
    csv_path: Path,
    *,
    sess: str | None = None,
    br_file: int | None = None,
) -> dict:
    """
    Parse structured metadata fields from session metadata CSV.
    Returns dictionary with:
      - stim_freq_hz: float
      - stim_current_ua: float
      - stim_depth_mm: float
      - stim_dur_nominal_ms: float
      - stim_delay_ms: float
      - ua_port: str
      - video_file: int | None
      - condition: str
      - overall_title: str
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return {
            "stim_freq_hz": np.nan,
            "stim_current_ua": np.nan,
            "stim_depth_mm": np.nan,
            "stim_dur_nominal_ms": np.nan,
            "stim_delay_ms": 0.0,
            "ua_port": "",
            "video_file": None,
            "condition": "n/a",
            "overall_title": "Condition: n/a, n/a Hz, n/a µA, n/a mm, n/a ms, Delay: 0 ms",
        }

    # read robustly
    df = None
    for enc in ("utf-8-sig", "latin-1", "cp1252", "utf-8"):
        try:
            df = pd.read_csv(csv_path, encoding=enc, engine="python", on_bad_lines="skip")
            break
        except Exception:
            continue
    if df is None or df.empty:
        return {
            "stim_freq_hz": np.nan,
            "stim_current_ua": np.nan,
            "stim_depth_mm": np.nan,
            "stim_dur_nominal_ms": np.nan,
            "stim_delay_ms": 0.0,
            "ua_port": "",
            "video_file": None,
            "condition": "n/a",
            "overall_title": "Condition: n/a, n/a Hz, n/a µA, n/a mm, n/a ms, Delay: 0 ms",
        }

    def _norm_col(c):
        return str(c).strip().lower().replace(" ", "_")

    df = df.copy()
    df.columns = [_norm_col(c) for c in df.columns]

    if len(df) > 0:
        first = df.iloc[0].astype(str).str.strip().str.lower()
        header_like_count = sum(col in first.values for col in df.columns)
        if header_like_count >= max(2, len(df.columns) // 2):
            df_data = df.iloc[1:].reset_index(drop=True)
        else:
            df_data = df.reset_index(drop=True)
    else:
        df_data = df.copy()

    def _find_col(df, *names):
        norm_map = {_norm_col(c): c for c in df.columns}
        for name in names:
            key = _norm_col(name)
            if key in norm_map:
                return norm_map[key]
        return None

    session_col = _find_col(df_data, "session", "sess", "intan_session", "intan_filename")
    br_col = _find_col(df_data, "br_file", "br", "br_idx")
    video_col = _find_col(df_data, "video_file", "video", "video_idx")

    freq_col = _find_col(df_data, "stim_frequency_hz", "frequency_hz", "freq_hz", "freq")
    current_col = _find_col(df_data, "current_ua", "current_u_a", "current", "current_microamps")
    depth_col = _find_col(df_data, "depth_mm", "depth")
    duration_col = _find_col(df_data, "stim_duration_ms", "duration_ms", "stim_duration", "duration")
    ua_col = _find_col(df_data, "ua_port", "port")
    delay_col = _find_col(df_data, "delay", "delay_ms")
    movement_col = _find_col(df_data, "movement_trigger", "trigger")

    mask = pd.Series(True, index=df_data.index)
    if br_file is not None and br_col is not None:
        br_numeric = pd.to_numeric(df_data[br_col], errors="coerce")
        br_mask = br_numeric.eq(int(br_file))
        if br_mask.any():
            mask &= br_mask

    if sess is not None and session_col is not None:
        sess_mask = df_data[session_col].astype(str).str.strip().eq(str(sess).strip())
        if sess_mask.any():
            mask &= sess_mask

    if movement_col is not None:
        non_velocity_mask = ~df_data[movement_col].astype(str).str.lower().str.contains("velocity", na=False)
        if (mask & non_velocity_mask).any():
            mask &= non_velocity_mask

    if not mask.any():
        return {
            "stim_freq_hz": np.nan,
            "stim_current_ua": np.nan,
            "stim_depth_mm": np.nan,
            "stim_dur_nominal_ms": np.nan,
            "stim_delay_ms": 0.0,
            "ua_port": "",
            "video_file": None,
            "condition": str(br_file) if br_file is not None else "n/a",
            "overall_title": f"Condition: {br_file if br_file is not None else 'n/a'}, n/a Hz, n/a µA, n/a mm, n/a ms, Delay: 0 ms",
        }

    row = df_data.loc[mask].iloc[0]

    def _safe_float(val):
        if pd.isna(val):
            return np.nan
        try:
            return float(val)
        except Exception:
            return np.nan

    def _parse_delay_ms(x):
        if pd.isna(x):
            return 0.0
        s = str(x).strip()
        if s == "":
            return 0.0
        try:
            return float(s)
        except Exception:
            pass
        s_low = s.lower()
        m = re.search(r"([-+]?\d*\.?\d+)\s*ms", s_low)
        if m:
            return float(m.group(1))
        m = re.search(r"([-+]?\d*\.?\d+)\s*s", s_low)
        if m:
            return float(m.group(1)) * 1000.0
        return 0.0

    freq = _safe_float(row[freq_col]) if freq_col is not None else np.nan
    current = _safe_float(row[current_col]) if current_col is not None else np.nan
    depth = _safe_float(row[depth_col]) if depth_col is not None else np.nan
    duration = _safe_float(row[duration_col]) if duration_col is not None else np.nan
    delay_ms = _parse_delay_ms(row[delay_col]) if delay_col is not None else 0.0
    ua_port = str(row[ua_col]).strip() if (ua_col is not None and pd.notna(row[ua_col])) else ""

    video_file = None
    if video_col is not None and not pd.isna(row[video_col]):
        try:
            video_file = int(float(row[video_col]))
        except Exception:
            video_file = None

    if br_file is not None:
        condition = str(br_file)
    elif video_file is not None:
        condition = str(video_file)
    else:
        condition = "n/a"

    def _fmt_num(x):
        if np.isnan(x):
            return "n/a"
        if float(x).is_integer():
            return str(int(x))
        return str(x)

    overall_title = (
        f"Condition: {condition}, "
        f"{_fmt_num(freq)} Hz, "
        f"{_fmt_num(current)} µA, "
        f"{_fmt_num(depth)} mm, "
        f"{_fmt_num(duration)} ms, "
        f"Delay: {int(delay_ms) if delay_ms.is_integer() else delay_ms} ms"
    )
    if ua_port:
        overall_title += f", UA Port: {ua_port}"

    return {
        "stim_freq_hz": freq,
        "stim_current_ua": current,
        "stim_depth_mm": depth,
        "stim_dur_nominal_ms": duration,
        "stim_delay_ms": delay_ms,
        "ua_port": ua_port,
        "video_file": video_file,
        "condition": condition,
        "overall_title": overall_title,
    }


def intan_samples_to_br_ms(
    intan_samples: np.ndarray | float | int,
    shift_sample: float | int,
    fs_intan: float = 30000.0,
    ppm_correction: float = -13.951,
) -> np.ndarray | float:
    """
    Convert Intan sample indices (or array of samples) to Blackrock-aligned milliseconds,
    accounting for hardware clock drift (PPM).

    Formula:
        t_br_ms = ((intan_samples - shift_sample) / fs_intan * 1000.0) * (1.0 + ppm_correction / 1e6)
    """
    clock_scale = 1.0 + (float(ppm_correction) / 1e6)
    delta_s = (np.asarray(intan_samples, dtype=np.float64) - float(shift_sample)) / float(fs_intan)
    ms = delta_s * 1000.0 * clock_scale
    if np.ndim(intan_samples) == 0:
        return float(ms)
    return ms


def intan_samples_to_br_samples(
    intan_samples: np.ndarray | int,
    shift_sample: float | int,
    fs_intan: float = 30000.0,
    fs_br: float = 30000.0,
    ppm_correction: float = -13.951,
) -> np.ndarray | int:
    """
    Convert Intan sample indices to Blackrock sample indices, accounting for
    sampling rate ratio and hardware clock drift (PPM).

    Formula:
        samp_br = round((intan_samples - shift_sample) * (fs_br / fs_intan) * (1.0 + ppm_correction / 1e6))
    """
    scale_corrected = (float(fs_br) / float(fs_intan)) * (1.0 + float(ppm_correction) / 1e6)
    delta = np.asarray(intan_samples, dtype=np.float64) - float(shift_sample)
    br_samps = np.round(delta * scale_corrected)
    if np.ndim(intan_samples) == 0:
        return int(br_samps)
    return br_samps.astype(np.int64)


def intan_ms_to_br_ms(
    intan_ms: np.ndarray | float,
    shift_ms: float,
    ppm_correction: float = -13.951,
) -> np.ndarray | float:
    """
    Convert Intan timestamps (already in ms) to Blackrock-aligned milliseconds,
    accounting for hardware clock drift (PPM).

    Formula:
        t_br_ms = (intan_ms - shift_ms) * (1.0 + ppm_correction / 1e6)
    """
    clock_scale = 1.0 + (float(ppm_correction) / 1e6)
    ms = (np.asarray(intan_ms, dtype=np.float64) - float(shift_ms)) * clock_scale
    if np.ndim(intan_ms) == 0:
        return float(ms)
    return ms


def resolve_process_only(
    val: Any = None,
    env_var: str = "RCP_PROCESS_ONLY",
    params_obj: Any = None,
) -> list[int] | None:
    """
    Resolve process_only list of condition / BR indices from:
      1. Explicit argument `val`
      2. Environment variable `RCP_PROCESS_ONLY`
      3. `params_obj.preprocessing.get("process_only")`
    Returns a sorted list of unique ints, or None if empty / not set / "all".
    """
    candidates = []
    if val is not None:
        candidates.append(val)

    import os, json
    env_val = os.environ.get(env_var)
    if env_val:
        candidates.append(env_val)

    if params_obj and hasattr(params_obj, "preprocessing") and isinstance(params_obj.preprocessing, dict):
        cfg_po = params_obj.preprocessing.get("process_only")
        if cfg_po:
            candidates.append(cfg_po)

    for item in candidates:
        if isinstance(item, (list, tuple, set)):
            res = []
            for x in item:
                try:
                    res.append(int(x))
                except (ValueError, TypeError):
                    pass
            if len(res) > 0:
                return sorted(list(set(res)))
        elif isinstance(item, str):
            item_str = item.strip()
            if not item_str or item_str in ("[]", "None", "all"):
                continue
            try:
                parsed = json.loads(item_str)
                if isinstance(parsed, list) and len(parsed) > 0:
                    return sorted(list(set(int(x) for x in parsed)))
            except Exception:
                pass
            res = [int(x.strip()) for x in item_str.replace(",", " ").split() if x.strip().isdigit()]
            if len(res) > 0:
                return sorted(list(set(res)))
    return None


def get_spikesorting_paths(
    spikesorting_root: Path,
    process_only: list[int] | None = None,
) -> tuple[str, Path, Path, Path, Path]:
    """
    Returns (tag, concat_ckpt, drift_ckpt, by_session_dir, peri_sorted_dir)
    - If process_only is None or empty:
        tag = "all"
        concat_ckpt = spikesorting_root / "NPRW_concat_blanking"
        drift_ckpt = spikesorting_root / "NPRW_drift"
        by_session_dir = spikesorting_root / "by_session"
        peri_sorted_dir = spikesorting_root / "PeriStim_sorted"
    - If process_only is set, e.g. [3, 12]:
        tag = "cond_3_12"
        concat_ckpt = spikesorting_root / f"NPRW_concat_blanking_{tag}"
        drift_ckpt = spikesorting_root / f"NPRW_drift_{tag}"
        by_session_dir = spikesorting_root / f"by_session_{tag}"
        peri_sorted_dir = spikesorting_root / f"PeriStim_sorted_{tag}"
    """
    if process_only and len(process_only) > 0:
        sorted_conds = sorted(set(process_only))
        tag = f"cond_{'_'.join(str(c) for c in sorted_conds)}"
        concat_ckpt = spikesorting_root / f"NPRW_concat_blanking_{tag}"
        drift_ckpt = spikesorting_root / f"NPRW_drift_{tag}"
        by_session_dir = spikesorting_root / f"by_session_{tag}"
        peri_sorted_dir = spikesorting_root / f"PeriStim_sorted_{tag}"
    else:
        tag = "all"
        concat_ckpt = spikesorting_root / "NPRW_concat_blanking"
        drift_ckpt = spikesorting_root / "NPRW_drift"
        by_session_dir = spikesorting_root / "by_session"
        peri_sorted_dir = spikesorting_root / "PeriStim_sorted"

    return tag, concat_ckpt, drift_ckpt, by_session_dir, peri_sorted_dir


def get_ua_spikesorting_paths(
    spikesorting_ua_root: Path,
    array_name: str,
    port: str | None = None,
    process_only: list[int] | None = None,
) -> tuple[str, str, Path, Path, Path]:
    """
    Resolve condition- and array-scoped checkpoint directories for Utah Array spike sorting.

    Returns
    -------
    (tag, scope_key, concat_ckpt, by_session_dir, peri_sorted_dir)
      - tag: 'all' or 'cond_3_12'
      - scope_key: e.g. 'M1i_portA' (or 'M1i' if port is None)
      - concat_ckpt: spikesorting_ua_root / f"UA_{scope_key}" (or f"UA_{scope_key}_{tag}")
      - by_session_dir: spikesorting_ua_root / ("by_session" if tag == "all" else f"by_session_{tag}")
      - peri_sorted_dir: spikesorting_ua_root / ("PeriStim_sorted_UA" if tag == "all" else f"PeriStim_sorted_UA_{tag}")
    """
    arr_clean = str(array_name).strip()
    port_clean = str(port).strip().upper() if port else ""
    scope_key = f"{arr_clean}_port{port_clean}" if port_clean in ("A", "B") else arr_clean

    if process_only and len(process_only) > 0:
        sorted_conds = sorted(set(int(c) for c in process_only))
        tag = f"cond_{'_'.join(str(c) for c in sorted_conds)}"
        concat_ckpt = spikesorting_ua_root / f"UA_{scope_key}_{tag}"
        by_session_dir = spikesorting_ua_root / f"by_session_{tag}"
        peri_sorted_dir = spikesorting_ua_root / f"PeriStim_sorted_UA_{tag}"
    else:
        tag = "all"
        concat_ckpt = spikesorting_ua_root / f"UA_{scope_key}"
        by_session_dir = spikesorting_ua_root / "by_session"
        peri_sorted_dir = spikesorting_ua_root / "PeriStim_sorted_UA"

    return tag, scope_key, concat_ckpt, by_session_dir, peri_sorted_dir


