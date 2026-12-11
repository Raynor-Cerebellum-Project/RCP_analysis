from pathlib import Path
from typing import Any
import csv
import numpy as np
import pandas as pd
import spikeinterface.extractors as se

def list_br_sessions(br_root: Path) -> list[Path]:
    """
    List Blackrock sessions under br_root.

    A session can be either:
      - a subdirectory, or
      - a base filename for NSx/NEV pairs in br_root.
    """
    root = br_root
    if not root.exists():
        raise FileNotFoundError(f"Session root not found: {root}")

    # Case 1: sessions are organized as subdirectories
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    if subdirs:
        return sorted(subdirs)

    # Case 2: sessions are loose NSx/NEV files in the root
    files = [p for p in root.iterdir() if p.is_file()]
    nsx_nev = [
        p for p in files
        if p.suffix.lower().startswith(".ns") or p.suffix.lower() == ".nev"
    ]
    if not nsx_nev:
        raise FileNotFoundError(f"No NSx/NEV files found under {root}.")
    bases = sorted({p.stem for p in nsx_nev})
    return [root / b for b in bases]

def ua_excel_path(repo_root: Path, probes_cfg: dict | None) -> np.ndarray | None:
    ua_cfg = (probes_cfg).get("UA")
    rel = ua_cfg.get("mapping_mat_rel")
    if not rel:
        return None
    p = (repo_root / rel) if not str(rel).startswith("/") else Path(rel)
    return p if p.exists() else None

def extract_br_aux_streams_npz(
    sess,
    aux_dir: Path,
    camera_sync_ch: int,
    triangle_sync_ch: int,
    touchscreen_ch: int,
    hr_ch: int,
    vog_sig_ch: int,
) -> tuple[
    Path | None,
    np.ndarray | None, np.ndarray | None, np.ndarray | None,
    dict[str, Any], dict[str, Any]]:
    """
    Build and save BR aux streams in a unified format into ONE NPZ file:

      - ns5: selected sync channels (camera, triangle, optional extra) stacked as rows.
      - ns2: all channels stacked as rows, plus name-based extraction of:
            hhpos           -> vog_sig
            vog_sync        -> vog_sync
            touchscreen_syn -> touchscreen_sig
            heart_rate      -> hr_sig

    Returns
    -------
    (out_npz, touchscreen_sig, hr_sig, vog_sig, meta_ns5, meta_ns2)

      meta_ns5: dict with ns5 fields (or {} if ns5 missing)
      meta_ns2: dict with ns2 fields (or {} if ns2 missing)

    Notes
    -----
    meta_ns5/meta_ns2 are intended to be merged into a larger meta dict by the caller.
    """
    aux_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}
    meta_ns5: dict[str, Any] = {}
    meta_ns2: dict[str, Any] = {}
    out_npz: np.ndarray | None

    # ns5
    try:
        rec_ns5 = se.read_blackrock(str(sess), stream_name="nsx5", all_annotations=True)

        wanted = [camera_sync_ch, triangle_sync_ch]
        chan_ids_ns5 = rec_ns5.get_channel_ids().astype(int)
        traces_ns5 = []
        labels_ns5 = []
        ns5_fs_hz = rec_ns5.get_sampling_frequency()

        for ch in wanted:
            if ch in chan_ids_ns5:
                tr = rec_ns5.get_traces(channel_ids=[str(ch)], return_scaled=True).ravel()
                traces_ns5.append(tr)
                labels_ns5.append(ch)
            else:
                print(f"[WARN] ns5: channel {ch} not found.")

        if traces_ns5:
            aux_traces_ns5 = np.stack(traces_ns5, axis=0)
            meta_ns5.update(
                ns5_aux_traces=aux_traces_ns5,
                ns5_session=getattr(sess, "name", str(sess)),
                ns5_stream_name="nsx5",
                ns5_fs_hz=ns5_fs_hz,
                ns5_channel_ids=np.array(labels_ns5, dtype=int),
                fs_camera_sync=ns5_fs_hz,
                fs_triangle=ns5_fs_hz,
                fs_touchscreen=ns5_fs_hz,
            )
            meta.update(meta_ns5)
            # print(f"[AUX] prepared ns5 aux (channels {labels_ns5})")
        else:
            print("[WARN] ns5 found but no requested sync channels present; nothing saved for ns5.")

    except FileNotFoundError:
        print("[WARN] ns5 not found; syncs unavailable.")

    # ns2
    vog_sig = touchscreen_sig = hr_sig = None

    try:
        rec_ns2 = se.read_blackrock(str(sess), stream_name="nsx2", all_annotations=True)
        aux_traces_ns2 = rec_ns2.get_traces(return_scaled=True).T  # (n_channels, n_samples)
        ns2_chs = np.asarray(rec_ns2.get_channel_ids())

        # channel_name per channel (no lowercasing / mangling)
        chan_names = []
        for ch_id in ns2_chs:
            nm = rec_ns2.get_channel_property(ch_id, "channel_name")
            if isinstance(nm, bytes):
                nm = nm.decode("utf-8", errors="ignore")
            chan_names.append(str(nm))
        chan_names = np.array(chan_names)

        def _grab_by_name(target_name: str, label: str):
            """Return (signal, description_string)."""
            idxs = np.where(chan_names == target_name)[0]
            if idxs.size > 0:
                idx = int(idxs[0])
                sig = aux_traces_ns2[idx]
                desc = f"{label}={target_name}(id {ns2_chs[idx]})"
                return sig, desc
            else:
                return None, f"{label}=None"

        # Name-based extraction
        vog_sig, desc_vog            = _grab_by_name("hhpos",           "vog_sig")
        vog_sync, desc_vog_sync      = _grab_by_name("vog_sync",        "vog_sync")
        touchscreen_sig, desc_touch  = _grab_by_name("touchscreen_syn", "touchscreen_sig")
        hr_sig, desc_hr              = _grab_by_name("heart_rate",      "hr_sig")
        ns2_fs_hz = float(rec_ns2.get_sampling_frequency())

        meta_ns2.update(
            ns2_aux_traces=aux_traces_ns2,
            ns2_session=getattr(sess, "name", str(sess)),
            ns2_stream_name="nsx2",
            ns2_fs_hz=ns2_fs_hz,
            ns2_channel_ids=ns2_chs.astype(int),
            ns2_channel_names=chan_names,
        )

        # per-signal sampling rates (signals are extracted from ns2)
        meta_ns2.update(
            fs_ts=ns2_fs_hz,
            fs_hr=ns2_fs_hz,
            fs_vog=ns2_fs_hz,
        )

        if vog_sync is not None:
            meta_ns2["ns2_vog_sync_trace"] = vog_sync

        meta.update(meta_ns2)

        # single summary line
        # print("[AUX] ns2 signals: " + ", ".join([desc_vog, desc_vog_sync, desc_touch, desc_hr]))
        # print(f"[AUX] prepared ns2 digi (n_channels={aux_traces_ns2.shape[0]})")

    except FileNotFoundError:
        print("[WARN] ns2 not found; no digital channels.")

    if meta:
        out_npz = aux_dir / f"{getattr(sess, 'name', Path(sess).name)}__BR_aux_data.npz"
        np.savez_compressed(out_npz, **meta)
        print(f"[AUX] saved combined BR aux streams to {out_npz}")
    else:
        print("[AUX] No aux streams found; nothing saved.")

    return touchscreen_sig, hr_sig, vog_sig, meta_ns5, meta_ns2

# Mapping
def apply_ua_mapping_with_regions(
    recording,
    mapped_nsp: np.ndarray,
    br_idx: int,
    meta_csv: Path,
    monkey: str,
    port: str | None = None,
):
    """
    Apply UA mapping by renaming channels and build UA-related per-row arrays.

    Assumptions:
    - metadata CSV has columns: BR_File, UA_port
    - UA_port is 'A' or 'B'
    - recording.get_channel_ids() -> local NSP ids 1..128 (per port)
    - mapped_nsp uses 1..128 for Port A, 129..256 for Port B

    Parameters
    ----------
    port : str or None
        If 'A' or 'B', overrides the UA_port from the metadata CSV.
        If None, UA_port is read from meta_csv (BR_File row).

    Returns
    -------
    renamed : recording with renamed channel_ids
    idx_rows : np.ndarray (n_electrodes,), electrode -> recording row index (or -1)
    ua_elec : np.ndarray (n_channels,), row -> UA electrode number (or -1)
    ua_nsp  : np.ndarray (n_channels,), row -> NSP id (or -1)
    ua_region : np.ndarray (n_channels,), row -> region index {-1,0,1,2,3}
    ua_region_names   : np.ndarray (4,), ["SMA", "Dorsal premotor", "M1 inferior", "M1 superior"]
    ua_port:
    """
    ch_ids = np.asarray(recording.get_channel_ids(), int)
    n_channels = ch_ids.size

    # ---- decide which UA port to use ----
    ua_port = None

    # 1) Explicit override from function arg, if provided
    if port is not None:
        ua_port = str(port).strip().upper()
        print(f"[MAP] UA port override from argument: {ua_port!r}")
    else:
        # 2) Otherwise, read from metadata CSV
        if not meta_csv.exists():
            print(f"[WARN] metadata CSV not found at {meta_csv}")
        else:
            with meta_csv.open("r", newline="") as f:
                rdr = csv.DictReader(f)
                if not rdr.fieldnames:
                    print(f"[WARN] {meta_csv.name} has no header")
                elif "BR_File" not in rdr.fieldnames or "UA_port" not in rdr.fieldnames:
                    print(f"[WARN] metadata missing BR_File and/or UA_port columns (have: {rdr.fieldnames})")
                else:
                    for row in rdr:
                        try:
                            if int(row["BR_File"]) == br_idx:
                                ua_port = (row["UA_port"] or "").strip().upper() or None
                                break
                        except Exception:
                            continue
        if ua_port is not None:
            print(f"[MAP] UA port from metadata: {ua_port!r}")

    # 3) Fallback if still unknown
    if ua_port not in ("A", "B"):
        print(f"[WARN] UA port unknown or invalid ({ua_port!r}); assuming 'A' (no NSP offset).")
        ua_port = "A"

    # ---- If Port B, shift local 1..128 -> NSP 129..256 ----
    if ua_port == "B":
        ch_ids = ch_ids + 128
        # print("[MAP] Applying NSP offset for Port B: local 1..128 -> NSP 129..256")

    # ---- NSP id -> row index ----
    id_to_row = {ch: i for i, ch in enumerate(ch_ids)}
    mapped_nsp_int = mapped_nsp.astype(int, copy=False)

    # electrode -> row index (or -1)
    idx_rows = np.full(mapped_nsp_int.shape, -1)
    for elec_idx, nsp_id in enumerate(mapped_nsp_int):
        idx_rows[elec_idx] = id_to_row.get(int(nsp_id), -1)

    # ---- rename channels to UAe###_NSP### where applicable ----
    new_ids = [str(ch) for ch in ch_ids]
    for elec0, (row, nsp) in enumerate(zip(idx_rows, mapped_nsp_int)):
        if 0 <= row < n_channels:
            elec = elec0 + 1  # 1-based electrode index
            new_ids[row] = f"UAe{elec:03d}_NSP{nsp:03d}"

    renamed = recording.rename_channels(new_ids)
    mapped = np.count_nonzero((idx_rows >= 0) & (idx_rows < n_channels))
    print(
        # f"[MAP] renamed {mapped}/{n_channels} rows with UA mapping "
        # f"('UAe###_NSP###') using port {ua_port!r}."
    )

    renamed.set_annotation("ua_row_index", idx_rows)

    # ---- build per-row UA arrays ----
    ua_elec = -np.ones(n_channels)
    ua_nsp  = -np.ones(n_channels)
    for elec0, row in enumerate(idx_rows):
        if 0 <= row < n_channels:
            ua_elec[row] = elec0 + 1
            ua_nsp[row]  = int(mapped_nsp_int[elec0])

    # region assignment from electrode number, subject-specific
    monkey_norm = str(monkey).strip().lower()

    if monkey_norm == "nike":
        # Electrodes:
        #   1-64     SMA
        #   65-128   PMd
        #   129-192  M1i
        #   193-256  M1s
        ua_region_names = np.array(["SMA", "Dorsal premotor", "M1 inferior", "M1 superior"])

        def _ua_region_from_elec(e: int) -> int:
            if e <= 0:      return -1
            if e <= 64:     return 0  # SMA
            if e <= 128:    return 1  # PMd
            if e <= 192:    return 2  # M1i
            if e <= 256:    return 3  # M1s
            return -1

    elif monkey_norm == "ada":
        # Electrodes:
        #   1-64     M1s
        #   65-128   M1i
        #   129-192  SMA
        #   193-256  PMd
        #
        # Keep the same region index convention as Nike:
        #   0 = SMA
        #   1 = PMd
        #   2 = M1i
        #   3 = M1s
        ua_region_names = np.array(["SMA", "Dorsal premotor", "M1 inferior", "M1 superior"])

        def _ua_region_from_elec(e: int) -> int:
            if e <= 0:      return -1
            if e <= 64:     return 3  # M1s
            if e <= 128:    return 2  # M1i
            if e <= 192:    return 0  # SMA
            if e <= 256:    return 1  # PMd
            return -1

    else:
        raise ValueError(
            f"Unknown monkey={monkey!r}. Expected 'Nike' or 'Ada'. "
            "Check PARAMS.monkey from data_root."
        )

    ua_region = np.fromiter(
        (_ua_region_from_elec(int(e)) for e in ua_elec),
        dtype=np.int8,
        count=n_channels,
    )

    return (
        renamed,
        idx_rows,
        ua_elec,
        ua_nsp,
        ua_region,
        ua_region_names,
        ua_port,
    )

def load_UA_mapping_from_excel(
    xls_path: Path,
    sheet: str | int = 0,
    n_elec: int | None = None,
) -> dict[str, Any]:
    """
    Use pandas only to load the sheet, then convert columns to numpy
    and do all processing in pure numpy.
    """
    xls_path = Path(xls_path)
    if not xls_path.exists():
        raise FileNotFoundError(f"Excel not found: {xls_path}")

    # Load into DataFrame
    df = pd.read_excel(xls_path, sheet_name=sheet)

    if "NSP ch" not in df.columns or "Elec#" not in df.columns:
        raise ValueError(
            f"Expected columns NSP ch and Elec# not found.\n"
            f"Columns present: {list(df.columns)}"
        )

    # Convert to NumPy
    nsp_np  = df["NSP ch"].to_numpy()
    elec_np = df["Elec#"].to_numpy()

    # ----- Parse both columns with NumPy loops -----
    parsed_nsp = np.char.replace(nsp_np.astype(str), "ch-", "").astype(int)
    parsed_elec = np.array([int(v) if v is not None and not pd.isna(v) else None
                            for v in elec_np], dtype=object)

    # valid mask
    mask = [(parsed_nsp[i] is not None and parsed_elec[i] is not None)
            for i in range(len(parsed_nsp))]

    nsp  = np.array([parsed_nsp[i]  for i in range(len(mask)) if mask[i]])
    elec = np.array([parsed_elec[i] for i in range(len(mask)) if mask[i]])

    # ----- Build mapping -----
    max_elec = int(n_elec or elec.max())
    mapped_nsp = np.zeros(max_elec)
    mapped_nsp[elec - 1] = nsp

    return mapped_nsp

def load_electrode_mapping(csv_path: Path, return_table: bool = False):
    """
    Load electrode mapping from CSV.
    Returns:
        When return_table=False (default):
            nsp_to_elec: {nsp_id: electrode_id} mapping.
            region_grids: {region: 8x8_array} of electrode IDs.
            elec_to_region: {electrode_id: region} mapping.
        When return_table=True:
            Normalized pandas DataFrame with Array, Port, GridRow, GridCol,
            ElectrodeID, NSP_ID, and channel_id ('UAe###_NSP###').
    """
    csv_path = Path(csv_path)
    if return_table:
        df = pd.read_csv(csv_path)
        df["Array"] = df["Array"].astype(str).str.strip()
        df["Port"] = df["Port"].astype(str).str.upper().apply(lambda s: "A" if "A" in s else ("B" if "B" in s else s.strip()))
        for col in ("GridRow", "GridCol", "ElectrodeID", "NSP_ID"):
            df[col] = df[col].astype(int)
        df["channel_id"] = [f"UAe{e:03d}_NSP{n:03d}" for e, n in zip(df["ElectrodeID"], df["NSP_ID"])]
        return df

    nsp_to_elec = {}
    region_grids = {}
    elec_to_region = {}

    if not csv_path.exists():
        print(f"  [Warn] Electrode mapping CSV not found: {csv_path}")
        return nsp_to_elec, region_grids, elec_to_region

    try:
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            elec_id = int(row['ElectrodeID'])
            nsp_id = int(row['NSP_ID'])
            region = str(row['Array']).strip()
            r = int(row['GridRow'])
            c = int(row['GridCol'])

            nsp_to_elec[nsp_id] = elec_id
            elec_to_region[elec_id] = region

            if region not in region_grids:
                region_grids[region] = np.zeros((8, 8), dtype=int)
            region_grids[region][r, c] = elec_id
            
    except Exception as e:
        print(f"  [Error] Failed to load electrode mapping from {csv_path}: {e}")

    return nsp_to_elec, region_grids, elec_to_region

def get_region_from_group_name(group_name: str) -> str:
    """Extracts region name from group string like 'M1s (n=45)' -> 'M1s'
    Args:
        grp_name (str): Ex: 'M1s (n=45)'

    Returns:
        str: ex: M1s
    """
    return group_name.split(" (")[0].strip()

def get_region_grid(region_name: str, utah_elec_grids: dict):
    """Gets the 8x8 grid for a given region."""
    aliases = {"M1 Inf": "M1i", "M1 Sup": "M1s"}
    target = aliases.get(region_name, region_name)
    return utah_elec_grids.get(target, None)

def build_elec_to_data_idx(ua_ids_1based, nsp_to_elec, ua_port='A'):
    """
    Builds electrode_id -> channel index mapping.
    
    For Port A: data channels 0-127 correspond to NSP 1-128
    For Port B: data channels 0-127 correspond to NSP 129-256
    """
    elec_to_idx = {}
    ua_port = str(ua_port).strip().upper()
    
    # Determine NSP offset based on port
    nsp_offset = 0 if ua_port == 'A' else 128
    
    # Check if the values in ua_ids_1based are physical Electrode IDs
    port_elecs = set(nsp_to_elec.values())
    is_elec_ids = False
    if ua_ids_1based is not None and len(ua_ids_1based) > 0:
        valid_elecs_count = sum(1 for x in ua_ids_1based if int(x) in port_elecs)
        if valid_elecs_count > len(ua_ids_1based) * 0.5:
            is_elec_ids = True
            
    if is_elec_ids:
        for ch_idx, elec_id_raw in enumerate(ua_ids_1based):
            try:
                elec_id = int(elec_id_raw)
                elec_to_idx[elec_id] = ch_idx
            except (ValueError, TypeError):
                continue
    else:
        # Fallback: assume sequential mapping
        n_channels = len(ua_ids_1based) if ua_ids_1based is not None else 128
        for ch_idx in range(n_channels):
            nsp_id = ch_idx + 1 + nsp_offset  # Channel 0 -> NSP 1 (Port A) or NSP 129 (Port B)
            elec_id = nsp_to_elec.get(nsp_id, -1)
            if elec_id > 0:
                elec_to_idx[elec_id] = ch_idx
    
    return elec_to_idx


def build_ua_array_probe(
    repo_root: Path,
    monkey: str,
    array_name: str,
    channel_ids_present: list[str] | np.ndarray | None = None,
    port: str | None = None,
    pitch_um: float = 400.0,
):
    """
    Build a 2D ProbeInterface Probe for one 8x8 Utah array (SMA, PMd, M1i, or M1s)
    ordered to match `channel_ids_present` (or filtered by `port` if given).

    Returns
    -------
    probe : probeinterface.Probe
    ordered_channel_ids : list[str]
        Channel IDs ('UAe###_NSP###') in exact probe contact order.
    chan_meta : dict[str, dict]
        Mapping channel_id -> {electrode_id, nsp_id, port, array, row, col, x_um, y_um}.
    """
    from probeinterface import Probe

    cfg_dir = Path(repo_root) / "config"
    m_str = str(monkey).strip()
    csv_path = next(
        (p for p in (cfg_dir / f"electrode_port_mapping_{m_str}.csv", cfg_dir / f"electrode_port_mapping_{m_str.capitalize()}.csv") if p.exists()),
        None,
    )
    if csv_path is None:
        raise FileNotFoundError(f"Utah electrode mapping CSV not found for monkey={monkey!r} in {cfg_dir}")

    df = load_electrode_mapping(csv_path, return_table=True)
    arr_df = df[df["Array"].str.lower() == str(array_name).strip().lower()].copy()
    if arr_df.empty:
        raise ValueError(f"Array {array_name!r} not found in electrode mapping for monkey={monkey!r}")

    if port is not None and str(port).strip().upper() in ("A", "B"):
        arr_df = arr_df[arr_df["Port"] == str(port).strip().upper()].copy()

    row_by_chid = {r["channel_id"]: r for _, r in arr_df.iterrows()}

    if channel_ids_present is not None:
        selected_rows = [row_by_chid[str(c)] for c in channel_ids_present if str(c) in row_by_chid]
    else:
        arr_df = arr_df.sort_values(["GridRow", "GridCol", "ElectrodeID"])
        selected_rows = [r for _, r in arr_df.iterrows()]

    if not selected_rows:
        raise ValueError(
            f"No channels matched array={array_name!r}, port={port!r} in provided channel_ids."
        )

    ordered_ids: list[str] = []
    positions = []
    contact_ids = []
    chan_meta: dict[str, dict[str, Any]] = {}

    for r in selected_rows:
        ch_id = str(r["channel_id"])
        elec_id = int(r["ElectrodeID"])
        nsp_id = int(r["NSP_ID"])
        g_row = int(r["GridRow"])
        g_col = int(r["GridCol"])
        x_um = float(g_col * pitch_um)
        y_um = float(g_row * pitch_um)

        ordered_ids.append(ch_id)
        positions.append([x_um, y_um])
        contact_ids.append(str(elec_id))
        chan_meta[ch_id] = {
            "electrode_id": elec_id,
            "nsp_id": nsp_id,
            "port": str(r["Port"]),
            "array": str(r["Array"]),
            "row": g_row,
            "col": g_col,
            "x_um": x_um,
            "y_um": y_um,
        }

    probe = Probe(ndim=2, si_units="um")
    probe.set_contacts(
        positions=np.asarray(positions, dtype=float),
        shapes="circle",
        shape_params={"radius": 10.0},
    )
    probe.set_contact_ids(contact_ids)
    probe.set_device_channel_indices(np.arange(len(ordered_ids), dtype=int))
    return probe, ordered_ids, chan_meta


def preprocess_ua_session_ns6(
    sess: Path,
    br_idx: int,
    ua_map: np.ndarray,
    metadata_csv: Path,
    shift_csv: Path,
    nprw_aux_data: Path,
    ua_ckpt_out: Path,
    repo_root: Path,
    monkey: str,
    params_obj: Any,
    overwrite: bool = False,
):
    """
    Load cached pp__<sess.name>__NS6 or run exact lag-calibrated region-wise IPCA
    artifact removal and 300 Hz high-pass filtering matching UA_BR_analysis_ssmf.py.
    """
    import gc
    import spikeinterface as si
    import spikeinterface.preprocessing as spre
    from .artifact_correction import IPCA_Artifact_Correction, Template, PerChannelIPCACorrectedRecording
    from .utils import (
        stim_npz_path_from_br_idx,
        load_stim_detection,
        get_metadata_mapping,
        intan_samples_to_br_samples,
    )

    out_dir = Path(ua_ckpt_out) / f"pp__{sess.name}__NS6"
    raw_port = str((get_metadata_mapping(metadata_csv, "BR_File", "UA_port") or {}).get(br_idx, "A")).strip().upper()
    ua_port = "B" if "B" in raw_port else "A"

    if out_dir.exists() and not overwrite:
        try:
            rec_pp = si.load(out_dir)
            print(f"[UA preproc] Loaded cached artifact-corrected NS6 -> {out_dir}")
            return rec_pp, ua_port
        except Exception as e:
            print(f"[UA preproc] Warning: cached {out_dir} could not be loaded ({e}); recomputing...")

    rec_ns6 = se.read_blackrock(sess, stream_name="nsx6", all_annotations=True)
    rec_ns6, _, ua_elec, ua_nsp, ua_region, ua_region_names, ua_port = apply_ua_mapping_with_regions(
        rec_ns6, ua_map, br_idx, metadata_csv, monkey=monkey
    )

    fs_ua = float(rec_ns6.get_sampling_frequency())
    highpass_hz = float(getattr(params_obj, "highpass_hz", 300.0))

    ipca_params = getattr(params_obj, "IPCA_Params", {}) or {}
    use_ipca = bool(ipca_params.get("use_ipca", True))
    ipca_rank = int(ipca_params.get("rank", 10))
    ipca_win_ms = tuple(ipca_params.get("pulse_window_ms", ipca_params.get("pulse_windows_ms", (-0.4, 0.3))))

    ua_rate_cfg = getattr(params_obj, "UA_rate_est", {}) or {}
    artrmv_ms_before = float(ua_rate_cfg.get("remove_ms_before", 0.0))
    artrmv_tail_ms = float(ua_rate_cfg.get("remove_tail_ms_after", 0.0))
    ppm_correction = float((getattr(params_obj, "preprocessing", {}) or {}).get("ppm_correction", -13.951))

    block_bounds = np.empty((0, 2), dtype=int)
    br2fs_intan = {}
    br2shift_samp_intan = {}

    if br_idx is not None:
        stim_npz_path, _ = stim_npz_path_from_br_idx(br_idx, metadata_csv, nprw_aux_data)
        br2fs_intan = get_metadata_mapping(shift_csv, "br_idx", "fs_intan") or {}
        br2shift_samp_intan = get_metadata_mapping(shift_csv, "br_idx", "shift_sample") or {}
        if stim_npz_path and Path(stim_npz_path).exists():
            stim = load_stim_detection(stim_npz_path)
            block_bounds = np.asarray(stim.get("block_bounds_samples", np.empty((0, 2), dtype=int)))

    starts_ua = np.empty(0, dtype=np.int64)
    ends_ua = np.empty(0, dtype=np.int64)

    if block_bounds.size and br2shift_samp_intan:
        fs_intan = float(br2fs_intan.get(br_idx, fs_ua))
        shift_raw = br2shift_samp_intan.get(br_idx, None)
        if shift_raw is not None and not (isinstance(shift_raw, str) and shift_raw.strip() == ""):
            shift_samp_intan = float(shift_raw)
            starts_intan = block_bounds[:, 0].astype(np.int64)
            ends_intan = block_bounds[:, 1].astype(np.int64)

            starts_ua = intan_samples_to_br_samples(starts_intan, shift_samp_intan, fs_intan, fs_ua, ppm_correction)
            ends_ua = intan_samples_to_br_samples(ends_intan, shift_samp_intan, fs_intan, fs_ua, ppm_correction)

            n_total = rec_ns6.get_num_samples()
            ends_ua = np.minimum(ends_ua, n_total)
            valid = (ends_ua > starts_ua) & (starts_ua >= 0) & (ends_ua <= n_total)
            starts_ua = starts_ua[valid]
            ends_ua = ends_ua[valid]
            starts_intan = starts_intan[valid]
            ends_intan = ends_intan[valid]

    rec_corr_mem = None
    if starts_ua.size:
        if use_ipca:
            stim_freq_meta = float(get_metadata_mapping(metadata_csv, "BR_File", "Stim_Frequency_Hz").get(br_idx, 400.0))
            if np.isnan(stim_freq_meta):
                stim_freq_meta = 400.0
            pulse_interval_ms = 1000.0 / stim_freq_meta
            mw_start = int(ipca_win_ms[0] / 1000.0 * fs_ua)
            mw_end = int(ipca_win_ms[1] / 1000.0 * fs_ua)
            micro_n_time = mw_end - mw_start

            lag_csv = Path(repo_root) / "config" / "channel_lag_calibration" / f"channel_lags_port{ua_port}.csv"
            if not lag_csv.exists():
                print(f"[UA preproc] Lag calibration not found: {lag_csv}; applying highpass only.")
                rec_artif_removed = spre.highpass_filter(rec_ns6, freq_min=highpass_hz)
            else:
                channel_lags_by_name = {}
                channel_lags_by_electrode = {}
                with open(lag_csv, "r", newline="") as f:
                    for row in csv.DictReader(f):
                        ch_name = row["channel_id"]
                        elec_id = int(row["electrode"]) if row.get("electrode") else None
                        if row.get("lag_samples") and row["lag_samples"].strip():
                            lag_samp = int(row["lag_samples"])
                        elif row.get("lag_ms"):
                            lag_samp = int(round(float(row["lag_ms"]) / 1000.0 * fs_ua))
                        else:
                            continue
                        channel_lags_by_name[ch_name] = lag_samp
                        if elec_id is not None and elec_id > 0:
                            channel_lags_by_electrode[elec_id] = lag_samp

                CLOCK_DRIFT_FACTOR = 1.0133
                interval_ua_samples = (pulse_interval_ms / 1000.0 * fs_ua) * CLOCK_DRIFT_FACTOR
                all_ua_pulse_times = []
                for st_intan, en_intan in zip(starts_intan, ends_intan):
                    anchor_ua = intan_samples_to_br_samples(st_intan, shift_samp_intan, fs_intan, fs_ua, ppm_correction)
                    en_ua = intan_samples_to_br_samples(en_intan, shift_samp_intan, fs_intan, fs_ua, ppm_correction)
                    stim_dur_ms = (en_ua - anchor_ua) / fs_ua * 1000.0
                    num_pulses = int(np.floor(stim_dur_ms / pulse_interval_ms)) + 1
                    all_ua_pulse_times.extend(anchor_ua + np.arange(num_pulses) * interval_ua_samples)

                intan_pulses_base_ua = np.round(all_ua_pulse_times).astype(np.int64)
                n_channels = rec_ns6.get_num_channels()
                channel_ids = rec_ns6.get_channel_ids()
                available_lags = list(channel_lags_by_name.values())
                fallback_lag = int(np.median(available_lags)) if available_lags else 17
                n_total = rec_ns6.get_num_samples()

                intan_pulses_per_channel = {}
                for ch_idx, ch_name in enumerate(channel_ids):
                    if ch_name in channel_lags_by_name:
                        lag = channel_lags_by_name[ch_name]
                    else:
                        elec_id = int(ua_elec[ch_idx]) if ch_idx < len(ua_elec) else None
                        lag = channel_lags_by_electrode[elec_id] if (elec_id and elec_id > 0 and elec_id in channel_lags_by_electrode) else fallback_lag
                    pts = intan_pulses_base_ua + lag
                    intan_pulses_per_channel[ch_idx] = pts[(pts >= 0) & (pts < n_total)]

                n_pulses = max((len(t) for t in intan_pulses_per_channel.values()), default=0)
                if n_pulses == 0:
                    rec_artif_removed = spre.highpass_filter(rec_ns6, freq_min=highpass_hz)
                else:
                    micro_signal_list = []
                    micro_map_per_channel = {ch_idx: [] for ch_idx in range(n_channels)}
                    for pulse_idx in range(n_pulses):
                        pulse_data = np.zeros((micro_n_time, n_channels), dtype=np.float32)
                        for ch_idx, ch_name in enumerate(channel_ids):
                            ch_pulses = intan_pulses_per_channel[ch_idx]
                            if pulse_idx >= len(ch_pulses):
                                continue
                            center = ch_pulses[pulse_idx]
                            p_start, p_end = center + mw_start, center + mw_end
                            if p_start >= 0 and p_end <= n_total:
                                pulse_data[:, ch_idx] = rec_ns6.get_traces(
                                    start_frame=p_start, end_frame=p_end, channel_ids=[ch_name], return_in_uV=False
                                ).flatten()
                            micro_map_per_channel[ch_idx].append((p_start, p_end))
                        micro_signal_list.append(pulse_data)

                    micro_signal_array = np.stack(micro_signal_list)
                    micro_corrected = micro_signal_array.copy()
                    corrector = IPCA_Artifact_Correction(rank=ipca_rank)
                    valid_idx = np.where(ua_elec > 0)[0]
                    region_to_idxs: dict[str, list[int]] = {}
                    for valid_ch_idx in valid_idx:
                        reg_idx = int(ua_region[valid_ch_idx])
                        reg_name = ua_region_names[reg_idx] if reg_idx >= 0 else "Unknown"
                        region_to_idxs.setdefault(reg_name, []).append(valid_ch_idx)

                    n_time = micro_signal_array.shape[1]
                    for _, idxs in region_to_idxs.items():
                        if not idxs:
                            continue
                        reg_signal = micro_signal_array[:, :, idxs]
                        pooled_signal = np.transpose(reg_signal, (0, 2, 1)).reshape(-1, n_time)
                        reg_template = Template()
                        _, reg_template = corrector.ipca_template_per_channel(pooled_signal, reg_template)
                        for ch_idx in idxs:
                            micro_corrected[:, :, ch_idx] = corrector.apply_template(
                                micro_signal_array[:, :, ch_idx].copy(), reg_template
                            )

                    rec_corr_mem = PerChannelIPCACorrectedRecording(rec_ns6, micro_map_per_channel, micro_corrected)
                    rec_artif_removed = spre.highpass_filter(rec_corr_mem, freq_min=highpass_hz)
                    del micro_signal_array, micro_corrected
                    gc.collect()
        else:
            rec_hp = spre.highpass_filter(rec_ns6, freq_min=highpass_hz)
            dur_ms = (ends_ua - starts_ua) * 1000.0 / fs_ua
            ms_after = float(dur_ms.max() + artrmv_tail_ms)
            rec_artif_removed = spre.remove_artifacts(
                rec_hp, list_triggers=starts_ua.tolist(), ms_before=artrmv_ms_before, ms_after=ms_after, mode="zeros"
            )
    else:
        rec_artif_removed = spre.highpass_filter(rec_ns6, freq_min=highpass_hz)

    out_dir.mkdir(parents=True, exist_ok=True)
    skip_multiproc = use_ipca and block_bounds.size > 0
    if skip_multiproc:
        rec_pp = rec_artif_removed.save(folder=out_dir, overwrite=True, n_jobs=1, progress_bar=False)
    else:
        rec_pp = rec_artif_removed.save(folder=out_dir, overwrite=True, progress_bar=False)
    print(f"[UA preproc] [{sess.name}] saved artifact-corrected NS6 -> {out_dir}")
    del rec_corr_mem
    gc.collect()
    return rec_pp, ua_port


__all__ = [
    "list_br_sessions", "ua_excel_path", "extract_br_aux_streams_npz", "apply_ua_mapping_with_regions", 
    "load_UA_mapping_from_excel", "load_electrode_mapping", "get_region_from_group_name", 
    "get_region_grid", "build_elec_to_data_idx", "build_ua_array_probe", "preprocess_ua_session_ns6",
]