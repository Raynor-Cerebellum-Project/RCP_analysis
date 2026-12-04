from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import os
import logging

logger = logging.getLogger("rsa")
logger.setLevel(logging.INFO)  # set to logging.DEBUG for per-file detail
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

from .utils import short_npz_name

# rsa params
Z_SCORE_FEATURES = True          # z-score channels across trials before distances
SAVE_SVG = True                  # save under figures/rsa_from_peristim/
MIN_TRIALS_PER_COND = 4          # drop conditions (NPZ files) with fewer trials
MIN_VALID_FEATURES = 2           # trial must have at least this many channels

def _axis_label(val, axis: str) -> str:
    # val is a str (both axes) or a dict with "x"/"y" keys
    if isinstance(val, dict):
        return str(val.get(axis, val.get("y", val.get("x", ""))))
    return str(val)

def _prepare_rsa_fig_dir(fig_dir: Path | str, target: str) -> Path:
    """
    Create and return the target-specific RSA figure directory.

    This is intentionally runtime-only. Do not create FIG_DIR at import time.
    """
    fig_dir = Path(fig_dir)
    target_fig_dir = fig_dir / target
    target_fig_dir.mkdir(parents=True, exist_ok=True)
    return target_fig_dir

# Block: one condition's worth of trials, carried through the pipeline
@dataclass
class Block:
    X: np.ndarray                       # (n_trials, n_ch * n_t) flattened (channel, timebin) features
    cond: object                        # "Baseline" or BR_File index (int) or None
    target: str                         # "target_A" / "target_B"
    is_baseline: bool
    path: Path
    n_ch: int = 0                       # channels, so X can be reshaped back to 3D
    n_t: int = 0                        # timebins in the feature window
    bin_ms: float = 0.0                 # bin width, must agree across blocks
    labels: list = field(default_factory=list)
    stim_mask: Optional[np.ndarray] = None   # set by compute_stim_mask, if channel_criterion uses it
    move_mask: Optional[np.ndarray] = None   # effective channel mask used for RSM construction
    X_z: Optional[np.ndarray] = None         # set after global z-scoring

    @property
    def n_trials(self) -> int:
        return self.X.shape[0]

# NPZ helpers    
def _load_rates(path: Path, source: str):
    """Return (rates [n_trials, n_ch, T], rel_t [T]) or (None, None)"""
    # Get fields by source
    if source.upper() == "NPRW":
        rate_key, t_key = "NPRW_rates_zeroed", "NPRW_rel_t"
    else:
        rate_key, t_key = "UA_rates_zeroed", "UA_rel_t"

    npz = np.load(path, allow_pickle=True)
    if t_key not in npz.files or rate_key not in npz.files:
        return None, None
    rates = npz[rate_key].astype(float)
    rel_t = npz[t_key].astype(float)
    if rates.size == 0 or rates.shape[-1] != rel_t.size:
        return None, None
    return rates, rel_t

def _get_region_arrays(npz_path: Path, source: str):
    """
    Best-effort fetch of (region_names, region_id_per_channel) for debug plot labeling.
    Region grouping (ua_region / ua_region_names) only applies to UA channels; NPRW
    channels have no such grouping, so this returns (None, None) for NPRW regardless
    of what's in the NPZ.
    """
    if source.upper() != "UA":
        return None, None
    try:
        npz = np.load(npz_path, allow_pickle=True)
        names = npz["ua_region_names"] if "ua_region_names" in npz.files else None
        arr = npz["ua_region"] if "ua_region" in npz.files else None
        return names, arr
    except Exception:
        return None, None

def _stim_dur_ms(peristim_npz) -> float:
    """
    Best-effort fetch of this file's stim duration (ms), used to convert a
    post-stim-relative window into an absolute peri-stim window. Falls back to
    0.0 (i.e. poststim_win_ms is treated as already absolute) for files with no
    stim-duration metadata, e.g. baseline/at_rest NPZs that were never stimulated.
    """
    try:
        return float(np.median(peristim_npz["nprw_meta"].item()["stim_dur"]))
    except Exception:
        return 0.0

def _trial_features_from_peristim_npz(
    npz_path: Path,
    source: str = "NPRW",
    poststim_win_ms: tuple[float, float] = (0.0, 50.0),
) -> tuple[np.ndarray, list, dict]:
    """
    Build per-trial feature vectors from a peri-stim NPZ.
      - NPRW_rates_zeroed / UA_rates_zeroed : (n_trials, n_channels, T)
      - NPRW_rel_t / UA_rel_t              : (T,)

    poststim_win_ms is relative to stim OFFSET (i.e. stim onset + this file's
    stim_dur), not stim onset. e.g. poststim_win_ms=(0.0, 50.0) with a 100ms
    stim_dur pulls features from rel_t in [100, 150] ms (absolute, rel_t=0 at
    stim onset). stim_dur is read per-file from this NPZ's own metadata, so
    files with different stim durations get different absolute windows for the
    same poststim_win_ms.
    """
    peristim_npz = np.load(npz_path, allow_pickle=True)

    # choose time axis and source array key depending on source
    src = source.upper()
    if src == "NPRW":
        t_key = "NPRW_rel_t"
        rate_key = "NPRW_rates_zeroed"
    else:
        t_key = "UA_rel_t"
        rate_key = "UA_rates_zeroed"

    # bail out early with an empty result if this NPZ doesn't have the expected time axis
    if t_key not in peristim_npz.files:
        return np.zeros((0, 0), float), [], {"cond": None, "n_trials": 0, "n_ch": 0}
    rel_t = peristim_npz[t_key].astype(float)  # (T,)

    # ---------- basic metadata ----------
    br_idx = None
    if "br_idx" in peristim_npz.files:
        try:
            br_idx = int(peristim_npz["br_idx"])
        except Exception:
            br_idx = None

    target = npz_path.parent.name  # "target_A" / "target_B"
    is_baseline = "control_reaches" in str(npz_path)  # baseline files live under control_reaches/
    # cond is always the file's br_idx (baseline included) so skip_conds can target
    # a specific baseline file by BR number, not just non-baseline conditions;
    # is_baseline is a separate flag used for display labeling and the trial-count floor
    cond_label = br_idx
    stim_dur = _stim_dur_ms(peristim_npz)
    # print(f"BR Index: {br_idx}, Stim Duration: {stim_dur}")

    # time window mask: convert the post-stim-relative window to an absolute
    # peri-stim window using this file's own stim_dur, then find which samples
    # in rel_t fall inside it
    w0 = float(poststim_win_ms[0]) + stim_dur
    w1 = float(poststim_win_ms[1]) + stim_dur
    mask_t = (rel_t >= w0) & (rel_t <= w1)
    if not np.any(mask_t):
        logger.debug(
                    f"[run][warn] poststim window {poststim_win_ms} ms "
                    f"(abs {w0:.1f}-{w1:.1f} ms, stim_dur={stim_dur:.1f} ms) has no samples; "
                    f"skipping file {npz_path.name}"
                )
        return np.zeros((0, 0), float), [], {"cond": cond_label, "n_trials": 0, "n_ch": 0}

    if rate_key not in peristim_npz.files:
        return np.zeros((0, 0), float), [], {"cond": cond_label, "n_trials": 0, "n_ch": 0}

    rates = peristim_npz[rate_key].astype(float)  # (n_trials, n_channels, T)

    # guard against empty arrays or a mismatched time axis (corrupt/incomplete file)
    if rates.size == 0 or rates.shape[-1] != rel_t.size:
        return np.zeros((0, 0), float), [], {
            "cond": cond_label,
            "n_trials": 0,
            "n_ch": rates.shape[1] if rates.ndim >= 2 else 0,
        }

    _, n_ch, _ = rates.shape

    # keep the time dimension: one feature per (channel, timebin), flattened
    # channel-major so X[:, c * n_t + k] is channel c at timebin k
    W = rates[:, :, mask_t]                       # (n_trials, n_ch, n_t)
    n_t = int(W.shape[2])
    bin_ms = float(np.median(np.diff(rel_t))) if rel_t.size > 1 else 0.0
    X = W.reshape(W.shape[0], n_ch * n_t)

    # ---- drop trials with too few usable channels (e.g. mostly NaN channels) ----
    # A channel counts only if every timebin in the window is finite, matching
    # what the RSM builder needs from a trial's selected features.
    ch_ok = np.isfinite(W).all(axis=2)            # (n_trials, n_ch)
    valid_trials = ch_ok.sum(axis=1) >= MIN_VALID_FEATURES
    if not valid_trials.any():
        return np.zeros((0, 0), float), [], {
            "cond": cond_label, "n_trials": 0, "n_ch": n_ch, "n_t": n_t,
            "bin_ms": bin_ms,
        }
    X = X[valid_trials, :]

    n_final = X.shape[0]
    # build a human-readable label per surviving trial: cond/baseline + target + trial index
    labels = [
        f"{'Baseline' if is_baseline else f'cond{br_idx}'}_{target}_t{j+1}"
        for j in range(n_final)
    ]

    info = {
        "cond": cond_label,
        "target": target,
        "is_baseline": bool(is_baseline),
        "n_trials": n_final,
        "n_ch": n_ch,
        "n_t": n_t,
        "bin_ms": bin_ms,
        "file": npz_path.name,
    }
    return X, labels, info

# NPZ collection helpers
def _collect_condition_blocks(
    npz_files: list[Path],
    source: str,
    poststim_win_ms: tuple[float, float],
    skip_conds: set,
    min_trials: int,
) -> tuple[list[Block], dict]:
    """
    Extract one Block per NPZ file, applying:
      - skip_conds by BR number (applies to any file, including baseline -- a
        baseline NPZ with br_idx 18 is skipped the same way a stim condition
        18 would be)
      - min_trials floor (non-baseline only; a baseline block just needs >=1 trial)
    Returns (blocks, skip_summary) where skip_summary buckets dropped files by reason,
    for the one-line skip report printed by the caller.
    """
    blocks: list[Block] = []
    skipped = {
        "in_skip_conds": set(),
        "too_few_trials": set(),
        "missing_or_empty": [],
    }

    for path in npz_files:
        X, labels, info = _trial_features_from_peristim_npz(
            path, source=source, poststim_win_ms=poststim_win_ms,
        )
        cond = info.get("cond", None)
        is_baseline = info.get("is_baseline", False)
        target = info.get("target", path.parent.name)
        n_trials = int(info.get("n_trials", 0))

        if (cond is not None) and (cond in skip_conds):
            skipped["in_skip_conds"].add(int(cond))
            continue

        floor = 1 if is_baseline else min_trials
        if n_trials < floor:
            if cond is not None:
                skipped["too_few_trials"].add(int(cond))
            else:
                skipped["missing_or_empty"].append(path.name)
            continue

        blocks.append(Block(
            X=X, cond=cond, target=target, is_baseline=is_baseline, path=path,
            n_ch=int(info.get("n_ch", 0)), n_t=int(info.get("n_t", 0)),
            bin_ms=float(info.get("bin_ms", 0.0)), labels=labels,
        ))

    return blocks, skipped

def _assert_uniform_bin_width(blocks: list[Block], tol_ms: float = 1e-6) -> None:
    """
    Every block must share a bin width.

    Features are (channel, timebin) pairs, so feature k only means the same
    elapsed time in every block if the bins are the same duration. Mixing widths
    would silently correlate, say, a 5 ms bin against a 20 ms one.
    """
    widths = sorted({round(block.bin_ms, 6) for block in blocks if block.bin_ms > 0})
    if len(widths) <= 1:
        return

    by_width: dict[float, list[str]] = {}
    for block in blocks:
        by_width.setdefault(round(block.bin_ms, 6), []).append(short_npz_name(block.path))
    detail = "\n".join(
        f"  {w:g} ms: {', '.join(sorted(names))}" for w, names in sorted(by_width.items())
    )
    raise ValueError(
        f"[rsa] peri-stim files disagree on bin width ({', '.join(f'{w:g}' for w in widths)} ms).\n"
        f"{detail}\n"
        "Re-run extract_peri_stim with one bin_ms, or restrict this run to files that match."
    )

# Multiple comparison correction
def _fdr_pass_mask(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """
    Benjamini-Hochberg FDR correction across channels. NaN p-values (channel
    couldn't be tested, e.g. too few valid trials) never pass.
    """
    pvals = np.asarray(pvals, dtype=float)
    passes = np.zeros(pvals.shape, dtype=bool)
    valid = np.isfinite(pvals)
    if not valid.any():
        return passes
    adjusted = stats.false_discovery_control(pvals[valid], method="bh")
    passes[valid] = adjusted < alpha
    return passes

# Movement mask
def _movement_pvalues(rates: np.ndarray, mb: np.ndarray, mr: np.ndarray) -> np.ndarray:
    """
    Per-channel two-sided Wilcoxon signed-rank test: is this trial's response-window
    mean different from that same trial's pre-movement baseline-window mean?
    Paired by trial, since baseline and response come from the same set of trials.
    Returns one p-value per channel (NaN where the test can't be run, e.g. fewer
    than 2 valid trials or all-zero differences).
    """
    base_trial_mean = np.nanmean(rates[:, :, mb], axis=2)  # (n_trials, n_ch)
    resp_trial_mean = np.nanmean(rates[:, :, mr], axis=2)  # (n_trials, n_ch)
    n_ch = rates.shape[1]
    pvals = np.full(n_ch, np.nan)
    for ch in range(n_ch):
        b = base_trial_mean[:, ch]
        r = resp_trial_mean[:, ch]
        valid = np.isfinite(b) & np.isfinite(r)
        if valid.sum() < 2 or not np.any(r[valid] != b[valid]):
            continue
        try:
            _, p = stats.wilcoxon(b[valid], r[valid])
        except ValueError:
            continue
        pvals[ch] = p
    return pvals

def _compute_movement_mask(
    baseline_paths: list[Path],
    source: str,
    base_win: tuple[float, float] = (-800.0, -500.0),
    resp_win: tuple[float, float] = (0.0,  300.0),
    alpha: float = 0.05,
) -> np.ndarray | None:
    """
    Flag channels whose movement-response window differs from their own
    pre-movement baseline window (paired Wilcoxon signed-rank test per channel,
    FDR-corrected across channels, per baseline file), OR'd across all provided
    baseline files.
    """
    n_ch = None
    ever_passes = None

    for path in baseline_paths:
        rates, rel_t = _load_rates(path, source)
        if rates is None:
            continue
        baseline_mask, response_mask = (rel_t >= base_win[0]) & (rel_t <= base_win[1]), (rel_t >= resp_win[0]) & (rel_t <= resp_win[1])

        if not baseline_mask.any() or not response_mask.any():
            continue

        n_ch_file = rates.shape[1]
        if n_ch is None:
            n_ch = n_ch_file
            ever_passes = np.zeros(n_ch, dtype=bool)
        if n_ch_file != n_ch:
            logger.debug(f"[move] ch mismatch in {short_npz_name(path)}; skipping")
            continue

        pvals = _movement_pvalues(rates, baseline_mask, response_mask)
        ever_passes |= _fdr_pass_mask(pvals, alpha)

    if ever_passes is None:
        logger.warning("[move] no usable baseline files")
        return None
    logger.info(f"[move] {ever_passes.sum()}/{n_ch} channels pass movement criterion")
    return ever_passes

def _build_ctrl_pool(
    baseline_paths: list[Path],
    source: str,
    stim_win: tuple[float, float] = (105.0,  150.0),
) -> np.ndarray | None:
    """
    Per-trial mean firing rate in stim_win for every control trial, pooled across
    baseline files. Returns (n_ch, n_ctrl_trials): each column is one control
    trial's per-channel mean, so the rank-sum test in compute_stim_mask treats
    trials (not trial x timepoint samples) as the independent unit.
    """
    chunks = []
    for path in baseline_paths:
        rates, rel_t = _load_rates(path, source)
        if rates is None:
            continue
        stim_mask = (rel_t >= stim_win[0]) & (rel_t <= stim_win[1])
        if not stim_mask.any():
            continue
        trial_mean = np.nanmean(rates[:, :, stim_mask], axis=2)  # (n_trials, n_ch)
        chunks.append(trial_mean.T)  # (n_ch, n_trials)
    if not chunks:
        return None
    pool = np.concatenate(chunks, axis=1)  # (n_ch, N_ctrl_trials)
    logger.info(f"[stim] ctrl pool: {pool.shape[1]} control trials")
    return pool

# Stim mask
def _compute_stim_mask(
    stim_path: Path,
    ctrl_pool: np.ndarray,
    source: str,
    stim_win: tuple[float, float] = (105.0,  150.0),
    alpha: float = 0.05,
) -> np.ndarray | None:
    """
    Flag channels in this stim file whose per-trial mean rate in stim_win differs
    from the pooled control trials' per-trial mean rate (unpaired two-sided
    Mann-Whitney U / Wilcoxon rank-sum test per channel, FDR-corrected across
    channels). Unpaired because control and stim trials are different trials.
    """
    rates, rel_t = _load_rates(stim_path, source)
    if rates is None:
        return None
    stim_mask = (rel_t >= stim_win[0]) & (rel_t <= stim_win[1])

    if not stim_mask.any():
        return None
    n_ch = rates.shape[1]
    if ctrl_pool.shape[0] != n_ch:
        logger.debug(f"[stim] ch mismatch for {short_npz_name(stim_path)}; skipping stim mask")
        return None

    stim_trial_mean = np.nanmean(rates[:, :, stim_mask], axis=2)  # (n_trials, n_ch)
    pvals = np.full(n_ch, np.nan)
    for ch in range(n_ch):
        ctrl_vals = ctrl_pool[ch, :]
        stim_vals = stim_trial_mean[:, ch]
        ctrl_vals = ctrl_vals[np.isfinite(ctrl_vals)]
        stim_vals = stim_vals[np.isfinite(stim_vals)]
        if ctrl_vals.size < 1 or stim_vals.size < 1:
            continue
        try:
            _, p = stats.mannwhitneyu(ctrl_vals, stim_vals, alternative="two-sided")
        except ValueError:
            continue
        pvals[ch] = p

    passes = _fdr_pass_mask(pvals, alpha)
    logger.info(f"[stim] {passes.sum()}/{n_ch} pass for {short_npz_name(stim_path)}")
    return passes

# Channel-mask for UA files
def _draw_channel_heatmap(
    ax, traces, rel_t, vext, title,
    region_arr=None, region_names=None, ch_subset=None,
    vlines=(), vspans=(),
):
    """Shared imshow + region-boundary + colorbar rendering used by both debug plots below."""
    im = ax.imshow(
        traces, aspect="auto", origin="upper",
        extent=[rel_t[0], rel_t[-1], traces.shape[0], 0],
        vmin=-vext, vmax=vext, cmap="RdBu_r",
    )
    for x, color in vlines:
        ax.axvline(x, color=color, linewidth=1, linestyle="--")
    for (x0, x1), color, alpha in vspans:
        ax.axvspan(x0, x1, color=color, alpha=alpha)
    ax.set_title(title)
    ax.set_xlabel("time (ms)")

    # Segment into UA channel regions if available
    if region_arr is not None and ch_subset is not None and len(ch_subset):
        subset_regions = region_arr[ch_subset]
        for i in range(1, len(ch_subset)):
            if subset_regions[i] != subset_regions[i - 1]:
                ax.axhline(i - 0.5, color="black", linewidth=0.8, linestyle="-")
        if region_names is not None:
            ytick_pos, ytick_labels = [], []
            for rid in np.unique(subset_regions):
                rows = np.where(subset_regions == rid)[0]
                ytick_pos.append(rows.mean())
                ytick_labels.append(str(region_names[rid]))
            ax.set_yticks(ytick_pos)
            ax.set_yticklabels(ytick_labels, fontsize=8)
        else:
            ax.set_ylabel("channel")
    else:
        ax.set_ylabel("channel")
    plt.colorbar(im, ax=ax, label="firing rate (baselined)")
    return im

# Debug plots
def _plot_movement_mask_debug(
    baseline_paths: list[Path],
    source: str,
    target: str,
    target_fig_dir: Path,
    out_base: Path,
    base_win: tuple[float, float] = (-800.0, -500.0),
    resp_win: tuple[float, float] = (0.0, 300.0),
    alpha: float = 0.05,
):
    """One figure per baseline file: median trace heatmaps for all / failing / passing channels."""
    for path in baseline_paths:
        rates, rel_t = _load_rates(path, source)
        if rates is None:
            continue
        baseline_mask, response_mask = (rel_t >= base_win[0]) & (rel_t <= base_win[1]), (rel_t >= resp_win[0]) & (rel_t <= resp_win[1])
        if not baseline_mask.any() or not response_mask.any():
            continue

        n_ch = rates.shape[1]
        pvals = _movement_pvalues(rates, baseline_mask, response_mask)
        passes = _fdr_pass_mask(pvals, alpha)
        region_names, region_arr = _get_region_arrays(path, source)
        median_trace = np.nanmedian(rates.transpose(1, 0, 2), axis=1)  # (n_ch, T)
        vext = np.nanpercentile(np.abs(median_trace), 95)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
        vlines = [(base_win[0], "red"), (base_win[1], "red"),
                  (resp_win[0], "blue"), (resp_win[1], "blue"), (0, "k")]

        for ax, (label, ch_mask) in zip(axes, [
            ("all", np.ones(n_ch, dtype=bool)),
            ("failing", ~passes),
            ("passing", passes),
        ]):
            if not ch_mask.any():
                ax.set_visible(False)
                continue
            ch_subset = np.where(ch_mask)[0]
            _draw_channel_heatmap(
                ax, median_trace[ch_mask], rel_t, vext, f"{label} ({ch_mask.sum()} ch)",
                region_arr=region_arr, region_names=region_names, ch_subset=ch_subset,
                vlines=vlines,
            )
        plt.suptitle(f"Movement mask  Wilcoxon signed-rank, FDR alpha={alpha}  {short_npz_name(path).removesuffix('.npz')}", fontsize=10)
        plt.tight_layout()
        
        out_svg = (
            target_fig_dir / f"debug_{source}_movement_criterion_"
            f"baseline{int(base_win[0])}-{int(base_win[1])}"
            f"movement{int(resp_win[0])}-{int(resp_win[1])}.svg"
            if SAVE_SVG else None
        )

        fig.savefig(out_svg, dpi=300)
        logger.info(f"[move][debug-plot] wrote {os.path.relpath(out_svg, out_base)}")
        plt.close(fig)

def _plot_stim_mask_debug(
    stim_path: Path,
    passes: np.ndarray,
    source: str,
    target: str,
    target_fig_dir: Path,
    out_base: Path,
    stim_win: tuple[float, float] = (105.0, 150.0),
    alpha: float = 0.05,
    baseline_rates: np.ndarray | None = None,
    baseline_rel_t: np.ndarray | None = None,
):
    """One figure: baseline (all ch) / stim (all ch) / failing / passing, for a single stim file."""
    rates, rel_t = _load_rates(stim_path, source)
    if rates is None:
        return
    region_names, region_arr = _get_region_arrays(stim_path, source)
    n_ch = rates.shape[1]
    median_stim = np.nanmedian(rates.transpose(1, 0, 2), axis=1)  # (n_ch, T)

    stim_vals = np.abs(median_stim)
    if baseline_rates is not None:
        bl_median = np.nanmedian(baseline_rates.transpose(1, 0, 2), axis=1)
        vext = np.nanpercentile(np.concatenate([stim_vals.ravel(), np.abs(bl_median).ravel()]), 95)
    else:
        bl_median = None
        vext = np.nanpercentile(stim_vals, 95)

    fig, axes = plt.subplots(1, 4, figsize=(22, 6), sharey=False)
    all_ch = np.ones(n_ch, dtype=bool)
    passes = np.asarray(passes, dtype=bool)

    for ax, (label, ch_mask, traces, t_axis, vlines_color) in zip(axes, [
        ("baseline (all channels)", all_ch, bl_median, baseline_rel_t, "blue"),
        ("stim (all channels)", all_ch, median_stim, rel_t, "green"),
        ("failing", ~passes, median_stim, rel_t, "green"),
        ("passing", passes, median_stim, rel_t, "green"),
    ]):
        if not ch_mask.any() or traces is None:
            ax.set_visible(False)
            continue
        ch_subset = np.where(ch_mask)[0]
        vlines = [(stim_win[0], vlines_color), (stim_win[1], vlines_color), (0, "k")]
        vspans = [((0, 105), "gray", 0.5 if "baseline" in label else 1.0)]
        _draw_channel_heatmap(
            ax, traces[ch_mask], t_axis, vext, f"{label} ({ch_mask.sum()} ch)",
            region_arr=region_arr, region_names=region_names, ch_subset=ch_subset,
            vlines=vlines, vspans=vspans,
        )
    
    plt.suptitle(f"Stim mask  Mann-Whitney U, FDR alpha={alpha}  {short_npz_name(stim_path).removesuffix('.npz')}", fontsize=10)
    plt.tight_layout()
    
    out_svg = (
        target_fig_dir / f"debug_{source}_stim_criterion_"
        f"poststim{int(stim_win[0])}-{int(stim_win[1])}.svg"
        if SAVE_SVG else None
    )

    fig.savefig(out_svg, dpi=300)
    logger.info(f"[stim][debug-plot] saved {os.path.relpath(out_svg, out_base)}")
    plt.close(fig)

# RSM construction
def _build_rsm_pairwise(blocks: list[Block]) -> tuple[np.ndarray, list[int]]:
    """
    Build the full trial x trial similarity matrix across blocks.
    The correlation is computed over the union of their two channel masks, expanded
    across timebins since each feature is one (channel, timebin) pair.
    Within-block and cross-block similarities use a consistent channel set.
    
    Pearson correlation between two trials only depends on those two trials' features.
    """
    sizes = [block.X_z.shape[0] for block in blocks]
    offsets = np.r_[0, np.cumsum(sizes)]
    N = int(offsets[-1])
    RSM = np.full((N, N), np.nan)

    n_blocks = len(blocks)
    for block_i in range(n_blocks):
        for block_j in range(block_i, n_blocks):
            pair_mask = blocks[block_i].move_mask | blocks[block_j].move_mask
            if not pair_mask.any():
                pair_mask = np.ones(blocks[block_i].n_ch, bool)
            # masks are per channel; features are (channel, timebin) flattened
            pair_mask = np.repeat(pair_mask, blocks[block_i].n_t)

            response_i = np.arange(offsets[block_i], offsets[block_i + 1])
            response_j = np.arange(offsets[block_j], offsets[block_j + 1])
            ni = len(response_i)

            Xi = blocks[block_i].X_z[:, pair_mask]
            Xj = blocks[block_j].X_z[:, pair_mask]
            X_cat = Xi if block_i == block_j else np.vstack([Xi, Xj])

            valid = np.isfinite(X_cat).all(axis=1)
            if valid.sum() < 2:
                continue
            X_cat[~valid] = 0.0
            C = np.corrcoef(X_cat)

            if block_i == block_j:
                RSM[np.ix_(response_i, response_i)] = C
                if not valid.all():
                    RSM[np.ix_(response_i[~valid], response_i)] = np.nan
                    RSM[np.ix_(response_i, response_i[~valid])] = np.nan
            else:
                RSM[np.ix_(response_i, response_i)] = C[:ni, :ni]
                RSM[np.ix_(response_j, response_j)] = C[ni:, ni:]
                RSM[np.ix_(response_i, response_j)] = C[:ni, ni:]
                RSM[np.ix_(response_j, response_i)] = C[ni:, :ni]

    return RSM, sizes

# Plotting
def _plot_rdm_with_block_ticks(
    RSM: np.ndarray,
    block_sizes: list[int],
    block_labels: list[str],
    title: str,
    out_svg: Path | None,
    out_base: Path | None = None,
    ax: plt.Axes | None = None,
    vmin: float = -1.0,
    vmax: float = 1.0,
    block_labels_x: list[str] | None = None,
):
    """fos.path.relpath(out_svg
    Plot *similarity* matrix (correlation r in [-1, 1]) with:
      - small ticks BETWEEN conditions at block boundaries (no labels)
      - text labels centered on each block (no ticks at the centers),
        mirrored on two axes.

    If ax is None, creates its own figure and handles saving/showing.
    If ax is provided, draws into that axes and leaves saving/showing to caller.
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    im = ax.imshow(
        RSM, aspect="equal", origin="upper", interpolation="nearest",
        cmap="RdBu_r", vmin=vmin, vmax=vmax,
    )
    ax.set_title(title)

    cum = np.cumsum(block_sizes)
    starts = np.r_[0, cum[:-1]]
    boundaries = cum[:-1] - 0.5
    centers = starts + (np.asarray(block_sizes) / 2.0) - 0.5

    ax.set_xticks(boundaries, minor=True)
    ax.set_yticks(boundaries, minor=True)
    ax.tick_params(axis="x", which="minor", length=4, width=0.8, direction="out")
    ax.tick_params(axis="y", which="minor", length=4, width=0.8, direction="out")
    ax.set_xticks([])
    ax.set_yticks([])

    labels_x = block_labels_x or block_labels
    for c, lab_y, lab_x in zip(centers, block_labels, labels_x):
        ax.text(c, -0.02, lab_x, transform=ax.get_xaxis_transform(),
                 ha="right", va="top", rotation=45, rotation_mode="anchor",
                 fontsize=10, clip_on=False)
        ax.text(-0.02, c, lab_y, transform=ax.get_yaxis_transform(),
                 ha="right", va="center", fontsize=10, clip_on=False)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Correlation (r)")

    if own_fig:
        fig.tight_layout()
        if out_svg is not None:
            fig.savefig(out_svg, dpi=300, bbox_inches="tight")
            out_svg_rel = os.path.relpath(out_svg, out_base) if out_base is not None else str(out_svg)
            plt.close(fig)
            return out_svg_rel
        else:
            plt.close(fig)
            return None

def _two_group_silhouette(D: np.ndarray, in_group_b: np.ndarray) -> float:
    """
    Mean silhouette for a 2-cluster split of a precomputed distance matrix.
    Equivalent to silhouette_score(D, labels, metric="precomputed") for K=2,
    but ~100x faster, which matters when it's called n_perm times per pair.
    D must have a zero diagonal (guaranteed by _rsm_to_distance).
    """
    gb = np.asarray(in_group_b, dtype=bool)
    ga = ~gb
    nb, na = int(gb.sum()), int(ga.sum())
    if nb < 2 or na < 2:
        return np.nan
    sum_b = D[:, gb].sum(axis=1)  # self-distance is 0, so it drops out
    sum_a = D[:, ga].sum(axis=1)
    a = np.where(gb, sum_b / (nb - 1), sum_a / (na - 1))  # within-cluster
    b = np.where(gb, sum_a / na, sum_b / nb)              # nearest-other-cluster
    denom = np.maximum(a, b)
    s = np.divide(b - a, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(np.mean(s))

def _null_pvalue(obs: float, null: np.ndarray, tail: str) -> float:
    """
    Empirical p-value: fraction of the label-shuffle null at least as extreme as
    obs, with the +1 correction. No distributional assumption, but resolution is
    floored at 1/(n_perm+1) -- see _p_stars for why that matters for the stars.
    """
    null = null[np.isfinite(null)]
    if null.size == 0:
        return np.nan
    n = null.size
    if tail == "greater":
        return (1.0 + np.sum(null >= obs)) / (n + 1.0)
    if tail == "less":
        return (1.0 + np.sum(null <= obs)) / (n + 1.0)
    center = null.mean()
    return (1.0 + np.sum(np.abs(null - center) >= abs(obs - center))) / (n + 1.0)

def _fdr_adjust_pairs(P: np.ndarray) -> np.ndarray:
    """BH-adjust the K*(K-1)/2 unique pair p-values, mirrored back to K x K."""
    K = P.shape[0]
    Q = np.full_like(P, np.nan)
    iu = np.triu_indices(K, k=1)
    pv = P[iu]
    valid = np.isfinite(pv)
    if not valid.any():
        return Q
    adj = np.full(pv.shape, np.nan)
    adj[valid] = stats.false_discovery_control(pv[valid], method="bh")
    Q[iu] = adj
    Q[iu[1], iu[0]] = adj
    return Q

def _p_stars(q: float) -> str:
    """
    Single significance tier. Graded tiers (**/***) aren't used because with a
    1/(n_perm+1) p-value floor, BH ties give a pair a smaller q the more OTHER
    pairs are also significant -- so tier would track the number of significant
    pairs, not this pair's separation.
    """
    return "*" if np.isfinite(q) and q < 0.05 else ""

def _rsm_to_distance(RSM: np.ndarray, kind: str = "angular") -> np.ndarray:
    """Correlation similarity -> distance for silhouette (metric='precomputed')."""
    R = 0.5 * (RSM + RSM.T)  # enforce exact symmetry
    if kind == "angular":
        D = np.sqrt(np.clip(2.0 * (1.0 - R), 0.0, None))
    else:  # "corr"
        D = np.clip(1.0 - R, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    return D

def _pairwise_silhouette(
    RSM: np.ndarray,
    block_sizes: list[int],
    kind: str = "angular",
    n_perm: int = 0,
    tail: str = "greater",
    rng=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    K x K silhouette computed two conditions at a time; NaN diagonal.

    If n_perm > 0, each pair also gets a null distribution built by shuffling the
    two conditions' trial labels (group sizes preserved) and recomputing the
    silhouette on the same distance matrix. Returns (S, P) where P holds the
    uncorrected empirical p-values; NaN P entries mean the pair wasn't tested.
    """
    K = len(block_sizes)
    S = np.full((K, K), np.nan)
    P = np.full((K, K), np.nan)
    if K < 2:
        logger.info(f"[sil-pair] {K} condition(s); pairwise silhouette needs >=2, skipping")
        return S, P

    if n_perm > 0:
        p_floor = 1.0 / (n_perm + 1.0)
        n_pairs = K * (K - 1) // 2
        if p_floor * n_pairs > 0.05:
            logger.warning(
                f"[sil-pair][warn] p floor {p_floor:.4f} x {n_pairs} pairs > 0.05; "
                f"no pair can reach q<0.05. Need n_perm >~ {int(n_pairs / 0.05)}."
            )

    rng = np.random.default_rng(rng)
    D = _rsm_to_distance(RSM, kind=kind)
    labels = np.repeat(np.arange(K), block_sizes)

    for i in range(K):
        for j in range(i + 1, K):
            sel = np.where((labels == i) | (labels == j))[0]
            Dij, lij = D[np.ix_(sel, sel)], labels[sel]
            ok = np.isfinite(Dij).all(axis=1)
            Dij, lij = Dij[np.ix_(ok, ok)], lij[ok]
            g = lij == j
            if g.sum() < 2 or (~g).sum() < 2:
                continue

            obs = _two_group_silhouette(Dij, g)
            if not np.isfinite(obs):
                continue
            S[i, j] = S[j, i] = obs

            if n_perm > 0:
                null = np.empty(n_perm)
                perm = g.copy()
                for p in range(n_perm):
                    rng.shuffle(perm)  # in-place, preserves group sizes
                    null[p] = _two_group_silhouette(Dij, perm)
                P[i, j] = P[j, i] = _null_pvalue(obs, null, tail)

    return S, P

def _pairwise_lda(
    blocks: list[Block],
    metric: str = "balanced_accuracy",
    n_splits: int = 5,
    n_repeats: int = 5,
    shrinkage: str | float | None = "auto",
    n_perm: int = 0,
    tail: str = "greater",
    rng=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    K x K cross-validated LDA separability, two conditions at a time; NaN diagonal.

    Answers "given one trial's evoked response, how reliably can you tell which
    of these two conditions it came from". Chance is 0.5 for balanced_accuracy
    and for auc, so 0.5 means the two conditions are indistinguishable and 1.0
    means perfectly separable.

    The score MUST be cross-validated here. Features are (channel, timebin)
    pairs, so a block is trials x (n_ch * n_t) -- hundreds of features against
    tens of trials. An unregularised LDA separates any two such conditions
    perfectly in-sample, so resubstitution accuracy is always 1.0 and says
    nothing. For the same reason the discriminant is fit with Ledoit-Wolf
    shrinkage (solver="lsqr"), since the within-class covariance is singular.

    Channels are selected exactly as in _build_rsm_pairwise: the union of the
    two blocks' masks, expanded across timebins.

    If n_perm > 0, each pair also gets a null built by shuffling the two
    conditions' trial labels and re-running the whole cross-validation, so the
    p-value accounts for the fitting as well as the scoring.

    Args:
        blocks: per-condition Blocks, already z-scored (X_z set)
        metric: "balanced_accuracy" (default) or "auc"
        n_splits: CV folds, capped at the smaller class's trial count
        n_repeats: independent fold shufflings to average over. With this few
            trials a single split is noisy -- across seeds the score moved by up
            to 0.3 on the weakest pairs -- so the score is the mean over repeats
        shrinkage: passed to LinearDiscriminantAnalysis; "auto" is Ledoit-Wolf
        n_perm: label-shuffle permutations per pair; 0 skips the test
        tail: "greater" (separability above chance) or "two-sided"
        rng: seed or Generator

    Returns:
        (ACC, P): K x K score matrix and uncorrected empirical p-values, both
            NaN on the diagonal and NaN where a pair could not be tested.
    """
    try:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    except ImportError as e:  # pragma: no cover
        raise ImportError("pairwise LDA needs scikit-learn; pip install scikit-learn") from e

    K = len(blocks)
    ACC = np.full((K, K), np.nan)
    P = np.full((K, K), np.nan)
    if K < 2:
        logger.info(f"[lda-pair] {K} condition(s); pairwise LDA needs >=2, skipping")
        return ACC, P

    scoring = {"balanced_accuracy": "balanced_accuracy", "auc": "roc_auc"}.get(metric)
    if scoring is None:
        raise ValueError(f"metric must be 'balanced_accuracy' or 'auc', got {metric!r}")

    if n_perm > 0:
        p_floor = 1.0 / (n_perm + 1.0)
        n_pairs = K * (K - 1) // 2
        if p_floor * n_pairs > 0.05:
            logger.warning(
                f"[lda-pair][warn] p floor {p_floor:.4f} x {n_pairs} pairs > 0.05; "
                f"no pair can reach q<0.05. Need n_perm >~ {int(n_pairs / 0.05)}."
            )
        # every permutation refits the whole CV, so cost is pairs x perms x splits x repeats
        logger.info(
            f"[lda-pair] permutation test: {n_pairs} pairs x {n_perm} perms x "
            f"{n_splits}x{n_repeats} fits; expect this to be slow"
        )

    rng = np.random.default_rng(rng)
    seed_seq = rng.integers(0, 2**31 - 1)  # one stable seed, folds vary per pair below

    for i in range(K):
        for j in range(i + 1, K):
            bi, bj = blocks[i], blocks[j]
            pair_mask = bi.move_mask | bj.move_mask
            if not pair_mask.any():
                pair_mask = np.ones(bi.n_ch, bool)
            pair_mask = np.repeat(pair_mask, bi.n_t)  # channel mask -> feature mask

            Xi, Xj = bi.X_z[:, pair_mask], bj.X_z[:, pair_mask]
            Xi = Xi[np.isfinite(Xi).all(axis=1)]
            Xj = Xj[np.isfinite(Xj).all(axis=1)]

            n_min = min(len(Xi), len(Xj))
            if n_min < 2:
                continue
            k_folds = int(min(n_splits, n_min))
            if k_folds < 2:
                continue

            X = np.vstack([Xi, Xj])
            y = np.r_[np.zeros(len(Xi), int), np.ones(len(Xj), int)]

            def _score(labels, fold_seed):
                clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage)
                cv = RepeatedStratifiedKFold(n_splits=k_folds, n_repeats=n_repeats,
                                             random_state=fold_seed)
                return float(np.mean(cross_val_score(clf, X, labels, cv=cv, scoring=scoring)))

            obs = _score(y, int(seed_seq))
            if not np.isfinite(obs):
                continue
            ACC[i, j] = ACC[j, i] = obs

            if n_perm > 0:
                null = np.empty(n_perm)
                perm = y.copy()
                for pi in range(n_perm):
                    rng.shuffle(perm)  # in-place, preserves class sizes
                    null[pi] = _score(perm, int(seed_seq))
                P[i, j] = P[j, i] = _null_pvalue(obs, null, tail)

    n_done = int(np.isfinite(ACC[np.triu_indices(K, 1)]).sum())
    logger.info(
        f"[lda-pair] {metric}: {n_done}/{K*(K-1)//2} pairs scored "
        f"({n_splits}-fold CV x{n_repeats} repeats, shrinkage={shrinkage})"
    )
    return ACC, P

def _within_condition_consistency(
    RSM: np.ndarray, block_sizes: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-condition mean within-block trial-to-trial correlation.
    Returns (mean_r [K], n_pairs [K]); NaN where a block has <2 usable trials.
    """
    offs = np.r_[0, np.cumsum(block_sizes)]
    K = len(block_sizes)
    mean_r = np.full(K, np.nan)
    n_pairs = np.zeros(K, dtype=int)
    for k in range(K):
        blk = RSM[offs[k]:offs[k + 1], offs[k]:offs[k + 1]]
        if blk.shape[0] < 2:
            continue
        vals = blk[np.triu_indices(blk.shape[0], k=1)]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        mean_r[k] = float(vals.mean())
        n_pairs[k] = vals.size
    return mean_r, n_pairs

def _mean_block_correlation(RSM: np.ndarray, block_sizes: list[int]) -> np.ndarray:
    """
    K x K mean trial-to-trial correlation, averaged within each RSM block.
    Off-diagonal: mean over all cross-condition trial pairs.
    Diagonal: within-condition mean, excluding self-correlations
    (same as _within_condition_consistency).
    """
    offs = np.r_[0, np.cumsum(block_sizes)]
    K = len(block_sizes)
    M = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(i + 1, K):
            vals = RSM[offs[i]:offs[i + 1], offs[j]:offs[j + 1]]
            vals = vals[np.isfinite(vals)]
            if vals.size:
                M[i, j] = M[j, i] = float(vals.mean())
    M[np.diag_indices(K)] = _within_condition_consistency(RSM, block_sizes)[0]
    return M

def _plot_pairwise_comparison(
    S: np.ndarray,
    block_labels: list[str],
    title: str,
    out_svg: Path | None,
    out_base: Path | None = None,
    vmax: float | None = None,
    vmin: float | None = None,
    annotate: bool = True,
    diag_values: np.ndarray | None = None,
    ax: plt.Axes | None = None,
    qvals: np.ndarray | None = None,
    footnote: str | None = None,
    block_labels_x: list[str] | None = None,
    cbar_label: str = "Pairwise silhouette",
    cell_in: float = 0.7,
    fontsize: float = 10,
    cmap: str = "RdBu_r",
):
    """
    Heatmap of any K x K pairwise condition-comparison matrix. Used for the
    silhouette scores, the cross-validated LDA separability and the mean
    block correlation, which is why it takes the value matrix rather than
    computing one. NaN cells (e.g. the undefined silhouette/LDA diagonal) are
    rendered as a distinct 'bad' color, not as zero.

    S: the K x K matrix of pairwise values; finite diagonal entries are colored
    and annotated like any other cell.

    vmin/vmax: color limits. Left unset they default symmetric about 0, which
    suits silhouette (0 = no separation sits mid-map). For a score whose chance
    level is not 0, pass them explicitly -- LDA passes vmin=0.5, vmax=1.0.

    diag_values: optional length-K values printed on the (uncolored) diagonal --
    e.g. within-condition mean correlation alongside silhouette. These are a
    DIFFERENT quantity from the off-diagonal values and are deliberately left
    off the color scale; say so via footnote.

    qvals: optional K x K BH-adjusted p-values; cells below 0.05 are starred.

    cell_in: inches per cell, so annotations fit regardless of K.
    fontsize: base font size; annotations, ticks and footnote scale from it.
    """
    K = len(block_labels)
    own_fig = ax is None
    if own_fig:
        side = max(3.0, cell_in * K)
        fig, ax = plt.subplots(figsize=(side + 1.5, side + 1.0))
    else:
        fig = ax.figure

    finite = np.isfinite(S)
    if vmax is None:
        vmax = float(np.max(np.abs(S[finite]))) if finite.any() else 1.0
        vmax = max(vmax, 1e-3)
    if vmin is None:
        vmin = -vmax

    cmap = plt.colormaps[cmap].copy()
    cmap.set_bad("0.85")  # undefined pairs and the diagonal

    im = ax.imshow(
        np.ma.masked_invalid(S), cmap=cmap, vmin=vmin, vmax=vmax,
        origin="upper", interpolation="nearest", aspect="equal",
    )

    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(block_labels_x or block_labels, rotation=45, ha="right",
                       rotation_mode="anchor", fontsize=fontsize)
    ax.set_yticklabels(block_labels, fontsize=fontsize)
    ax.set_xticks(np.arange(K + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(K + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=3)
    ax.set_title(title, fontsize=fontsize + 1)

    annot_fs = fontsize - 1
    if annotate:
        for i in range(K):
            for j in range(K):
                if not np.isfinite(S[i, j]):
                    continue
                txt = f"{S[i, j]:.2f}"
                if qvals is not None:
                    stars = _p_stars(qvals[i, j])
                    if stars:
                        txt += f"$^{{{stars}}}$"
                # Pick text color from the cell's rendered luminance
                r, g, b, _ = im.cmap(im.norm(S[i, j]))
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                color = "black" if lum > 0.5 else "white"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=annot_fs, color=color)

    if diag_values is not None:
        for k in range(min(K, len(diag_values))):
            if not np.isfinite(diag_values[k]):
                continue
            # diagonal is uncolored, so always dark text
            ax.text(k, k, f"{diag_values[k]:.2f}", ha="center", va="center",
                    fontsize=annot_fs, color="0.25", style="italic")

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cbar_label, fontsize=fontsize)
    cb.ax.tick_params(labelsize=fontsize - 1)

    if footnote:
        fig.text(0.98, 0.01, footnote, ha="right", va="bottom",
                 fontsize=fontsize - 2, color="0.35")
    if own_fig:
        fig.tight_layout()
        if out_svg is not None:
            fig.savefig(out_svg, dpi=300, bbox_inches="tight")
            out_svg_rel = os.path.relpath(out_svg, out_base) if out_base is not None else str(out_svg)
            plt.close(fig)
            return out_svg_rel
        plt.close(fig)
    return None

def run_time_domain_corr(
    source: str = "NPRW",
    target: str = "target_A",
    poststim_win_ms: tuple[float, float] = (-800, 600.0),
    channel_criterion: str | None | Iterable[str | None] = None,
    cond_label_extras: dict | None = None,
    vmin: float = -1.0,
    vmax: float = 1.0,
    skip_conds: Optional[Iterable[int]] = None,
    cond_order: Optional[Iterable] = None,
    move_alpha: float = 0.05,
    stim_alpha: float = 0.05,
    debug_masks: bool = False,
    peri_root: Path | str | None = None,
    out_base: Path | str | None = None,
    fig_dir: Path | str | None = None,
):
    """
    """
    cond_label_extras = cond_label_extras or {}
    skip_conds = set(skip_conds or [])

    peri_root = Path(peri_root)
    out_base = Path(out_base)

    if fig_dir is None:
        fig_dir = out_base / "figures" / "rsa_from_peristim"
    else:
        fig_dir = Path(fig_dir)

    target_fig_dir = _prepare_rsa_fig_dir(fig_dir, target)

    # normalize channel_criterion to a list of criteria to build/plot; a bare
    # string or None means "just one", anything else is treated as an iterable
    if channel_criterion is None or isinstance(channel_criterion, str):
        criteria = [channel_criterion]
    else:
        criteria = list(channel_criterion)
    needs_movement = any(c in ("movement", "union", "intersection") for c in criteria)
    needs_stim = any(c in ("stim", "union", "intersection") for c in criteria)

    logger.info(
        f"\n{'='*70}\n"
        f"[run] probe={source}  target={target}  "
        f"poststim={poststim_win_ms[0]}-{poststim_win_ms[1]}ms\n"
        f"{'='*70}"
    )

    # 1. Gather NPZ files: stim + control + at_rest given a target
    #   at_rest NPZs have no target subfolder
    stim_dir = peri_root / "stim_reaches" / target
    baseline_dir = peri_root / "control_reaches" / target
    at_rest_dir = peri_root / "at_rest"

    # List folders
    stim_files = sorted(stim_dir.glob("*.npz")) if stim_dir.exists() else []
    baseline_paths = sorted(baseline_dir.glob("*.npz")) if baseline_dir.exists() else []
    at_rest_files = sorted(at_rest_dir.glob("*.npz")) if at_rest_dir.exists() else []

    # Checks
    if not stim_files:
        raise SystemExit(f"[rsa] no PeriStim NPZs found in {stim_dir}")
    if baseline_paths:
        logger.info(f"[run] baseline: {[short_npz_name(p) for p in baseline_paths]}")
    else:
        logger.warning(f"[run][warn] no control_reaches NPZs found in {baseline_dir}")
    if at_rest_files:
        logger.info(f"[run] at_rest: {[short_npz_name(p) for p in at_rest_files]}")

    # Collect conditions -- done once regardless of how many criteria are requested
    blocks, skipped = _collect_condition_blocks(
        baseline_paths + stim_files + at_rest_files, source=source, poststim_win_ms=poststim_win_ms,
        skip_conds=skip_conds, min_trials=MIN_TRIALS_PER_COND,
    )
    _assert_uniform_bin_width(blocks)

    # Report skipped files
    parts = []
    if skipped.get("in_skip_conds"):
        parts.append("skip_conds=" + ",".join(map(str, sorted(skipped["in_skip_conds"]))))
    if skipped.get("too_few_trials"):
        parts.append(f"too_few_trials(<{MIN_TRIALS_PER_COND})=" + ",".join(map(str, sorted(skipped["too_few_trials"]))))
    if skipped.get("missing_or_empty"):
        parts.append("other_skips=" + str(len(skipped["missing_or_empty"])))
    if parts:
        logger.info("[run][skip] " + " | ".join(parts))

    if not blocks:
        raise SystemExit("[rsa] no conditions with enough trials")

    # baseline files actually retained after skip_conds/min_trials filtering -- masks
    # must be computed from these, not the raw glob result, or a skipped baseline
    # file would still silently contribute to the movement/stim null distribution
    baseline_paths_kept = [block.path for block in blocks if block.is_baseline]
    if len(baseline_paths_kept) != len(baseline_paths):
        dropped = sorted(set(short_npz_name(p) for p in baseline_paths) - set(short_npz_name(p) for p in baseline_paths_kept))
        logger.info(f"[run] baseline (after skip_conds): {[short_npz_name(p) for p in baseline_paths_kept]}  (dropped: {dropped})")

    # Channel masks: computed from the raw baseline NPZs and build flags for the blocks
    move_mask = None
    if needs_movement:
        move_mask = _compute_movement_mask(baseline_paths_kept, source, alpha=move_alpha)
        if debug_masks:
            _plot_movement_mask_debug(
                baseline_paths_kept,
                source,
                target,
                target_fig_dir=target_fig_dir,
                out_base=out_base,
                alpha=move_alpha,
            )

    ctrl_pool = None
    if needs_stim:
        ctrl_pool = _build_ctrl_pool(baseline_paths_kept, source)
        if ctrl_pool is None:
            logger.warning("[run][warn] no ctrl files for stim criterion; stim mask disabled")

    if ctrl_pool is not None:
        bl_rates, bl_rel_t = _load_rates(baseline_paths_kept[0], source)
        for block in blocks:
            if block.is_baseline:
                continue
            block.stim_mask = _compute_stim_mask(block.path, ctrl_pool, source, alpha=stim_alpha)

    # Reorder blocks to match given condition order
    if cond_order is not None:
        order_map = {c: i for i, c in enumerate(cond_order)}

        def _okey(block: Block):
            c = "Baseline" if block.is_baseline or block.cond is None else block.cond
            return order_map.get(c, len(order_map))

        blocks = sorted(blocks, key=_okey)

    # Crop all blocks to a common channel count
    ch_cts = [block.n_ch for block in blocks]
    t_cts = [block.n_t for block in blocks]
    if len(set(ch_cts)) > 1 or len(set(t_cts)) > 1:
        # Crop on the 3D view so channels stay aligned; a flat crop would mix
        # one block's channel c with another's channel c+1.
        min_ch, min_t = min(ch_cts), min(t_cts)
        logger.warning(
            f"[run][warn] feature shape mismatch channels={set(ch_cts)} timebins={set(t_cts)}"
            f" -> cropping all to {min_ch} x {min_t}"
            " (bin widths already checked, so timebin k is the same elapsed time"
            " into each file's own window)"
        )
        for block in blocks:
            n_trials = block.X.shape[0]
            W = block.X.reshape(n_trials, block.n_ch, block.n_t)
            block.X = W[:, :min_ch, :min_t].reshape(n_trials, min_ch * min_t)
            block.n_ch, block.n_t = min_ch, min_t
            if block.stim_mask is not None:
                block.stim_mask = block.stim_mask[:min_ch]
        if move_mask is not None:
            move_mask = move_mask[:min_ch]

    # z-score per channel then slice back into per-block chunks
    X_all = np.vstack([block.X for block in blocks])
    if Z_SCORE_FEATURES and X_all.size:
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.nanmean(X_all, axis=0, keepdims=True)
            sd = np.nanstd(X_all, axis=0, keepdims=True)
            X_all = (X_all - mu) / np.where(sd > 0, sd, 1.0)

    # drop any trials that are still NaNs post normalization (e.g. constant channels)
    valid_rows = np.isfinite(X_all).all(axis=1)
    if not valid_rows.all():
        logger.info(f"[run][note] dropping {int((~valid_rows).sum())} trials post-normalization")
        block_edge = 0
        
        # Remove NaN trials from each block and update block sizes
        for block in blocks:
            n = block.X.shape[0]
            keep = valid_rows[block_edge:block_edge + n]
            block.X = block.X[keep]
            block_edge += n
        X_all = X_all[valid_rows]
        blocks = [block for block in blocks if block.n_trials > 0]
        if not blocks:
            raise SystemExit("[rsa] all blocks empty after final filtering")
        
    # Redistribute
    block_edge = 0
    for block in blocks:
        n = block.X.shape[0]
        block.X_z = X_all[block_edge:block_edge + n, :]
        block_edge += n

    # labels and title pieces that don't depend on channel_criterion -- computed once
    target_disp = {"target_A": "Left reaches", "target_B": "Right reaches"}.get(target, target.replace("_", " "))

    def _label_for_block(block: Block, cond_label_extras: dict, axis: str = "y") -> str:
        if block.target == "at_rest":
            val = cond_label_extras.get("at_rest", "At rest")
        elif block.is_baseline:
            val = cond_label_extras.get("Baseline", "Baseline")
        else:
            val = cond_label_extras.get(block.cond, f"Cond {block.cond}")
        return _axis_label(val, axis)

    block_labels_t = [_label_for_block(b, cond_label_extras, "y") for b in blocks]
    block_labels_x = [_label_for_block(b, cond_label_extras, "x") for b in blocks]

    # Global union of channels that pass the stim criterion in *any* condition,
    # used as a single fixed channel set for the "stim" criterion (instead of
    # each block keeping its own per-condition stim_mask, which gave every
    # condition a different channel selection).
    stim_mask_union = None
    if any(c == "stim" for c in criteria):
        per_block_stim_masks = [b.stim_mask for b in blocks if b.stim_mask is not None]
        if per_block_stim_masks:
            stim_mask_union = np.zeros_like(per_block_stim_masks[0])
            for m in per_block_stim_masks:
                stim_mask_union |= m
            logger.info(
                f"[stim][union] {stim_mask_union.sum()}/{stim_mask_union.size} "
                f"channels passing stim criterion"
            )
        else:
            logger.info("[stim][union] no per-block stim masks available; falling back to all channels")

    if debug_masks and stim_mask_union is not None:
        stim_block = next(
            (b for b in blocks if not b.is_baseline and b.target != "at_rest"),
            None,
        )
        if stim_block is not None:
            _plot_stim_mask_debug(
                stim_block.path,
                stim_mask_union,
                source,
                target,
                target_fig_dir=target_fig_dir,
                out_base=out_base,
                baseline_rates=bl_rates,
                baseline_rel_t=bl_rel_t,
                alpha=stim_alpha,
            )
        
    # Build and plot one RSM per criterion
    for criterion in criteria:
        # Determine channel mask for each criterion
        for block in blocks:
            all_ch = np.ones(block.n_ch, bool)  # masks live at channel resolution
            
            if criterion == "movement":
                block.move_mask = move_mask if move_mask is not None else all_ch
            elif criterion == "stim":
                block.move_mask = stim_mask_union if stim_mask_union is not None else all_ch
            elif criterion == "union":
                move_mask_checked = move_mask if move_mask is not None else all_ch
                block.move_mask = (move_mask_checked | stim_mask_union) if stim_mask_union is not None else move_mask_checked
            elif criterion == "intersection":
                move_mask_checked = move_mask if move_mask is not None else all_ch
                block.move_mask = (move_mask_checked & stim_mask_union) if stim_mask_union is not None else move_mask_checked
            else:
                block.move_mask = all_ch
        
        # Blocks contain per condition data (condition x time_bin x channels) (Condition 1: blocks[1].X_z)
        # should have 63 time bins
        # Sliding window for 80 ms (4 time bins) with 20 ms (1 time bin) step
        # Plot condition x time bin x channels, after correlating sliding window with control condition (Control: blocks[0].X_z)
        
    return 1

# Do RSA
def run_rsa(
    source: str = "NPRW",
    target: str = "target_A",
    poststim_win_ms: tuple[float, float] = (0.0, 50.0),
    channel_criterion: str | None | Iterable[str | None] = None,
    cond_label_extras: dict | None = None,
    vmin: float = -1.0,
    vmax: float = 1.0,
    skip_conds: Optional[Iterable[int]] = None,
    cond_order: Optional[Iterable] = None,
    move_alpha: float = 0.05,
    stim_alpha: float = 0.05,
    sil_vmax: float | None = None,
    sil_vmin: float | None = None,
    sil_n_perm: int = 1000,
    sil_tail: str = "greater",
    sil_seed: int | None = 0,
    run_lda: bool = False,
    lda_metric: str = "balanced_accuracy",
    lda_n_perm: int = 0,
    lda_n_splits: int = 5,
    debug_masks: bool = False,
    peri_root: Path | str | None = None,
    out_base: Path | str | None = None,
    fig_dir: Path | str | None = None,
):
    """
    Build a trial x trial RDM/RSM for one reach target from peri-stim NPZs.

    source:
      - "NPRW" / "UA"

    target:
      - "target_A" / "target_B" -> which reach-target subfolder to pull NPZs from
        (under stim_reaches/ and control_reaches/). Call this once per target if
        you want both. at_rest NPZs (under PERI_ROOT/at_rest, no target subfolder)
        are always included regardless of target, labeled via
        cond_label_extras["at_rest"] (default "At rest").

    poststim_win_ms:
      - Window relative to stim OFFSET (stim onset + this file's own stim_dur),
        not stim onset. e.g. (0.0, 50.0) with a 100ms stim_dur pulls features
        from absolute rel_t in [100, 150] ms. stim_dur is read per-file from
        each NPZ's own metadata (median of nprw_meta['stim_dur']), so files
        with different stim durations get different absolute windows for the
        same poststim_win_ms. Falls back to stim_dur=0 (poststim_win_ms treated
        as already absolute) for files with no stim-duration metadata, e.g.
        baseline/at_rest NPZs.

    channel_criterion:
      - None (default)               -> use all channels.
      - "movement" | "stim" |
        "union" | "intersection"     -> restrict each block's channels using functional criteria
                                          computed from all control_reaches NPZs for this target.
                                          "movement": paired Wilcoxon signed-rank test per channel
                                          (baseline window vs response window, same trials).
                                          "stim": unpaired Mann-Whitney U test per channel (pooled
                                          control trials vs this condition's trials). Both are
                                          FDR-corrected (Benjamini-Hochberg) across channels; see
                                          move_alpha / stim_alpha and compute_movement_mask /
                                          compute_stim_mask for details.
      - an iterable of any of the above, e.g. ("movement", "stim", "union",
        "intersection", None) -> NPZs are loaded, feature-extracted, and z-scored
        only once; one RSM + figure is then built and saved per criterion in the
        iterable. The movement/stim masks themselves are also each computed only
        once and reused across every criterion that needs them (e.g. "union" and
        "intersection" both reuse the same movement mask and stim masks computed
        for "movement" and "stim").

    move_alpha / stim_alpha:
      - FDR-corrected significance threshold for the movement / stim channel
        tests, respectively. A channel passes if its Benjamini-Hochberg adjusted
        p-value is below this threshold.

    debug_masks:
      - If True and any requested criterion uses movement/stim, render the diagnostic
        heatmaps used to sanity-check the mask (does not affect the RSA output).
        Rendered once per mask type, not once per criterion.
    """
    cond_label_extras = cond_label_extras or {}
    skip_conds = set(skip_conds or [])

    if peri_root is None:
        raise ValueError("run_rsa requires peri_root. Pass PERI_ROOT from config_loading.")

    if out_base is None:
        raise ValueError("run_rsa requires out_base. Pass OUT_BASE from config_loading.")

    peri_root = Path(peri_root)
    out_base = Path(out_base)

    if fig_dir is None:
        fig_dir = out_base / "figures" / "rsa_from_peristim"
    else:
        fig_dir = Path(fig_dir)

    target_fig_dir = _prepare_rsa_fig_dir(fig_dir, target)

    # normalize channel_criterion to a list of criteria to build/plot; a bare
    # string or None means "just one", anything else is treated as an iterable
    if channel_criterion is None or isinstance(channel_criterion, str):
        criteria = [channel_criterion]
    else:
        criteria = list(channel_criterion)
    needs_movement = any(c in ("movement", "union", "intersection") for c in criteria)
    needs_stim = any(c in ("stim", "union", "intersection") for c in criteria)

    logger.info(
        f"\n{'='*70}\n"
        f"[run] probe={source}  target={target}  "
        f"poststim={poststim_win_ms[0]}-{poststim_win_ms[1]}ms\n"
        f"{'='*70}"
    )

    # 1. Gather NPZ files: stim + control + at_rest given a target
    #   at_rest NPZs have no target subfolder
    stim_dir = peri_root / "stim_reaches" / target
    baseline_dir = peri_root / "control_reaches" / target
    at_rest_dir = peri_root / "at_rest"

    # List folders
    stim_files = sorted(stim_dir.glob("*.npz")) if stim_dir.exists() else []
    baseline_paths = sorted(baseline_dir.glob("*.npz")) if baseline_dir.exists() else []
    at_rest_files = sorted(at_rest_dir.glob("*.npz")) if at_rest_dir.exists() else []

    # Checks
    if not stim_files:
        raise SystemExit(f"[rsa] no PeriStim NPZs found in {stim_dir}")
    if baseline_paths:
        logger.info(f"[run] baseline: {[short_npz_name(p) for p in baseline_paths]}")
    else:
        logger.warning(f"[run][warn] no control_reaches NPZs found in {baseline_dir}")
    if at_rest_files:
        logger.info(f"[run] at_rest: {[short_npz_name(p) for p in at_rest_files]}")

    # Collect conditions -- done once regardless of how many criteria are requested
    blocks, skipped = _collect_condition_blocks(
        baseline_paths + stim_files + at_rest_files, source=source, poststim_win_ms=poststim_win_ms,
        skip_conds=skip_conds, min_trials=MIN_TRIALS_PER_COND,
    )
    _assert_uniform_bin_width(blocks)

    # Report skipped files
    parts = []
    if skipped.get("in_skip_conds"):
        parts.append("skip_conds=" + ",".join(map(str, sorted(skipped["in_skip_conds"]))))
    if skipped.get("too_few_trials"):
        parts.append(f"too_few_trials(<{MIN_TRIALS_PER_COND})=" + ",".join(map(str, sorted(skipped["too_few_trials"]))))
    if skipped.get("missing_or_empty"):
        parts.append("other_skips=" + str(len(skipped["missing_or_empty"])))
    if parts:
        logger.info("[run][skip] " + " | ".join(parts))

    if not blocks:
        raise SystemExit("[rsa] no conditions with enough trials")

    # baseline files actually retained after skip_conds/min_trials filtering -- masks
    # must be computed from these, not the raw glob result, or a skipped baseline
    # file would still silently contribute to the movement/stim null distribution
    baseline_paths_kept = [block.path for block in blocks if block.is_baseline]
    if len(baseline_paths_kept) != len(baseline_paths):
        dropped = sorted(set(short_npz_name(p) for p in baseline_paths) - set(short_npz_name(p) for p in baseline_paths_kept))
        logger.info(f"[run] baseline (after skip_conds): {[short_npz_name(p) for p in baseline_paths_kept]}  (dropped: {dropped})")

    # Channel masks: computed from the raw baseline NPZs and build flags for the blocks
    move_mask = None
    if needs_movement:
        move_mask = _compute_movement_mask(baseline_paths_kept, source, alpha=move_alpha)
        if debug_masks:
            _plot_movement_mask_debug(
                baseline_paths_kept,
                source,
                target,
                target_fig_dir=target_fig_dir,
                out_base=out_base,
                alpha=move_alpha,
            )

    ctrl_pool = None
    if needs_stim:
        ctrl_pool = _build_ctrl_pool(baseline_paths_kept, source)
        if ctrl_pool is None:
            logger.warning("[run][warn] no ctrl files for stim criterion; stim mask disabled")

    if ctrl_pool is not None:
        bl_rates, bl_rel_t = _load_rates(baseline_paths_kept[0], source)
        for block in blocks:
            if block.is_baseline:
                continue
            block.stim_mask = _compute_stim_mask(block.path, ctrl_pool, source, alpha=stim_alpha)

    # Reorder blocks to match given condition order
    if cond_order is not None:
        order_map = {c: i for i, c in enumerate(cond_order)}

        def _okey(block: Block):
            c = "Baseline" if block.is_baseline or block.cond is None else block.cond
            return order_map.get(c, len(order_map))

        blocks = sorted(blocks, key=_okey)

    # Crop all blocks to a common channel count
    ch_cts = [block.n_ch for block in blocks]
    t_cts = [block.n_t for block in blocks]
    if len(set(ch_cts)) > 1 or len(set(t_cts)) > 1:
        # Crop on the 3D view so channels stay aligned; a flat crop would mix
        # one block's channel c with another's channel c+1.
        min_ch, min_t = min(ch_cts), min(t_cts)
        logger.warning(
            f"[run][warn] feature shape mismatch channels={set(ch_cts)} timebins={set(t_cts)}"
            f" -> cropping all to {min_ch} x {min_t}"
            " (bin widths already checked, so timebin k is the same elapsed time"
            " into each file's own window)"
        )
        for block in blocks:
            n_trials = block.X.shape[0]
            W = block.X.reshape(n_trials, block.n_ch, block.n_t)
            block.X = W[:, :min_ch, :min_t].reshape(n_trials, min_ch * min_t)
            block.n_ch, block.n_t = min_ch, min_t
            if block.stim_mask is not None:
                block.stim_mask = block.stim_mask[:min_ch]
        if move_mask is not None:
            move_mask = move_mask[:min_ch]

    # z-score per channel then slice back into per-block chunks
    X_all = np.vstack([block.X for block in blocks])
    if Z_SCORE_FEATURES and X_all.size:
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.nanmean(X_all, axis=0, keepdims=True)
            sd = np.nanstd(X_all, axis=0, keepdims=True)
            X_all = (X_all - mu) / np.where(sd > 0, sd, 1.0)

    # drop any trials that are still NaNs post normalization (e.g. constant channels)
    valid_rows = np.isfinite(X_all).all(axis=1)
    if not valid_rows.all():
        logger.info(f"[run][note] dropping {int((~valid_rows).sum())} trials post-normalization")
        block_edge = 0
        
        # Remove NaN trials from each block and update block sizes
        for block in blocks:
            n = block.X.shape[0]
            keep = valid_rows[block_edge:block_edge + n]
            block.X = block.X[keep]
            block_edge += n
        X_all = X_all[valid_rows]
        blocks = [block for block in blocks if block.n_trials > 0]
        if not blocks:
            raise SystemExit("[rsa] all blocks empty after final filtering")
        
    # Redistribute
    block_edge = 0
    for block in blocks:
        n = block.X.shape[0]
        block.X_z = X_all[block_edge:block_edge + n, :]
        block_edge += n

    # labels and title pieces that don't depend on channel_criterion -- computed once
    target_disp = {"target_A": "Left reaches", "target_B": "Right reaches"}.get(target, target.replace("_", " "))

    def _label_for_block(block: Block, cond_label_extras: dict, axis: str = "y") -> str:
        if block.target == "at_rest":
            val = cond_label_extras.get("at_rest", "At rest")
        elif block.is_baseline:
            val = cond_label_extras.get("Baseline", "Baseline")
        else:
            val = cond_label_extras.get(block.cond, f"Cond {block.cond}")
        return _axis_label(val, axis)

    block_labels_t = [_label_for_block(b, cond_label_extras, "y") for b in blocks]
    block_labels_x = [_label_for_block(b, cond_label_extras, "x") for b in blocks]

    # Global union of channels that pass the stim criterion in *any* condition,
    # used as a single fixed channel set for the "stim" criterion (instead of
    # each block keeping its own per-condition stim_mask, which gave every
    # condition a different channel selection).
    stim_mask_union = None
    if any(c == "stim" for c in criteria):
        per_block_stim_masks = [b.stim_mask for b in blocks if b.stim_mask is not None]
        if per_block_stim_masks:
            stim_mask_union = np.zeros_like(per_block_stim_masks[0])
            for m in per_block_stim_masks:
                stim_mask_union |= m
            logger.info(
                f"[stim][union] {stim_mask_union.sum()}/{stim_mask_union.size} "
                f"channels passing stim criterion"
            )
        else:
            logger.info("[stim][union] no per-block stim masks available; falling back to all channels")

    if debug_masks and stim_mask_union is not None:
        stim_block = next(
            (b for b in blocks if not b.is_baseline and b.target != "at_rest"),
            None,
        )
        if stim_block is not None:
            _plot_stim_mask_debug(
                stim_block.path,
                stim_mask_union,
                source,
                target,
                target_fig_dir=target_fig_dir,
                out_base=out_base,
                baseline_rates=bl_rates,
                baseline_rel_t=bl_rel_t,
                alpha=stim_alpha,
            )
        
    # Build and plot one RSM per criterion
    for criterion in criteria:
        # Determine channel mask for each criterion
        for block in blocks:
            all_ch = np.ones(block.n_ch, bool)  # masks live at channel resolution
            
            if criterion == "movement":
                block.move_mask = move_mask if move_mask is not None else all_ch
            elif criterion == "stim":
                block.move_mask = stim_mask_union if stim_mask_union is not None else all_ch
            elif criterion == "union":
                move_mask_checked = move_mask if move_mask is not None else all_ch
                block.move_mask = (move_mask_checked | stim_mask_union) if stim_mask_union is not None else move_mask_checked
            elif criterion == "intersection":
                move_mask_checked = move_mask if move_mask is not None else all_ch
                block.move_mask = (move_mask_checked & stim_mask_union) if stim_mask_union is not None else move_mask_checked
            else:
                block.move_mask = all_ch




        RSM, sizes_t = _build_rsm_pairwise(blocks)

        kept_ch = blocks[0].move_mask.sum() if blocks else 0

        title = (
            f"RSA\n{target_disp} ({source}, criterion={criterion or 'all-ch'}, {kept_ch} channels)\n"
            f"{int(poststim_win_ms[0])} to {int(poststim_win_ms[1])} ms post-stim\n"
            f"n={RSM.shape[0]}, {len(blocks)} conditions"
        )

        out_svg = (
            target_fig_dir / f"RSA_{source}_{criterion or 'all-ch'}_criterion_"
            f"poststim{int(poststim_win_ms[0])}-{int(poststim_win_ms[1])}.svg"
            if SAVE_SVG else None
        )

        out_svg_rel = _plot_rdm_with_block_ticks(
            RSM,
            sizes_t,
            block_labels_t,
            title,
            out_svg=out_svg,
            out_base=out_base,
            vmin=vmin,
            vmax=vmax,
            block_labels_x=block_labels_x,
        )
        M_corr = _mean_block_correlation(RSM, sizes_t)
        if np.isfinite(M_corr).any():
            corr_svg = (
                target_fig_dir / f"mean_corr_{source}_{criterion or 'all-ch'}_criterion_"
                f"poststim{int(poststim_win_ms[0])}-{int(poststim_win_ms[1])}.svg"
                if SAVE_SVG else None
            )
            corr_rel = _plot_pairwise_comparison(
                M_corr,
                block_labels_t,
                f"Mean correlation matrix\n{target_disp} ({source}, criterion={criterion or 'all-ch'}, {kept_ch} channels)\n"
                f"{int(poststim_win_ms[0])} to {int(poststim_win_ms[1])} ms post-stim",
                vmin=vmin,
                vmax=vmax,
                footnote="Mean trial-pair r per RSA block; diagonal excludes self-pairs",
                out_svg=corr_svg,
                out_base=out_base,
                block_labels_x=block_labels_x,
                cbar_label="Mean correlation (r)",
            )
            if corr_rel is not None:
                logger.info(f"[corr-pair]{'':<7} figure saved  {corr_rel}")

        S_pair, P_pair = _pairwise_silhouette(
            RSM, sizes_t, n_perm=sil_n_perm, tail=sil_tail, rng=sil_seed,
        )
        Q_pair = _fdr_adjust_pairs(P_pair) if sil_n_perm > 0 else None
        cons_r, cons_n = _within_condition_consistency(RSM, sizes_t)
        logger.info(
            f"[within] {criterion or 'all-ch'}: " +
            "  ".join(f"{lab}={r:+.3f}(n={n})"
                      for lab, r, n in zip(block_labels_t, cons_r, cons_n)
                      if np.isfinite(r))
        )
        if Q_pair is not None:
            iu = np.triu_indices(len(sizes_t), 1)
            q = Q_pair[iu]
            tested = np.isfinite(q)
            logger.info(
                f"[sil-pair] {int((q[tested] < 0.05).sum())}/{int(tested.sum())} pairs significant "
                f"(perm n={sil_n_perm}, tail={sil_tail}, BH q<0.05)"
            )
        sil_rel = None
        if np.isfinite(S_pair).any():
            sil_svg = (
                target_fig_dir / f"silhouette_{source}_{criterion or 'all-ch'}_criterion_"
                f"poststim{int(poststim_win_ms[0])}-{int(poststim_win_ms[1])}.svg"
                if SAVE_SVG else None
            )
            star_note = ("  * - q<0.05 vs shuffle null (BH-corrected)"
                if Q_pair is not None else "")
            sil_rel = _plot_pairwise_comparison(
                S_pair,
                block_labels_t,
                f"Silhouette score matrix\n{target_disp} ({source}, criterion={criterion or 'all-ch'}, {kept_ch} channels)\n"
                f"{int(poststim_win_ms[0])} to {int(poststim_win_ms[1])} ms post-stim",
                vmax=sil_vmax,
                vmin=sil_vmin,
                diag_values=cons_r,
                qvals=Q_pair,
                footnote=f"Diagonal = within-condition correlation{star_note}",
                out_svg=sil_svg,
                out_base=out_base,
                block_labels_x=block_labels_x,
            )
        if sil_rel is not None:
            logger.info(f"[sil-pair]{'':<8} figure saved  {sil_rel}")

        if run_lda:
            ACC_pair, P_lda = _pairwise_lda(
                blocks, metric=lda_metric, n_splits=lda_n_splits,
                n_perm=lda_n_perm, rng=sil_seed,
            )
            Q_lda = _fdr_adjust_pairs(P_lda) if lda_n_perm > 0 else None
            iu = np.triu_indices(len(blocks), 1)
            vals = ACC_pair[iu][np.isfinite(ACC_pair[iu])]
            if vals.size:
                logger.info(
                    f"[lda-pair] {criterion or 'all-ch'}: {lda_metric} "
                    f"median={np.median(vals):.3f} min={vals.min():.3f} max={vals.max():.3f} "
                    f"(chance 0.5)"
                )
                lda_svg = (
                    target_fig_dir / f"LDA_{source}_{criterion or 'all-ch'}_criterion_"
                    f"poststim{int(poststim_win_ms[0])}-{int(poststim_win_ms[1])}.svg"
                    if SAVE_SVG else None
                )
                lda_star = ("  * - q<0.05 vs shuffle null (BH-corrected)"
                            if Q_lda is not None else "")
                lda_rel = _plot_pairwise_comparison(
                    ACC_pair,
                    block_labels_t,
                    f"Pairwise LDA separability\n{target_disp} ({source}, criterion={criterion or 'all-ch'}, {kept_ch} channels)\n"
                    f"{int(poststim_win_ms[0])} to {int(poststim_win_ms[1])} ms post-stim",
                    vmin=0.5, vmax=1.0,          # 0.5 = chance for both metrics
                    qvals=Q_lda,
                    footnote=f"CV accuracy, chance = 0.5{lda_star}",
                    out_svg=lda_svg,
                    out_base=out_base,
                    block_labels_x=block_labels_x,
                    cbar_label="Accuracy" if lda_metric ==     "balanced_accuracy" else "AUC",
                    cmap="Reds"
                )
                if lda_rel is not None:
                    logger.info(f"[lda-pair]{'':<8} figure saved  {lda_rel}")

            
        crit_label = criterion or "all-ch"
        tag = f"[rsa-{crit_label}]"
        if out_svg_rel is not None:
            logger.info(
                f"{tag:<18} figure saved  "
                f"n={sum(block.n_trials for block in blocks):<4} "
                f"channels={kept_ch:<4} "
                f"{out_svg_rel}"
            )
        else:
            logger.info(f"{tag:<18} figure not generated")