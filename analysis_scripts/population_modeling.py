"""
population_modeling.py
======================

Focused multi-region neural population & dynamical modeling for reaching (`IntA` + `Cortical UA`):
  1. Kalman Filter decoder (state-space [Position, Speed, Acceleration], 5-fold trial CV per condition
     with inner-CV parameter tuning over neural lead lag and noise covariances Q/R, plus held-out traces
     for Control, intermediate/8p, and high/40p stimulation conditions).
  2. Baseline-Aligned Demixed PCA (dPCA) per region (20 ms smoothing, [-800, -650] ms pre-reach baseline):
     Separates Condition-Independent Reach Timing (shared temporal envelope across all conditions),
     Stimulation-Evoked Condition Perturbation (deviation from mean reach after [-800, -650] ms baseline
     alignment), and Target (A vs B) tuning across the top 10 global dPCs, with 3D latent trajectories
     and per-latent variance explained.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers '3d' projection)


def _clean_ax(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _score_matrix(Y_true: np.ndarray, Y_pred: np.ndarray) -> Tuple[float, float]:
    """Return (R^2, Pearson r) over finite matched entries."""
    fin = np.isfinite(Y_true) & np.isfinite(Y_pred)
    if np.sum(fin) < 5:
        return np.nan, np.nan
    yt = Y_true[fin]
    yp = Y_pred[fin]
    if np.std(yt) <= 1e-10:
        return np.nan, np.nan
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    ss_res = float(np.sum((yt - yp) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    pr = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-10 else 0.0
    return float(r2), float(pr)


def _cond_palette(ordered_brs: List[int], cond_meta: Dict[int, Dict[str, Any]]) -> Dict[int, str]:
    """Assign dark charcoal to Control and colorblind-safe Okabe-Ito colors to Stim conditions."""
    palette = ["#0072B2", "#E69F00", "#56B4E9", "#CC79A7", "#D55E00", "#009E73"]
    stim_brs = [b for b in ordered_brs if not cond_meta[b].get("is_control", False)]
    if len(stim_brs) > len(palette):
        cm = plt.get_cmap("viridis")
        stim_cols = [
            matplotlib.colors.to_hex(cm(0.10 + 0.75 * (i / max(len(stim_brs) - 1, 1))))
            for i in range(len(stim_brs))
        ]
    else:
        stim_cols = palette[:len(stim_brs)]
    out: Dict[int, str] = {}
    si_i = 0
    for b in ordered_brs:
        if cond_meta[b].get("is_control", False):
            out[b] = "#1a1a1a"
        else:
            out[b] = stim_cols[si_i]
            si_i += 1
    return out


# =============================================================================
# 1. KALMAN FILTER DECODER (NEURAL LEAD + Q/R TUNING)
# =============================================================================
def _shift_neural_lead(X: np.ndarray, lead_bins: int) -> np.ndarray:
    """
    Shift neural firing earlier relative to kinematics by `lead_bins` samples
    so neural activity at t - tau predicts behavior at t (causal motor lead).
    """
    if lead_bins <= 0:
        return X
    out = np.empty_like(X)
    out[:, :lead_bins, :] = X[:, :1, :]
    out[:, lead_bins:, :] = X[:, :-lead_bins, :]
    return out


def _fit_kalman_fold(
    X_tr: np.ndarray,   # (N_tr, T, D_units)
    S_tr: np.ndarray,   # (N_tr, T, 3) -> [pos, spd, acc]
    lead_bins: int = 2,
    reg_shrink: float = 0.50,
    q_scale: float = 1.5,
    r_scale: float = 0.65,
) -> Optional[Dict[str, Any]]:
    """
    Fit state-space Kalman Filter (A, Q, H, R, mu0, P0) strictly inside training trials.

    Parameters controlling trace amplitude & responsiveness:
      - `lead_bins`: causal neural lead before movement (typically 40-80 ms -> 2-4 bins).
      - `r_scale`: observation noise multiplier (< 1 increases Kalman gain K to track fast peaks).
      - `q_scale`: process noise multiplier (> 1 allows sharper kinematic state transitions).
      - `reg_shrink`: diagonal shrinkage on high-dimensional neural noise covariance R.
    """
    n_tr, n_t, d_u = X_tr.shape
    k_s = S_tr.shape[2]
    if n_tr < 3 or n_t < 4 or d_u == 0:
        return None

    X_lead = _shift_neural_lead(X_tr, lead_bins)

    S_flat = S_tr.reshape(-1, k_s)
    fin_s = np.all(np.isfinite(S_flat), axis=1)
    if np.sum(fin_s) < 10:
        return None
    mu_s = np.mean(S_flat[fin_s], axis=0)
    sig_s = np.std(S_flat[fin_s], axis=0)
    sig_s = np.where(sig_s < 1e-6, 1.0, sig_s)
    S_z = np.nan_to_num((S_tr - mu_s) / sig_s, nan=0.0)

    X_flat = X_lead.reshape(-1, d_u)
    mu_x = np.mean(X_flat, axis=0)
    sig_x = np.std(X_flat, axis=0)
    sig_x = np.where(sig_x < 1e-6, 1.0, sig_x)
    X_z = np.nan_to_num((X_lead - mu_x) / sig_x, nan=0.0)

    s0 = S_z[:, 0, :]
    mu0 = np.mean(s0, axis=0)
    P0 = np.cov(s0.T) if n_tr > 2 else np.eye(k_s)
    if np.ndim(P0) < 2:
        P0 = np.array([[float(P0)]])
    P0 = P0 + 1e-3 * np.eye(k_s)

    St = S_z[:, :-1, :].reshape(-1, k_s)
    St1 = S_z[:, 1:, :].reshape(-1, k_s)
    A = np.linalg.solve(St.T @ St + 1e-2 * np.eye(k_s), St.T @ St1).T
    res_w = St1 - (St @ A.T)
    Q = q_scale * ((res_w.T @ res_w) / max(len(res_w) - 1, 1) + 1e-3 * np.eye(k_s))

    S_all = S_z.reshape(-1, k_s)
    Z_all = X_z.reshape(-1, d_u)
    H = np.linalg.solve(S_all.T @ S_all + 5e-2 * np.eye(k_s), S_all.T @ Z_all).T
    res_q = Z_all - (S_all @ H.T)
    R_emp = (res_q.T @ res_q) / max(len(res_q) - 1, 1)
    R_reg = (1.0 - reg_shrink) * R_emp + reg_shrink * np.diag(np.diag(R_emp))
    R = r_scale * R_reg + 1e-2 * np.eye(d_u)

    return {
        "lead_bins": int(lead_bins),
        "mu_s": mu_s, "sig_s": sig_s,
        "mu_x": mu_x, "sig_x": sig_x,
        "mu0": mu0, "P0": P0,
        "A": A, "Q": Q, "H": H, "R": R,
    }


def _run_kalman_forward(model: Dict[str, Any], X_te: np.ndarray) -> np.ndarray:
    """Run forward Kalman recursion on held-out trials and return unstandardized predictions."""
    X_lead = _shift_neural_lead(X_te, int(model.get("lead_bins", 0)))
    n_te, n_t, _ = X_lead.shape
    A, Q, H, R = model["A"], model["Q"], model["H"], model["R"]
    k_s = A.shape[0]
    I_s = np.eye(k_s)

    Z_te = np.nan_to_num((X_lead - model["mu_x"]) / model["sig_x"], nan=0.0)
    S_hat = np.zeros((n_te, n_t, k_s), dtype=float)
    Ht = H.T

    for tr in range(n_te):
        x_est = model["mu0"].copy()
        P_est = model["P0"].copy()
        for t in range(n_t):
            if t == 0:
                x_pred, P_pred = x_est, P_est
            else:
                x_pred = A @ x_est
                P_pred = A @ P_est @ A.T + Q
            S_innov = H @ P_pred @ Ht + R
            K = np.linalg.solve(S_innov, H @ P_pred).T
            x_est = x_pred + K @ (Z_te[tr, t] - H @ x_pred)
            P_est = (I_s - K @ H) @ P_pred
            S_hat[tr, t] = x_est

    return S_hat * model["sig_s"] + model["mu_s"]


def _select_inner_kf_params(
    X_tr: np.ndarray,
    S_tr: np.ndarray,
    seed: int = 42,
) -> Tuple[int, float, float]:
    """Select (lead_bins, q_scale, r_scale) strictly on training trials via fast 3-fold inner CV."""
    n_tr = X_tr.shape[0]
    if n_tr < 6:
        return 2, 1.5, 0.65

    rng = np.random.default_rng(seed)
    in_folds = np.array_split(rng.permutation(n_tr), min(3, n_tr))
    best_score = -np.inf
    best_params = (2, 1.5, 0.65)

    for lead_b in (0, 2, 4):           # 0 ms, 40 ms, 80 ms neural lead
        for r_sc, q_sc in ((0.45, 1.8), (0.75, 1.2), (1.10, 1.0)):
            fold_scores: List[float] = []
            for te_i in in_folds:
                tr_m = np.ones(n_tr, dtype=bool)
                tr_m[te_i] = False
                mod = _fit_kalman_fold(
                    X_tr[tr_m], S_tr[tr_m],
                    lead_bins=lead_b, reg_shrink=0.50, q_scale=q_sc, r_scale=r_sc,
                )
                if mod is None:
                    continue
                s_hat = _run_kalman_forward(mod, X_tr[te_i])
                r2s = [_score_matrix(S_tr[te_i, :, j], s_hat[:, :, j])[0] for j in range(S_tr.shape[2])]
                fin_r2s = [v for v in r2s if np.isfinite(v)]
                if fin_r2s:
                    fold_scores.append(float(np.mean(fin_r2s)))
            if fold_scores and float(np.mean(fold_scores)) > best_score:
                best_score = float(np.mean(fold_scores))
                best_params = (lead_b, q_sc, r_sc)
    return best_params


def _cv_kalman_condition(
    X_cond: np.ndarray,
    Y_pos: np.ndarray,
    Y_spd: np.ndarray,
    Y_acc: np.ndarray,
    n_folds: int = 5,
    dt_ms: float = 20.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate 5-fold whole-trial CV Kalman Filter on [Position, Speed, Acceleration]."""
    S_cond = np.stack([Y_pos, Y_spd, Y_acc], axis=2)
    n_tr = X_cond.shape[0]
    k = min(n_folds, n_tr)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n_tr), k)

    S_pred = np.full_like(S_cond, np.nan, dtype=float)
    fold_r2s: Dict[str, List[float]] = {"position": [], "speed": [], "acceleration": []}
    names = ["position", "speed", "acceleration"]
    chosen_params: List[Tuple[int, float, float]] = []

    for fi, te_idx in enumerate(folds):
        tr_mask = np.ones(n_tr, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = np.flatnonzero(tr_mask)
        lead_b, q_sc, r_sc = _select_inner_kf_params(X_cond[tr_idx], S_cond[tr_idx], seed=seed + fi)
        chosen_params.append((lead_b, q_sc, r_sc))
        mod = _fit_kalman_fold(
            X_cond[tr_idx], S_cond[tr_idx],
            lead_bins=lead_b, reg_shrink=0.50, q_scale=q_sc, r_scale=r_sc,
        )
        if mod is None:
            continue
        s_te_hat = _run_kalman_forward(mod, X_cond[te_idx])
        S_pred[te_idx] = s_te_hat
        for j, kn in enumerate(names):
            r2_f, _ = _score_matrix(S_cond[te_idx, :, j], s_te_hat[:, :, j])
            if np.isfinite(r2_f):
                fold_r2s[kn].append(r2_f)

    mean_lead_ms = float(np.mean([p[0] * dt_ms for p in chosen_params])) if chosen_params else 0.0
    mean_r_sc = float(np.mean([p[2] for p in chosen_params])) if chosen_params else 0.65
    mean_q_sc = float(np.mean([p[1] for p in chosen_params])) if chosen_params else 1.50

    out: Dict[str, Any] = {
        "S_pred": S_pred,
        "n_trials": n_tr,
        "n_units": X_cond.shape[2],
        "lead_ms": mean_lead_ms,
        "r_scale": mean_r_sc,
        "q_scale": mean_q_sc,
    }
    for j, kn in enumerate(names):
        r2, pr = _score_matrix(S_cond[:, :, j], S_pred[:, :, j])
        f_list = fold_r2s[kn]
        sem = float(np.std(f_list, ddof=1) / np.sqrt(len(f_list))) if len(f_list) > 1 else 0.0
        out[kn] = {"r2": r2, "pearson_r": pr, "fold_sem": sem}
    return out


def _select_kalman_trace_conditions(
    ordered_brs: List[int],
    cond_meta: Dict[int, Dict[str, Any]],
) -> List[int]:
    """
    Pick up to 3 representative conditions for held-out trace comparison:
      1) Control baseline (first control condition)
      2) 8-pulse stim condition (or median non-control condition if 8p label absent)
      3) 40-pulse stim condition (or highest/last non-control condition if 40p label absent)
    """
    if not ordered_brs:
        return []

    ctrl = [b for b in ordered_brs if cond_meta[b].get("is_control", False)]
    stims = [b for b in ordered_brs if b not in ctrl]

    def _has_pulse_count(br_i: int, p_count: int) -> bool:
        lbl = f"{cond_meta[br_i].get('cond_label', '')} {cond_meta[br_i].get('cond_tag', '')}".lower()
        return bool(re.search(rf"(?<!\d){p_count}\s*p(?:ulses?)?\b", lbl))

    selected: List[int] = []
    if ctrl:
        selected.append(ctrl[0])
    elif ordered_brs:
        selected.append(ordered_brs[0])

    p8 = [b for b in stims if _has_pulse_count(b, 8)]
    if p8 and p8[0] not in selected:
        selected.append(p8[0])
    elif len(stims) >= 2:
        mid = stims[len(stims) // 2]
        if mid not in selected:
            selected.append(mid)

    p40 = [b for b in stims if _has_pulse_count(b, 40)]
    if p40 and p40[0] not in selected:
        selected.append(p40[0])
    elif stims and stims[-1] not in selected:
        selected.append(stims[-1])

    return selected


# =============================================================================
# 2. BASELINE-ALIGNED DEMIXED PCA (Kobak et al. 2016) + 3D GEOMETRY
# =============================================================================
def _fit_dpca_region(
    datasets: Sequence[Any],
    t_bins: np.ndarray,
    smooth_fn: Callable[[Any, np.ndarray, float], np.ndarray],
    n_comp_per_marg: int = 6,
    n_top_global: int = 10,
    reg_frac: float = 1e-3,
    baseline_win_ms: Tuple[float, float] = (-800.0, -650.0),
    sigma_ms: float = 20.0,
    min_peak_fr_hz: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """
    Build condition x target x time PSTH tensor for one region (20 ms Gaussian smoothing),
    baseline-align each condition on canonical pre-reach rest activity ([-800, -650] ms),
    and decompose into:
      - Condition-Independent Reach Timing (`time`): shared neural dynamics common to all reaches
      - Stimulation / Condition Evoked (`condition`): how stimulation perturbs population activity
        away from that shared reach trajectory
      - Target (`target`): directional Left (A) vs Right (B) separation
    Extracts up to `n_comp_per_marg` components per marginal and ranks the top `n_top_global`
    dPCs (e.g., dPC 1 .. dPC 10) globally by variance explained.
    """
    if len(datasets) < 2:
        return None

    all_uids = sorted({int(u) for ds in datasets for u in ds.unit_ids})
    if len(all_uids) < 2:
        return None

    ordered_ds = sorted(
        datasets,
        key=lambda d: (0 if (d.condition_type == "control_reach" or "control" in d.condition_label.lower()) else 1, d.br_indices[0] if d.br_indices else 0),
    )
    n_c = len(ordered_ds)
    n_t = len(t_bins)
    dt_step = float(np.median(np.diff(t_bins))) if n_t > 1 else 20.0
    t_full_start = min(float(baseline_win_ms[0]), float(t_bins[0]))
    t_full_end = max(float(baseline_win_ms[1]), float(t_bins[-1]))
    t_full = np.arange(t_full_start, t_full_end + 0.5 * dt_step, dt_step)
    base_mask = (t_full >= baseline_win_ms[0] - 1e-6) & (t_full <= baseline_win_ms[1] + 1e-6)
    eval_mask = (t_full >= t_bins[0] - 1e-6) & (t_full <= t_bins[-1] + 1e-6)
    if np.sum(eval_mask) != n_t:
        eval_idx = [int(np.argmin(np.abs(t_full - tb))) for tb in t_bins]
    else:
        eval_idx = np.flatnonzero(eval_mask)

    has_A = all(np.any(ds.target_labels == "A") for ds in ordered_ds)
    has_B = all(np.any(ds.target_labels == "B") for ds in ordered_ds)
    target_vals = ["A", "B"] if (has_A and has_B) else ["ALL"]
    n_s = len(target_vals)

    psth_full = np.zeros((len(all_uids), n_c, n_s, len(t_full)), dtype=float)
    for c_i, ds in enumerate(ordered_ds):
        for s_i, tgt in enumerate(target_vals):
            tr_idx = np.arange(ds.n_trials) if tgt == "ALL" else np.flatnonzero(ds.target_labels == tgt)
            if len(tr_idx) == 0:
                continue
            for u_i, uid in enumerate(all_uids):
                sp_list = ds.unit_spikes.get(uid, [])
                tr_rates = [smooth_fn(sp_list[tr], t_full, sigma_ms) for tr in tr_idx if tr < len(sp_list)]
                if tr_rates:
                    psth_full[u_i, c_i, s_i, :] = np.mean(tr_rates, axis=0)

    psth_eval = psth_full[:, :, :, eval_idx]
    psth_base = psth_full[:, :, :, base_mask] if np.any(base_mask) else psth_eval[:, :, :, :max(1, n_t // 4)]

    # Keep active units matching plot_units_reaching (peak FR >= 2.0 Hz); fallback to non-constant units
    peak_u = np.max(psth_eval.reshape(len(all_uids), -1), axis=1)
    keep = peak_u >= min_peak_fr_hz
    if np.sum(keep) < 2:
        keep = np.ptp(psth_eval.reshape(len(all_uids), -1), axis=1) > 1e-6
    if np.sum(keep) < 2:
        return None
    X_full = psth_eval[keep]
    X_base_raw = psth_base[keep]
    n_u = X_full.shape[0]

    # Soft-normalize across total modulation, then subtract each condition's [-800, -650] ms rest baseline
    scale_u = np.std(X_full.reshape(n_u, -1), axis=1)[:, None, None, None] + 2.0
    X_scaled = X_full / scale_u
    X_base_scaled = X_base_raw / scale_u
    cond_base = np.mean(X_base_scaled, axis=(2, 3), keepdims=True)
    X_aligned = X_scaled - cond_base
    X_norm = X_aligned - np.mean(X_aligned, axis=(1, 2, 3), keepdims=True)

    # Exact ANOVA marginalization
    M_t = np.mean(X_norm, axis=(1, 2), keepdims=True)
    X_t = np.broadcast_to(M_t, X_norm.shape).copy()
    rem = X_norm - X_t
    M_c = np.mean(rem, axis=2, keepdims=True)
    X_cond = np.broadcast_to(M_c, X_norm.shape).copy()

    if n_s > 1:
        M_s = np.mean(rem, axis=1, keepdims=True)
        X_tgt = np.broadcast_to(M_s, X_norm.shape).copy()
        X_inter = X_norm - X_t - X_cond - X_tgt
        margs = [
            ("time", "Reach Timing (Cond-Indep)", X_t),
            ("condition", "Stim Evoked (vs Mean Reach)", X_cond + 0.5 * X_inter),
            ("target", "Target (A vs B)", X_tgt + 0.5 * X_inter),
        ]
    else:
        margs = [
            ("time", "Reach Timing (Cond-Indep)", X_t),
            ("condition", "Stim Evoked (vs Mean Reach)", X_cond),
        ]

    X_mat = X_norm.reshape(n_u, -1)
    total_var = float(np.sum(X_mat ** 2))
    if total_var <= 1e-12:
        return None

    Cxx = X_mat @ X_mat.T
    lam = reg_frac * float(np.trace(Cxx)) / max(n_u, 1)
    Cxx_reg_inv = np.linalg.inv(Cxx + lam * np.eye(n_u))

    components: Dict[str, Dict[str, Any]] = {}
    var_pct_by_marg: Dict[str, float] = {}
    all_candidates: List[Dict[str, Any]] = []

    def _marginal_split_3d(z_3d: np.ndarray) -> Tuple[float, float, float]:
        """Exact ANOVA energy fraction of a 1D latent trajectory across (time, condition, target)."""
        zt = np.mean(z_3d, axis=(0, 1), keepdims=True)
        rem_z = z_3d - zt
        zc = np.mean(rem_z, axis=1, keepdims=True)
        e_t = float(np.sum(np.broadcast_to(zt, z_3d.shape) ** 2))
        e_c = float(np.sum(np.broadcast_to(zc, z_3d.shape) ** 2))
        if n_s > 1:
            zs = np.mean(rem_z, axis=0, keepdims=True)
            zi = z_3d - zt - zc - zs
            e_c += 0.5 * float(np.sum(zi ** 2))
            e_s = float(np.sum(np.broadcast_to(zs, z_3d.shape) ** 2)) + 0.5 * float(np.sum(zi ** 2))
        else:
            e_s = 0.0
        tot_z = max(e_t + e_c + e_s, 1e-12)
        return e_t / tot_z, e_c / tot_z, e_s / tot_z

    for m_key, m_lbl, X_phi in margs:
        X_phi_mat = X_phi.reshape(n_u, -1)
        var_pct_by_marg[m_key] = float(np.sum(X_phi_mat ** 2) / total_var * 100.0)
        B_phi = (X_phi_mat @ X_mat.T) @ Cxx_reg_inv
        U, _, _ = np.linalg.svd(B_phi @ X_mat, full_matrices=False)
        k_m = min(n_comp_per_marg, U.shape[1])
        F_phi = U[:, :k_m]
        D_phi = F_phi.T @ B_phi
        Z_phi = (D_phi @ X_mat).reshape(k_m, n_c, n_s, n_t)

        comp_var: List[float] = []
        for i in range(k_m):
            f_i = F_phi[:, i : i + 1]
            z_i = Z_phi[i].reshape(1, -1)
            recon_var = float(np.sum((f_i @ z_i) ** 2))
            v_pct = float(recon_var / total_var * 100.0)
            comp_var.append(v_pct)
            if v_pct >= 0.05:
                ft, fc, fs = _marginal_split_3d(Z_phi[i])
                all_candidates.append({
                    "marg_key": m_key,
                    "marg_label": m_lbl,
                    "marg_rank": i + 1,
                    "Z": Z_phi[i],
                    "f_vec": f_i[:, 0],
                    "z_flat": z_i[0],
                    "var_pct": v_pct,
                    "split_time_pct": v_pct * ft,
                    "split_cond_pct": v_pct * fc,
                    "split_tgt_pct": v_pct * fs,
                })

        components[m_key] = {
            "label": m_lbl,
            "Z": Z_phi,
            "comp_var_pct": comp_var,
        }

    # Global top-K ranking (dPC 1 .. dPC N) and true cumulative reconstruction variance
    all_candidates.sort(key=lambda c: c["var_pct"], reverse=True)
    ranked_dpcs = all_candidates[: max(1, int(n_top_global))]
    cum_var_pct: List[float] = []
    if ranked_dpcs:
        Z_stack = []
        for rank_i, cand in enumerate(ranked_dpcs, start=1):
            cand["global_rank"] = rank_i
            Z_stack.append(cand["z_flat"])
            Z_sub = np.vstack(Z_stack)
            # Least-squares optimal encoder for the first `rank_i` latents on X_mat
            F_ls, _, _, _ = np.linalg.lstsq(Z_sub.T, X_mat.T, rcond=None)
            X_rec = F_ls.T @ Z_sub
            ss_res = float(np.sum((X_mat - X_rec) ** 2))
            cum_var_pct.append(max(0.0, min(100.0, (1.0 - ss_res / total_var) * 100.0)))

    return {
        "datasets": ordered_ds,
        "target_vals": target_vals,
        "components": components,
        "ranked_dpcs": ranked_dpcs,
        "cum_var_pct": cum_var_pct,
        "marginal_var_pct": var_pct_by_marg,
        "n_units_used": int(n_u),
    }


# =============================================================================
# UNIFIED ORCHESTRATION & PLOTTING ENTRY POINT
# =============================================================================
def run_population_modeling(
    inta_datasets: Sequence[Any],
    ua_datasets_by_array: Dict[str, Sequence[Any]],
    out_dirs: Sequence[Path],
    extract_tensors_fn: Callable[..., Tuple[List[Any], Dict[Any, Dict[str, Any]]]],
    smooth_fn: Callable[[Any, np.ndarray, float], np.ndarray],
    cond_tag: str = "all",
    session_label: str = "",
    run_kalman: bool = True,
    run_dpca: bool = True,
) -> List[Path]:
    """
    Run Kalman Filter decoding (when `run_kalman=True`) and Baseline-Aligned Demixed PCA
    (when `run_dpca=True`).
    """
    if not out_dirs or (not run_kalman and not run_dpca):
        return []
    dt_ms = 20.0
    t_bins = np.arange(-300.0, 451.0, dt_ms)
    primary_dir = Path(out_dirs[0])
    primary_dir.mkdir(parents=True, exist_ok=True)
    generated_files: List[Path] = []
    sess_txt = f" | {session_label}" if session_label else ""

    has_inta = len(inta_datasets) > 0
    ua_names = [k for k, v in ua_datasets_by_array.items() if len(v) > 0]
    has_ua = len(ua_names) > 0
    if not has_inta and not has_ua:
        return []

    ordered_brs: List[int] = []
    cond_groups: Dict[int, List[Any]] = {}
    cond_meta: Dict[int, Dict[str, Any]] = {}
    region_defs: List[Tuple[str, str, Callable[[Any], np.ndarray], str]] = []
    base_map: Dict[Any, Dict[str, Any]] = {}

    if run_kalman:
        cort_keys: List[Any] = []
        cort_map: Dict[Any, Dict[str, Any]] = {}
        if has_ua:
            first_keys, first_map = extract_tensors_fn(ua_datasets_by_array[ua_names[0]], t_bins)
            common_ua = list(first_keys)
            extra_maps = [first_map]
            for an in ua_names[1:]:
                _, ma = extract_tensors_fn(ua_datasets_by_array[an], t_bins)
                common_ua = [k for k in common_ua if k in ma]
                extra_maps.append(ma)
            for k in common_ua:
                rc = dict(first_map[k])
                rc["X"] = np.hstack([ma[k]["X"] for ma in extra_maps])
                cort_keys.append(k)
                cort_map[k] = rc

        inta_keys, inta_map = extract_tensors_fn(inta_datasets, t_bins) if has_inta else ([], {})

        if cort_map and inta_map:
            active_keys = [k for k in inta_keys if k in cort_map]
            base_map = inta_map
            cort_lbl = f"Cortical ({'+'.join(ua_names)})"
            region_defs = [
                ("Cortical", cort_lbl, lambda k: cort_map[k]["X"], "#0072B2"),
                ("IntA", "IntA", lambda k: inta_map[k]["X"], "#D55E00"),
                ("Combined", "Combined", lambda k: np.concatenate([cort_map[k]["X"], inta_map[k]["X"]], axis=1), "#009E73"),
            ]
        elif cort_map:
            active_keys = list(cort_keys)
            base_map = cort_map
            cort_lbl = f"Cortical ({'+'.join(ua_names)})"
            region_defs = [("Cortical", cort_lbl, lambda k: cort_map[k]["X"], "#0072B2")]
        elif inta_map:
            active_keys = list(inta_keys)
            base_map = inta_map
            region_defs = [("IntA", "IntA", lambda k: inta_map[k]["X"], "#D55E00")]
        else:
            active_keys = []

        for k in active_keys:
            mk = base_map[k]
            cbr = int(mk["cond_br"])
            cond_groups.setdefault(cbr, []).append(k)
            if cbr not in cond_meta:
                cond_meta[cbr] = {
                    "cond_br": cbr,
                    "cond_tag": mk["cond_tag"],
                    "cond_label": mk["cond_label"],
                    "is_control": bool(mk["is_control"]),
                }

        valid_brs = [b for b in sorted(cond_groups.keys()) if len(cond_groups[b]) >= 5]
        if not valid_brs and active_keys:
            print("[Population Modeling] No condition has >= 5 matched trials; skipping Kalman decoding.")
        ctrl_brs = [b for b in valid_brs if cond_meta[b]["is_control"]]
        ordered_brs = ctrl_brs + [b for b in valid_brs if b not in ctrl_brs]
    else:
        print("\n[Population Modeling] Skipping Kalman Filter (--kalman False).")

    # -------------------------------------------------------------------------
    # A. KALMAN FILTER DECODER (TUNED NEURAL LEAD + CONTROL / 8p / 40p TRACES)
    # -------------------------------------------------------------------------
    if run_kalman and ordered_brs:
        print(f"\n[Population Modeling] 1. Running 5-fold CV Kalman Filter (inner-tuned lead/Q/R) across {len(ordered_brs)} condition(s)...")
        kf_results: Dict[Tuple[int, str], Dict[str, Any]] = {}
        kf_rows: List[Dict[str, Any]] = []
        Y_obs_by_cond: Dict[int, Dict[str, np.ndarray]] = {}

        for b in ordered_brs:
            ks = cond_groups[b]
            Y_p = np.stack([base_map[k]["position"] for k in ks], axis=0)
            Y_s = np.stack([base_map[k]["speed"] for k in ks], axis=0)
            Y_a = np.stack([base_map[k]["acceleration"] for k in ks], axis=0)
            Y_obs_by_cond[b] = {"position": Y_p, "speed": Y_s, "acceleration": Y_a}
            for m_name, _, x_fn, _ in region_defs:
                X_m = np.stack([x_fn(k) for k in ks], axis=0)
                kf_results[(b, m_name)] = _cv_kalman_condition(X_m, Y_p, Y_s, Y_a, n_folds=5, dt_ms=dt_ms, seed=42)

            for tn in ("position", "speed", "acceleration"):
                for m_name, _, _, _ in region_defs:
                    res_k = kf_results[(b, m_name)]
                    kf_rows.append({
                        "condition_br": b,
                        "condition_tag": cond_meta[b]["cond_tag"],
                        "model": m_name,
                        "target": tn,
                        "kf_cv_r2": res_k[tn]["r2"],
                        "kf_fold_sem": res_k[tn]["fold_sem"],
                        "kf_pearson_r": res_k[tn]["pearson_r"],
                        "lead_ms": res_k["lead_ms"],
                        "r_scale": res_k["r_scale"],
                        "q_scale": res_k["q_scale"],
                        "n_trials": res_k["n_trials"],
                        "n_units": res_k["n_units"],
                    })

            top_res = kf_results.get((b, "Combined"), kf_results[(b, region_defs[0][0])])
            print(
                f"  [Kalman | {cond_meta[b]['cond_tag']:6s}] Top R²: "
                f"Pos={top_res['position']['r2']:+.3f} | Spd={top_res['speed']['r2']:+.3f} | "
                f"Acc={top_res['acceleration']['r2']:+.3f} "
                f"(avg lead={top_res['lead_ms']:.0f}ms, r_scale={top_res['r_scale']:.2f})"
            )

        kin_cols = [("position", "Position [0–1]"), ("speed", "3D Speed (cm/s)"), ("acceleration", "Acceleration (cm/s²)")]
        trace_brs = _select_kalman_trace_conditions(ordered_brs, cond_meta)
        n_rows_kf = 1 + len(trace_brs)
        fig_kf, axes_kf = plt.subplots(n_rows_kf, 3, figsize=(16.5, 3.6 * n_rows_kf + 0.8), squeeze=False)
        xs_c = np.arange(len(ordered_brs), dtype=float)
        n_m = len(region_defs)
        bw = 0.72 / max(n_m, 1)

        for ci, (tk, tlbl) in enumerate(kin_cols):
            # Row 0: Kalman CV R^2 bars across all conditions
            ax_b = axes_kf[0, ci]
            vals = []
            for mi, (m_name, m_disp, _, m_col) in enumerate(region_defs):
                off = (mi - 0.5 * (n_m - 1)) * bw
                r2s = [kf_results[(b, m_name)][tk]["r2"] for b in ordered_brs]
                sems = [kf_results[(b, m_name)][tk]["fold_sem"] for b in ordered_brs]
                vals.extend([v for v in r2s if np.isfinite(v)])
                ax_b.bar(xs_c + off, r2s, yerr=sems, capsize=3, width=bw * 0.92, color=m_col, alpha=0.88, edgecolor="#222222", lw=0.7, label=m_disp if ci == 0 else None)
            ax_b.axhline(0.0, color="#444444", lw=1.0, ls="--")
            ax_b.set_ylim(min(-0.15, min(vals + [0.0]) - 0.10), min(1.08, max([0.45] + vals) * 1.22))
            ax_b.set_xticks(xs_c)
            ax_b.set_xticklabels([cond_meta[b]["cond_tag"] for b in ordered_brs], rotation=20 if len(ordered_brs) > 4 else 0, fontsize=8.5, fontweight="bold")
            if ci == 0:
                ax_b.set_ylabel("5-Fold Kalman CV R²", fontsize=10.0, fontweight="bold")
                ax_b.legend(loc="upper right", frameon=False, fontsize=8.5)
            ax_b.set_title(f"{tlbl} | Kalman CV R²", fontsize=11.0, fontweight="bold", pad=8)
            _clean_ax(ax_b)

            # Rows 1..k: Held-out predicted vs observed traces for Control, 8p, and 40p
            for ri, tb_br in enumerate(trace_brs, start=1):
                ax_t = axes_kf[ri, ci]
                tb_tag = cond_meta[tb_br]["cond_tag"]
                tb_lbl = cond_meta[tb_br]["cond_label"]
                tb_short = tb_lbl if len(tb_lbl) <= 28 else tb_lbl[:25] + "..."
                Y_obs = Y_obs_by_cond[tb_br][tk]
                m_obs = np.nanmean(Y_obs, axis=0)
                s_obs = np.nanstd(Y_obs, axis=0) / np.sqrt(max(Y_obs.shape[0], 1))
                ax_t.plot(t_bins, m_obs, color="#1a1a1a", lw=2.5, label="Observed (Mean ± SEM)" if (ci == 0 and ri == 1) else None, zorder=4)
                ax_t.fill_between(t_bins, m_obs - s_obs, m_obs + s_obs, color="#1a1a1a", alpha=0.14, lw=0)
                for m_name, _, _, m_col in region_defs:
                    s_hat = kf_results[(tb_br, m_name)]["S_pred"][:, :, ci]
                    m_pr = np.nanmean(s_hat, axis=0)
                    r2_disp = kf_results[(tb_br, m_name)][tk]["r2"]
                    ax_t.plot(
                        t_bins, m_pr, color=m_col, lw=2.0,
                        ls="--" if m_name == "Combined" else "-",
                        label=f"Kalman {m_name} (R²={r2_disp:.2f})" if ci == 0 else None,
                        zorder=5 if m_name == "Combined" else 3,
                    )
                ax_t.axvline(0.0, color="#c0392b", ls="--", lw=1.2, alpha=0.7)
                ax_t.set_xlim(t_bins[0], t_bins[-1])
                if ri == n_rows_kf - 1:
                    ax_t.set_xlabel("Time rel. t = 0 (ms)", fontsize=9.5, fontweight="bold")
                if ci == 0:
                    ax_t.set_ylabel(tlbl, fontsize=9.5, fontweight="bold")
                    ax_t.legend(loc="upper left", frameon=False, fontsize=7.5)
                ax_t.set_title(f"{tb_tag} ({tb_short})", fontsize=10.0, fontweight="bold", pad=6)
                _clean_ax(ax_t)

        fig_kf.suptitle(f"State-Space Kalman Filter Decoding & Held-Out Traces [{cond_tag}]{sess_txt}", fontsize=12.5, fontweight="bold", y=0.988)
        fig_kf.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
        kf_png = primary_dir / f"figure_kalman_decoding_{cond_tag}.png"
        kf_csv = primary_dir / f"kalman_decoding_summary_{cond_tag}.csv"
        fig_kf.savefig(kf_png, dpi=300, bbox_inches="tight")
        plt.close(fig_kf)
        pd.DataFrame(kf_rows).to_csv(kf_csv, index=False)
        generated_files.extend([kf_png, kf_csv])
        print(f"  [saved] Kalman Decoding -> {kf_png.name}")

    # -------------------------------------------------------------------------
    # B. BASELINE-ALIGNED DEMIXED PCA (TOP 10 dPCs, 3D STATE TRAJECTORY, VAR/LATENT)
    # -------------------------------------------------------------------------
    dpca_targets: List[Tuple[str, Sequence[Any]]] = []
    if run_dpca:
        if has_inta and len(inta_datasets) >= 2:
            dpca_targets.append(("IntA", inta_datasets))
        for an in ua_names:
            if len(ua_datasets_by_array[an]) >= 2:
                dpca_targets.append((an, ua_datasets_by_array[an]))
    else:
        print("\n[Population Modeling] Skipping dPCA (--dPCA False).")

    for reg_name, ds_seq in dpca_targets:
        dp = _fit_dpca_region(ds_seq, t_bins=t_bins, smooth_fn=smooth_fn, n_comp_per_marg=6, n_top_global=10)
        if dp is None:
            continue
        ranked_dpcs = dp["ranked_dpcs"]
        cum_var = dp["cum_var_pct"]
        print(f"\n[Population Modeling] 2. Baseline-Aligned dPCA ({reg_name}, {dp['n_units_used']} units): marginal var = { {k: round(v, 1) for k, v in dp['marginal_var_pct'].items()} } | top {len(ranked_dpcs)} dPCs cum = {cum_var[-1]:.1f}%")

        ds_ord = dp["datasets"]
        tgts_ord = dp["target_vals"]
        local_meta = {
            (d.br_indices[0] if d.br_indices else idx): {
                "is_control": (d.condition_type == "control_reach" or "control" in d.condition_label.lower()),
                "cond_tag": d.get_br_condition_tag(),
            }
            for idx, d in enumerate(ds_ord)
        }
        local_brs = list(local_meta.keys())
        lcols = _cond_palette(local_brs, local_meta)

        fam_colors = {"time": "#0072B2", "condition": "#D55E00", "target": "#CC79A7"}
        fam_short = {"time": "Cond-Indep", "condition": "Stim Evoked", "target": "Target"}

        n_top = len(ranked_dpcs)
        n_cols_top = 5
        n_rows_top = 2 if n_top > 5 else 1
        fig_h = 13.6 if n_rows_top == 2 else 9.6
        fig_d = plt.figure(figsize=(21.0, fig_h))
        gs_top = fig_d.add_gridspec(n_rows_top, n_cols_top, top=0.90, bottom=0.42 if n_rows_top == 2 else 0.52, hspace=0.40, wspace=0.25)
        gs_bot = fig_d.add_gridspec(1, 2, top=0.33 if n_rows_top == 2 else 0.41, bottom=0.06, wspace=0.28)

        # Top rows: Up to dPC 1 .. dPC 10 ranked by variance explained
        for slot_i in range(n_rows_top * n_cols_top):
            r_i = slot_i // n_cols_top
            c_i = slot_i % n_cols_top
            ax = fig_d.add_subplot(gs_top[r_i, c_i])
            if slot_i >= n_top:
                ax.set_visible(False)
                continue
            cand = ranked_dpcs[slot_i]
            Z = cand["Z"]
            mk = cand["marg_key"]
            for ci, d_c in enumerate(ds_ord):
                br_k = d_c.br_indices[0] if d_c.br_indices else ci
                col_c = lcols[br_k]
                lw_c = 2.3 if local_meta[br_k]["is_control"] else 1.6
                for si, _ in enumerate(tgts_ord):
                    ax.plot(
                        t_bins, Z[ci, si],
                        color=col_c, lw=lw_c,
                        ls="-" if si == 0 else "--",
                        alpha=0.92,
                        label=local_meta[br_k]["cond_tag"] if (slot_i == 0 and si == 0) else None,
                    )
            ax.axvline(0.0, color="#c0392b", ls="--", lw=1.1, alpha=0.7)
            ax.set_xlim(t_bins[0], t_bins[-1])
            if r_i == n_rows_top - 1:
                ax.set_xlabel("Time rel. t = 0 (ms)", fontsize=8.8, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel("Latent (a.u.)", fontsize=8.8, fontweight="bold")
            title_col = fam_colors.get(mk, "#1a1a1a")
            ax.set_title(
                f"dPC {cand['global_rank']} [{fam_short.get(mk, mk)} #{cand['marg_rank']}] ({cand['var_pct']:.1f}%)",
                fontsize=9.6, fontweight="bold", color=title_col, pad=6,
            )
            _clean_ax(ax)
            if slot_i == 0:
                ax.legend(loc="best", frameon=False, fontsize=7.5, ncol=2 if len(ds_ord) > 4 else 1)

        # Bottom Left: 3D Latent State Trajectory (Time dPC1, Time dPC2, Stim Evoked dPC1)
        ax_3d = fig_d.add_subplot(gs_bot[0, 0], projection="3d")
        if "time" in dp["components"] and "condition" in dp["components"]:
            Zt1 = dp["components"]["time"]["Z"][0].mean(axis=1)
            Zcond1 = dp["components"]["condition"]["Z"][0].mean(axis=1)
            if dp["components"]["time"]["Z"].shape[0] > 1:
                Zt2 = dp["components"]["time"]["Z"][1].mean(axis=1)
                y_lbl_3d = "Time dPC2"
            else:
                Zt2 = dp["components"]["condition"]["Z"][1].mean(axis=1) if dp["components"]["condition"]["Z"].shape[0] > 1 else np.zeros_like(Zt1)
                y_lbl_3d = "Stim Evoked dPC2"
            t0_idx = int(np.argmin(np.abs(t_bins - 0.0)))
            for ci, d_c in enumerate(ds_ord):
                br_k = d_c.br_indices[0] if d_c.br_indices else ci
                col_c = lcols[br_k]
                lw_c = 2.5 if local_meta[br_k]["is_control"] else 1.8
                ax_3d.plot(Zt1[ci], Zt2[ci], Zcond1[ci], color=col_c, lw=lw_c, alpha=0.92, label=local_meta[br_k]["cond_tag"])
                ax_3d.scatter([Zt1[ci, t0_idx]], [Zt2[ci, t0_idx]], [Zcond1[ci, t0_idx]], color=col_c, s=42, edgecolor="white", linewidth=0.7, zorder=6)
                ax_3d.scatter([Zt1[ci, -1]], [Zt2[ci, -1]], [Zcond1[ci, -1]], color=col_c, marker="^", s=34, alpha=0.9, zorder=5)
            ax_3d.set_xlabel("Time dPC1", fontsize=8.5, fontweight="bold", labelpad=5)
            ax_3d.set_ylabel(y_lbl_3d, fontsize=8.5, fontweight="bold", labelpad=5)
            ax_3d.set_zlabel("Stim Evoked dPC1", fontsize=8.5, fontweight="bold", labelpad=5)
            ax_3d.view_init(elev=22, azim=-55)
            ax_3d.set_title("3D Latent State Trajectory\n(dot = t=0, triangle = end)", fontsize=10.2, fontweight="bold", pad=8)

        # Bottom Right: Stacked Variance Explained by Latent (dPC 1 .. dPC 10) + Cumulative %
        ax_v = fig_d.add_subplot(gs_bot[0, 1])
        xs_d = np.arange(n_top, dtype=float)
        v_t = np.array([c["split_time_pct"] for c in ranked_dpcs], dtype=float)
        v_c = np.array([c["split_cond_pct"] for c in ranked_dpcs], dtype=float)
        v_s = np.array([c["split_tgt_pct"] for c in ranked_dpcs], dtype=float)
        ax_v.bar(xs_d, v_t, width=0.62, color=fam_colors["time"], edgecolor="#222222", lw=0.6, label="Cond-Indep (Time)")
        ax_v.bar(xs_d, v_c, bottom=v_t, width=0.62, color=fam_colors["condition"], edgecolor="#222222", lw=0.6, label="Stim Evoked")
        if np.any(v_s > 0):
            ax_v.bar(xs_d, v_s, bottom=v_t + v_c, width=0.62, color=fam_colors["target"], edgecolor="#222222", lw=0.6, label="Target (A/B)")
        for xi, c_item in enumerate(ranked_dpcs):
            ax_v.text(xi, c_item["var_pct"] + 0.5, f"{c_item['var_pct']:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax_v.set_xticks(xs_d)
        ax_v.set_xticklabels([f"dPC{i + 1}" for i in range(n_top)], fontsize=8.2, fontweight="bold")
        ax_v.set_ylim(0.0, max(25.0, float(np.max(v_t + v_c + v_s)) * 1.25))
        ax_v.set_ylabel("Single-Latent Var. Explained (%)", fontsize=9.2, fontweight="bold")
        _clean_ax(ax_v)

        ax_vcum = ax_v.twinx()
        ax_vcum.plot(xs_d, cum_var, color="#1a1a1a", lw=2.0, marker="o", ms=4.5, label="Cumulative Var (%)")
        ax_vcum.set_ylim(0.0, 105.0)
        ax_vcum.set_ylabel("Cumulative Variance (%)", fontsize=9.2, fontweight="bold")
        ax_vcum.spines["top"].set_visible(False)

        h1, l1 = ax_v.get_legend_handles_labels()
        h2, l2 = ax_vcum.get_legend_handles_labels()
        ax_v.legend(h1 + h2, l1 + l2, loc="center right", frameon=False, fontsize=7.6)

        marg_tot_txt = " | ".join(
            f"{fam_short.get(k, k)}={dp['marginal_var_pct'][k]:.0f}%"
            for k in dp["components"].keys()
        )
        ax_v.set_title(f"{reg_name} Variance by Latent (Top {n_top}, {dp['n_units_used']}u)\n[{marg_tot_txt}]", fontsize=10.0, fontweight="bold", pad=8)

        tgt_note = " | Solid = Target A, Dashed = Target B" if len(tgts_ord) > 1 else ""
        fig_d.suptitle(
            f"{reg_name} Baseline-Aligned Demixed PCA (dPCA, Top {n_top} Latents) [{cond_tag}]{sess_txt}{tgt_note}",
            fontsize=13.0,
            fontweight="bold",
            y=0.975,
        )
        dpca_png = primary_dir / f"figure_{reg_name}_dpca_{cond_tag}.png"
        fig_d.savefig(dpca_png, dpi=300, bbox_inches="tight")
        plt.close(fig_d)
        generated_files.append(dpca_png)
        print(f"  [saved] dPCA ({reg_name}) -> {dpca_png.name}")

    for extra_d in out_dirs[1:]:
        try:
            Path(extra_d).mkdir(parents=True, exist_ok=True)
            for gf in generated_files:
                shutil.copy2(gf, Path(extra_d) / gf.name)
        except Exception:
            pass

    return generated_files
