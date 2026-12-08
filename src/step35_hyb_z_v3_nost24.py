"""Step 35 (Pillar 1): Z-Normalized Boosted Hybrid V3 with Per-Store-Trend Stage-1 (`P35_HYB_Z_V3_NO_ST24`, ZERO `st24`!).

Synthesizes the `-14 bps` Step 34 Boosted Hybrid breakthrough (`P34_HYB_V2_NO_ST24`) with the Z-Normalized space
(`+0.10..+0.12` on 35D Hilbert from `sub34 = 0.36531`) & upgraded Per-Store-Trend Stage-1:
  1. Stage 1 (`_fit_per_store_stage1`): Continuous IRLS Huber-Ridge (`alpha=200`, ZERO cutoff jump!) adding
     Per-Store Linear Trends (`t_yr * store_oh`) + 2017 Trend Knot (`max(t_yr + 1, 0)`) + Type-AB Weekend interaction
     so every store (Store 52, high-growth 2017 stores, Sierra Hypermarkets) extrapolates its own true trajectory!
  2. Stage 2: Z-Normalized Stationary Residual Space `Z = (Y - Y_s1) / sd_s` (clean `sd_s` on ETL-Clean V2, clamped
     to `[0.35, 3.0]`) + Live Sierra/Costa Regional Hierarchy (`S9_HIER`) + Cross-Store Future Promo Wave + `tx_cal_delta`
     (100% ZERO `st24`!).
  3. 3 Superior Second-Order / Symmetric Engines: `xgb_h (delta=1.80)`, `cat_h (delta=1.80)`, `xgb_soft (delta=3.20)`.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5
from .step3_direct_v5 import fit_tx_calendar_delta
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day
from .step31_boosted_hybrid_rec import _stage1_design_matrix
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _precompute_cross_promo
from .step34_hyb_v2_nost24 import _make_hyb_v2_features
from .step34_pf_dir4b_nost24 import _rolling_promo_means

KEYS_HYB_Z = ("xgb_h", "cat_h", "xgb_soft")


def _stage1_v3_design_matrix(
    panel: SimpleNamespace,
    s_idx: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
    cutoff: int,
    n_f: int,
) -> np.ndarray:
    """Upgraded Stage-1 design matrix: base Stage-1 + Per-Store Trend Slopes + 2017 Trend Knot + Type-AB Weekend."""
    base = _stage1_design_matrix(panel, s_idx, local_idx, d, cutoff, n_f)
    k = s_idx[local_idx]
    t_yr = (d.astype(np.float32) - float(cutoff)) / 365.25
    t_knot17 = np.maximum(t_yr + 1.0, 0.0).astype(np.float32)
    st_oh = np.eye(n_f, dtype=np.float32)[local_idx]
    st_trend = st_oh * t_yr[:, None]
    is_ab = np.isin(panel.type_codes[k], [0, 1]).astype(np.float32)
    is_wknd = (panel.dow_arr[d] >= 5).astype(np.float32)
    return np.hstack([
        base,
        st_trend,
        np.column_stack([
            t_knot17,
            t_knot17 * panel.is_sierra[k],
            t_knot17 * is_ab,
            is_ab * is_wknd,
        ]),
    ]).astype(np.float32)


def fit_per_store_stage1(
    panel: SimpleNamespace,
    Y_fam: np.ndarray,
    s_idx: np.ndarray,
    cutoff: int,
    d_lo: int,
) -> np.ndarray:
    """100% continuous Per-Store-Trend parametric Stage-1 surface — ZERO cutoff jump!"""
    n_f = len(s_idx)
    n_t = cutoff + HORIZON + 1
    loc_all = np.arange(n_f, dtype=np.int32)

    ds = np.arange(d_lo, cutoff + 1, 1, dtype=np.int32)
    ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
    l_g = np.tile(loc_all, len(ds))
    d_g = np.repeat(ds, n_f)
    yv = Y_fam[l_g, d_g]
    ok = np.isfinite(yv)
    if ok.sum() < 80:
        with np.errstate(all="ignore"):
            mu = np.nanmean(Y_fam[:, : cutoff + 1], axis=1)
        mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32)
        return np.broadcast_to(mu[:, None], (n_f, n_t)).copy()

    l_tr, d_tr, y_tr = l_g[ok], d_g[ok], yv[ok].astype(np.float32)
    X_tr = _stage1_v3_design_matrix(panel, s_idx, l_tr, d_tr, cutoff, n_f)
    w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

    w = w_tr.copy()
    mdl = Ridge(alpha=350.0, fit_intercept=True).fit(X_tr, y_tr, sample_weight=w)
    res = np.abs(y_tr - mdl.predict(X_tr))
    w = w_tr * np.where(res <= 1.15, 1.0, 1.15 / np.maximum(res, 1e-6))
    mdl = Ridge(alpha=350.0, fit_intercept=True).fit(X_tr, y_tr, sample_weight=w)

    all_d = np.arange(n_t, dtype=np.int32)
    X_all = _stage1_v3_design_matrix(panel, s_idx, np.tile(loc_all, n_t), np.repeat(all_d, n_f), cutoff, n_f)
    return np.maximum(mdl.predict(X_all).reshape(n_t, n_f).T, 0.0).astype(np.float32)


def compute_clean_sd(p_clean: SimpleNamespace, cutoff: int) -> np.ndarray:
    """Strictly causal series-level residual scale `sd_s` on ETL-Cleaned Panel V2 (clamped [0.35, 3.0])."""
    with np.errstate(all="ignore"):
        sd730 = np.nanstd(p_clean.y[:, max(0, cutoff - 729) : cutoff + 1], axis=1)
        sdall = np.nanstd(p_clean.y[:, : cutoff + 1], axis=1)
    sd = np.where(np.isfinite(sd730) & (sd730 > 0.05), sd730, np.where(np.isfinite(sdall) & (sdall > 0.05), sdall, 0.70))
    return np.clip(sd, 0.35, 3.0).astype(np.float32)


def train_predict_step35_hyb_z_v3_nost24(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    p_clean = apply_etl_clean_v2(panel, cutoff)
    tx_cal = fit_tx_calendar_delta(p_clean, cutoff, smoke=smoke)
    end_h = cutoff + HORIZON
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)
    pr_ma7, pr_ma28 = _rolling_promo_means(pr_mat)
    sd_all = compute_clean_sd(p_clean, cutoff)

    n_s = panel.n_series
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_HYB_Z}

    d_lo = 485 if cutoff >= 900 else 200
    stride = 3 if smoke else 1
    n_xgb = 55 if smoke else 240
    n_cat = 60 if smoke else 320
    n_soft = 55 if smoke else 260
    lr_g = 0.08 if smoke else 0.044
    lr_c = 0.09 if smoke else 0.052

    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        ns_f = never_sold[s_idx]
        cl_f = panel.cluster_codes[s_idx]
        sierra_f = panel.is_sierra[s_idx].astype(np.int32)
        sd_f = sd_all[s_idx]

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan
        Y_s1 = fit_per_store_stage1(p_clean, Y_fam, s_idx, cutoff, d_lo)

        Z_base = ((Y_fam - Y_s1) / sd_f[:, None]).astype(np.float32)
        Z_base[:, cutoff + 1 :] = np.nan
        fam_r_b, reg_r_b, cl_r_b = compute_family_hierarchy(Z_base, cl_f, sierra_f, cutoff)

        ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        zv = Z_base[l_g, d_g]
        valid = np.isfinite(zv)

        if valid.sum() < 80 or float(np.std(zv[valid])) < 1e-6:
            fb = np.maximum(Y_s1[:, cutoff + 1 :], 0.0)
            fb[ns_f] = 0.0
            for k in KEYS_HYB_Z:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        z_tr = zv[valid].astype(np.float32)
        Xb = _make_hyb_v2_features(
            p_clean, aux, tx_cal, Z_base, Y_s1, fam_r_b, reg_r_b, cl_r_b,
            pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, l_tr, d_tr, f_i, end_h
        )
        X_tr = np.hstack([Xb, sd_f[l_tr, None]]).astype(np.float32)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        seed = 3500 + f_i
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=1.80, n_estimators=n_xgb, learning_rate=lr_g,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "cat_h": CatBoostRegressor(
                loss_function="Huber:delta=1.80", iterations=n_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 100, verbose=False,
            ),
            "xgb_soft": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=3.20, n_estimators=n_soft, learning_rate=lr_g,
                max_depth=5, min_child_weight=30, max_bin=127,
                subsample=0.80, colsample_bytree=0.65,
                reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed + 200, verbosity=0,
            ),
        }

        for k, mdl in models.items():
            mdl.fit(X_tr, z_tr, sample_weight=w_tr)
            Z_sim = Z_base.copy()
            fr_s, rr_s, cr_s = fam_r_b.copy(), reg_r_b.copy(), cl_r_b.copy()
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xbh = _make_hyb_v2_features(
                    p_clean, aux, tx_cal, Z_sim, Y_s1, fr_s, rr_s, cr_s,
                    pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, loc_all, d_vec, f_i, end_h
                )
                Xh = np.hstack([Xbh, sd_f[:, None]]).astype(np.float32)
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)
                z_hat = np.clip(mdl.predict(Xh), -5.0, 5.0)
                y_hat = np.maximum(Y_s1[:, day_t] + sd_f * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, hi] = y_hat
                Z_sim[:, day_t] = ((y_hat - Y_s1[:, day_t]) / sd_f).astype(np.float32)
                update_family_hierarchy_day(Z_sim, cl_f, sierra_f, fr_s, rr_s, cr_s, day_t)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in KEYS_HYB_Z}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in KEYS_HYB_Z)
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_HYB_Z], axis=0)
            print(f"[P35_HYB_Z_V3] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={np.sqrt(np.mean((tri-act)**2)):.5f} (bias={np.mean(act-tri):+.4f})", flush=True)
        else:
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_HYB_Z], axis=0)
            print(f"[P35_HYB_Z_V3] {fold:10s} ({dt:5.1f}s) | test mean_log={tri.mean():.4f}", flush=True)
    return out_dfs
