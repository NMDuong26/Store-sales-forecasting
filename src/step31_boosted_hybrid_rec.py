"""Step 31 (Pillar 2): Two-Stage Boosted Hybrid Recursive (`P31_BOOSTED_HYBRID_REC`)
on ETL-Cleaned Panel V2 + Live Sierra/Costa Regional Hierarchy (ZERO `st24`!).

Breaks the GBDT Leaf-Extrapolation Ceiling on 2017 Sierra Back-to-School & High-Growth Series:
  - Stage 1 (Parametric Ridge-Huber Extrapolator per Family):
      Fits smooth Trend + Store Fixed Effects + DOW + 3-Harmonic Annual Fourier + Sierra B2S Ramp
      (Aug 16 -> Sep 1) + Promo Elasticity + Payday/Holiday/Puente on ETL-Cleaned `d >= 485`,
      then calibrates each series's live local level via a strictly causal 14-day Puente-guarded
      residual median shift -> extrapolates smoothly above historical 2015-2016 peaks!
  - Stage 2 (Pure-Huber Triple GBDT `xgb_h`, `lgbm_h`, `cat_h` on Stationary Stage-1 Residuals):
      Predicts bounded stationary `r_{s,t} = y_{s,t} - y_stage1_{s,t}` with Live Cross-Store
      Hierarchical Rollout (`fam_r`, `reg_r` Sierra/Costa, `cl_r` updated live at every h=1..16!)
      + `tx_cal_delta` (ZERO `st24`!) + Promo-Matched Kernel `pm_adj` + Month-Aligned Payday Lags.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean, row_median
from .step3_direct_v5 import fit_tx_calendar_delta
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day
from .step31_clean_panel_v2 import apply_etl_clean_v2


def _stage1_design_matrix(
    panel: SimpleNamespace,
    s_idx: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
    cutoff: int,
    n_f: int,
) -> np.ndarray:
    """Smooth parametric design matrix for Stage-1 Ridge-Huber extrapolator (one family)."""
    k = s_idx[local_idx]
    st = panel.store_codes[k]
    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d]
    t_yr = (d.astype(np.float32) - float(cutoff)) / 365.25

    # One-hot store (n_f) & DOW (7)
    st_oh = np.eye(n_f, dtype=np.float32)[local_idx]
    dow_oh = np.eye(7, dtype=np.float32)[dow]

    # 3-harmonic annual Fourier (6 cols) + Sierra-specific annual Fourier (2 cols)
    ang1 = 2.0 * np.pi * doy / 365.25
    ang2 = 4.0 * np.pi * doy / 365.25
    ang3 = 6.0 * np.pi * doy / 365.25
    sierra = panel.is_sierra[k]
    in_b2s = ((doy >= 205) & (doy <= 265)).astype(np.float32)
    b2s_ramp = sierra * in_b2s * np.clip((doy - 205.0) / 38.0, 0.0, 1.5)
    b2s_late = sierra * ((doy >= 228) & (doy <= 245)).astype(np.float32) * ((doy - 227.0) / 16.0)
    is_type_ab = np.isin(panel.type_codes[k], [0, 1]).astype(np.float32)

    pr = panel.promo[k, d]
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)

    return np.hstack([
        st_oh,
        dow_oh,
        np.column_stack([
            t_yr,
            t_yr * sierra,
            np.sin(ang1), np.cos(ang1),
            np.sin(ang2), np.cos(ang2),
            np.sin(ang3), np.cos(ang3),
            sierra * np.sin(ang1), sierra * np.cos(ang1),
            sierra * in_b2s, b2s_ramp, b2s_late, b2s_ramp * is_type_ab, b2s_late * is_type_ab,
            pr, pr * is_type_ab,
            panel.is_payday[d].astype(np.float32),
            (md == 1).astype(np.float32),
            (dte == 0).astype(np.float32),
            panel.national_day[d],
            panel.local_day[st, d],
            panel.national_event[d],
            panel.is_pre_nat_holiday[d],
            panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d],
            panel.is_puente_sun[d],
        ]),
    ]).astype(np.float32)


def _fit_stage1_family(
    panel: SimpleNamespace,
    Y_fam: np.ndarray,
    s_idx: np.ndarray,
    cutoff: int,
    d_lo: int,
) -> np.ndarray:
    """Fit Stage-1 Ridge-Huber parametric trend+seasonal+B2S+promo model & apply causal live-level calibration.
    Returns `Y_s1` of shape `(n_f, cutoff + HORIZON + 1)` with ZERO extrapolation ceiling!
    """
    n_f = len(s_idx)
    n_t = cutoff + HORIZON + 1
    loc_all = np.arange(n_f, dtype=np.int32)

    ds = np.arange(d_lo, cutoff + 1, 1, dtype=np.int32)
    ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
    l_g = np.tile(loc_all, len(ds))
    d_g = np.repeat(ds, n_f)
    y_v = Y_fam[l_g, d_g]
    ok = np.isfinite(y_v)
    if ok.sum() < 60:
        with np.errstate(all="ignore"):
            mu = np.nanmean(Y_fam[:, : cutoff + 1], axis=1)
        mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32)
        return np.broadcast_to(mu[:, None], (n_f, n_t)).copy()

    l_tr, d_tr, y_tr = l_g[ok], d_g[ok], y_v[ok].astype(np.float32)
    X_tr = _stage1_design_matrix(panel, s_idx, l_tr, d_tr, cutoff, n_f)
    w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

    # Fast 3-step IRLS Huber-Ridge (delta=1.15, alpha=40.0)
    w = w_tr.copy()
    mdl = Ridge(alpha=40.0, fit_intercept=True).fit(X_tr, y_tr, sample_weight=w)
    for _ in range(2):
        res = np.abs(y_tr - mdl.predict(X_tr))
        w = w_tr * np.where(res <= 1.15, 1.0, 1.15 / np.maximum(res, 1e-6))
        mdl = Ridge(alpha=40.0, fit_intercept=True).fit(X_tr, y_tr, sample_weight=w)

    # Predict parametric Stage-1 surface for all days [0 .. cutoff + HORIZON]
    all_d = np.arange(n_t, dtype=np.int32)
    l_all = np.tile(loc_all, n_t)
    d_all = np.repeat(all_d, n_f)
    X_all = _stage1_design_matrix(panel, s_idx, l_all, d_all, cutoff, n_f)
    Y_s1_raw = np.maximum(mdl.predict(X_all).reshape(n_t, n_f).T, 0.0).astype(np.float32)

    # Strictly causal live-level calibration: rolling 21-day median of (Y_obs - Y_s1_raw) shifted by HORIZON=16!
    # At cutoff+1..cutoff+16, freezes at the clean recent 14-day median right up to cutoff (down-weighting Puente days).
    err_hist = np.full((n_f, cutoff + 1), np.nan, dtype=np.float32)
    obs_m = np.isfinite(Y_fam[:, : cutoff + 1])
    err_hist[obs_m] = Y_fam[:, : cutoff + 1][obs_m] - Y_s1_raw[:, : cutoff + 1][obs_m]

    # Causal rolling mean shifted by HORIZON=16 for training days [0..cutoff]
    fin = np.isfinite(err_hist).astype(np.float32)
    val = np.where(np.isfinite(err_hist), np.clip(err_hist, -2.5, 2.5), 0.0).astype(np.float32)
    cs_v = np.zeros((n_f, cutoff + 2), dtype=np.float32)
    cs_c = np.zeros((n_f, cutoff + 2), dtype=np.float32)
    cs_v[:, 1:] = np.cumsum(val, axis=1)
    cs_c[:, 1:] = np.cumsum(fin, axis=1)
    idx = np.arange(cutoff + 1, dtype=np.int32)
    hi = np.maximum(idx - HORIZON + 1, 0)
    lo = np.maximum(hi - 21, 0)
    cnt = cs_c[:, hi] - cs_c[:, lo]
    shift_hist = np.where(cnt >= 5, 0.70 * (cs_v[:, hi] - cs_v[:, lo]) / np.maximum(cnt, 1.0), 0.0).astype(np.float32)

    # Forecast-window live calibration from last 21 clean days ending at cutoff (strictly <= cutoff!)
    rec_err = err_hist[:, max(0, cutoff - 20) : cutoff + 1]
    shift_fut = 0.70 * row_median(rec_err, 0.0)
    shift_fut = np.clip(shift_fut, -2.0, 2.0).astype(np.float32)

    Y_s1 = Y_s1_raw.copy()
    Y_s1[:, : cutoff + 1] = np.maximum(Y_s1_raw[:, : cutoff + 1] + shift_hist, 0.0)
    Y_s1[:, cutoff + 1 :] = np.maximum(Y_s1_raw[:, cutoff + 1 :] + shift_fut[:, None], 0.0)
    return Y_s1


def _make_stage2_residual_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    tx_cal: np.ndarray,
    R_fam: np.ndarray,
    Y_s1: np.ndarray,
    fam_r: np.ndarray,
    reg_r: np.ndarray,
    cl_r: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
    end_h: int,
) -> np.ndarray:
    """Stationary Stage-2 residual features + Live Regional Sierra/Costa Hierarchy + tx_cal_delta (ZERO st24!)."""
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]
    reg = panel.is_sierra[k].astype(np.int32)

    lags14 = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)]
    lags15_21 = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(15, 22, dtype=np.int32), 0)]
    wk_lags = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.array([28, 35, 42, 49, 56], dtype=np.int32), 0)]

    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg21 = row_mean(np.hstack([lags14, lags15_21]), avg14)
    sw6 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_21[:, 6], wk_lags[:, :3]])
    sw_m = row_mean(sw6, avg14)
    ew = (0.50 ** np.arange(6, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw6), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw6)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    # Live Cross-Store Hierarchical Residual Pulses (updated at every step h=1..16!)
    d7 = np.maximum(d[:, None] - np.arange(1, 8, dtype=np.int32)[None, :], 0)
    d_m1 = np.maximum(d - 1, 0)
    d_m7 = np.maximum(d - 7, 0)
    fam_lag1 = fam_r[d_m1]
    fam_lag7 = fam_r[d_m7]
    fam_avg7 = row_mean(fam_r[d7], 0.0)
    reg_lag1 = reg_r[reg, d_m1]
    reg_lag7 = reg_r[reg, d_m7]
    reg_avg7 = row_mean(reg_r[reg[:, None], d7], 0.0)
    cl_lag1 = cl_r[cl, d_m1]
    cl_avg7 = row_mean(cl_r[cl[:, None], d7], 0.0)

    # Month-aligned & YoY residual lags
    pm1 = R_fam[local_idx, np.minimum(panel.prev_month_days[1][d], np.maximum(d - 1, 0))]
    pm2 = R_fam[local_idx, np.minimum(panel.prev_month_days[2][d], np.maximum(d - 1, 0))]
    y1_364 = np.where(d >= 364, R_fam[local_idx, np.maximum(d - 364, 0)], np.nan)
    y1_371 = np.where(d >= 371, R_fam[local_idx, np.maximum(d - 371, 0)], np.nan)

    # Promo & tx_cal_delta (NO st24!)
    d_p1 = np.minimum(d + 1, end_h)
    pr0 = panel.promo[k, d]
    pr_m1 = panel.promo[k, d_m1]
    pr_p1 = panel.promo[k, d_p1]
    pr_m7 = panel.promo[k, d_m7]
    tx_d = tx_cal[st, d]
    tx_m1 = tx_cal[st, d_m1]

    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    s1_level = Y_s1[local_idx, d]

    return np.hstack([
        lags14,
        lags15_21,
        wk_lags,
        np.column_stack([
            s1_level, avg7, avg14, avg21, avg7 - avg21, sw_m, sw_ema,
            lags14[:, 0] - lags14[:, 7], lags14[:, 6] - lags14[:, 13],
            fam_lag1, fam_lag7, fam_avg7,
            reg_lag1, reg_lag7, reg_avg7,
            cl_lag1, cl_avg7,
            lags14[:, 0] - fam_lag1, avg7 - reg_avg7,
            pm1, pm2, y1_364, y1_371,
            pr0, pr0 - pr_m1, pr0 - pr_p1, pr0 - pr_m7,
            aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            tx_d, tx_d - tx_m1,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, (dow == 4).astype(np.float32), (dow == 5).astype(np.float32), (dow == 6).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d],
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d],
            panel.is_sierra[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)


def train_predict_step31_boosted_hybrid(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 31 Pillar 2 (`P31_BOOSTED_HYBRID_REC`: Stage-1 Parametric + Stage-2 Pure-Huber Triple)."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    p_clean = apply_etl_clean_v2(panel, cutoff)
    tx_cal = fit_tx_calendar_delta(p_clean, cutoff, smoke=smoke)

    n_s = panel.n_series
    keys = ("xgb_h", "lgbm_h", "cat_h")
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in keys}

    d_lo = 485 if cutoff >= 900 else 200
    stride = 3 if smoke else 1
    n_xgb = 55 if smoke else 220
    n_lgb = 60 if smoke else 250
    n_cat = 60 if smoke else 300
    lr_g = 0.08 if smoke else 0.048
    lr_c = 0.09 if smoke else 0.055

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)
    end_h = cutoff + HORIZON

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        ns_f = never_sold[s_idx]
        cl_f = panel.cluster_codes[s_idx]
        sierra_f = panel.is_sierra[s_idx].astype(np.int32)

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan

        # Stage 1: Parametric extrapolator (Trend + DOW + Fourier + Sierra B2S + Promo + Live Calibration)
        Y_s1 = _fit_stage1_family(p_clean, Y_fam, s_idx, cutoff, d_lo)

        # Stationary Stage-1 residual matrix R_fam = Y_fam - Y_s1
        R_fam_base = (Y_fam - Y_s1).astype(np.float32)
        R_fam_base[:, cutoff + 1 :] = np.nan

        fam_r_base, reg_r_base, cl_r_base = compute_family_hierarchy(R_fam_base, cl_f, sierra_f, cutoff)

        ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        r_raw = R_fam_base[l_g, d_g]
        valid = np.isfinite(r_raw)

        if valid.sum() < 80 or float(np.std(r_raw[valid])) < 1e-6:
            fb = np.maximum(Y_s1[:, cutoff + 1 :], 0.0)
            fb[ns_f] = 0.0
            for k in keys:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        r_tr = r_raw[valid].astype(np.float32)
        X_tr = _make_stage2_residual_features(
            p_clean, aux, tx_cal, R_fam_base, Y_s1, fam_r_base, reg_r_base, cl_r_base, s_idx, l_tr, d_tr, end_h
        )
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        seed = 3100 + f_i
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=1.10, n_estimators=n_xgb, learning_rate=lr_g,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.72,
                reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "lgbm_h": lgb.LGBMRegressor(
                objective="huber", alpha=1.10, n_estimators=n_lgb, learning_rate=lr_g,
                num_leaves=31, min_child_samples=40, max_bin=127,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.72,
                reg_alpha=0.8, reg_lambda=6.0, n_jobs=4, random_state=seed + 100, verbose=-1,
            ),
            "cat_h": CatBoostRegressor(
                loss_function="Huber:delta=1.10", iterations=n_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 200, verbose=False,
            ),
        }

        for k, mdl in models.items():
            mdl.fit(X_tr, r_tr, sample_weight=w_tr)
            R_sim = R_fam_base.copy()
            fr_sim, rr_sim, cr_sim = fam_r_base.copy(), reg_r_base.copy(), cl_r_base.copy()

            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xh = _make_stage2_residual_features(
                    p_clean, aux, tx_cal, R_sim, Y_s1, fr_sim, rr_sim, cr_sim, s_idx, loc_all, d_vec, end_h
                )
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)
                r_hat = np.clip(mdl.predict(Xh), -3.5, 3.5)
                y_hat = np.maximum(Y_s1[:, day_t] + r_hat, 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, hi] = y_hat
                R_sim[:, day_t] = (y_hat - Y_s1[:, day_t]).astype(np.float32)
                update_family_hierarchy_day(R_sim, cl_f, sierra_f, fr_sim, rr_sim, cr_sim, day_t)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in keys}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in keys)
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            q_sc = float(np.sqrt(np.mean((q_log - act) ** 2)))
            q_bs = float(np.mean(act - q_log))
            print(f"[P31_HYB_REC] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            print(f"[P31_HYB_REC] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
