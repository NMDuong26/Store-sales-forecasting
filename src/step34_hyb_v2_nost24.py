"""Step 34 (Pillar 2): Fixed Boosted Hybrid V2 on ETL-Cleaned Panel V2 (`P34_HYB_V2_NO_ST24`, 100% ZERO `st24`!).

Fixes the `shift_hist` vs `shift_fut` cutoff discontinuity bug that handicapped Step 31's `P31_HYB`
(which STILL ranked #1 among all recent models on 34D Hilbert `c5 = +0.0724, c6 = +0.0798`!):
  1. Stage 1: 100% CONTINUOUS Smooth Parametric Ridge-Huber (`alpha=120.0`, ZERO cutoff jump!) extrapolating
     Trend + Sierra Trend + DOW + 3-Harmonic Fourier + Sierra B2S Ramp + Promo + Payday/Holiday/Puente cleanly
     above historical 2015-2016 peaks.
  2. Stage 2: Full rich lags (`lags1..21, wk_lags, y1, y2, yoy_did, pm1..3, nz7/28`) + Live Sierra/Costa
     Regional Hierarchy (`S9_HIER`) + Cross-Store & Store-Total Future Promo Wave + `tx_cal_delta` (ZERO `st24`!).
  3. 3 Superior Second-Order / Symmetric Engines: `xgb_h` (`delta=1.15`), `cat_h` (`delta=1.15`), `xgb_soft` (`delta=2.20`).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean
from .step3_direct_v5 import fit_tx_calendar_delta
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day
from .step31_boosted_hybrid_rec import _stage1_design_matrix
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _precompute_cross_promo
from .step34_pf_dir4b_nost24 import _rolling_promo_means

KEYS_HYB_V2 = ("xgb_h", "cat_h", "xgb_soft")


def _fit_continuous_stage1(
    panel: SimpleNamespace,
    Y_fam: np.ndarray,
    s_idx: np.ndarray,
    cutoff: int,
    d_lo: int,
) -> np.ndarray:
    """100% continuous smooth parametric Stage-1 surface — ZERO cutoff shift discontinuity!"""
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
    X_tr = _stage1_design_matrix(panel, s_idx, l_tr, d_tr, cutoff, n_f)
    w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

    w = w_tr.copy()
    mdl = Ridge(alpha=120.0, fit_intercept=True).fit(X_tr, y_tr, sample_weight=w)
    res = np.abs(y_tr - mdl.predict(X_tr))
    w = w_tr * np.where(res <= 1.15, 1.0, 1.15 / np.maximum(res, 1e-6))
    mdl = Ridge(alpha=120.0, fit_intercept=True).fit(X_tr, y_tr, sample_weight=w)

    all_d = np.arange(n_t, dtype=np.int32)
    X_all = _stage1_design_matrix(panel, s_idx, np.tile(loc_all, n_t), np.repeat(all_d, n_f), cutoff, n_f)
    return np.maximum(mdl.predict(X_all).reshape(n_t, n_f).T, 0.0).astype(np.float32)


def _make_hyb_v2_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    tx_cal: np.ndarray,
    R_fam: np.ndarray,
    Y_s1: np.ndarray,
    fam_r: np.ndarray,
    reg_r: np.ndarray,
    cl_r: np.ndarray,
    pr_mat: np.ndarray,
    pr_ma7: np.ndarray,
    pr_ma28: np.ndarray,
    fam_pr: np.ndarray,
    store_pr: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
    f_i: int,
    end_h: int,
) -> np.ndarray:
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]
    reg = panel.is_sierra[k].astype(np.int32)

    lags14 = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)]
    lags15_28 = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)]
    wk_lags = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)]
    y28 = np.hstack([lags14, lags15_28])

    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg28 = row_mean(y28, avg14)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_28[:, 6], lags15_28[:, 13], wk_lags[:, :4]])
    sw_m = row_mean(sw8, avg14)
    ew = (0.48 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw8), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw8)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    raw28 = y28 + Y_s1[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 29, dtype=np.int32), 0)]
    pos28 = (np.isfinite(raw28) & (raw28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    d7 = np.maximum(d[:, None] - np.arange(1, 8, dtype=np.int32)[None, :], 0)
    d_m1 = np.maximum(d - 1, 0)
    d_m7 = np.maximum(d - 7, 0)
    fam_l1 = fam_r[d_m1]; fam_l7 = fam_r[d_m7]; fam_a7 = row_mean(fam_r[d7], 0.0)
    reg_l1 = reg_r[reg, d_m1]; reg_l7 = reg_r[reg, d_m7]; reg_a7 = row_mean(reg_r[reg[:, None], d7], 0.0)
    cl_l1 = cl_r[cl, d_m1]; cl_a7 = row_mean(cl_r[cl[:, None], d7], 0.0)

    pm1 = R_fam[local_idx, np.minimum(panel.prev_month_days[1][d], d_m1)]
    pm2 = R_fam[local_idx, np.minimum(panel.prev_month_days[2][d], d_m1)]
    pm3 = R_fam[local_idx, np.minimum(panel.prev_month_days[3][d], d_m1)]

    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d[:, None] >= 371, R_fam[local_idx[:, None], np.maximum(d[:, None] - y1_off, 0)], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d[:, None] >= 730, R_fam[local_idx[:, None], np.maximum(d[:, None] - y2_off, 0)], np.nan)
    y1_pre = np.where(
        d[:, None] >= 380,
        R_fam[local_idx[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    yoy_did = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)

    d_p1 = np.minimum(d + 1, end_h); d_p2 = np.minimum(d + 2, end_h); d_p3 = np.minimum(d + 3, end_h)
    pr0 = pr_mat[k, d]; p7 = pr_ma7[k, d]; p28 = pr_ma28[k, d]
    fp0 = fam_pr[f_i, d]; sp0 = store_pr[st, d]

    tx0 = tx_cal[st, d]; tx_m1 = tx_cal[st, d_m1]; tx_m7 = tx_cal[st, d_m7]

    doy = panel.doy_arr[d]; dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32); dte = panel.days_to_eom[d].astype(np.float32)
    dtp = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    return np.hstack([
        lags14, lags15_28[:, :7], wk_lags, y1, y2,
        np.column_stack([
            Y_s1[local_idx, d], avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m,
            lags14[:, 0] - lags14[:, 7], lags14[:, 6] - lags14[:, 13],
            nz7, nz28, pm1, pm2, pm3, yoy_did, t_yr,
            fam_l1, fam_l7, fam_a7, reg_l1, reg_l7, reg_a7, cl_l1, cl_a7,
            lags14[:, 0] - fam_l1, avg7 - reg_a7,
            pr0, pr0 - pr_mat[k, d_m1], pr0 - pr_mat[k, d_p1], pr0 - pr_mat[k, d_p2],
            pr0 - pr_mat[k, d_p3], pr0 - pr_mat[k, d_m7], pr0 - p7, pr0 - p28, p7 - p28,
            pr0 - fp0, fp0, fp0 - fam_pr[f_i, d_m1], fp0 - fam_pr[f_i, d_p1], fp0 - fam_pr[f_i, d_m7],
            sp0, sp0 - store_pr[st, d_m7],
            aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            tx0, tx0 - tx_m1, tx0 - tx_m7,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, (dow == 4).astype(np.float32), (dow == 5).astype(np.float32), (dow == 6).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d], dtp,
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d],
            sierra_aug, sierra_to_sep1,
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)


def train_predict_step34_hyb_v2_nost24(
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

    n_s = panel.n_series
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_HYB_V2}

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

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan
        Y_s1 = _fit_continuous_stage1(p_clean, Y_fam, s_idx, cutoff, d_lo)

        R_base = (Y_fam - Y_s1).astype(np.float32)
        R_base[:, cutoff + 1 :] = np.nan
        fam_r_b, reg_r_b, cl_r_b = compute_family_hierarchy(R_base, cl_f, sierra_f, cutoff)

        ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        rv = R_base[l_g, d_g]
        valid = np.isfinite(rv)

        if valid.sum() < 80 or float(np.std(rv[valid])) < 1e-6:
            fb = np.maximum(Y_s1[:, cutoff + 1 :], 0.0)
            fb[ns_f] = 0.0
            for k in KEYS_HYB_V2:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        r_tr = rv[valid].astype(np.float32)
        X_tr = _make_hyb_v2_features(
            p_clean, aux, tx_cal, R_base, Y_s1, fam_r_b, reg_r_b, cl_r_b,
            pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, l_tr, d_tr, f_i, end_h
        )
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        seed = 3450 + f_i
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=1.15, n_estimators=n_xgb, learning_rate=lr_g,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "cat_h": CatBoostRegressor(
                loss_function="Huber:delta=1.15", iterations=n_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 100, verbose=False,
            ),
            "xgb_soft": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=2.20, n_estimators=n_soft, learning_rate=lr_g,
                max_depth=5, min_child_weight=30, max_bin=127,
                subsample=0.80, colsample_bytree=0.65,
                reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed + 200, verbosity=0,
            ),
        }

        for k, mdl in models.items():
            mdl.fit(X_tr, r_tr, sample_weight=w_tr)
            R_sim = R_base.copy()
            fr_s, rr_s, cr_s = fam_r_b.copy(), reg_r_b.copy(), cl_r_b.copy()
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xh = _make_hyb_v2_features(
                    p_clean, aux, tx_cal, R_sim, Y_s1, fr_s, rr_s, cr_s,
                    pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, loc_all, d_vec, f_i, end_h
                )
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)
                r_hat = np.clip(mdl.predict(Xh), -3.5, 3.5)
                y_hat = np.maximum(Y_s1[:, day_t] + r_hat, 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, hi] = y_hat
                R_sim[:, day_t] = (y_hat - Y_s1[:, day_t]).astype(np.float32)
                update_family_hierarchy_day(R_sim, cl_f, sierra_f, fr_s, rr_s, cr_s, day_t)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in KEYS_HYB_V2}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in KEYS_HYB_V2)
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_HYB_V2], axis=0)
            print(f"[P34_HYB_V2  ] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={np.sqrt(np.mean((tri-act)**2)):.5f} (bias={np.mean(act-tri):+.4f})", flush=True)
        else:
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_HYB_V2], axis=0)
            print(f"[P34_HYB_V2  ] {fold:10s} ({dt:5.1f}s) | test mean_log={tri.mean():.4f}", flush=True)
    return out_dfs
