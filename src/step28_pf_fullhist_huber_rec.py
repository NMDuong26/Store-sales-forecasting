"""Step 28: Full-History 4.6-Yr (d >= 28, All 4 Augusts 2013-2016) Per-Family Recursive
Exact-log1p Pure-Huber Triple (`P28_PF_FH_HUBER_REC`).

Targets the two exact blind spots revealed by 28D Hilbert Forensics from sub27 = 0.36559:
1. Full-History 4.6-Yr Orthogonal Signal (`d >= 28`, seeing all 4 Augusts 2013-2016) —
   directly upgrading our ancient Step 2 `S2` pillar (13.6% weight, where `S2_cat` is +0.0538
   and `S2_lgbm` L2 is -0.0745!) with modern `tx_hat_v2`, 10 Static Peer/Jensen features,
   Centered Own-Promo Waves, and 100% Pure-Huber engines (`xgb_h`, `lgbm_h`, `cat_h`).
2. Promo Saturation & Regime Awareness on 4.6-Yr History:
   - Explicit `has_promo_regime = (d >= 485)` flag cleanly separating pre-promo 2013-early2014
     from post-promo 2014-2017.
   - `pr_excess_28 = log1p(promo_t) - mean(log1p(promo_{t-28..t-1}))` measuring excess promo
     intensity relative to each series's own recent 28-day promo baseline to prevent
     over-prediction on saturated `Promo > 0` rows in Aug 2017.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean
from .step5_anchor_free_fullhist import compute_step5_aux
from .step23_pf_peer_dir4b import compute_store_total_daily, precompute_family_peer_grid
from .step24_pf_z_multiyear_rec import build_step24_z_state


def _compute_promo_excess_28(promo_mat: np.ndarray, end_h: int) -> np.ndarray:
    """Strictly causal excess log-promo over trailing 28-day mean: log1p(p_t) - ma28(log1p(p_{t-28..t-1}))."""
    p_log = np.log1p(np.maximum(promo_mat[:, : end_h + 1].astype(np.float32), 0.0))
    n_s, n_t = p_log.shape
    cs = np.zeros((n_s, n_t + 1), dtype=np.float32)
    cs[:, 1:] = np.cumsum(p_log, axis=1)
    idx = np.arange(n_t, dtype=np.int32)
    lo = np.maximum(idx - 28, 0)
    cnt = np.maximum(idx - lo, 1).astype(np.float32)
    ma28 = (cs[:, idx] - cs[:, lo]) / cnt[None, :]
    ma28[:, 0] = p_log[:, 0]
    return (p_log - ma28).astype(np.float32)


def _make_p28_fh_log_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st24: SimpleNamespace,
    pr_excess_28: np.ndarray,
    Y_fam: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Full-History 4.6-Yr Exact-log1p Recursive features (centered around static `mu_730`)."""
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]
    mu = st24.mu_s[k]

    lags14 = Y_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)] - mu[:, None]
    lags15_28 = Y_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)] - mu[:, None]
    wk_lags = np.where(
        d[:, None] >= np.array([35, 42, 49, 56, 63], dtype=np.int32)[None, :],
        Y_fam[local_idx[:, None], np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)] - mu[:, None],
        np.nan,
    )
    y28 = np.hstack([lags14, lags15_28])

    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg28 = row_mean(y28, avg14)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_28[:, 6], lags15_28[:, 13], wk_lags[:, :4]])
    sw_m = row_mean(sw8, avg14)
    ew_f = (0.48 ** np.arange(8, dtype=np.float32))[None, :]
    wm_f = np.where(np.isfinite(sw8), ew_f, 0.0)
    sw_ema = np.where(wm_f.sum(1) > 0, (wm_f * np.nan_to_num(sw8)).sum(1) / np.maximum(wm_f.sum(1), 1e-8), sw_m)

    raw28 = y28 + mu[:, None]
    pos28 = (np.isfinite(raw28) & (raw28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    pm1 = np.where(d >= 31, Y_fam[local_idx, np.minimum(panel.prev_month_days[1][d], np.maximum(d - 1, 0))] - mu, np.nan)
    pm2 = np.where(d >= 62, Y_fam[local_idx, np.minimum(panel.prev_month_days[2][d], np.maximum(d - 1, 0))] - mu, np.nan)
    pm3 = np.where(d >= 93, Y_fam[local_idx, np.minimum(panel.prev_month_days[3][d], np.maximum(d - 1, 0))] - mu, np.nan)

    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d[:, None] >= 371, Y_fam[local_idx[:, None], np.maximum(d[:, None] - y1_off, 0)] - mu[:, None], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d[:, None] >= 730, Y_fam[local_idx[:, None], np.maximum(d[:, None] - y2_off, 0)] - mu[:, None], np.nan)
    y1_pre = np.where(
        d[:, None] >= 380,
        Y_fam[local_idx[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)] - mu[:, None],
        np.nan,
    )
    yoy_did = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)
    c1 = st24.cal_yr[1][d]
    y1_cal = np.where(c1 >= 0, Y_fam[local_idx, np.maximum(c1, 0)] - mu, np.nan)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st24.end_h)
    d_p2 = np.minimum(d + 2, st24.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr_0 = st24.pr_z[k, d]
    pr_ma7 = st24.pr_ma7_c[k, d]
    pr_ma28 = st24.pr_ma28_c[k, d]
    has_promo_regime = (d >= 485).astype(np.float32)
    pr_ex = pr_excess_28[k, d]
    pr_log = np.log1p(np.maximum(panel.promo[k, d], 0.0)).astype(np.float32)

    d7_idx = np.maximum(d[:, None] - np.arange(1, 8, dtype=np.int32)[None, :], 0)
    d28_idx = np.maximum(d[:, None] - np.arange(1, 29, dtype=np.int32)[None, :], 0)
    tx_0 = st24.tx_z[st, d]
    tx_m1 = st24.tx_z[st, d_m1]
    tx_m7 = st24.tx_z[st, d_m7]
    tx_avg7 = row_mean(st24.tx_z[st[:, None], d7_idx], 0.0)
    tx_avg28 = row_mean(st24.tx_z[st[:, None], d28_idx], tx_avg7)

    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    days_to_payday = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)

    return np.hstack([
        lags14,
        lags15_28[:, :7],
        wk_lags,
        y1,
        y2,
        np.column_stack([
            avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m,
            lags14[:, 0] - lags14[:, 7], lags14[:, 6] - lags14[:, 13],
            nz7, nz28, pm1, pm2, pm3, yoy_did, y1_cal, t_yr,
            mu, st24.sd_s[k], st24.mu365[k] - mu,
            has_promo_regime, pr_ex, pr_log,
            pr_0, pr_0 - st24.pr_z[k, d_m1], pr_0 - st24.pr_z[k, d_p1], pr_0 - st24.pr_z[k, d_p2],
            pr_0 - st24.pr_z[k, d_m7], pr_0 - st24.pr_z[k, d_m14],
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28, pr_ma7 - pr_ma28,
            panel.promo[k, d], aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            tx_0, tx_0 - tx_m1, tx_0 - tx_m7, tx_0 - tx_avg7, tx_0 - tx_avg28, tx_avg7 - tx_avg28,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, (dow == 4).astype(np.float32), (dow == 5).astype(np.float32), (dow == 6).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d], days_to_payday,
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d],
            sierra_aug, sierra_to_sep1,
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)


def train_predict_step28_pf_fullhist_huber_rec(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 28 (`P28_PF_FH_HUBER_REC`: Full-History 4.6-Yr Exact-log1p Pure-Huber Triple)."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st24 is None:
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    st_tot = compute_store_total_daily(panel, cutoff)
    pr_excess_28 = _compute_promo_excess_28(panel.promo, st24.end_h)

    n_s = panel.n_series
    keys = ("xgb_h", "lgbm_h", "cat_h")
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in keys}

    d_lo = 28
    stride = 4 if smoke else 1
    n_xgb = 55 if smoke else 230
    n_lgb = 60 if smoke else 260
    n_cat = 60 if smoke else 320
    lr_g = 0.08 if smoke else 0.048
    lr_c = 0.09 if smoke else 0.055

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        Y_fam_base = panel.y[s_idx, : cutoff + HORIZON + 1].copy().astype(np.float32)
        Y_fam_base[:, cutoff + 1 :] = np.nan
        mu_f = st24.mu_s[s_idx]
        ns_f = never_sold[s_idx]

        Y_obs = Y_fam_base[:, : cutoff + 1]
        peer_grid = precompute_family_peer_grid(Y_obs, mu_f, st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx])

        ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        y_raw = Y_fam_base[l_g, d_g]
        valid = np.isfinite(y_raw)

        if valid.sum() < 80 or float(np.std(y_raw[valid])) < 1e-6:
            fb = np.maximum(mu_f[:, None], 0.0)
            fb[ns_f] = 0.0
            for k in keys:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        y_tr = (y_raw[valid] - mu_f[l_tr]).astype(np.float32)
        X_base = _make_p28_fh_log_features(panel, aux, st24, pr_excess_28, Y_fam_base, s_idx, l_tr, d_tr)
        p_day_tr = np.maximum(d_tr - HORIZON, 0)
        X_tr = np.hstack([X_base, peer_grid[l_tr, p_day_tr]]).astype(np.float32)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        seed = 2800 + f_i
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=1.15, n_estimators=n_xgb, learning_rate=lr_g,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "lgbm_h": lgb.LGBMRegressor(
                objective="huber", alpha=1.15, n_estimators=n_lgb, learning_rate=lr_g,
                num_leaves=31, min_child_samples=40, max_bin=127,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=6.0, n_jobs=4, random_state=seed + 100, verbose=-1,
            ),
            "cat_h": CatBoostRegressor(
                loss_function="Huber:delta=1.15", iterations=n_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 200, verbose=False,
            ),
        }

        for k, mdl in models.items():
            mdl.fit(X_tr, y_tr, sample_weight=w_tr)
            Y_sim = Y_fam_base.copy()
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xb = _make_p28_fh_log_features(panel, aux, st24, pr_excess_28, Y_sim, s_idx, loc_all, d_vec)
                p_day = min(max(day_t - HORIZON, 0), cutoff)
                Xh = np.hstack([Xb, peer_grid[loc_all, p_day]]).astype(np.float32)
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)
                y_hat = np.maximum(mu_f + mdl.predict(Xh), 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, hi] = y_hat
                Y_sim[:, day_t] = y_hat.astype(np.float32)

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
            print(f"[P28_FH_HUB] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            print(f"[P28_FH_HUB] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
