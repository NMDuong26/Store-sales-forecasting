"""Step 26 (Pillar 2): Multi-Year 3.3-Yr Post-Promo Global Cross-Family Exact-log1p Pure-Huber Recursive Triple (`P26G_MY_HUBER`).

Directly replaces our #1 remaining negative drag in `sub25 = 0.36570` (`S12_GR`, cos_26D=-0.1620, LowVol=-0.1994!)
while preserving 100% of Global cross-family regularization across all 32 non-SCHOOL families:
  1. Pooled Global Cross-Family Recursive model across all 32 non-SCHOOL active families (1,675+ series in ONE tree!),
     sharing payday/holiday/Puente/promo/traffic elasticity across families.
  2. Full 3.3-Year Post-Promo Window (`d >= 485`, 3 clean Augusts 2014-2016), ZERO 2013 corruption!
  3. Unscaled `Exact-log1p` (`y - mu_365`, ZERO `1/sd` noise amplification on LowVol families that hurt `S12_GR`!)
     + multi-scale drift (`mu_180 - mu_365`, `mu_730 - mu_365`).
  4. Own-Series Centered Future Promo Waves (`pr_z, pr_ma7_c, pr_ma28_c`) + Puente-clean `tx_hat_v2`
     + 10 Zero-Feedback Static Cutoff Peer/Jensen features (`min(d-16, cutoff)`).
  5. 100% Pure-Huber Triple (`xgb_h`, `lgbm_h`, `cat_h`, `delta=1.05`).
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
from .step20_recent_pf_log180_rec import _compute_mu180
from .step22_clean_txhat_v2 import build_puente_clean_state_v2
from .step23_pf_peer_dir4b import compute_store_total_daily, precompute_family_peer_grid
from .step24_pf_z_multiyear_rec import build_step24_z_state


def _precompute_all_peer_mu365(panel: SimpleNamespace, st24: SimpleNamespace, cutoff: int) -> np.ndarray:
    st_tot = compute_store_total_daily(panel, cutoff)
    grid = np.zeros((panel.n_series, cutoff + 1, 10), dtype=np.float32)
    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        Y_obs = panel.y[s_idx, : cutoff + 1].astype(np.float32)
        grid[s_idx] = precompute_family_peer_grid(
            Y_obs, st24.mu365[s_idx], st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx]
        )
    return grid


def _make_global_log_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st24: SimpleNamespace,
    mu180: np.ndarray,
    peer_all: np.ndarray,
    Y_sim: np.ndarray,
    k: np.ndarray,
    d: np.ndarray,
    cutoff: int,
) -> tuple[np.ndarray, list[int]]:
    """Vectorized Global Cross-Family Exact-log1p features for arbitrary (k, d) pairs."""
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]
    mu = st24.mu365[k].astype(np.float32)

    lags14 = Y_sim[k[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)] - mu[:, None]
    lags15_28 = Y_sim[k[:, None], np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)] - mu[:, None]
    wk_lags = Y_sim[k[:, None], np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)] - mu[:, None]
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

    pm1 = Y_sim[k, np.minimum(panel.prev_month_days[1][d], np.maximum(d - 1, 0))] - mu
    pm2 = Y_sim[k, np.minimum(panel.prev_month_days[2][d], np.maximum(d - 1, 0))] - mu
    pm3 = Y_sim[k, np.minimum(panel.prev_month_days[3][d], np.maximum(d - 1, 0))] - mu

    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d[:, None] >= 371, Y_sim[k[:, None], np.maximum(d[:, None] - y1_off, 0)] - mu[:, None], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d[:, None] >= 730, Y_sim[k[:, None], np.maximum(d[:, None] - y2_off, 0)] - mu[:, None], np.nan)
    y1_pre = np.where(
        d[:, None] >= 380,
        Y_sim[k[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)] - mu[:, None],
        np.nan,
    )
    yoy_did = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)
    c1 = st24.cal_yr[1][d]
    y1_cal = np.where(c1 >= 0, Y_sim[k, np.maximum(c1, 0)] - mu, np.nan)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st24.end_h)
    d_p2 = np.minimum(d + 2, st24.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr_0 = st24.pr_z[k, d]
    pr_ma7 = st24.pr_ma7_c[k, d]
    pr_ma28 = st24.pr_ma28_c[k, d]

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

    p_day = np.minimum(np.maximum(d - HORIZON, 0), cutoff)
    num_block = np.hstack([
        lags14,
        lags15_28[:, :7],
        wk_lags,
        y1,
        y2,
        peer_all[k, p_day],
        np.column_stack([
            avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m,
            lags14[:, 0] - lags14[:, 7], lags14[:, 6] - lags14[:, 13],
            nz7, nz28, pm1, pm2, pm3, yoy_did, y1_cal, t_yr,
            mu, st24.sd365[k], mu180[k] - mu, st24.mu_s[k] - mu,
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
            sierra_aug,
        ]),
    ]).astype(np.float32)

    cat_block = np.column_stack([
        fam.astype(np.float32),
        st.astype(np.float32),
        cl.astype(np.float32),
        panel.state_codes[k].astype(np.float32),
        panel.type_codes[k].astype(np.float32),
    ]).astype(np.float32)

    X = np.hstack([num_block, cat_block]).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    n_tot = X.shape[1]
    cat_cols = list(range(n_tot - 5, n_tot))
    return X, cat_cols


def train_predict_step26_global_my_huber_rec(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 26 Pillar 2 (`P26G_MY_HUBER` Global Cross-Family Exact-log1p Pure-Huber Triple)."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st_v2 is None:
        st_v2 = build_puente_clean_state_v2(panel, cutoff)
    if st24 is None:
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    mu180 = _compute_mu180(panel, st_v2, cutoff)
    peer_all = _precompute_all_peer_mu365(panel, st24, cutoff)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    sch_fi = list(panel.families).index("SCHOOL AND OFFICE SUPPLIES")
    active_non_sch = np.where((~never_sold) & (panel.family_codes != sch_fi))[0].astype(np.int32)
    all_series = np.arange(panel.n_series, dtype=np.int32)

    Y_base = panel.y[:, : cutoff + HORIZON + 1].copy().astype(np.float32)
    Y_base[:, cutoff + 1 :] = np.nan
    mu_all = st24.mu365.astype(np.float32)

    d_lo = 485
    stride = 8 if smoke else 2
    ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
    ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]

    k_g = np.tile(active_non_sch, len(ds))
    d_g = np.repeat(ds, len(active_non_sch))
    y_raw = Y_base[k_g, d_g]
    valid = np.isfinite(y_raw)
    k_tr, d_tr = k_g[valid], d_g[valid]
    y_tr = (y_raw[valid] - mu_all[k_tr]).astype(np.float32)

    X_tr, cat_cols = _make_global_log_features(panel, aux, st24, mu180, peer_all, Y_base, k_tr, d_tr, cutoff)
    age_d = (cutoff - d_tr).astype(np.float64)
    w_tr = (0.35 * (0.5 ** (age_d / 240.0)) + 0.65 * annual_peak_weights(age_d)).astype(np.float32)

    keys = ("xgb_h", "lgbm_h", "cat_h")
    preds = {k: np.zeros((panel.n_series, HORIZON), dtype=np.float64) for k in keys}
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    seed = 2660
    models = {
        "xgb_h": xgb.XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=1.05,
            n_estimators=80 if smoke else 460, learning_rate=0.07 if smoke else 0.045,
            max_depth=7, min_child_weight=50, max_bin=127,
            subsample=0.80, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
        ),
        "lgbm_h": lgb.LGBMRegressor(
            objective="huber", alpha=1.05,
            n_estimators=90 if smoke else 560, learning_rate=0.07 if smoke else 0.045,
            num_leaves=63, min_child_samples=60, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=8.0, n_jobs=4, random_state=seed + 100, verbose=-1,
        ),
        "cat_h": CatBoostRegressor(
            loss_function="Huber:delta=1.05",
            iterations=90 if smoke else 560, learning_rate=0.08 if smoke else 0.055,
            depth=7, l2_leaf_reg=8.0, random_strength=1.0,
            thread_count=4, random_seed=seed + 200, verbose=False,
        ),
    }

    for k, mdl in models.items():
        if k == "lgbm_h":
            mdl.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_cols)
        elif k == "cat_h":
            mdl.fit(np.nan_to_num(X_tr, nan=0.0), y_tr, sample_weight=w_tr)
        else:
            mdl.fit(X_tr, y_tr, sample_weight=w_tr)

        Y_sim = Y_base.copy()
        for hi, day_t in enumerate(fut_days):
            d_vec = np.full(panel.n_series, day_t, dtype=np.int32)
            Xh, _ = _make_global_log_features(panel, aux, st24, mu180, peer_all, Y_sim, all_series, d_vec, cutoff)
            if k == "cat_h":
                Xh = np.nan_to_num(Xh, nan=0.0)
            y_hat = np.maximum(mu_all + mdl.predict(Xh), 0.0)
            y_hat[never_sold] = 0.0
            preds[k][:, hi] = y_hat
            Y_sim[:, day_t] = y_hat.astype(np.float32)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in keys}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            non_sch = (fr["family"] != "SCHOOL AND OFFICE SUPPLIES").to_numpy()
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va][non_sch] - act[non_sch])**2)):.5f}" for k in keys)
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            q_ns = float(np.sqrt(np.mean((q_log[non_sch] - act[non_sch]) ** 2)))
            q_bs = float(np.mean(act[non_sch] - q_log[non_sch]))
            print(f"[P26G_HUB] {fold:10s} ({dt:5.1f}s) | non-SCH: {sc_str} | TRI={q_ns:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            print(f"[P26G_HUB] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
