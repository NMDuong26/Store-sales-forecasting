"""Step 27 (Pillar 1 — Non-DL): Multi-Year 3.3-Yr Post-Promo Exact-log1p Pure-Huber 3-Bucket Direct Triple (`P27L_MY_HUBER_DIR3B`).

Fills the ONLY remaining empty quadrant in our 4-quadrant Per-Family Multi-Year Post-Promo matrix:
  - Z-Norm x Recursive        -> P24Z_REC (Step 24)
  - Z-Norm x Direct 3-Bucket  -> P24Z_DIR3B (Step 24)
  - Exact-log1p x Recursive   -> P25L (mu_730) + P26L (mu_365) (Steps 25 & 26)
  - Exact-log1p x Direct 3B   -> P27L_MY_HUBER_DIR3B (NEW! Step 27!)

Directly capitalizes on `P18D_QUAD`'s #1 LowVol 27D Hilbert cosine (+0.0700) from sub26=0.36562, modernized with:
  1. Full 3.3-Year Post-Promo Window (`d >= 485`, all 3 clean Augusts 2014-2016)
  2. Unscaled `Exact-log1p` (`y - mu_730`, ZERO 1/sd amplification!) + `mu_365 - mu_730` drift
  3. 3 HZ3-aligned Direct buckets (`1..5`, `6..10`, `11..16`, 0% recursive drift; `stride=2` for SCHOOL, `stride=6` others)
  4. Own-Series Centered Future Promo Waves (`pr_z, pr_ma7_c, pr_ma28_c`) + Puente-clean `tx_hat_v2`
     + 10 Static Cutoff Peer & Intermittency/Jensen features at true origin `o = d - h` (0% leakage!)
  5. 100% Pure-Huber Triple (`xgb_h`, `lgbm_h`, `cat_h`, `delta=1.05` — ZERO `lgbm_et` spike!).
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
from .step22_clean_txhat_v2 import build_puente_clean_state_v2
from .step23_pf_peer_dir4b import compute_store_total_daily, precompute_family_peer_grid
from .step24_pf_z_multiyear_rec import build_step24_z_state

DIR_BUCKETS = ((1, 5), (6, 10), (11, 16))


def _make_p27l_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st24: SimpleNamespace,
    Y_obs: np.ndarray,
    peer_grid: np.ndarray,
    fam_s: np.ndarray,
    loc_v: np.ndarray,
    d_v: np.ndarray,
    h_v: np.ndarray,
) -> np.ndarray:
    """Strictly causal Direct Exact-log1p features using ONLY observed Y <= origin (o = d - h)."""
    k = fam_s[loc_v]
    o = np.maximum(d_v - h_v, 0)
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]
    mu = st24.mu_s[k].astype(np.float32)

    o14 = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    y14 = Y_obs[loc_v[:, None], o14] - mu[:, None]
    o28 = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    y28 = Y_obs[loc_v[:, None], o28] - mu[:, None]

    avg7 = row_mean(y14[:, :7], 0.0)
    avg14 = row_mean(y14, avg7)
    avg28 = row_mean(y28, avg14)

    wk_back = np.ceil(h_v / 7.0).astype(np.int32)
    sw_days = np.maximum(d_v[:, None] - 7 * (wk_back[:, None] + np.arange(0, 8, dtype=np.int32)[None, :]), 0)
    sw8 = Y_obs[loc_v[:, None], sw_days] - mu[:, None]
    sw_m = row_mean(sw8, avg14)
    ew_f = (0.48 ** np.arange(8, dtype=np.float32))[None, :]
    wm_f = np.where(np.isfinite(sw8), ew_f, 0.0)
    sw_ema = np.where(wm_f.sum(1) > 0, (wm_f * np.nan_to_num(sw8)).sum(1) / np.maximum(wm_f.sum(1), 1e-8), sw_m)

    pm1 = Y_obs[loc_v, np.minimum(panel.prev_month_days[1][d_v], o)] - mu
    pm2 = Y_obs[loc_v, np.minimum(panel.prev_month_days[2][d_v], o)] - mu
    pm3 = Y_obs[loc_v, np.minimum(panel.prev_month_days[3][d_v], o)] - mu

    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d_v[:, None] >= 371, Y_obs[loc_v[:, None], np.minimum(np.maximum(d_v[:, None] - y1_off, 0), o[:, None])] - mu[:, None], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d_v[:, None] >= 730, Y_obs[loc_v[:, None], np.minimum(np.maximum(d_v[:, None] - y2_off, 0), o[:, None])] - mu[:, None], np.nan)
    y1_pre = np.where(
        d_v[:, None] >= 380,
        Y_obs[loc_v[:, None], np.minimum(np.maximum(d_v[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0), o[:, None])] - mu[:, None],
        np.nan,
    )
    yoy_did = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)
    c1 = st24.cal_yr[1][d_v]
    y1_cal = np.where((c1 >= 0) & (c1 <= o), Y_obs[loc_v, np.minimum(np.maximum(c1, 0), o)] - mu, np.nan)

    raw28 = y28 + mu[:, None]
    pos28 = (np.isfinite(raw28) & (raw28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    d_m1 = np.maximum(d_v - 1, 0)
    d_p1 = np.minimum(d_v + 1, st24.end_h)
    d_p2 = np.minimum(d_v + 2, st24.end_h)
    d_m7 = np.maximum(d_v - 7, 0)
    pr_0 = st24.pr_z[k, d_v]
    pr_ma7 = st24.pr_ma7_c[k, d_v]
    pr_ma28 = st24.pr_ma28_c[k, d_v]

    tx_0 = st24.tx_z[st, d_v]
    tx_m1 = st24.tx_z[st, d_m1]
    tx_m7 = st24.tx_z[st, d_m7]
    tx_o7 = row_mean(st24.tx_z[st[:, None], o14[:, :7]], 0.0)
    tx_o28 = row_mean(st24.tx_z[st[:, None], o28], tx_o7)

    doy = panel.doy_arr[d_v]
    dow = panel.dow_arr[d_v].astype(np.float32)
    md = panel.month_day[d_v].astype(np.float32)
    dte = panel.days_to_eom[d_v].astype(np.float32)
    days_to_payday = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (d_v.astype(np.float32) - 1000.0) / 365.25

    return np.hstack([
        y14[:, :7],
        sw8[:, :4],
        y1,
        y2,
        peer_grid[loc_v, o],
        np.column_stack([
            h_v.astype(np.float32),
            avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m,
            nz7, nz28, pm1, pm2, pm3, yoy_did, y1_cal, t_yr,
            mu, st24.sd_s[k], st24.mu365[k] - mu,
            pr_0, pr_0 - st24.pr_z[k, d_m1], pr_0 - st24.pr_z[k, d_p1], pr_0 - st24.pr_z[k, d_p2],
            pr_0 - st24.pr_z[k, d_m7], pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28, pr_ma7 - pr_ma28,
            panel.promo[k, d_v], aux.run_len[k, d_v], aux.promo_start[k, d_v], aux.promo_end[k, d_v],
            tx_0, tx_0 - tx_m1, tx_0 - tx_m7, tx_0 - tx_o7, tx_0 - tx_o28, tx_o7 - tx_o28,
            panel.oil_ma7[d_v] / 50.0, (panel.oil_ma7[d_v] - panel.oil_ma28[d_v]) / 10.0,
            dow, (dow == 4).astype(np.float32), (dow == 5).astype(np.float32), (dow == 6).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d_v].astype(np.float32), panel.days_since_payday[d_v], days_to_payday,
            panel.national_day[d_v], panel.local_day[st, d_v], panel.national_event[d_v],
            panel.is_pre_nat_holiday[d_v], panel.is_post_nat_holiday[d_v],
            panel.is_puente_sat[d_v], panel.is_puente_sun[d_v],
            sierra_aug, sierra_to_sep1,
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)


def train_predict_step27_pf_log_my_huber_dir3b(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 27 Pillar 1 (`P27L_MY_HUBER_DIR3B` Exact-log1p Pure-Huber 3-Bucket Direct Triple)."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st24 is None:
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    st_tot = compute_store_total_daily(panel, cutoff)

    n_s = panel.n_series
    keys = ("xgb_h", "lgbm_h", "cat_h")
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in keys}

    d_lo = 485
    n_xgb = 50 if smoke else 180
    n_lgb = 55 if smoke else 220
    n_cat = 55 if smoke else 260
    lr_g = 0.08 if smoke else 0.052
    lr_c = 0.09 if smoke else 0.060

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    sch_fi = list(panel.families).index("SCHOOL AND OFFICE SUPPLIES")

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        Y_obs = panel.y[s_idx, : cutoff + 1].copy().astype(np.float32)
        mu_f = st24.mu_s[s_idx].astype(np.float32)
        ns_f = never_sold[s_idx]

        peer_grid = precompute_family_peer_grid(Y_obs, mu_f, st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx])
        stride = (8 if smoke else (2 if f_i == sch_fi else 6))
        origins = np.arange(d_lo, cutoff, stride, dtype=np.int32)

        for b_idx, (h_lo, h_hi) in enumerate(DIR_BUCKETS):
            hs = np.arange(h_lo, h_hi + 1, dtype=np.int32)
            o_rep = np.repeat(origins, len(hs))
            h_rep = np.tile(hs, len(origins))
            d_rep = o_rep + h_rep
            ok_d = (d_rep <= cutoff) & ((d_rep < panel.eq_start) | (d_rep > panel.eq_end))
            o_rep, h_rep, d_rep = o_rep[ok_d], h_rep[ok_d], d_rep[ok_d]

            l_g = np.tile(loc_all, len(d_rep))
            d_g = np.repeat(d_rep, n_f)
            h_g = np.repeat(h_rep, n_f)
            y_all = Y_obs[l_g, d_g]
            valid = np.isfinite(y_all)

            if valid.sum() < 80 or float(np.std(y_all[valid])) < 1e-6:
                fb = np.maximum(mu_f[:, None], 0.0)
                fb[ns_f] = 0.0
                for k in keys:
                    preds[k][s_idx, h_lo - 1 : h_hi] = fb
                continue

            l_tr, d_tr, h_tr = l_g[valid], d_g[valid], h_g[valid]
            y_tr = (y_all[valid] - mu_f[l_tr]).astype(np.float32)
            X_tr = _make_p27l_dir_features(panel, aux, st24, Y_obs, peer_grid, s_idx, l_tr, d_tr, h_tr)
            X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
            w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

            l_va_b = np.tile(loc_all, len(hs))
            h_va_b = np.repeat(hs, n_f)
            d_va_b = cutoff + h_va_b
            X_va_b = _make_p27l_dir_features(panel, aux, st24, Y_obs, peer_grid, s_idx, l_va_b, d_va_b, h_va_b)
            X_va_b = np.nan_to_num(X_va_b, nan=0.0, posinf=0.0, neginf=0.0)

            seed = 2710 + f_i * 10 + b_idx
            models = {
                "xgb_h": xgb.XGBRegressor(
                    objective="reg:pseudohubererror", huber_slope=1.05, n_estimators=n_xgb, learning_rate=lr_g,
                    max_depth=6, min_child_weight=25, max_bin=127,
                    subsample=0.80, colsample_bytree=0.70,
                    reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
                ),
                "lgbm_h": lgb.LGBMRegressor(
                    objective="huber", alpha=1.05, n_estimators=n_lgb, learning_rate=lr_g,
                    num_leaves=31, min_child_samples=40, max_bin=127,
                    subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                    reg_alpha=0.8, reg_lambda=6.0, n_jobs=4, random_state=seed + 100, verbose=-1,
                ),
                "cat_h": CatBoostRegressor(
                    loss_function="Huber:delta=1.05", iterations=n_cat, learning_rate=lr_c, depth=6,
                    l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 200, verbose=False,
                ),
            }

            for k, mdl in models.items():
                mdl.fit(X_tr, y_tr, sample_weight=w_tr)
                res_hat = mdl.predict(X_va_b).reshape(len(hs), n_f).T
                y_hat = np.maximum(mu_f[:, None] + res_hat, 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, h_lo - 1 : h_hi] = y_hat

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
            print(f"[P27L_D3B] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            print(f"[P27L_D3B] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
