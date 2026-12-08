"""Step 24 (Pillar 2): Multi-Year 3.3-Yr Post-Promo Z-Norm 3-Bucket Direct + Centered Promo Wave + Static Peer (`P24Z_DIR3B`).

Fills a 100% EMPTY structural corner in the entire 12-column ensemble:
  - Previously, EVERY Per-Family Z-Norm model (`S7, S8, S10, S11, PR, Z365`) was 100% Recursive, while `S3` was
    legacy non-Z-norm Direct, and `P23D4B` was short-window `600d` log1p Direct!
  - `P24Z_DIR3B` builds a true **Multi-Year (d >= 485, all 3 Post-Promo Augusts: 2014, 2015, 2016) Per-Family Z-Norm
    3-Bucket Direct Quad (`1..5`, `6..10`, `11..16`, ZERO recursive drift!)** with:
      * Strictly causal 2-year (`mu_730, sd_730`) Z-normalization (shared with `P24Z_REC`)
      * OWN-SERIES Standardized Centered Future Promo Waves (`pr_z, pr_ma7_c, pr_ma28_c`, truncated at `cutoff+16`)
      * Step 22 Puente-clean `tx_hat_v2` + leap-year `cal_yr`
      * Step 23's 10 Static Cutoff Peer + Intermittency/Jensen features indexed at true origin `o = d - h` (0% leakage!)
      * `stride=2` for `SCHOOL AND OFFICE SUPPLIES` (preserving full August density) & `stride=4` for other 32 families
      * 4 Balanced Robust + Exact-L2 Engines (`lgbm_h`, `lgbm_et`, `xgb_h`, `cat_l2`).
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

DIR_BUCKETS = ((1, 5), (6, 10), (11, 16))


def _make_p24z_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st24: SimpleNamespace,
    Z_obs: np.ndarray,
    peer_grid: np.ndarray,
    fam_s: np.ndarray,
    loc_v: np.ndarray,
    d_v: np.ndarray,
    h_v: np.ndarray,
) -> np.ndarray:
    """Strictly causal Direct Z-Norm features using ONLY observed Z <= origin (o = d - h) + known future promo/tx/cal."""
    k = fam_s[loc_v]
    o = np.maximum(d_v - h_v, 0)
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]

    # Observed Z-history anchored at origin `o` (NO future sales leakage!)
    o14 = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    z14 = Z_obs[loc_v[:, None], o14]
    o28 = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    z28 = Z_obs[loc_v[:, None], o28]

    avg7 = row_mean(z14[:, :7], 0.0)
    avg14 = row_mean(z14, avg7)
    avg28 = row_mean(z28, avg14)

    # Same-weekday lags strictly <= origin `o`!
    wk_back = np.ceil(h_v / 7.0).astype(np.int32)
    sw_days = np.maximum(d_v[:, None] - 7 * (wk_back[:, None] + np.arange(0, 8, dtype=np.int32)[None, :]), 0)
    sw8 = Z_obs[loc_v[:, None], sw_days]
    sw_m = row_mean(sw8, avg14)
    ew_f = (0.48 ** np.arange(8, dtype=np.float32))[None, :]
    wm_f = np.where(np.isfinite(sw8), ew_f, 0.0)
    sw_ema = np.where(wm_f.sum(1) > 0, (wm_f * np.nan_to_num(sw8)).sum(1) / np.maximum(wm_f.sum(1), 1e-8), sw_m)

    # Month-aligned lags strictly <= origin `o`
    pm1 = Z_obs[loc_v, np.minimum(panel.prev_month_days[1][d_v], o)]
    pm2 = Z_obs[loc_v, np.minimum(panel.prev_month_days[2][d_v], o)]
    pm3 = Z_obs[loc_v, np.minimum(panel.prev_month_days[3][d_v], o)]

    # 1-Year & 2-Year seasonal Z-lags + calendar year lag
    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d_v[:, None] >= 371, Z_obs[loc_v[:, None], np.minimum(np.maximum(d_v[:, None] - y1_off, 0), o[:, None])], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d_v[:, None] >= 730, Z_obs[loc_v[:, None], np.minimum(np.maximum(d_v[:, None] - y2_off, 0), o[:, None])], np.nan)
    y1_pre = np.where(
        d_v[:, None] >= 380,
        Z_obs[loc_v[:, None], np.minimum(np.maximum(d_v[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0), o[:, None])],
        np.nan,
    )
    yoy_did = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)
    c1 = st24.cal_yr[1][d_v]
    y1_cal = np.where((c1 >= 0) & (c1 <= o), Z_obs[loc_v, np.minimum(np.maximum(c1, 0), o)], np.nan)

    # Zero-rate at origin
    zero_z = -st24.mu_s[k] / st24.sd_s[k]
    pos28 = (np.isfinite(z28) & (z28 > zero_z[:, None] + 1e-3)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    # OWN-SERIES centered promo waves (known future truncated at cutoff+16)
    d_m1 = np.maximum(d_v - 1, 0)
    d_p1 = np.minimum(d_v + 1, st24.end_h)
    d_p2 = np.minimum(d_v + 2, st24.end_h)
    d_m7 = np.maximum(d_v - 7, 0)
    pr_0 = st24.pr_z[k, d_v]
    pr_ma7 = st24.pr_ma7_c[k, d_v]
    pr_ma28 = st24.pr_ma28_c[k, d_v]
    pr_raw0 = panel.promo[k, d_v]

    # PUENTE-CLEAN SAME-DAY FORECASTED STORE TRAFFIC (`tx_hat_v2`)
    tx_0 = st24.tx_z[st, d_v]
    tx_m1 = st24.tx_z[st, d_m1]
    tx_m7 = st24.tx_z[st, d_m7]
    tx_o7 = row_mean(st24.tx_z[st[:, None], o14[:, :7]], 0.0)
    tx_o28 = row_mean(st24.tx_z[st[:, None], o28], tx_o7)

    # Calendar, payday, holiday, Puente, Sierra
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
        z14[:, :7],
        sw8[:, :4],
        y1,
        y2,
        peer_grid[loc_v, o],
        np.column_stack([
            h_v.astype(np.float32),
            avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m,
            nz7, nz28, pm1, pm2, pm3, yoy_did, y1_cal, t_yr,
            st24.mu_s[k], st24.sd_s[k], st24.mu365[k] - st24.mu_s[k],
            pr_0, pr_0 - st24.pr_z[k, d_m1], pr_0 - st24.pr_z[k, d_p1], pr_0 - st24.pr_z[k, d_p2],
            pr_0 - st24.pr_z[k, d_m7], pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28, pr_ma7 - pr_ma28,
            pr_raw0, aux.run_len[k, d_v], aux.promo_start[k, d_v], aux.promo_end[k, d_v],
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


def train_predict_step24_pf_z_multiyear_dir3b(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 24 Pillar 2 (`P24Z_DIR3B` Multi-Year Post-Promo Z-Norm 3-Bucket Direct Quad)."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st24 is None:
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    st_tot = compute_store_total_daily(panel, cutoff)

    n_s = panel.n_series
    keys = ("lgbm_h", "lgbm_et", "xgb_h", "cat_l2")
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in keys}

    d_lo = 485
    n_lgb = 55 if smoke else 220
    n_et = 55 if smoke else 260
    n_xgb = 50 if smoke else 180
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
        Z_obs = st24.Z_full[s_idx, : cutoff + 1].copy().astype(np.float32)
        mu_f = st24.mu_s[s_idx]
        sd_f = st24.sd_s[s_idx]
        ns_f = never_sold[s_idx]

        Y_obs = panel.y[s_idx, : cutoff + 1].astype(np.float32)
        peer_grid = precompute_family_peer_grid(Y_obs, mu_f, st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx])

        # Stride=2 on SCHOOL (high August seasonal density), stride=6 on other 32 families (proven 0.39037 in smoke!)
        stride = (6 if smoke else (2 if f_i == sch_fi else 6))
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
            y_all = Z_obs[l_g, d_g]
            valid = np.isfinite(y_all)

            if valid.sum() < 80 or float(np.std(y_all[valid])) < 1e-6:
                fb = np.maximum(mu_f[:, None], 0.0)
                fb[ns_f] = 0.0
                for k in keys:
                    preds[k][s_idx, h_lo - 1 : h_hi] = fb
                continue

            l_tr, d_tr, h_tr, y_tr = l_g[valid], d_g[valid], h_g[valid], y_all[valid].astype(np.float32)
            X_tr = _make_p24z_dir_features(panel, aux, st24, Z_obs, peer_grid, s_idx, l_tr, d_tr, h_tr)
            X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
            w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

            # Build test/val feature matrix for all horizons in this bucket at once!
            l_va_b = np.tile(loc_all, len(hs))
            h_va_b = np.repeat(hs, n_f)
            d_va_b = cutoff + h_va_b
            X_va_b = _make_p24z_dir_features(panel, aux, st24, Z_obs, peer_grid, s_idx, l_va_b, d_va_b, h_va_b)
            X_va_b = np.nan_to_num(X_va_b, nan=0.0, posinf=0.0, neginf=0.0)

            seed = 2460 + f_i * 10 + b_idx
            models = {
                "lgbm_h": lgb.LGBMRegressor(
                    objective="huber", alpha=1.8, n_estimators=n_lgb, learning_rate=lr_g,
                    num_leaves=31, min_child_samples=40, max_bin=127,
                    subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                    reg_alpha=0.8, reg_lambda=6.0, n_jobs=4, random_state=seed, verbose=-1,
                ),
                "lgbm_et": lgb.LGBMRegressor(
                    objective="regression", extra_trees=True, n_estimators=n_et, learning_rate=lr_g,
                    num_leaves=31, min_child_samples=40, max_bin=127,
                    subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                    reg_alpha=1.0, reg_lambda=8.0, n_jobs=4, random_state=seed + 100, verbose=-1,
                ),
                "xgb_h": xgb.XGBRegressor(
                    objective="reg:pseudohubererror", huber_slope=1.8, n_estimators=n_xgb, learning_rate=lr_g,
                    max_depth=6, min_child_weight=25, max_bin=127,
                    subsample=0.80, colsample_bytree=0.70,
                    reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed + 200, verbosity=0,
                ),
                "cat_l2": CatBoostRegressor(
                    loss_function="RMSE", iterations=n_cat, learning_rate=lr_c, depth=6,
                    l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 300, verbose=False,
                ),
            }

            for k, mdl in models.items():
                mdl.fit(X_tr, y_tr, sample_weight=w_tr)
                z_hat = np.clip(mdl.predict(X_va_b), -4.5, 7.5).reshape(len(hs), n_f).T
                y_hat = np.maximum(mu_f[:, None] + sd_f[:, None] * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, h_lo - 1 : h_hi] = y_hat

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {}
    for k in keys:
        p_log = preds[k][s_va, h_va]
        out_dfs[k] = pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(p_log, 0.0))})

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in keys)
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            q_sc = float(np.sqrt(np.mean((q_log - act) ** 2)))
            q_bs = float(np.mean(act - q_log))
            print(f"[P24Z_DIR3B] {fold:10s} ({dt:5.1f}s) | {sc_str} | QUAD={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            print(f"[P24Z_DIR3B] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
