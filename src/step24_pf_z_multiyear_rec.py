"""Step 24 (Pillar 1): Multi-Year 3.3-Yr Post-Promo Z-Norm + Centered Promo Wave + tx_hat_v2 + Static Peer Recursive Quad (`P24Z_REC`).

Unlocks the #1 highest positive 24D Hilbert direction from sub23 (`PF_Z_FULL = S8+S7`, cos=+0.2186 HighVol / +0.1589 LowVol,
standalone CV3=0.38336, bias=-0.0011) by modernizing Steps 7-8 with ALL Steps 18-23 breakthroughs:
  1. Full 3.3-Year Post-Promo Window (`d >= 485`, 05/2014 -> cutoff): sees ALL THREE clean Post-Promo Augusts
     (2014, 2015, 2016 = 3x seasonal August memory of Step 20-23's 600d window!), ZERO 2013 zero-promo corruption!
  2. Strictly Causal 2-Year (`730d`) Mean/Std Z-Normalization (`mu_730, sd_730`, floor=0.35, earthquake-excluded):
     equalizes store amplitudes within each family AND eliminates Step 20-23's `mu120/mu180` mid-year upward bias!
  3. Restores OWN-SERIES Standardized Promo (`pr_z`, stats on post-promo `485..cutoff`) + Centered Known-Future
     Promo Waves (`pr_ma7_c`, `pr_ma28_c`, truncated strictly at `cutoff+16`), while DROPPING noisy cross-family
     `fp_del/sp_del` (proven harmful in Step 19).
  4. Upgrades stale/old `tx` to Step 22 Puente-clean `tx_hat_v2` + leap-year `cal_yr` + Step 23's 10 Zero-Feedback
     Static Cutoff Cross-Store Same-Family Peer & Intermittency/Jensen features (`min(d-16, cutoff)`).
  5. 4 Balanced Robust + Exact-L2 Engines (`lgbm_h`, `lgbm_et`, `xgb_h`, `cat_l2`) for near-zero bias & low variance.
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


def build_step24_z_state(
    panel: SimpleNamespace,
    cutoff: int,
    st_v2: SimpleNamespace | None = None,
) -> SimpleNamespace:
    """Strictly causal 2-year Z-score state + post-promo own-series centered promo waves + Puente-clean tx_hat_v2."""
    if st_v2 is None:
        st_v2 = build_puente_clean_state_v2(panel, cutoff)

    n_s, n_d = panel.n_series, panel.n_days
    end_h = min(cutoff + HORIZON, n_d - 1)

    # 1. Causal 2-year (730d) sales mean/std per series (earthquake-excluded)
    y_c = panel.y[:, : cutoff + 1].copy()
    eq_lo, eq_hi = max(0, panel.eq_start), min(cutoff + 1, panel.eq_end + 1)
    if eq_lo < eq_hi:
        y_c[:, eq_lo:eq_hi] = np.nan

    w_lo = max(485, cutoff - 730)
    y_win = y_c[:, w_lo:]
    cnt_win = np.isfinite(y_win).sum(axis=1)
    mu_s = np.zeros(n_s, dtype=np.float32)
    sd_s = np.full(n_s, 1.0, dtype=np.float32)
    for s in range(n_s):
        arr = y_win[s] if cnt_win[s] >= 120 else y_c[s]
        v = arr[np.isfinite(arr)]
        if len(v) > 0:
            mu_s[s] = float(np.mean(v))
            sd_s[s] = float(max(np.std(v), 0.35))

    Z_full = np.full((n_s, n_d), np.nan, dtype=np.float32)
    Z_full[:, : cutoff + 1] = (panel.y[:, : cutoff + 1] - mu_s[:, None]) / sd_s[:, None]

    # 2. OWN-SERIES post-promo standardized promo + centered known-future MA7/MA28 (truncated strictly at end_h!)
    pr_raw = panel.promo[:, : end_h + 1].astype(np.float32)
    p_lo = min(485, cutoff)
    pr_mu = pr_raw[:, p_lo : cutoff + 1].mean(axis=1, keepdims=True)
    pr_sd = np.maximum(pr_raw[:, p_lo : cutoff + 1].std(axis=1, keepdims=True), 0.25)
    pr_z = np.zeros((n_s, n_d), dtype=np.float32)
    pr_z[:, : end_h + 1] = (pr_raw - pr_mu) / pr_sd

    pr_ma7_c = np.zeros((n_s, n_d), dtype=np.float32)
    pr_ma28_c = np.zeros((n_s, n_d), dtype=np.float32)
    cs = np.concatenate([np.zeros((n_s, 1), dtype=np.float32), np.cumsum(pr_z[:, : end_h + 1], axis=1)], axis=1)
    idx = np.arange(end_h + 1, dtype=np.int32)
    for half, out_arr in ((3, pr_ma7_c), (14, pr_ma28_c)):
        lo = np.maximum(idx - half, 0)
        hi = np.minimum(idx + half + 1, end_h + 1)
        out_arr[:, : end_h + 1] = (cs[:, hi] - cs[:, lo]) / (hi - lo)[None, :]

    return SimpleNamespace(
        mu_s=mu_s,
        sd_s=sd_s,
        Z_full=Z_full,
        tx_z=st_v2.tx_z,
        cal_yr=st_v2.cal_yr,
        mu365=st_v2.mu365,
        sd365=st_v2.sd365,
        pr_z=pr_z,
        pr_ma7_c=pr_ma7_c,
        pr_ma28_c=pr_ma28_c,
        end_h=end_h,
    )


def make_p24z_rec_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st24: SimpleNamespace,
    Z_fam: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Clean Multi-Year Z-Norm Recursive features with Centered Own-Promo Waves + Puente-clean tx_hat_v2."""
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]

    # Full 28 daily Z-lags + weekly Z-lags 35..63
    lags14 = Z_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)]
    lags15_28 = Z_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)]
    wk_lags = Z_fam[local_idx[:, None], np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)]
    z28 = np.hstack([lags14, lags15_28])

    avg7_z = row_mean(lags14[:, :7], 0.0)
    avg14_z = row_mean(lags14, avg7_z)
    avg28_z = row_mean(z28, avg14_z)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_28[:, 6], lags15_28[:, 13], wk_lags[:, :4]])
    sw_mean = row_mean(sw8, avg14_z)

    ew_fast = (0.48 ** np.arange(8, dtype=np.float32))[None, :]
    wm_f = np.where(np.isfinite(sw8), ew_fast, 0.0)
    sw_ema_fast = np.where(wm_f.sum(1) > 0, (wm_f * np.nan_to_num(sw8)).sum(1) / np.maximum(wm_f.sum(1), 1e-8), sw_mean)

    zero_z = -st24.mu_s[k] / st24.sd_s[k]
    pos28 = (np.isfinite(z28) & (z28 > zero_z[:, None] + 1e-3)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    # Month-aligned lags pm1..pm3
    pm1 = Z_fam[local_idx, np.minimum(panel.prev_month_days[1][d], np.maximum(d - 1, 0))]
    pm2 = Z_fam[local_idx, np.minimum(panel.prev_month_days[2][d], np.maximum(d - 1, 0))]
    pm3 = Z_fam[local_idx, np.minimum(panel.prev_month_days[3][d], np.maximum(d - 1, 0))]

    # 1-Year & 2-Year seasonal lags + Leap-Year Calendar lag + YoY DiD in Z-space
    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d[:, None] >= 371, Z_fam[local_idx[:, None], np.maximum(d[:, None] - y1_off, 0)], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d[:, None] >= 730, Z_fam[local_idx[:, None], np.maximum(d[:, None] - y2_off, 0)], np.nan)
    y1_pre = np.where(
        d[:, None] >= 380,
        Z_fam[local_idx[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    yoy_did_z = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)
    c1 = st24.cal_yr[1][d]
    y1_cal = np.where(c1 >= 0, Z_fam[local_idx, np.maximum(c1, 0)], np.nan)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    # OWN-SERIES known future promo waves (pr_z, centered MA7/MA28, lead/lag diffs) — ZERO cross-family fp_del/sp_del!
    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st24.end_h)
    d_p2 = np.minimum(d + 2, st24.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr_0 = st24.pr_z[k, d]
    pr_ma7 = st24.pr_ma7_c[k, d]
    pr_ma28 = st24.pr_ma28_c[k, d]
    pr_raw0 = panel.promo[k, d]

    # PUENTE-CLEAN SAME-DAY FORECASTED STORE TRAFFIC (`tx_hat_v2`) + momentum
    d7_idx = np.maximum(d[:, None] - np.arange(1, 8, dtype=np.int32)[None, :], 0)
    d28_idx = np.maximum(d[:, None] - np.arange(1, 29, dtype=np.int32)[None, :], 0)
    tx_0 = st24.tx_z[st, d]
    tx_m1 = st24.tx_z[st, d_m1]
    tx_m7 = st24.tx_z[st, d_m7]
    tx_avg7 = row_mean(st24.tx_z[st[:, None], d7_idx], 0.0)
    tx_avg28 = row_mean(st24.tx_z[st[:, None], d28_idx], tx_avg7)

    # Calendar, payday, holiday, Puente, Sierra back-to-school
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
            avg7_z, avg14_z, avg28_z, avg7_z - avg28_z, sw_mean, sw_ema_fast, sw_ema_fast - sw_mean,
            lags14[:, 0] - lags14[:, 7], lags14[:, 6] - lags14[:, 13],
            nz7, nz28, pm1, pm2, pm3, yoy_did_z, y1_cal, t_yr,
            st24.mu_s[k], st24.sd_s[k], st24.mu365[k] - st24.mu_s[k],
            pr_0, pr_0 - st24.pr_z[k, d_m1], pr_0 - st24.pr_z[k, d_p1], pr_0 - st24.pr_z[k, d_p2],
            pr_0 - st24.pr_z[k, d_m7], pr_0 - st24.pr_z[k, d_m14],
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28, pr_ma7 - pr_ma28,
            pr_raw0, aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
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


def train_predict_step24_pf_z_multiyear_rec(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 24 Pillar 1 (`P24Z_REC` Multi-Year Post-Promo Z-Norm Recursive Quad)."""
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

    # FULL 3.3-YEAR POST-PROMO WINDOW (d >= 485 -> sees ALL 3 clean Post-Promo Augusts: 2014, 2015, 2016!)
    d_lo = 485
    stride = 3 if smoke else 1
    n_lgb = 60 if smoke else 240
    n_et = 60 if smoke else 280
    n_xgb = 55 if smoke else 200
    n_cat = 60 if smoke else 280
    lr_g = 0.08 if smoke else 0.050
    lr_c = 0.09 if smoke else 0.058

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        Z_fam_base = st24.Z_full[s_idx].copy()
        Z_fam_base[:, cutoff + 1 :] = np.nan
        mu_f = st24.mu_s[s_idx]
        sd_f = st24.sd_s[s_idx]
        ns_f = never_sold[s_idx]

        # Strictly causal O(T) static peer grid on observed Y <= cutoff (NEVER updated with predictions!)
        Y_obs = panel.y[s_idx, : cutoff + 1].astype(np.float32)
        peer_grid = precompute_family_peer_grid(Y_obs, mu_f, st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx])

        ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        y_tr_all = Z_fam_base[l_g, d_g]
        valid = np.isfinite(y_tr_all)

        if valid.sum() < 80 or float(np.std(y_tr_all[valid])) < 1e-6:
            fb = np.maximum(mu_f[:, None], 0.0)
            fb[ns_f] = 0.0
            for k in keys:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr, y_tr = l_g[valid], d_g[valid], y_tr_all[valid].astype(np.float32)
        X_base = make_p24z_rec_features(panel, aux, st24, Z_fam_base, s_idx, l_tr, d_tr)
        p_day_tr = np.maximum(d_tr - HORIZON, 0)
        X_tr = np.hstack([X_base, peer_grid[l_tr, p_day_tr]]).astype(np.float32)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)

        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)
        seed = 2410 + f_i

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
            Z_sim = Z_fam_base.copy()
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xb = make_p24z_rec_features(panel, aux, st24, Z_sim, s_idx, loc_all, d_vec)
                p_day = min(max(day_t - HORIZON, 0), cutoff)
                Xh = np.hstack([Xb, peer_grid[loc_all, p_day]]).astype(np.float32)
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)
                z_hat = np.clip(mdl.predict(Xh), -4.5, 7.5)
                y_hat = np.maximum(mu_f + sd_f * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, hi] = y_hat
                Z_sim[:, day_t] = ((y_hat - mu_f) / sd_f).astype(np.float32)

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
            print(f"[P24Z_REC] {fold:10s} ({dt:5.1f}s) | {sc_str} | QUAD={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            print(f"[P24Z_REC] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
