"""Step 17 (Pillar 1): Post-Promo-Launch Recent-Regime Per-Family Z-365 Recursive Quad (`PF-Z365`).

Directly solves the 2013-2014 `onpromotion == 0.0000` regime poisoning (455 fake-zero promo days!)
while staying 100% independent of the Step 11-15 `build_prelaunch_clean_z_state` pipeline:
  1. Trains EXCLUSIVELY on Post-Promo-Launch history (`d >= max(485, cutoff - 820)`, 2014-05+ ONLY ->
     ZERO 2013/early-2014 zero-promo contamination!).
  2. Normalizes each series using RECENT 1-YEAR (`mu_365, sd_365`, earthquake-excluded, NO pre-launch
     zero masking) -> tracks 2016-2017 high-promo / post-earthquake level without 2013-2015 drag!
  3. Uses clean `Step 2` recursive `tx_hat` normalized over recent 1-year window + exact leap-year
     calendar lags (`d-365`, `d-731`) + `sierra_to_sep1`, ZERO live cross-series feedback!
  4. 4 Drift-Free Engines: `lgbm_l2`, `lgbm_h (alpha=1.8)`, `xgb_h (slope=1.8)`, `cat_h (delta=1.8)`.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean, row_median
from .step2_recursive_pf import forecast_transactions_recursive
from .step5_anchor_free_fullhist import compute_step5_aux
from .step16_dir_2block_v6 import _build_calendar_year_lookup


def build_recent_z365_state(
    panel: SimpleNamespace,
    cutoff: int,
    smoke: bool = False,
) -> SimpleNamespace:
    """Build strictly causal 1-year recent Z-state (NO pre-launch masking, Step 2 tx_hat)."""
    n_s, n_d = panel.n_series, panel.n_days
    end_h = min(cutoff + HORIZON, n_d - 1)

    y_h = panel.y[:, : cutoff + 1].copy()
    eq_lo, eq_hi = max(0, panel.eq_start), min(cutoff + 1, panel.eq_end + 1)
    if eq_lo < eq_hi:
        y_h[:, eq_lo:eq_hi] = np.nan

    w_lo = max(0, cutoff - 365)
    mu365 = np.zeros(n_s, dtype=np.float32)
    sd365 = np.ones(n_s, dtype=np.float32)
    for s in range(n_s):
        v = y_h[s, w_lo:]
        v = v[np.isfinite(v)]
        if len(v) < 30:
            v = y_h[s]
            v = v[np.isfinite(v)]
        if len(v) > 0:
            mu365[s] = float(np.mean(v))
            sd365[s] = float(max(np.std(v), 0.25))

    Z_full = ((panel.y - mu365[:, None]) / sd365[:, None]).astype(np.float32)
    Z_full[:, cutoff + 1 :] = np.nan

    tx_sim, _ = forecast_transactions_recursive(panel, cutoff, smoke=smoke)
    tx_w = tx_sim[:, max(0, cutoff - 365) : cutoff + 1]
    tx_mu = np.nanmean(tx_w, axis=1, keepdims=True)
    tx_sd = np.maximum(np.nanstd(tx_w, axis=1, keepdims=True), 0.15)
    tx_z = np.nan_to_num((tx_sim - tx_mu) / tx_sd, nan=0.0).astype(np.float32)

    cal_yr = _build_calendar_year_lookup(panel)
    return SimpleNamespace(
        Z_full=Z_full,
        mu365=mu365,
        sd365=sd365,
        tx_z=tx_z,
        cal_yr=cal_yr,
        end_h=end_h,
    )


def _make_pfz365_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_r: SimpleNamespace,
    Z_fam: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    d_vec: np.ndarray,
) -> np.ndarray:
    k = s_vec
    loc = loc_vec
    d = d_vec
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]

    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    l14 = Z_fam[loc[:, None], d14]
    d15_28 = np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32)[None, :], 0)
    l15_28 = Z_fam[loc[:, None], d15_28]
    d28 = np.concatenate([d14, d15_28], axis=1)
    z28 = np.hstack([l14, l15_28])

    wk_d = np.maximum(d[:, None] - np.array([21, 28, 35, 42, 49, 56], dtype=np.int32)[None, :], 0)
    wk = Z_fam[loc[:, None], wk_d]

    a7 = row_mean(l14[:, :7], 0.0)
    a14 = row_mean(l14, a7)
    a28 = row_mean(z28, a14)
    std28 = np.sqrt(row_mean((z28 - a28[:, None]) ** 2, 0.0))

    sw8 = np.column_stack([l14[:, 6], l14[:, 13], wk])
    sw_m = row_mean(sw8, a28)
    sw_med = row_median(sw8, sw_m)
    ew = (0.55 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw8), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw8)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    z_zero = (1e-4 - st_r.mu365[k]) / st_r.sd365[k]
    nz7 = np.nanmean((l14[:, :7] > z_zero[:, None]).astype(np.float32), axis=1)
    nz28 = np.nanmean((z28 > z_zero[:, None]).astype(np.float32), axis=1)

    pm1 = Z_fam[loc, panel.prev_month_days[1][d]]
    pm2 = Z_fam[loc, panel.prev_month_days[2][d]]
    pm3 = Z_fam[loc, panel.prev_month_days[3][d]]

    y364 = np.where(d >= 375, Z_fam[loc, np.maximum(d - 364, 0)], np.nan)
    y371 = np.where(d >= 375, Z_fam[loc, np.maximum(d - 371, 0)], np.nan)
    y357 = np.where(d >= 375, Z_fam[loc, np.maximum(d - 357, 0)], np.nan)
    y728 = np.where(d >= 735, Z_fam[loc, np.maximum(d - 728, 0)], np.nan)

    c1 = st_r.cal_yr[1][d]
    c2 = st_r.cal_yr[2][d]
    y1_cal = np.where(c1 >= 0, Z_fam[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Z_fam[loc, np.maximum(c2, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Z_fam[loc[:, None], d_y1_pre], np.nan), np.nan)

    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st_r.end_h)
    d_p2 = np.minimum(d + 2, st_r.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr0 = panel.promo[k, d]
    pr_avg28 = row_mean(panel.promo[k[:, None], d28], 0.0)

    tx0 = st_r.tx_z[st, d]
    tx7 = row_mean(st_r.tx_z[st[:, None], d14[:, :7]], 0.0)
    tx28 = row_mean(st_r.tx_z[st[:, None], d28], tx7)

    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    return np.hstack([
        l14,
        wk,
        np.column_stack([
            a7, a14, a28, std28, a7 - a28, a14 - a28, sw_m, sw_med, sw_ema, sw_ema - a28,
            nz7, nz28, pm1, pm2, pm3,
            y364, y371, y357, y728, y1_cal, y2_cal, y1_cal - y1_pre, y364 - y1_pre,
            pr0, pr0 - panel.promo[k, d_m1], pr0 - panel.promo[k, d_p1], pr0 - panel.promo[k, d_p2],
            pr0 - panel.promo[k, d_m7], pr0 - panel.promo[k, d_m14], pr0 - pr_avg28,
            aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            tx0, tx0 - st_r.tx_z[st, d_m1], tx0 - st_r.tx_z[st, d_m7], tx0 - tx7, tx0 - tx28, tx7 - tx28,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d],
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d],
            sierra_aug, sierra_to_sep1, t_yr,
            st_r.mu365[k], st_r.sd365[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)


def train_predict_step17_recent_pfz365(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 17 Pillar 1 Post-Promo Recent-Regime PF-Z365 Recursive Quad:
      - `results/step17_pfz365_lgbm_l2_{fold}.csv`
      - `results/step17_pfz365_lgbm_h_{fold}.csv`
      - `results/step17_pfz365_xgb_h_{fold}.csv`
      - `results/step17_pfz365_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step17_pfz365_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 17 Post-Promo PF-Z365 -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    f_va = panel.family_codes[s_va]
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    st_r = build_recent_z365_state(panel, cutoff, smoke=smoke)

    # Post-Promo-Launch history ONLY (d >= 485 = 2014-05-01; ZERO 2013/early-2014 fake promo=0!)
    d_start = max(485, cutoff - (240 if smoke else 820))
    all_d = np.arange(d_start, cutoff + 1, dtype=np.int32)
    all_d = all_d[(all_d < panel.eq_start) | (all_d > panel.eq_end)]
    if smoke:
        all_d = all_d[::2]

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        mu_f = st_r.mu365[fam_s]
        sd_f = st_r.sd365[fam_s]
        ns_f = never_sold[fam_s]

        Z_fam_base = st_r.Z_full[fam_s].copy()
        s_grid = np.repeat(fam_s, len(all_d))
        loc_grid = np.repeat(loc_all, len(all_d))
        d_grid = np.tile(all_d, n_fs)
        y_grid = Z_fam_base[loc_grid, d_grid]
        valid = np.isfinite(y_grid) & (~never_sold[s_grid])
        if valid.sum() < 20:
            continue

        s_tr, loc_tr, d_tr = s_grid[valid], loc_grid[valid], d_grid[valid]
        y_tr = np.clip(y_grid[valid], -5.0, 5.5).astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)
        X_tr = _make_pfz365_features(panel, aux, st_r, Z_fam_base, s_tr, loc_tr, d_tr)

        m_f = f_va == fam_id
        s_f_map = {int(s): i for i, s in enumerate(fam_s)}
        s_idx = np.array([s_f_map[int(s)] for s in s_va[m_f]], dtype=np.int32)
        h_idx = (ld_va[m_f] - 1).astype(np.int32)

        def _rollout(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Z_roll = Z_fam_base.copy()
            out_log = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for h_i, d_cur in enumerate(fut_days):
                Xh = _make_pfz365_features(panel, aux, st_r, Z_roll, fam_s, loc_all, np.full(n_fs, d_cur, dtype=np.int32))
                if fill_nan_zero:
                    Xh = np.nan_to_num(Xh, nan=0.0)
                z_hat = np.clip(np.asarray(predict_fn(Xh), dtype=np.float64), -5.0, 5.5)
                y_hat = np.maximum(mu_f + sd_f * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                Z_roll[:, d_cur] = ((y_hat - mu_f) / sd_f).astype(np.float32)
                out_log[:, h_i] = y_hat
            return out_log

        if need_map["lgbm_l2"]:
            m_l2 = lgb.LGBMRegressor(
                objective="regression", n_estimators=60 if smoke else 220,
                learning_rate=0.08 if smoke else 0.048, num_leaves=31, min_child_samples=35,
                max_bin=127, subsample=0.80, subsample_freq=1, colsample_bytree=0.72,
                reg_alpha=0.5, reg_lambda=5.0, random_state=17100 + fam_id, n_jobs=-1, verbosity=-1,
            )
            m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_l2"][m_f] = _rollout(m_l2.predict, False)[s_idx, h_idx]

        if need_map["lgbm_h"]:
            m_lh = lgb.LGBMRegressor(
                objective="huber", alpha=1.8, n_estimators=60 if smoke else 220,
                learning_rate=0.08 if smoke else 0.050, num_leaves=31, min_child_samples=35,
                max_bin=127, subsample=0.80, subsample_freq=1, colsample_bytree=0.72,
                reg_alpha=0.5, reg_lambda=5.0, random_state=17200 + fam_id, n_jobs=-1, verbosity=-1,
            )
            m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_h"][m_f] = _rollout(m_lh.predict, False)[s_idx, h_idx]

        if need_map["xgb_h"]:
            m_x = xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=1.8, tree_method="hist",
                max_bin=128, n_estimators=60 if smoke else 190, learning_rate=0.08 if smoke else 0.052,
                max_depth=6, min_child_weight=25, subsample=0.80, colsample_bytree=0.72,
                reg_alpha=0.5, reg_lambda=5.0, random_state=17300 + fam_id, n_jobs=-1, verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb_h"][m_f] = _rollout(m_x.predict, False)[s_idx, h_idx]

        if need_map["cat_h"]:
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.8", iterations=70 if smoke else 280,
                learning_rate=0.10 if smoke else 0.062, depth=6, l2_leaf_reg=6.0,
                border_count=128, random_seed=17400 + fam_id, thread_count=-1,
                verbose=False, allow_writing_files=False,
            )
            m_c.fit(np.nan_to_num(X_tr, nan=0.0), y_tr, sample_weight=w_tr)
            preds_log["cat_h"][m_f] = _rollout(m_c.predict, True)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 17 PF-Z365 {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step17_pfz365_{k}_{fold}"
        df_o = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
        if not smoke:
            tmp = paths[k].with_suffix(".tmp")
            df_o.to_csv(tmp, index=False)
            tmp.replace(paths[k])
        out_dfs[k] = df_o
        if act is not None:
            sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
            sc_e = float(np.sqrt(np.mean((p_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)))
            sc_l = float(np.sqrt(np.mean((p_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)))
            print(
                f"  ==> {fold:10s} [s17_z365_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S17_PFZ365_Q  ] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 17 Post-Promo PF-Z365 sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
