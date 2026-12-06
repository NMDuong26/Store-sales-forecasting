"""Step 19 (Pillar 2): Post-Promo Recent-Regime Per-Family Z-365 Direct-Stacked Quad (`Z365D`).

Completes the exact 2x2 Post-Promo Per-Family Matrix (`{Log365, Z365} x {Recursive, Direct-Stacked}`):
  1. Direct-Stacked (`h = 1..16`, ZERO recursive rollout!) partner to Step 17 `PF-Z365` Recursive.
  2. Post-Promo-Launch origins ONLY (`o >= max(485, cutoff - 820)`, 2014-05+ -> ZERO 2013/early-2014
     fake `onpromotion == 0.0000` contamination!).
  3. Recent 1-year volatility-scaled Z-score `(y - mu_365) / sd_365` (NO pre-launch zero masking!)
     + shares `st_r = build_recent_z365_state(panel, cutoff)` (`Step 2 tx_hat`) with Pillars 1 & 3!
  4. Upgraded causal features: Multi-scale recent trend (`a60, a90`), Payday-cycle lags (`t-15, t-30`),
     and Store-Wide & Family-Wide Promo Halo at target `t = o+h`!
  5. 4 Drift-Free Engines: `lgbm_l2`, `lgbm_h (alpha=1.8)`, `xgb_h (slope=1.8)`, `cat_h (delta=1.8)`.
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
from .step5_anchor_free_fullhist import compute_step5_aux
from .step17_recent_pfz365 import build_recent_z365_state
from .step19_recent_global_log_direct import causal_trailing_mean


def _make_pf_z365_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_r: SimpleNamespace,
    Z_fam: np.ndarray,
    z_a60_fam: np.ndarray,
    z_a90_fam: np.ndarray,
    st_pr_ma28: np.ndarray,
    fam_pr_ma28: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    o_vec: np.ndarray,
    h_vec: np.ndarray,
) -> np.ndarray:
    k = s_vec
    loc = loc_vec
    o = o_vec
    h = h_vec
    t = o + h
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    # 1. Origin snapshot lags in Z365 space (strictly <= origin o!)
    d14_o = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    z_snap = Z_fam[loc[:, None], d14_o]
    d28_o = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    z28_o = Z_fam[loc[:, None], d28_o]

    a7 = row_mean(z_snap[:, :7], 0.0)
    a14 = row_mean(z_snap, a7)
    a28 = row_mean(z28_o, a14)
    med28 = row_median(z28_o, a28)
    std28 = np.sqrt(row_mean((z28_o - a28[:, None]) ** 2, 0.0))
    a60 = np.nan_to_num(z_a60_fam[loc, o], nan=a28)
    a90 = np.nan_to_num(z_a90_fam[loc, o], nan=a60)

    # 2. Same-weekday-of-target lags strictly <= origin o!
    k_wk = ((h + 6) // 7).astype(np.int32)
    sw_d = np.column_stack([np.maximum(t - 7 * (k_wk + j), 0) for j in range(6)])
    sw_v = Z_fam[loc[:, None], sw_d]
    sw_m = row_mean(sw_v, a28)
    sw_med = row_median(sw_v, sw_m)
    ew = (0.55 ** np.arange(6, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw_v), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_v)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    z_zero = (1e-4 - st_r.mu365[k]) / st_r.sd365[k]
    nz7 = np.nanmean((z_snap[:, :7] > z_zero[:, None]).astype(np.float32), axis=1)
    nz28 = np.nanmean((z28_o > z_zero[:, None]).astype(np.float32), axis=1)
    nz_sw = np.nanmean((sw_v > z_zero[:, None]).astype(np.float32), axis=1)

    # 3. Month-aligned, Payday-cycle (t-15, t-30), & Exact Leap-Year Calendar Annual Lags (all <= o!)
    pm1 = Z_fam[loc, np.minimum(panel.prev_month_days[1][t], o)]
    pm2 = Z_fam[loc, np.minimum(panel.prev_month_days[2][t], o)]
    pm3 = Z_fam[loc, np.minimum(panel.prev_month_days[3][t], o)]
    pay15 = Z_fam[loc, np.maximum(np.minimum(t - 15, o), 0)]
    pay30 = Z_fam[loc, np.maximum(np.minimum(t - 30, o), 0)]

    y364 = np.where(t >= 375, Z_fam[loc, np.maximum(t - 364, 0)], np.nan)
    y371 = np.where(t >= 375, Z_fam[loc, np.maximum(t - 371, 0)], np.nan)
    y357 = np.where(t >= 375, Z_fam[loc, np.maximum(t - 357, 0)], np.nan)
    y728 = np.where(t >= 735, Z_fam[loc, np.maximum(t - 728, 0)], np.nan)

    c1 = st_r.cal_yr[1][t]
    c2 = st_r.cal_yr[2][t]
    y1_cal = np.where(c1 >= 0, Z_fam[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Z_fam[loc, np.maximum(c2, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Z_fam[loc[:, None], d_y1_pre], np.nan), np.nan)

    # 4. Known promo at target t + Store/Family Promo Halo + episodes
    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st_r.end_h)
    t_p2 = np.minimum(t + 2, st_r.end_h)
    t_m7 = np.maximum(t - 7, 0)
    pr0 = panel.promo[k, t]
    pr_avg28 = row_mean(panel.promo[k[:, None], d28_o], 0.0)
    pr_sw4 = row_mean(panel.promo[k[:, None], sw_d[:, :4]], 0.0)

    st_pr_t = panel.store_promo_daily[st, t]
    st_pr_d = st_pr_t - np.nan_to_num(st_pr_ma28[st, t], nan=st_pr_t)
    fam_pr_t = panel.family_promo_daily[fam, t]
    fam_pr_d = fam_pr_t - np.nan_to_num(fam_pr_ma28[fam, t], nan=fam_pr_t)

    # 5. Forecasted store traffic (`Step 2 tx_hat`) at target t + origin momentum
    tx0 = st_r.tx_z[st, t]
    tx7 = row_mean(st_r.tx_z[st[:, None], d14_o[:, :7]], 0.0)
    tx28 = row_mean(st_r.tx_z[st[:, None], d28_o], tx7)

    # 6. Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown at target t
    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (t.astype(np.float32) - 1000.0) / 365.25

    return np.hstack([
        np.column_stack([h.astype(np.float32), (h <= 7).astype(np.float32)]),
        z_snap,
        sw_v,
        np.column_stack([
            a7, a14, a28, med28, std28, a60, a90,
            a7 - a28, a28 - a90, sw_m, sw_med, sw_ema, sw_ema - a28,
            nz7, nz28, nz_sw,
            pm1, pm2, pm3, pay15, pay30,
            y364, y371, y357, y728, y1_cal, y2_cal, y1_cal - y1_pre, y364 - y1_pre,
            pr0, pr0 - panel.promo[k, t_m1], pr0 - panel.promo[k, t_p1], pr0 - panel.promo[k, t_p2],
            pr0 - panel.promo[k, t_m7], pr0 - pr_sw4, pr0 - pr_avg28,
            st_pr_t, st_pr_d, fam_pr_t, fam_pr_d,
            aux.run_len[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            tx0, tx0 - st_r.tx_z[st, t_m1], tx0 - st_r.tx_z[st, t_m7], tx0 - tx7, tx0 - tx28, tx7 - tx28,
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t],
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t],
            sierra_aug, sierra_to_sep1, t_yr,
            st_r.mu365[k], st_r.sd365[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)


def train_predict_step19_recent_pf_z365_direct(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_r: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 19 Pillar 2 Post-Promo Recent-Regime PF-Z365 Direct-Stacked Quad:
      - `results/step19_pfz365_dir_lgbm_l2_{fold}.csv`
      - `results/step19_pfz365_dir_lgbm_h_{fold}.csv`
      - `results/step19_pfz365_dir_xgb_h_{fold}.csv`
      - `results/step19_pfz365_dir_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step19_pfz365_dir_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 19 PF-Z365-Direct -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    f_va = panel.family_codes[s_va]
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    if st_r is None:
        st_r = build_recent_z365_state(panel, cutoff, smoke=smoke)

    z_a60_full = causal_trailing_mean(st_r.Z_full, 60)
    z_a90_full = causal_trailing_mean(st_r.Z_full, 90)
    st_pr_ma28 = causal_trailing_mean(panel.store_promo_daily.astype(np.float32), 28)
    fam_pr_ma28 = causal_trailing_mean(panel.family_promo_daily.astype(np.float32), 28)

    d_min_o = max(485, cutoff - (240 if smoke else 820))
    if smoke:
        orig_arr = np.array(sorted(set(list(range(cutoff - 16, d_min_o - 1, -28)) + [cutoff - 8])), dtype=np.int32)
    else:
        base_o = list(range(cutoff - 16, max(d_min_o, cutoff - 380) - 1, -9))
        older_o = list(range(cutoff - 395, d_min_o - 1, -18)) if cutoff - 395 >= d_min_o else []
        recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= d_min_o]
        anniv_o = [o for o in range(cutoff - 350, max(d_min_o, cutoff - 390) - 1, -7) if o >= d_min_o]
        orig_arr = np.array(sorted(set(base_o + older_o + recent_o + anniv_o)), dtype=np.int32)

    h_arr = np.arange(1, HORIZON + 1, dtype=np.int32)
    o_p = np.repeat(orig_arr, HORIZON)
    h_p = np.tile(h_arr, len(orig_arr))
    t_p = o_p + h_p
    ok = (o_p >= d_min_o) & (t_p <= cutoff) & ((t_p < panel.eq_start) | (t_p > panel.eq_end))
    o_p, h_p, t_p = o_p[ok], h_p[ok], t_p[ok]

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        Z_fam = st_r.Z_full[fam_s]
        z60_fam = z_a60_full[fam_s]
        z90_fam = z_a90_full[fam_s]

        s_grid = np.repeat(fam_s, len(o_p))
        loc_grid = np.repeat(loc_all, len(o_p))
        o_grid = np.tile(o_p, n_fs)
        h_grid = np.tile(h_p, n_fs)
        t_grid = np.tile(t_p, n_fs)
        y_grid = Z_fam[loc_grid, t_grid]
        valid = np.isfinite(y_grid) & (~never_sold[s_grid])
        if valid.sum() < 20:
            continue

        s_tr, loc_tr = s_grid[valid], loc_grid[valid]
        o_tr, h_tr, t_tr = o_grid[valid], h_grid[valid], t_grid[valid]
        y_tr = np.clip(y_grid[valid], -5.0, 5.5).astype(np.float32)
        w_tr = annual_peak_weights(cutoff - t_tr).astype(np.float32)

        X_tr = _make_pf_z365_dir_features(
            panel, aux, st_r, Z_fam, z60_fam, z90_fam, st_pr_ma28, fam_pr_ma28, s_tr, loc_tr, o_tr, h_tr
        )

        m_f = f_va == fam_id
        s_f_map = {int(s): i for i, s in enumerate(fam_s)}
        s_vf = s_va[m_f]
        loc_vf = np.array([s_f_map[int(s)] for s in s_vf], dtype=np.int32)
        o_vf = np.full(len(s_vf), cutoff, dtype=np.int32)
        h_vf = ld_va[m_f]
        mu_vf = st_r.mu365[s_vf]
        sd_vf = st_r.sd365[s_vf]
        X_va = _make_pf_z365_dir_features(
            panel, aux, st_r, Z_fam, z60_fam, z90_fam, st_pr_ma28, fam_pr_ma28, s_vf, loc_vf, o_vf, h_vf
        )

        if need_map["lgbm_l2"]:
            m_l2 = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=60 if smoke else 230,
                learning_rate=0.08 if smoke else 0.048,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=19500 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_l2"][m_f] = np.maximum(mu_vf + sd_vf * np.clip(m_l2.predict(X_va), -5.0, 5.5), 0.0)

        if need_map["lgbm_h"]:
            m_lh = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.8,
                n_estimators=60 if smoke else 230,
                learning_rate=0.08 if smoke else 0.050,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=19600 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_h"][m_f] = np.maximum(mu_vf + sd_vf * np.clip(m_lh.predict(X_va), -5.0, 5.5), 0.0)

        if need_map["xgb_h"]:
            m_x = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=1.8,
                tree_method="hist",
                max_bin=128,
                n_estimators=60 if smoke else 190,
                learning_rate=0.08 if smoke else 0.052,
                max_depth=6,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=19700 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb_h"][m_f] = np.maximum(mu_vf + sd_vf * np.clip(m_x.predict(X_va), -5.0, 5.5), 0.0)

        if need_map["cat_h"]:
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.8",
                iterations=70 if smoke else 280,
                learning_rate=0.10 if smoke else 0.062,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=19800 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(np.nan_to_num(X_tr, nan=0.0), y_tr, sample_weight=w_tr)
            preds_log["cat_h"][m_f] = np.maximum(
                mu_vf + sd_vf * np.clip(m_c.predict(np.nan_to_num(X_va, nan=0.0)), -5.0, 5.5), 0.0
            )

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 19 PF-Z365-Dir {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step19_pfz365_dir_{k}_{fold}"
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
                f"  ==> {fold:10s} [s19_zd_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S19_PFZ365_DIR] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 19 PF-Z365-Direct sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
