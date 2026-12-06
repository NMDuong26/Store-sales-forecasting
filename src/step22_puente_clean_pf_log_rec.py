"""Step 22 (Pillar 2): Puente/Holiday-Despiked Post-Promo Per-Family Exact-Log180 Recursive Quad (`P22R`).

Directly upgrades our #1 all-time 22D model (`S20_P20R`, cos_22D = +0.2166) by eliminating
National Holiday / Puente / Local-Holiday lag contamination at BOTH the traffic and sales layers:
  1. Uses `tx_hat_v2` (`build_puente_clean_state_v2`, -0.00314 RMSLE on `aug2016_h2` transactions!).
  2. Masks holiday/Puente/local-holiday days out of past sales lags when computing clean rolling
     baselines (`sw_clean_ema_fast/slow`, `sw_clean_med`, `a7/14/28_clean`, `l7_clean`), so a
     3-day Puente crash (e.g. Aug 12-13 -0.11..-0.12) NEVER drags down subsequent normal weekends!
  3. Passes explicit strictly-causal past-lag regime flags (`lag1_is_anom`, `lag7_is_nat`,
     `lag7_is_puente`, `lag7_is_local`, `lag7_is_payday`, `lag14_is_puente`, `days_since_puente`,
     `y1_cal_is_anom`).
  4. 100% Pure Per-Family, Post-Promo `d >= max(485, cutoff - 650)`, static `y - mu_180` exact `log1p`,
     ZERO Promo Halo chéo, ZERO pre-launch mask, 4 proven #1 engines (`lgbm_l2`, `xgb_l2`, `xgb_ht`, `cat_l2`).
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
from .step22_clean_txhat_v2 import build_puente_clean_state_v2


def _make_p22_rec_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_v2: SimpleNamespace,
    Y_fam: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    d_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    k = s_vec
    loc = loc_vec
    d = d_vec
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]

    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    l14 = Y_fam[loc[:, None], d14]
    d15_28 = np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32)[None, :], 0)
    l15_28 = Y_fam[loc[:, None], d15_28]
    d28 = np.concatenate([d14, d15_28], axis=1)
    y28 = np.hstack([l14, l15_28])

    # Puente/Holiday-Despiked rolling averages (mask holiday/puente/local anomaly days to NaN!)
    anom28 = st_v2.anom_st_day[st[:, None], d28]
    y28_c = np.where(anom28, np.nan, y28)

    a7 = row_mean(l14[:, :7], 0.0)
    a14 = row_mean(l14, a7)
    a28 = row_mean(y28, a14)
    a7_c = row_mean(y28_c[:, :7], a7)
    a14_c = row_mean(y28_c[:, :14], a14)
    a28_c = row_mean(y28_c, a28)
    med28_c = row_median(y28_c, a28_c)
    std28 = np.sqrt(row_mean((y28 - a28[:, None]) ** 2, 0.0))

    wk_d = np.maximum(d[:, None] - np.array([21, 28, 35, 42, 49, 56], dtype=np.int32)[None, :], 0)
    wk = Y_fam[loc[:, None], wk_d]

    sw8_d = np.column_stack([d14[:, 6], d14[:, 13], wk_d])
    sw8 = np.column_stack([l14[:, 6], l14[:, 13], wk])
    sw8_anom = st_v2.anom_st_day[st[:, None], sw8_d]
    sw8_c = np.where(sw8_anom, np.nan, sw8)

    sw_m = row_mean(sw8, a28)
    sw_m_c = row_mean(sw8_c, a28_c)
    sw_med_c = row_median(sw8_c, sw_m_c)

    ew_fast = (0.45 ** np.arange(8, dtype=np.float32))[None, :]
    wm_f = np.where(np.isfinite(sw8_c), ew_fast, 0.0)
    sw_ema_f_c = np.where(wm_f.sum(1) > 0, (wm_f * np.nan_to_num(sw8_c)).sum(1) / np.maximum(wm_f.sum(1), 1e-8), sw_m_c)

    ew_slow = (0.72 ** np.arange(8, dtype=np.float32))[None, :]
    wm_s = np.where(np.isfinite(sw8_c), ew_slow, 0.0)
    sw_ema_s_c = np.where(wm_s.sum(1) > 0, (wm_s * np.nan_to_num(sw8_c)).sum(1) / np.maximum(wm_s.sum(1), 1e-8), sw_m_c)

    l7_clean = np.where(np.isfinite(sw8_c[:, 0]), sw8_c[:, 0], np.where(np.isfinite(sw8_c[:, 1]), sw8_c[:, 1], sw_ema_f_c))

    # Static 6-month recent mean centering in exact log1p units (ZERO rollout drift & ZERO 1/sd_s!)
    anc = st_v2.mu180[k].astype(np.float32)

    # Dynamic rollout intermittency & days-since-last-sale
    pos28 = (np.isfinite(y28) & (y28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)
    sold_yest = pos28[:, 0]
    has_pos28 = pos28.any(axis=1)
    first_p28 = np.argmax(pos28 > 0.5, axis=1).astype(np.float32) + 1.0
    dsls_est = np.where(has_pos28, first_p28, np.maximum(panel.dsls[k, np.maximum(d - 1, 0)], 29.0))

    wow_1 = l14[:, 0] - l14[:, 7]
    wow_7 = l14[:, 6] - l14[:, 13]
    lag15 = Y_fam[loc, np.maximum(d - 15, 0)]
    lag30 = Y_fam[loc, np.maximum(d - 30, 0)]

    pm1 = Y_fam[loc, panel.prev_month_days[1][d]]
    pm2 = Y_fam[loc, panel.prev_month_days[2][d]]
    pm3 = Y_fam[loc, panel.prev_month_days[3][d]]

    y364 = np.where(d >= 375, Y_fam[loc, np.maximum(d - 364, 0)], np.nan)
    y371 = np.where(d >= 375, Y_fam[loc, np.maximum(d - 371, 0)], np.nan)
    y357 = np.where(d >= 375, Y_fam[loc, np.maximum(d - 357, 0)], np.nan)
    y728 = np.where(d >= 735, Y_fam[loc, np.maximum(d - 728, 0)], np.nan)

    c1 = st_v2.cal_yr[1][d]
    c2 = st_v2.cal_yr[2][d]
    y1_cal = np.where(c1 >= 0, Y_fam[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Y_fam[loc, np.maximum(c2, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Y_fam[loc[:, None], d_y1_pre], np.nan), np.nan)
    y1_cal_is_anom = np.where(c1 >= 0, st_v2.anom_st_day[st, np.maximum(c1, 0)].astype(np.float32), 0.0)

    # Explicit strictly-causal past-lag holiday/puente/payday flags!
    d_m1 = np.maximum(d - 1, 0)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    lag1_is_anom = st_v2.anom_st_day[st, d_m1].astype(np.float32)
    lag7_is_nat = (panel.national_day[d_m7] > 0.5).astype(np.float32)
    lag7_is_puente = ((panel.is_puente_sat[d_m7] > 0.5) | (panel.is_puente_sun[d_m7] > 0.5)).astype(np.float32)
    lag7_is_local = (panel.local_day[st, d_m7] > 0.5).astype(np.float32)
    lag7_is_payday = panel.is_payday[d_m7].astype(np.float32)
    lag14_is_puente = st_v2.is_puente_day[d_m14].astype(np.float32)

    # Strictly own-series promo ONLY (ZERO cross-series store_promo_daily / family_promo_daily!)
    d_p1 = np.minimum(d + 1, st_v2.end_h)
    d_p2 = np.minimum(d + 2, st_v2.end_h)
    pr0 = panel.promo[k, d]
    pr_avg28 = row_mean(panel.promo[k[:, None], d28], 0.0)

    # Puente-clean store traffic (`tx_hat_v2`)!
    tx0 = st_v2.tx_z[st, d]
    tx7 = row_mean(st_v2.tx_z[st[:, None], d14[:, :7]], 0.0)
    tx28 = row_mean(st_v2.tx_z[st[:, None], d28], tx7)

    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    days_to_payday = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    X = np.hstack([
        l14 - anc[:, None],
        wk - anc[:, None],
        np.column_stack([
            anc, st_v2.mu365[k] - anc, a7_c, a14_c, a28_c, med28_c, std28,
            a7 - a7_c, a7_c - a28_c, a14_c - a28_c, wow_1, wow_7,
            l7_clean - anc, sw_m_c - anc, sw_m - sw_m_c, sw_med_c - anc,
            sw_ema_f_c - anc, sw_ema_s_c - anc, sw_ema_f_c - sw_ema_s_c,
            nz7, nz28, sold_yest, np.log1p(dsls_est),
            lag15 - anc, lag30 - anc, pm1 - anc, pm2 - anc, pm3 - anc,
            y364 - anc, y371 - anc, y357 - anc, y728 - anc,
            y1_cal - anc, y2_cal - anc, y1_cal - y1_pre, y364 - y1_pre,
            lag1_is_anom, lag7_is_nat, lag7_is_puente, lag7_is_local, lag7_is_payday,
            lag14_is_puente, st_v2.days_since_puente[d] / 15.0, y1_cal_is_anom,
            pr0, pr0 - panel.promo[k, d_m1], pr0 - panel.promo[k, d_p1], pr0 - panel.promo[k, d_p2],
            pr0 - panel.promo[k, d_m7], pr0 - panel.promo[k, d_m14], pr0 - pr_avg28,
            aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            tx0, tx0 - st_v2.tx_z[st, d_m1], tx0 - st_v2.tx_z[st, d_m7], tx0 - tx7, tx0 - tx28, tx7 - tx28,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, (dow == 4).astype(np.float32), (dow == 5).astype(np.float32), (dow == 6).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d], days_to_payday,
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d],
            sierra_aug, sierra_to_sep1, t_yr,
            st_v2.sd365[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X, anc


def train_predict_step22_puente_clean_pf_log_rec(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_v2: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 22 Pillar 2 Puente-Despiked PF-Log180 Recursive Quad (`P22R`):
      - `results/step22_pf_puente_rec_lgbm_l2_{fold}.csv`
      - `results/step22_pf_puente_rec_xgb_l2_{fold}.csv`
      - `results/step22_pf_puente_rec_xgb_ht_{fold}.csv`
      - `results/step22_pf_puente_rec_cat_l2_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "xgb_l2", "xgb_ht", "cat_l2")
    paths = {k: res_dir / f"step22_pf_puente_rec_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 22 Puente-Clean PF-Log-Rec -> nạp từ cache!", flush=True)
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

    if st_v2 is None:
        st_v2 = build_puente_clean_state_v2(panel, cutoff, smoke=smoke)

    Y_full = panel.y.copy().astype(np.float32)
    Y_full[:, cutoff + 1 :] = np.nan

    d_start = max(485, cutoff - (240 if smoke else 650))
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
        ns_f = never_sold[fam_s]

        Y_fam_base = Y_full[fam_s].copy()
        s_grid = np.repeat(fam_s, len(all_d))
        loc_grid = np.repeat(loc_all, len(all_d))
        d_grid = np.tile(all_d, n_fs)
        y_grid = Y_fam_base[loc_grid, d_grid]
        valid = np.isfinite(y_grid) & (~never_sold[s_grid])
        if valid.sum() < 20:
            continue

        s_tr, loc_tr, d_tr = s_grid[valid], loc_grid[valid], d_grid[valid]
        y_raw_tr = y_grid[valid].astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)
        X_tr, anc_tr = _make_p22_rec_features(panel, aux, st_v2, Y_fam_base, s_tr, loc_tr, d_tr)
        y_tr = np.clip(y_raw_tr - anc_tr, -4.5, 4.5).astype(np.float32)

        m_f = f_va == fam_id
        s_f_map = {int(s): i for i, s in enumerate(fam_s)}
        s_idx = np.array([s_f_map[int(s)] for s in s_va[m_f]], dtype=np.int32)
        h_idx = (ld_va[m_f] - 1).astype(np.int32)

        def _rollout(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Y_roll = Y_fam_base.copy()
            out_log = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for h_i, d_cur in enumerate(fut_days):
                Xh, anch = _make_p22_rec_features(
                    panel, aux, st_v2, Y_roll, fam_s, loc_all, np.full(n_fs, d_cur, dtype=np.int32)
                )
                if fill_nan_zero:
                    Xh = np.nan_to_num(Xh, nan=0.0)
                res_hat = np.clip(np.asarray(predict_fn(Xh), dtype=np.float64), -4.5, 4.5)
                y_hat = np.maximum(anch + res_hat, 0.0)
                y_hat[ns_f] = 0.0
                Y_roll[:, d_cur] = y_hat.astype(np.float32)
                out_log[:, h_i] = y_hat
            return out_log

        if need_map["lgbm_l2"]:
            m_ll2 = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=60 if smoke else 230,
                learning_rate=0.08 if smoke else 0.045,
                num_leaves=23,
                min_child_samples=40,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=0.8,
                reg_lambda=8.0,
                random_state=22100 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_ll2.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_l2"][m_f] = _rollout(m_ll2.predict, False)[s_idx, h_idx]

        if need_map["xgb_l2"]:
            m_xl2 = xgb.XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                max_bin=128,
                n_estimators=60 if smoke else 200,
                learning_rate=0.08 if smoke else 0.048,
                max_depth=5,
                min_child_weight=30,
                subsample=0.80,
                colsample_bytree=0.68,
                reg_alpha=0.8,
                reg_lambda=8.0,
                random_state=22200 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_xl2.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb_l2"][m_f] = _rollout(m_xl2.predict, False)[s_idx, h_idx]

        if need_map["xgb_ht"]:
            m_xht = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=0.80,
                tree_method="hist",
                max_bin=128,
                n_estimators=60 if smoke else 210,
                learning_rate=0.08 if smoke else 0.050,
                max_depth=5,
                min_child_weight=30,
                subsample=0.80,
                colsample_bytree=0.68,
                reg_alpha=0.8,
                reg_lambda=8.0,
                random_state=22300 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_xht.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb_ht"][m_f] = _rollout(m_xht.predict, False)[s_idx, h_idx]

        if need_map["cat_l2"]:
            m_cl2 = CatBoostRegressor(
                loss_function="RMSE",
                iterations=70 if smoke else 280,
                learning_rate=0.10 if smoke else 0.058,
                depth=6,
                l2_leaf_reg=8.0,
                border_count=128,
                random_seed=22400 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_cl2.fit(np.nan_to_num(X_tr, nan=0.0), y_tr, sample_weight=w_tr)
            preds_log["cat_l2"][m_f] = _rollout(m_cl2.predict, True)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 22 Puente-Rec {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step22_pf_puente_rec_{k}_{fold}"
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
                f"  ==> {fold:10s} [s22_rec_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S22_PUENTE_REC] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 22 Puente-Clean PF-Log-Rec sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
