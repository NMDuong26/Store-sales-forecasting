"""Step 15 (Pillar 1): Pure Feedback-Free Per-Store (54 Store-Specialized) Z-Norm Recursive Quad (`Per-Store-Rec`).

Introduces the ONLY missing structural axis of the 2D (54 stores x 33 families) forecasting matrix:
  - Steps 2, 7, 8, 9, 10, 11, 13, 14 split by FAMILY (33 models, pooling 54 stores per family).
  - Step 12 pooled GLOBALLY (1 model across all 1,782 series).
  - Step 15 splits by STORE (54 store-specialized models, pooling 33 Z-normalized families inside EACH store!):
    * Every store learns its OWN dedicated local holiday calendar, payday elasticity, city/state economy,
      earthquake recovery curve, and `tx_hat` traffic response across all 33 families!
    * Native `family_code` categoricals in LightGBM, XGBoost (`enable_categorical=True`), and CatBoost
      (`one_hot_max_size=40`) let each store model family-specific interactions cleanly.
    * 100% Pre-Launch Zero Masking + Exact Leap-Year Calendar (`d-365/731/1096`) + `tx_hat_z` + ZERO live
      cross-series feedback (zero rollout drift!).
    * 4 Drift-Free Engines: `lgbm_l2`, `lgbm_h (alpha=1.8)`, `xgb_h (slope=1.8)`, `cat_h (delta=1.8)`.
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
from .step11_clean_prelaunch_pfz import build_prelaunch_clean_z_state


def _to_xgb_fam_df(X_num: np.ndarray, fam_cat: np.ndarray, n_fams: int) -> pd.DataFrame:
    df = pd.DataFrame(X_num, columns=[f"f{i}" for i in range(X_num.shape[1])])
    df["fam_cat"] = pd.Categorical.from_codes(fam_cat, categories=np.arange(n_fams))
    return df


def make_s15_per_store_rec_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Z_st: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    d_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-Store Z-Norm causal recursive features (own-series lags + leap-year cal + promo + tx_hat + family cat)."""
    k = s_vec
    loc = loc_vec
    d = d_vec
    st = panel.store_codes[k]
    fam = panel.family_codes[k]

    # 1. Own-series Z-lags strictly <= d-1
    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    lags14 = Z_st[loc[:, None], d14]
    d15_28 = np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32)[None, :], 0)
    lags15_28 = Z_st[loc[:, None], d15_28]
    d28 = np.concatenate([d14, d15_28], axis=1)
    d7 = d14[:, :7]

    wk_d = np.maximum(d[:, None] - np.array([21, 28, 35, 42, 49, 56], dtype=np.int32)[None, :], 0)
    wk_lags = Z_st[loc[:, None], wk_d]

    z28 = np.hstack([lags14, lags15_28])
    avg7_z = row_mean(lags14[:, :7], 0.0)
    avg14_z = row_mean(lags14, avg7_z)
    avg28_z = row_mean(z28, avg14_z)
    std28_z = np.sqrt(row_mean((z28 - avg28_z[:, None]) ** 2, 0.0))

    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], wk_lags])
    sw_mean = row_mean(sw8, avg28_z)
    sw_med = row_median(sw8, sw_mean)
    ew = (0.55 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw8), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw8)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)

    z_zero_thr = (1e-4 - st_z.mu_s[k]) / st_z.sd_s[k]
    nz7 = np.nanmean((lags14[:, :7] > z_zero_thr[:, None]).astype(np.float32), axis=1)
    nz28 = np.nanmean((z28 > z_zero_thr[:, None]).astype(np.float32), axis=1)

    # 2. Month-aligned & Exact Leap-Year Calendar Annual Lags (d-365, d-731, d-1096)
    pm1 = Z_st[loc, panel.prev_month_days[1][d]]
    pm2 = Z_st[loc, panel.prev_month_days[2][d]]
    pm3 = Z_st[loc, panel.prev_month_days[3][d]]

    y1_wk_d = np.maximum(d[:, None] - np.array([364, 371, 357], dtype=np.int32)[None, :], 0)
    y1_wk = np.where((d >= 375)[:, None], Z_st[loc[:, None], y1_wk_d], np.nan)
    y2_wk = np.where(d >= 735, Z_st[loc, np.maximum(d - 728, 0)], np.nan)

    c1 = st_z.cal_yr[1][d]
    c2 = st_z.cal_yr[2][d]
    c3 = st_z.cal_yr[3][d]
    y1_cal = np.where(c1 >= 0, Z_st[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Z_st[loc, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Z_st[loc, np.maximum(c3, 0)], np.nan)

    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Z_st[loc[:, None], d_y1_pre], np.nan), np.nan)
    yoy_did_cal = y1_cal - y1_pre
    yoy_did_wk = y1_wk[:, 0] - y1_pre

    # 3. Promo trajectory + anticipation + episodes + store/family deltas
    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st_z.end_h)
    d_p2 = np.minimum(d + 2, st_z.end_h)
    d_p3 = np.minimum(d + 3, st_z.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr_0 = st_z.pr_z[k, d]
    pr_ma7 = st_z.pr_ma7_c[k, d]
    pr_ma28 = st_z.pr_ma28_c[k, d]

    # 4. Same-day forecasted store traffic (`tx_hat_z`) + momentum
    tx_0 = st_z.tx_z[st, d]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d7], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28], tx_avg7)

    # 5. Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown, Series stats
    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = panel.is_sierra[k] * in_b2s * ((doy - 244.0) / 30.0)
    t_yr = (d.astype(np.float32) - 700.0) / 365.25
    age_launch = np.log1p(np.maximum(d - st_z.first_pos[k], 0).astype(np.float32))

    X_num = np.hstack([
        lags14,
        wk_lags,
        np.column_stack([
            avg7_z, avg14_z, avg28_z, std28_z,
            avg7_z - avg28_z, avg14_z - avg28_z, sw_mean, sw_med, sw_ema, sw_ema - avg28_z,
            nz7, nz28,
            pm1, pm2, pm3,
            y1_wk[:, 0], y1_wk[:, 1], y1_wk[:, 2], y2_wk,
            y1_cal, y2_cal, y3_cal,
            yoy_did_cal, yoy_did_wk,
            pr_0, pr_0 - st_z.pr_z[k, d_m1], pr_0 - st_z.pr_z[k, d_p1],
            pr_0 - st_z.pr_z[k, d_p2], pr_0 - st_z.pr_z[k, d_p3],
            pr_0 - st_z.pr_z[k, d_m7], pr_0 - st_z.pr_z[k, d_m14],
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28,
            aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            st_z.fp_del[fam, d], st_z.sp_del[st, d],
            tx_0, tx_0 - st_z.tx_z[st, d_m1], tx_0 - st_z.tx_z[st, d_m7],
            tx_0 - tx_avg7, tx_0 - tx_avg28, tx_avg7 - tx_avg28,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d],
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d],
            sierra_aug, sierra_to_sep1, t_yr, age_launch,
            st_z.mu_s[k], st_z.sd_s[k],
        ]),
    ]).astype(np.float32)
    return X_num, fam.astype(np.int32)


def train_predict_step15_per_store_rec(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 15 Pillar 1 Pure Per-Store (54 Store-Specialized) Z-Norm Recursive Quad:
      - `results/step15_ps_rec_lgbm_l2_{fold}.csv`
      - `results/step15_ps_rec_lgbm_h_{fold}.csv`
      - `results/step15_ps_rec_xgb_h_{fold}.csv`
      - `results/step15_ps_rec_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step15_ps_rec_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 15 Per-Store-Rec -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    st_va = panel.store_codes[s_va]
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    if st_z is None:
        st_z = build_prelaunch_clean_z_state(panel, cutoff, smoke=smoke)

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_stores = int(panel.store_codes.max()) + 1
    n_fams = int(panel.family_codes.max()) + 1
    school_fid = int(np.where(panel.families == "SCHOOL AND OFFICE SUPPLIES")[0][0])
    is_sch_va = panel.family_codes[s_va] == school_fid

    for st_id in range(n_stores):
        st_s = np.where((panel.store_codes == st_id) & (panel.family_codes != school_fid))[0].astype(np.int32)
        n_ss = len(st_s)
        loc_all = np.arange(n_ss, dtype=np.int32)
        mu_st = st_z.mu_s[st_s]
        sd_st = st_z.sd_s[st_s]
        ns_st = never_sold[st_s]
        fp_st = st_z.first_pos[st_s]

        Z_st_base = st_z.Z_full[st_s].copy()
        Z_st_base[:, cutoff + 1 :] = np.nan

        d_start = max(45, cutoff - 240) if smoke else 45
        all_d = np.arange(d_start, cutoff + 1, dtype=np.int32)
        all_d = all_d[(all_d < panel.eq_start) | (all_d > panel.eq_end)]
        if smoke:
            all_d = all_d[::2]

        s_grid = np.repeat(st_s, len(all_d))
        loc_grid = np.repeat(loc_all, len(all_d))
        d_grid = np.tile(all_d, n_ss)
        y_grid = Z_st_base[loc_grid, d_grid]
        fp_grid = fp_st[loc_grid]
        valid = np.isfinite(y_grid) & (d_grid >= fp_grid)

        s_tr = s_grid[valid]
        if len(s_tr) < 50:
            continue
        loc_tr = loc_grid[valid]
        d_tr = d_grid[valid]
        y_tr = np.clip(y_grid[valid], -5.0, 5.5).astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        X_num, fam_cat = make_s15_per_store_rec_features(panel, aux, st_z, Z_st_base, s_tr, loc_tr, d_tr)
        n_num = X_num.shape[1]
        X_lgb = np.hstack([X_num, fam_cat[:, None].astype(np.float32)])

        m_st = (st_va == st_id) & (~is_sch_va)
        s_st_map = {int(s): i for i, s in enumerate(st_s)}
        s_idx = np.array([s_st_map[int(s)] for s in s_va[m_st]], dtype=np.int32)
        h_idx = (ld_va[m_st] - 1).astype(np.int32)

        def _ps_rollout(predict_fn, mode: str) -> np.ndarray:
            Z_roll = Z_st_base.copy()
            out_log = np.zeros((n_ss, HORIZON), dtype=np.float64)
            for h_i, d_cur in enumerate(fut_days):
                d_v = np.full(n_ss, d_cur, dtype=np.int32)
                Xh_n, Xh_c = make_s15_per_store_rec_features(panel, aux, st_z, Z_roll, st_s, loc_all, d_v)
                if mode == "lgb":
                    Xh = np.hstack([Xh_n, Xh_c[:, None].astype(np.float32)])
                elif mode == "xgb":
                    Xh = _to_xgb_fam_df(Xh_n, Xh_c, n_fams)
                else:
                    Xh = pd.DataFrame(np.nan_to_num(Xh_n, nan=0.0), columns=[f"f{i}" for i in range(n_num)])
                    Xh["fam_cat"] = Xh_c.astype(np.int32)
                z_hat = np.clip(np.asarray(predict_fn(Xh), dtype=np.float64), -5.0, 5.5)
                y_hat = np.maximum(mu_st + sd_st * z_hat, 0.0)
                y_hat[ns_st] = 0.0
                Z_roll[:, d_cur] = ((y_hat - mu_st) / sd_st).astype(np.float32)
                out_log[:, h_i] = y_hat
            return out_log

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
                random_state=15100 + st_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_lgb, y_tr, sample_weight=w_tr, categorical_feature=[n_num])
            preds_log["lgbm_l2"][m_st] = _ps_rollout(m_l2.predict, "lgb")[s_idx, h_idx]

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
                random_state=15200 + st_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_lgb, y_tr, sample_weight=w_tr, categorical_feature=[n_num])
            preds_log["lgbm_h"][m_st] = _ps_rollout(m_lh.predict, "lgb")[s_idx, h_idx]

        if need_map["xgb_h"]:
            df_x = _to_xgb_fam_df(X_num, fam_cat, n_fams)
            m_x = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=1.8,
                tree_method="hist",
                enable_categorical=True,
                max_cat_to_onehot=4,
                max_bin=128,
                n_estimators=60 if smoke else 200,
                learning_rate=0.08 if smoke else 0.052,
                max_depth=6,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=15300 + st_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(df_x, y_tr, sample_weight=w_tr)
            preds_log["xgb_h"][m_st] = _ps_rollout(m_x.predict, "xgb")[s_idx, h_idx]

        if need_map["cat_h"]:
            df_c = pd.DataFrame(np.nan_to_num(X_num, nan=0.0), columns=[f"f{i}" for i in range(n_num)])
            df_c["fam_cat"] = fam_cat.astype(np.int32)
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.8",
                iterations=70 if smoke else 260,
                learning_rate=0.10 if smoke else 0.065,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=64,
                one_hot_max_size=40,
                random_seed=15400 + st_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(df_c, y_tr, sample_weight=w_tr, cat_features=["fam_cat"])
            preds_log["cat_h"][m_st] = _ps_rollout(m_c.predict, "cat")[s_idx, h_idx]

        if (st_id + 1) in (18, 36, 54):
            print(f"  {fold:10s} | Step 15 Per-Store-Rec {st_id + 1:2d}/54 stores ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step15_ps_rec_{k}_{fold}"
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
                f"  ==> {fold:10s} [s15_psr_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        m32 = ~is_sch_va
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S15_PER_ST_REC 32f] | RMSLE={np.sqrt(np.mean((q_log[m32] - act[m32]) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[m32 & (ld_va <= 8)] - act[m32 & (ld_va <= 8)]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[m32 & (ld_va >= 9)] - act[m32 & (ld_va >= 9)]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log[m32] - act[m32]):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 15 Per-Store-Rec sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
