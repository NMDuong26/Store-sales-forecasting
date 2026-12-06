"""Step 15 (Pillar 2): Pure Per-Store (54 Store-Specialized) Z-Norm Direct-Stacked Multi-Horizon Quad (`Per-Store-Direct`).

Non-recursive (ZERO rollout!) counterpart to `Per-Store-Rec`:
  - 54 store-specialized Direct-Stacked `(origin, h=1..16)` models pooling 33 Z-normalized families inside each store!
  - Native `family_code` categoricals in LightGBM, XGBoost, and CatBoost (`one_hot_max_size=40`).
  - Full modern causal feature suite: origin snapshot lags + same-weekday-of-target lags + exact leap-year annual lags
    (`d-365/731/1096`) + YoY DiD + target-day promo/anticipation + target-day `tx_hat_z` + local/national holidays!
  - 4 Drift-Free Engines: `lgbm_l2`, `lgbm_h (alpha=1.8)`, `xgb_h (slope=1.8)`, `cat_h (delta=1.8)`.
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
from .step15_per_store_rec import _to_xgb_fam_df


def make_s15_per_store_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Z_st: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    o_vec: np.ndarray,
    h_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-Store Direct-Stacked Z-Norm causal features (sales strictly <= origin `o`; known exogenous at `t=o+h`)."""
    k = s_vec
    loc = loc_vec
    o = o_vec
    h = h_vec
    t = o + h
    st = panel.store_codes[k]
    fam = panel.family_codes[k]

    # 1. Origin snapshot Z-lags strictly <= origin o
    d14_o = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    z_snap = Z_st[loc[:, None], d14_o]
    d28_o = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    z28_o = Z_st[loc[:, None], d28_o]

    avg7_z = row_mean(z_snap[:, :7], 0.0)
    avg14_z = row_mean(z_snap, avg7_z)
    avg28_z = row_mean(z28_o, avg14_z)
    std28_z = np.sqrt(row_mean((z28_o - avg28_z[:, None]) ** 2, 0.0))

    # 2. Same-weekday-of-target Z-lags strictly <= origin o
    k_wk = ((h + 6) // 7).astype(np.int32)
    sw_d = np.column_stack([np.maximum(t - 7 * (k_wk + j), 0) for j in range(6)])
    sw_v = Z_st[loc[:, None], sw_d]
    sw_mean = row_mean(sw_v, avg28_z)
    sw_med = row_median(sw_v, sw_mean)
    ew = (0.55 ** np.arange(6, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw_v), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_v)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)

    z_zero_thr = (1e-4 - st_z.mu_s[k]) / st_z.sd_s[k]
    nz7 = np.nanmean((z_snap[:, :7] > z_zero_thr[:, None]).astype(np.float32), axis=1)
    nz28 = np.nanmean((z28_o > z_zero_thr[:, None]).astype(np.float32), axis=1)
    nz_sw = np.nanmean((sw_v > z_zero_thr[:, None]).astype(np.float32), axis=1)

    # 3. Month-aligned & Exact Leap-Year Calendar Annual Lags at target t
    pm1 = Z_st[loc, np.minimum(panel.prev_month_days[1][t], o)]
    pm2 = Z_st[loc, np.minimum(panel.prev_month_days[2][t], o)]
    pm3 = Z_st[loc, np.minimum(panel.prev_month_days[3][t], o)]

    y1_wk = np.where(t >= 375, Z_st[loc, np.maximum(t - 364, 0)], np.nan)
    y1_wk_p7 = np.where(t >= 375, Z_st[loc, np.maximum(t - 371, 0)], np.nan)
    y1_wk_m7 = np.where(t >= 375, Z_st[loc, np.maximum(t - 357, 0)], np.nan)
    y2_wk = np.where(t >= 735, Z_st[loc, np.maximum(t - 728, 0)], np.nan)

    c1 = st_z.cal_yr[1][t]
    c2 = st_z.cal_yr[2][t]
    c3 = st_z.cal_yr[3][t]
    y1_cal = np.where(c1 >= 0, Z_st[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Z_st[loc, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Z_st[loc, np.maximum(c3, 0)], np.nan)

    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Z_st[loc[:, None], d_y1_pre], np.nan), np.nan)
    yoy_did_cal = y1_cal - y1_pre
    yoy_did_wk = y1_wk - y1_pre

    # 4. Known promo at target t + anticipation + episodes
    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st_z.end_h)
    t_p2 = np.minimum(t + 2, st_z.end_h)
    t_p3 = np.minimum(t + 3, st_z.end_h)
    t_m7 = np.maximum(t - 7, 0)
    pr_0 = st_z.pr_z[k, t]
    pr_ma7 = st_z.pr_ma7_c[k, t]
    pr_ma28 = st_z.pr_ma28_c[k, t]
    pr_sw4 = row_mean(st_z.pr_z[k[:, None], sw_d[:, :4]], 0.0)

    # 5. Same-day forecasted store traffic (`tx_hat_z`) at target t
    tx_0 = st_z.tx_z[st, t]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d14_o[:, :7]], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28_o], tx_avg7)

    # 6. Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown at target t
    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = panel.is_sierra[k] * in_b2s * ((doy - 244.0) / 30.0)
    t_yr = (t.astype(np.float32) - 700.0) / 365.25
    age_launch = np.log1p(np.maximum(t - st_z.first_pos[k], 0).astype(np.float32))

    X_num = np.hstack([
        np.column_stack([h.astype(np.float32), (h <= 7).astype(np.float32)]),
        z_snap,
        sw_v,
        np.column_stack([
            avg7_z, avg14_z, avg28_z, std28_z,
            avg7_z - avg28_z, sw_mean, sw_med, sw_ema, sw_ema - avg28_z,
            nz7, nz28, nz_sw,
            pm1, pm2, pm3,
            y1_wk, y1_wk_p7, y1_wk_m7, y2_wk,
            y1_cal, y2_cal, y3_cal,
            yoy_did_cal, yoy_did_wk,
            pr_0, pr_0 - st_z.pr_z[k, t_m1], pr_0 - st_z.pr_z[k, t_p1],
            pr_0 - st_z.pr_z[k, t_p2], pr_0 - st_z.pr_z[k, t_p3], pr_0 - pr_sw4,
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28,
            aux.run_len[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            st_z.fp_del[fam, t], st_z.sp_del[st, t],
            tx_0, tx_0 - st_z.tx_z[st, t_m1], tx_0 - st_z.tx_z[st, t_m7],
            tx_0 - tx_avg7, tx_0 - tx_avg28, tx_avg7 - tx_avg28,
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t],
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t],
            sierra_aug, sierra_to_sep1, t_yr, age_launch,
            st_z.mu_s[k], st_z.sd_s[k],
        ]),
    ]).astype(np.float32)
    return X_num, fam.astype(np.int32)


def train_predict_step15_per_store_direct(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 15 Pillar 2 Pure Per-Store (54 Store-Specialized) Z-Norm Direct-Stacked Quad:
      - `results/step15_ps_dir_lgbm_l2_{fold}.csv`
      - `results/step15_ps_dir_lgbm_h_{fold}.csv`
      - `results/step15_ps_dir_xgb_h_{fold}.csv`
      - `results/step15_ps_dir_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step15_ps_dir_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 15 Per-Store-Direct -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    st_va = panel.store_codes[s_va]
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    if st_z is None:
        st_z = build_prelaunch_clean_z_state(panel, cutoff, smoke=smoke)

    if smoke:
        orig_arr = np.array(sorted(set(list(range(cutoff - 16, max(60, cutoff - 180), -28)) + [cutoff - 8])), dtype=np.int32)
    else:
        base_o = list(range(cutoff - 16, max(60, cutoff - 380), -9)) + list(range(cutoff - 395, 60, -24))
        recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= 60]
        anniv_o = [o for o in range(cutoff - 350, max(60, cutoff - 390), -7)]
        orig_arr = np.array(sorted(set(base_o + recent_o + anniv_o)), dtype=np.int32)

    h_arr = np.arange(1, HORIZON + 1, dtype=np.int32)
    o_p = np.repeat(orig_arr, HORIZON)
    h_p = np.tile(h_arr, len(orig_arr))
    t_p = o_p + h_p
    ok = (t_p <= cutoff) & ((t_p < panel.eq_start) | (t_p > panel.eq_end))
    o_p, h_p, t_p = o_p[ok], h_p[ok], t_p[ok]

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
        fp_st = st_z.first_pos[st_s]
        Z_st_base = st_z.Z_full[st_s].copy()
        Z_st_base[:, cutoff + 1 :] = np.nan

        s_grid = np.repeat(st_s, len(o_p))
        loc_grid = np.repeat(loc_all, len(o_p))
        o_grid = np.tile(o_p, n_ss)
        h_grid = np.tile(h_p, n_ss)
        t_grid = np.tile(t_p, n_ss)
        y_grid = Z_st_base[loc_grid, t_grid]
        fp_grid = fp_st[loc_grid]
        valid = np.isfinite(y_grid) & (t_grid >= fp_grid)

        s_tr = s_grid[valid]
        if len(s_tr) < 50:
            continue
        loc_tr = loc_grid[valid]
        o_tr = o_grid[valid]
        h_tr = h_grid[valid]
        t_tr = t_grid[valid]
        y_tr = np.clip(y_grid[valid], -5.0, 5.5).astype(np.float32)
        w_tr = annual_peak_weights(cutoff - t_tr).astype(np.float32)

        X_num, fam_cat = make_s15_per_store_dir_features(panel, aux, st_z, Z_st_base, s_tr, loc_tr, o_tr, h_tr)
        n_num = X_num.shape[1]
        X_lgb = np.hstack([X_num, fam_cat[:, None].astype(np.float32)])

        m_st = (st_va == st_id) & (~is_sch_va)
        s_st_map = {int(s): i for i, s in enumerate(st_s)}
        s_vs = s_va[m_st]
        loc_vs = np.array([s_st_map[int(s)] for s in s_vs], dtype=np.int32)
        o_vs = np.full(len(s_vs), cutoff, dtype=np.int32)
        h_vs = ld_va[m_st]
        mu_vs = st_z.mu_s[s_vs]
        sd_vs = st_z.sd_s[s_vs]

        Xv_num, Xv_cat = make_s15_per_store_dir_features(panel, aux, st_z, Z_st_base, s_vs, loc_vs, o_vs, h_vs)
        Xv_lgb = np.hstack([Xv_num, Xv_cat[:, None].astype(np.float32)])

        if need_map["lgbm_l2"]:
            m_l2 = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=60 if smoke else 240,
                learning_rate=0.08 if smoke else 0.048,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=15500 + st_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_lgb, y_tr, sample_weight=w_tr, categorical_feature=[n_num])
            preds_log["lgbm_l2"][m_st] = np.maximum(mu_vs + sd_vs * np.clip(m_l2.predict(Xv_lgb), -5.0, 5.5), 0.0)

        if need_map["lgbm_h"]:
            m_lh = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.8,
                n_estimators=60 if smoke else 240,
                learning_rate=0.08 if smoke else 0.050,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=15600 + st_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_lgb, y_tr, sample_weight=w_tr, categorical_feature=[n_num])
            preds_log["lgbm_h"][m_st] = np.maximum(mu_vs + sd_vs * np.clip(m_lh.predict(Xv_lgb), -5.0, 5.5), 0.0)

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
                random_state=15700 + st_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(df_x, y_tr, sample_weight=w_tr)
            preds_log["xgb_h"][m_st] = np.maximum(mu_vs + sd_vs * np.clip(m_x.predict(_to_xgb_fam_df(Xv_num, Xv_cat, n_fams)), -5.0, 5.5), 0.0)

        if need_map["cat_h"]:
            df_c = pd.DataFrame(np.nan_to_num(X_num, nan=0.0), columns=[f"f{i}" for i in range(n_num)])
            df_c["fam_cat"] = fam_cat.astype(np.int32)
            df_cv = pd.DataFrame(np.nan_to_num(Xv_num, nan=0.0), columns=[f"f{i}" for i in range(n_num)])
            df_cv["fam_cat"] = Xv_cat.astype(np.int32)
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.8",
                iterations=70 if smoke else 260,
                learning_rate=0.10 if smoke else 0.065,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=64,
                one_hot_max_size=40,
                random_seed=15800 + st_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(df_c, y_tr, sample_weight=w_tr, cat_features=["fam_cat"])
            preds_log["cat_h"][m_st] = np.maximum(mu_vs + sd_vs * np.clip(m_c.predict(df_cv), -5.0, 5.5), 0.0)

        if (st_id + 1) in (18, 36, 54):
            print(f"  {fold:10s} | Step 15 Per-Store-Dir {st_id + 1:2d}/54 stores ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step15_ps_dir_{k}_{fold}"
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
                f"  ==> {fold:10s} [s15_psd_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        m32 = ~is_sch_va
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S15_PER_ST_DIR 32f] | RMSLE={np.sqrt(np.mean((q_log[m32] - act[m32]) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[m32 & (ld_va <= 8)] - act[m32 & (ld_va <= 8)]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[m32 & (ld_va >= 9)] - act[m32 & (ld_va >= 9)]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log[m32] - act[m32]):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 15 Per-Store-Direct sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
