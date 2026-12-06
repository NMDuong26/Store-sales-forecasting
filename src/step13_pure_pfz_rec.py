"""Step 13 (Pillar 1): Pure Feedback-Free Prelaunch-Clean Leap-Year PF-ZNorm Recursive Quad (`Pure-PFZ-Rec`).

Directly upgrades our #1 & #2 highest-LB-cosine paradigms (`S8 cos=+0.465`, `S7 cos=+0.281`)
with ALL proven zero-cliff hygiene fixes while strictly keeping ZERO live cross-store feedback:
  1. Causal Pre-Launch Zero Masking (`250,887` fake pre-POS-launch zeros -> NaN strictly <= cutoff!).
  2. Exact Leap-Year Calendar Annual Lags (`d-365`, `d-731`, `d-1096`) + 3-day YoY DiD + `sierra_to_sep1`.
  3. Same-Day Forecasted Store Traffic (`tx_hat_z`, `val_RMSLE ~ 0.055`) ONLY — ZERO live cross-store
     hierarchy rollout feedback (eliminates `+0.012` late-horizon drift!) and ZERO Macro-OOF cliff!
  4. Dual-Loss Drift-Free Quad-Engine (NO Extra-Trees):
      - `lgbm_l2`  (LightGBM L2 regression — Step 7 `+0.281` symmetry)
      - `lgbm_h`   (LightGBM Huber 1.8 — Step 8 `+0.465` robustness)
      - `xgb_h`    (XGBoost Pseudo-Huber 1.8 — zero drift)
      - `cat_h`    (CatBoost Huber 1.8 — symmetric oblivious trees)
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


def make_s13_pure_pfz_rec_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Z_fam: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    d_vec: np.ndarray,
) -> np.ndarray:
    """Pure Per-Family Z-Norm features (own-series lags + leap-year cal + promo + tx_hat ONLY; 0 live hierarchy!)."""
    k = s_vec
    loc = loc_vec
    d = d_vec
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    # 1. Series own Z-lags (strictly <= d-1)
    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    lags14 = Z_fam[loc[:, None], d14]
    d15_28 = np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32)[None, :], 0)
    lags15_28 = Z_fam[loc[:, None], d15_28]
    d28 = np.concatenate([d14, d15_28], axis=1)
    d7 = d14[:, :7]

    wk_d = np.maximum(d[:, None] - np.array([21, 28, 35, 42, 49, 56], dtype=np.int32)[None, :], 0)
    wk_lags = Z_fam[loc[:, None], wk_d]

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

    # 2. Month-aligned & Exact Leap-Year Calendar Annual Lags (d-365, d-731, d-1096!)
    pm1 = Z_fam[loc, panel.prev_month_days[1][d]]
    pm2 = Z_fam[loc, panel.prev_month_days[2][d]]
    pm3 = Z_fam[loc, panel.prev_month_days[3][d]]

    y1_wk_d = np.maximum(d[:, None] - np.array([364, 371, 357], dtype=np.int32)[None, :], 0)
    y1_wk = np.where((d >= 375)[:, None], Z_fam[loc[:, None], y1_wk_d], np.nan)
    y2_wk = np.where(d >= 735, Z_fam[loc, np.maximum(d - 728, 0)], np.nan)

    c1 = st_z.cal_yr[1][d]
    c2 = st_z.cal_yr[2][d]
    c3 = st_z.cal_yr[3][d]
    y1_cal = np.where(c1 >= 0, Z_fam[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Z_fam[loc, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Z_fam[loc, np.maximum(c3, 0)], np.nan)

    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Z_fam[loc[:, None], d_y1_pre], np.nan), np.nan)
    yoy_did_cal = y1_cal - y1_pre
    yoy_did_wk = y1_wk[:, 0] - y1_pre

    # 3. Promo trajectory + multi-day anticipation + centered MA7/MA28 + episode
    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st_z.end_h)
    d_p2 = np.minimum(d + 2, st_z.end_h)
    d_p3 = np.minimum(d + 3, st_z.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr_0 = st_z.pr_z[k, d]
    pr_ma7 = st_z.pr_ma7_c[k, d]
    pr_ma28 = st_z.pr_ma28_c[k, d]

    # 4. Same-day forecasted store traffic (`tx_hat_z`) + local momentum (ONLY clean exogenous!)
    tx_0 = st_z.tx_z[st, d]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d7], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28], tx_avg7)

    # 5. Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown, Series age since launch
    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = panel.is_sierra[k] * in_b2s * ((doy - 244.0) / 30.0)
    t_yr = (d.astype(np.float32) - 700.0) / 365.25
    age_launch = np.log1p(np.maximum(d - st_z.first_pos[k], 0).astype(np.float32))

    X = np.hstack([
        lags14,
        lags15_28,
        wk_lags,
        np.column_stack([
            avg7_z, avg14_z, avg28_z, std28_z, avg7_z - avg14_z, avg7_z - avg28_z,
            sw_mean, sw_med, sw_ema, sw_ema - avg28_z, nz7, nz28,
            pm1, pm2, pm3,
        ]),
        y1_wk,
        np.column_stack([y2_wk, y1_cal, y2_cal, y3_cal, yoy_did_wk, yoy_did_cal, t_yr, age_launch]),
        np.column_stack([
            pr_0, pr_0 - st_z.pr_z[k, d_m1], pr_0 - st_z.pr_z[k, d_p1], pr_0 - st_z.pr_z[k, d_p2],
            pr_0 - st_z.pr_z[k, d_p3], pr_0 - st_z.pr_z[k, d_m7], st_z.pr_z[k, d_m14],
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28,
            aux.run_len[k, d], aux.days_since_promo[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            st_z.fp_del[fam, d], st_z.sp_del[st, d],
        ]),
        np.column_stack([
            tx_0, tx_0 - st_z.tx_z[st, d_m1], tx_0 - st_z.tx_z[st, d_m7],
            tx_0 - tx_avg7, tx_0 - tx_avg28, tx_avg7 - tx_avg28,
        ]),
        np.column_stack([
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow,
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d],
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d], sierra_aug, sierra_to_sep1,
            st_z.mu_s[k], st_z.sd_s[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X


def train_predict_step13_pure_pfz_rec(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 13 Pillar 1 Pure Feedback-Free Prelaunch-Clean PF-ZNorm Recursive Quad:
      - `results/step13_pfz_rec_lgbm_l2_{fold}.csv`
      - `results/step13_pfz_rec_lgbm_h_{fold}.csv`
      - `results/step13_pfz_rec_xgb_h_{fold}.csv`
      - `results/step13_pfz_rec_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step13_pfz_rec_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 13 Pure-PFZ-Rec -> nạp từ cache!", flush=True)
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

    if st_z is None:
        st_z = build_prelaunch_clean_z_state(panel, cutoff, smoke=smoke)

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        mu_f = st_z.mu_s[fam_s]
        sd_f = st_z.sd_s[fam_s]
        ns_f = never_sold[fam_s]
        fp_f = st_z.first_pos[fam_s]

        Z_fam_base = st_z.Z_full[fam_s].copy()
        Z_fam_base[:, cutoff + 1 :] = np.nan

        d_start = max(45, cutoff - 240) if smoke else 45
        all_d = np.arange(d_start, cutoff + 1, dtype=np.int32)
        all_d = all_d[(all_d < panel.eq_start) | (all_d > panel.eq_end)]
        if smoke:
            all_d = all_d[::2]

        s_grid = np.repeat(fam_s, len(all_d))
        loc_grid = np.repeat(loc_all, len(all_d))
        d_grid = np.tile(all_d, n_fs)
        y_grid = Z_fam_base[loc_grid, d_grid]
        fp_grid = fp_f[loc_grid]
        valid = np.isfinite(y_grid) & (d_grid >= fp_grid)

        s_tr, loc_tr, d_tr = s_grid[valid], loc_grid[valid], d_grid[valid]
        y_tr = np.clip(y_grid[valid], -4.5, 7.5)
        w_tr = annual_peak_weights(cutoff - d_tr)
        if len(y_tr) == 0 or float(np.std(y_tr)) < 1e-7:
            continue

        X_tr = make_s13_pure_pfz_rec_features(panel, aux, st_z, Z_fam_base, s_tr, loc_tr, d_tr)

        m_f = f_va == fam_id
        s_map = np.full(panel.n_series, -1, dtype=np.int32)
        s_map[fam_s] = loc_all
        s_idx = s_map[s_va[m_f]]
        h_idx = ld_va[m_f] - 1

        def _pure_z_rollout(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Z_sim = Z_fam_base.copy()
            pred_mat = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_fs, day_t, dtype=np.int32)
                X_h = make_s13_pure_pfz_rec_features(panel, aux, st_z, Z_sim, fam_s, loc_all, d_vec)
                if fill_nan_zero:
                    X_h = np.nan_to_num(X_h, nan=0.0)
                z_hat = np.clip(predict_fn(X_h), -4.5, 7.5)
                y_hat = np.maximum(mu_f + sd_f * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                pred_mat[:, hi] = y_hat
                Z_sim[:, day_t] = (y_hat - mu_f) / sd_f
            return pred_mat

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
                random_state=13100 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_l2"][m_f] = _pure_z_rollout(m_l2.predict, fill_nan_zero=False)[s_idx, h_idx]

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
                random_state=13200 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_h"][m_f] = _pure_z_rollout(m_lh.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["xgb_h"]:
            m_x = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=1.8,
                tree_method="hist",
                max_bin=128,
                n_estimators=60 if smoke else 200,
                learning_rate=0.08 if smoke else 0.052,
                max_depth=6,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=13300 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb_h"][m_f] = _pure_z_rollout(m_x.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["cat_h"]:
            X_tr_c = np.nan_to_num(X_tr, nan=0.0)
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.8",
                iterations=80 if smoke else 320,
                learning_rate=0.10 if smoke else 0.060,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=13400 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(X_tr_c, y_tr, sample_weight=w_tr)
            preds_log["cat_h"][m_f] = _pure_z_rollout(m_c.predict, fill_nan_zero=True)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 13 Pure-PFZ-Rec {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step13_pfz_rec_{k}_{fold}"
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
                f"  ==> {fold:10s} [s13_rec_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S13_PFZ_REC_Q ] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 13 Pure-PFZ-Rec sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
