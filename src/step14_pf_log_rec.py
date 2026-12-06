"""Step 14 (Pillar 1): Pure Feedback-Free Prelaunch-Clean Per-Family Raw-Log1p Residual Recursive Quad (`PF-Log-Rec`).

Directly upgrades our #2 highest-LB-cosine paradigm (`S2 RecPF_v2`, cos_14D = +0.3392 — untouched for 11 steps!)
by bringing ALL modern zero-cliff hygiene upgrades into EXACT competition `log1p` space (ZERO `1/sd_s^2` Z-score distortion!):
  1. Exact `log1p` residual target (`y_log - anc_rec`), where `anc_rec = 0.55 * sw_ema + 0.45 * avg28`
     computed strictly from causal prelaunch-masked own-series `log1p` lags (<= d-1).
  2. Causal Pre-Launch Zero Masking (`250,887` fake pre-POS-launch zeros -> NaN strictly <= cutoff!).
  3. Exact Leap-Year Calendar Annual Lags (`d-365`, `d-731`, `d-1096`) + YoY DiD + `sierra_to_sep1`.
  4. Same-Day Forecasted Store Traffic (`tx_hat_z`) ONLY — ZERO live cross-store hierarchy feedback!
  5. Drift-Free Quad-Engine (NO Extra-Trees!):
      - `lgbm_l2`  (LightGBM L2 regression in exact `log1p` space)
      - `lgbm_h`   (LightGBM Huber `alpha=1.2` in `log1p` units)
      - `xgb_h`    (XGBoost Pseudo-Huber `slope=1.2`)
      - `cat_h`    (CatBoost Huber `delta=1.2`)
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


def make_s14_pf_log_rec_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Y_fam: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    d_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-Family Raw-`log1p` causal recursive features + clean `anc_rec` baseline (0 live hierarchy!)."""
    k = s_vec
    loc = loc_vec
    d = d_vec
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    # 1. Own-series exact log1p lags (strictly <= d-1)
    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    lags14 = Y_fam[loc[:, None], d14]
    d15_28 = np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32)[None, :], 0)
    lags15_28 = Y_fam[loc[:, None], d15_28]
    d28 = np.concatenate([d14, d15_28], axis=1)
    d7 = d14[:, :7]

    wk_d = np.maximum(d[:, None] - np.array([21, 28, 35, 42, 49, 56], dtype=np.int32)[None, :], 0)
    wk_lags = Y_fam[loc[:, None], wk_d]

    y28 = np.hstack([lags14, lags15_28])
    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg28 = row_mean(y28, avg14)
    med28 = row_median(y28, avg28)
    std28 = np.sqrt(row_mean((y28 - avg28[:, None]) ** 2, 0.0))

    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], wk_lags])
    sw_mean = row_mean(sw8, avg28)
    sw_med = row_median(sw8, sw_mean)
    ew = (0.55 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw8), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw8)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)

    # Static per-series mean centering in exact log1p units (ZERO moving-anchor rollout drift & ZERO 1/sd_s distortion!)
    mu_c = st_z.mu_s[k].astype(np.float32)
    anc_rec = mu_c

    pos14 = (np.isfinite(lags14) & (lags14 > 1e-4)).astype(np.float32)
    pos28 = (np.isfinite(y28) & (y28 > 1e-4)).astype(np.float32)
    nz7 = pos14[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)
    has_pos28 = pos28.any(axis=1)
    first_p28 = np.argmax(pos28 > 0.5, axis=1).astype(np.float32) + 1.0
    dsls_est = np.where(has_pos28, first_p28, np.maximum(panel.dsls[k, np.maximum(d - 1, 0)], 29.0))

    # 2. Month-aligned & Exact Leap-Year Calendar Annual Lags (centered by anc_rec!)
    pm1 = Y_fam[loc, panel.prev_month_days[1][d]]
    pm2 = Y_fam[loc, panel.prev_month_days[2][d]]
    pm3 = Y_fam[loc, panel.prev_month_days[3][d]]

    y1_wk_d = np.maximum(d[:, None] - np.array([364, 371, 357], dtype=np.int32)[None, :], 0)
    y1_wk = np.where((d >= 375)[:, None], Y_fam[loc[:, None], y1_wk_d], np.nan)
    y2_wk = np.where(d >= 735, Y_fam[loc, np.maximum(d - 728, 0)], np.nan)

    c1 = st_z.cal_yr[1][d]
    c2 = st_z.cal_yr[2][d]
    c3 = st_z.cal_yr[3][d]
    y1_cal = np.where(c1 >= 0, Y_fam[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Y_fam[loc, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Y_fam[loc, np.maximum(c3, 0)], np.nan)

    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Y_fam[loc[:, None], d_y1_pre], np.nan), np.nan)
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
    pr_raw0 = panel.promo[k, d]
    pr_ma7 = st_z.pr_ma7_c[k, d]
    pr_ma28 = st_z.pr_ma28_c[k, d]

    # 4. Same-day forecasted store traffic (`tx_hat_z`) ONLY
    tx_0 = st_z.tx_z[st, d]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d7], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28], tx_avg7)

    # 5. Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown, Series age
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
        lags14 - anc_rec[:, None],
        wk_lags - anc_rec[:, None],
        np.column_stack([
            anc_rec, avg7, avg14, avg28, med28, std28,
            avg7 - avg28, avg14 - avg28, sw_mean - anc_rec, sw_med - anc_rec, sw_ema - avg28,
            nz7, nz28, np.log1p(dsls_est),
            pm1 - anc_rec, pm2 - anc_rec, pm3 - anc_rec,
            y1_wk[:, 0] - anc_rec, y1_wk[:, 1] - anc_rec, y1_wk[:, 2] - anc_rec, y2_wk - anc_rec,
            y1_cal - anc_rec, y2_cal - anc_rec, y3_cal - anc_rec,
            yoy_did_cal, yoy_did_wk,
            pr_0, pr_raw0, pr_0 - st_z.pr_z[k, d_m1], pr_0 - st_z.pr_z[k, d_p1],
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
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X, anc_rec


def train_predict_step14_pf_log_rec(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 14 Pillar 1 Pure Per-Family Raw-Log1p Residual Recursive Quad:
      - `results/step14_pf_log_rec_lgbm_l2_{fold}.csv`
      - `results/step14_pf_log_rec_lgbm_h_{fold}.csv`
      - `results/step14_pf_log_rec_xgb_h_{fold}.csv`
      - `results/step14_pf_log_rec_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step14_pf_log_rec_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 14 PF-Log-Rec -> nạp từ cache!", flush=True)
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

    # Prelaunch-masked exact log1p matrix strictly <= cutoff
    Y_full = st_z.Y_clean.copy().astype(np.float32)
    Y_full[:, cutoff + 1 :] = np.nan

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        ns_f = never_sold[fam_s]
        fp_f = st_z.first_pos[fam_s]

        Y_fam_base = Y_full[fam_s].copy()

        d_start = max(45, cutoff - 240) if smoke else 45
        all_d = np.arange(d_start, cutoff + 1, dtype=np.int32)
        all_d = all_d[(all_d < panel.eq_start) | (all_d > panel.eq_end)]
        if smoke:
            all_d = all_d[::2]

        s_grid = np.repeat(fam_s, len(all_d))
        loc_grid = np.repeat(loc_all, len(all_d))
        d_grid = np.tile(all_d, n_fs)
        y_grid = Y_fam_base[loc_grid, d_grid]
        fp_grid = fp_f[loc_grid]
        valid = np.isfinite(y_grid) & (d_grid >= fp_grid)

        s_tr = s_grid[valid]
        if len(s_tr) < 20:
            continue
        loc_tr = loc_grid[valid]
        d_tr = d_grid[valid]
        y_raw_tr = y_grid[valid].astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        X_tr, anc_tr = make_s14_pf_log_rec_features(panel, aux, st_z, Y_fam_base, s_tr, loc_tr, d_tr)
        y_tr = np.clip(y_raw_tr - anc_tr, -4.5, 4.5).astype(np.float32)

        m_f = f_va == fam_id
        s_f_map = {int(s): i for i, s in enumerate(fam_s)}
        s_idx = np.array([s_f_map[int(s)] for s in s_va[m_f]], dtype=np.int32)
        h_idx = (ld_va[m_f] - 1).astype(np.int32)

        def _pure_log_rollout(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Y_roll = Y_fam_base.copy()
            out_log = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for h_i, d_cur in enumerate(fut_days):
                d_v = np.full(n_fs, d_cur, dtype=np.int32)
                Xh, anch = make_s14_pf_log_rec_features(panel, aux, st_z, Y_roll, fam_s, loc_all, d_v)
                if fill_nan_zero:
                    Xh = np.nan_to_num(Xh, nan=0.0)
                res_hat = np.clip(np.asarray(predict_fn(Xh), dtype=np.float64), -4.5, 4.5)
                y_hat = np.maximum(anch + res_hat, 0.0)
                y_hat[ns_f] = 0.0
                Y_roll[:, d_cur] = y_hat.astype(np.float32)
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
                random_state=14100 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_l2"][m_f] = _pure_log_rollout(m_l2.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["lgbm_h"]:
            m_lh = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.2,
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
                random_state=14200 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_h"][m_f] = _pure_log_rollout(m_lh.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["xgb_h"]:
            m_x = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=1.2,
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
                random_state=14300 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb_h"][m_f] = _pure_log_rollout(m_x.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["cat_h"]:
            X_tr_c = np.nan_to_num(X_tr, nan=0.0)
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.2",
                iterations=80 if smoke else 320,
                learning_rate=0.10 if smoke else 0.060,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=14400 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(X_tr_c, y_tr, sample_weight=w_tr)
            preds_log["cat_h"][m_f] = _pure_log_rollout(m_c.predict, fill_nan_zero=True)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 14 PF-Log-Rec {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step14_pf_log_rec_{k}_{fold}"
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
                f"  ==> {fold:10s} [s14_rec_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S14_PF_LOG_REC] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 14 PF-Log-Rec sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
