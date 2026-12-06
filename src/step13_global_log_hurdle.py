"""Step 13 (Pillar 3): Global Pooled Prelaunch-Clean Raw-Log1p Two-Stage Hurdle + Direct-Log (`Global-Log-Hurdle`).

Directly attacks the TWO blindspots that NO Z-Score model can solve:
  1. EXACT SHARED ZERO BOUNDARY (`y == 0.0` = 18.7% of total MSE, bias +0.2383!):
     In Z-score space, `y == 0` sits at a different arbitrary negative Z (`-mu_s / sd_s`) for every
     series, preventing global trees from learning the universal zero-activity boundary.
     In Raw `log1p` space (pooling 32 non-SCHOOL families = ~1.4M prelaunch-clean rows!), EVERY
     series shares the EXACT `y == 0.0` boundary -> Stage 1 binary classifier (`LGBM + XGB`) learns
     `P(y > 0)` with 32x more transition data (`dsls`, `nz7`, `nz28`, `tx_hat`, `promo`, holidays)!
  2. EXACT COMPETITION RMSLE OBJECTIVE (`log1p` space, ZERO `1/sd_s^2` distortion!) + ZERO `SCHOOL`
     TREE CONTAMINATION:
     Excludes `SCHOOL AND OFFICE SUPPLIES` from global tree fitting so SCHOOL's unique +400% August
     Sierra surge NEVER distorts August splits for the other 32 families (`LADIESWEAR`, `BOOKS`,
     `HOME CARE`, `GROCERY II`, `LINGERIE`, `CLEANING`!). `SCHOOL` is routed cleanly to Per-Family
     `S13_Pure_PFZ_Rec`!
  - Produces TWO genuinely orthogonal exact-`log1p` global engines (both ZERO live cross-store feedback!):
      - `gl_hurdle`: Recursive Two-Stage Hurdle `P(y > 0) * E[log1p(y) | y > 0]` (`LGBM + XGB` binary & pos)
      - `gl_direct`: Non-Recursive Direct-Stacked `h=1..16` Exact-`log1p` L2 + Huber (`LGBM + XGB`, 0 rollout!)
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean, row_median
from .step5_anchor_free_fullhist import compute_step5_aux
from .step11_clean_prelaunch_pfz import build_prelaunch_clean_z_state
from .step12_global_z_rec import CAT_NAMES, _to_xgb_df


def _make_global_log_rec_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Y_mat: np.ndarray,
    s_vec: np.ndarray,
    d_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build Raw-`log1p` causal recursive features + clean `anc_pos` baseline (for conditional positive residual).
    Uses exact `Y_mat` (`log1p` scale, prelaunch-masked) so `0.0` is universal across all 32 families!
    """
    k = s_vec
    d = d_vec
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    lags14 = Y_mat[k[:, None], d14]
    d28 = np.maximum(d[:, None] - np.arange(1, 29, dtype=np.int32)[None, :], 0)
    y28 = Y_mat[k[:, None], d28]
    wk_d = np.maximum(d[:, None] - np.array([21, 28, 35, 42, 49, 56], dtype=np.int32)[None, :], 0)
    wk_lags = Y_mat[k[:, None], wk_d]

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

    # Exact zero-activity features (universal across ALL 32 families in raw log1p space!)
    pos14 = (np.isfinite(lags14) & (lags14 > 1e-4)).astype(np.float32)
    pos28 = (np.isfinite(y28) & (y28 > 1e-4)).astype(np.float32)
    pos_sw = (np.isfinite(sw8) & (sw8 > 1e-4)).astype(np.float32)
    nz7 = pos14[:, :7].mean(axis=1)
    nz14 = pos14.mean(axis=1)
    nz28 = pos28.mean(axis=1)
    nz_sw = pos_sw.mean(axis=1)
    # Days since last positive sale strictly <= d-1 (computed fast from 28d window + panel.dsls!)
    has_pos28 = pos28.any(axis=1)
    first_p28 = np.argmax(pos28 > 0.5, axis=1).astype(np.float32) + 1.0
    dsls_est = np.where(has_pos28, first_p28, np.maximum(panel.dsls[k, np.maximum(d - 1, 0)], 29.0))

    # Positive-only conditional mean (anchor for Stage 2 E[y | y > 0]!)
    y28_pos = np.where(pos28 > 0.5, y28, np.nan)
    sw_pos = np.where(pos_sw > 0.5, sw8, np.nan)
    pos_avg28 = row_mean(y28_pos, np.maximum(st_z.mu_s[k], 0.5))
    pos_sw_m = row_mean(sw_pos, pos_avg28)
    anc_pos = (0.55 * pos_sw_m + 0.45 * pos_avg28).astype(np.float32)

    # Month-aligned & Exact Leap-Year Calendar Annual Lags (in log1p space, centered by avg28!)
    pm1 = Y_mat[k, panel.prev_month_days[1][d]]
    pm2 = Y_mat[k, panel.prev_month_days[2][d]]
    y1_wk = np.where(d >= 375, Y_mat[k, np.maximum(d - 364, 0)], np.nan)
    c1 = st_z.cal_yr[1][d]
    c2 = st_z.cal_yr[2][d]
    c3 = st_z.cal_yr[3][d]
    y1_cal = np.where(c1 >= 0, Y_mat[k, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Y_mat[k, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Y_mat[k, np.maximum(c3, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Y_mat[k[:, None], d_y1_pre], np.nan), np.nan)

    # Known promo & same-day tx_hat
    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st_z.end_h)
    d_p2 = np.minimum(d + 2, st_z.end_h)
    d_m7 = np.maximum(d - 7, 0)
    pr0 = st_z.pr_z[k, d]
    pr_raw0 = panel.promo[k, d]
    pr_ma7 = st_z.pr_ma7_c[k, d]
    pr_ma28 = st_z.pr_ma28_c[k, d]
    tx0 = st_z.tx_z[st, d]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d14[:, :7]], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28], tx_avg7)

    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    t_yr = (d.astype(np.float32) - 700.0) / 365.25
    age_l = np.log1p(np.maximum(d - st_z.first_pos[k], 0).astype(np.float32))

    # Centered local lags (`lag - avg28`) + absolute scale features (`avg28`, `sw_ema`, `anc_pos`, `mu_s`, `sd_s`)
    lags14_c = lags14 - avg28[:, None]
    wk_c = wk_lags - avg28[:, None]

    X_num = np.hstack([
        lags14_c,
        wk_c,
        np.column_stack([
            avg7, avg14, avg28, med28, std28, avg7 - avg14, avg7 - avg28,
            sw_mean, sw_med, sw_ema, sw_ema - avg28, anc_pos, pos_sw_m - pos_avg28,
            nz7, nz14, nz28, nz_sw, np.log1p(dsls_est),
            pm1 - avg28, pm2 - avg28, y1_wk - avg28, y1_cal - avg28, y2_cal - avg28, y3_cal - avg28,
            y1_cal - y1_pre, y1_wk - y1_pre,
            pr0, pr_raw0, pr0 - st_z.pr_z[k, d_m1], pr0 - st_z.pr_z[k, d_p1], pr0 - st_z.pr_z[k, d_p2], pr0 - st_z.pr_z[k, d_m7],
            pr_ma7, pr_ma28, pr0 - pr_ma7, pr0 - pr_ma28, aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            st_z.fp_del[fam, d], st_z.sp_del[st, d],
            tx0, tx0 - st_z.tx_z[st, d_m1], tx0 - st_z.tx_z[st, d_m7], tx0 - tx_avg7, tx0 - tx_avg28,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d],
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d], t_yr, age_l,
            st_z.mu_s[k], st_z.sd_s[k],
        ]),
    ]).astype(np.float32)

    X_cat = np.column_stack([
        fam, st, cl, panel.state_codes[k], panel.type_codes[k],
    ]).astype(np.int32)
    return X_num, X_cat, anc_pos


def _make_global_log_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Y_base: np.ndarray,
    s_vec: np.ndarray,
    orig_vec: np.ndarray,
    h_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal Raw-`log1p` Direct-Stacked (`h=1..16`) features + clean `sw_anc` baseline."""
    k = s_vec
    orig = orig_vec
    h = h_vec
    t = orig + h
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    offs = np.array([0, 1, 2, 3, 6, 7, 13, 14], dtype=np.int32)
    y_snap = Y_base[k[:, None], np.maximum(orig[:, None] - offs[None, :], 0)]
    d7_o = np.maximum(orig[:, None] - np.arange(0, 7, dtype=np.int32)[None, :], 0)
    d28_o = np.maximum(orig[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    y7_o = Y_base[k[:, None], d7_o]
    y28_o = Y_base[k[:, None], d28_o]
    avg7 = row_mean(y7_o, 0.0)
    avg28 = row_mean(y28_o, avg7)
    med28 = row_median(y28_o, avg28)
    std28 = np.sqrt(row_mean((y28_o - avg28[:, None]) ** 2, 0.0))

    pos28 = (np.isfinite(y28_o) & (y28_o > 1e-4)).astype(np.float32)
    nz14 = pos28[:, :14].mean(axis=1)
    nz28 = pos28.mean(axis=1)
    dsls_o = panel.dsls[k, orig]

    fl = ((h + 6) // 7) * 7
    sw_d = np.maximum((t - fl)[:, None] - 7 * np.arange(0, 8, dtype=np.int32)[None, :], 0)
    sw_v = Y_base[k[:, None], sw_d]
    sw_mean = row_mean(sw_v, avg28)
    sw_med = row_median(sw_v, sw_mean)
    ew = (0.50 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw_v), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_v)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)
    sw_anc = (0.50 * sw_ema + 0.50 * sw_med).astype(np.float32)
    nz_sw = (np.isfinite(sw_v) & (sw_v > 1e-4)).astype(np.float32).mean(axis=1)
    pr_sw4 = row_mean(st_z.pr_z[k[:, None], sw_d[:, :4]], 0.0)

    pm1_d = panel.prev_month_days[1][t]
    pm2_d = panel.prev_month_days[2][t]
    pm1 = np.where(pm1_d <= orig, Y_base[k, np.minimum(pm1_d, orig)], np.nan)
    pm2 = np.where(pm2_d <= orig, Y_base[k, np.minimum(pm2_d, orig)], np.nan)
    y1_wk = np.where((t >= 375) & (t - 364 <= orig), Y_base[k, np.maximum(t - 364, 0)], np.nan)
    c1 = st_z.cal_yr[1][t]
    c2 = st_z.cal_yr[2][t]
    c3 = st_z.cal_yr[3][t]
    y1_cal = np.where((c1 >= 0) & (c1 <= orig), Y_base[k, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Y_base[k, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Y_base[k, np.maximum(c3, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Y_base[k[:, None], d_y1_pre], np.nan), np.nan)

    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st_z.end_h)
    t_p2 = np.minimum(t + 2, st_z.end_h)
    t_m7 = np.maximum(t - 7, 0)
    pr0 = st_z.pr_z[k, t]
    pr_raw0 = panel.promo[k, t]
    pr_ma7 = st_z.pr_ma7_c[k, t]
    pr_ma28 = st_z.pr_ma28_c[k, t]
    tx0 = st_z.tx_z[st, t]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d7_o], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28_o], tx_avg7)

    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    t_yr = (t.astype(np.float32) - 700.0) / 365.25
    age_l = np.log1p(np.maximum(t - st_z.first_pos[k], 0).astype(np.float32))

    X_num = np.hstack([
        np.column_stack([h.astype(np.float32), (h <= 7).astype(np.float32)]),
        y_snap - sw_anc[:, None],
        sw_v - sw_anc[:, None],
        np.column_stack([
            sw_anc, avg7, avg28, med28, std28, avg7 - avg28, sw_ema - avg28,
            nz14, nz28, nz_sw, np.log1p(dsls_o),
            pm1 - sw_anc, pm2 - sw_anc, y1_wk - sw_anc, y1_cal - sw_anc, y2_cal - sw_anc, y3_cal - sw_anc,
            y1_cal - y1_pre, y1_wk - y1_pre,
            pr0, pr_raw0, pr0 - st_z.pr_z[k, t_m1], pr0 - st_z.pr_z[k, t_p1], pr0 - st_z.pr_z[k, t_p2], pr0 - pr_sw4,
            pr_ma7, pr_ma28, pr0 - pr_ma7, pr0 - pr_ma28, aux.run_len[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            st_z.fp_del[fam, t], st_z.sp_del[st, t],
            tx0, tx0 - st_z.tx_z[st, t_m1], tx0 - st_z.tx_z[st, t_m7], tx0 - tx_avg7, tx0 - tx_avg28,
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t],
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t], t_yr, age_l,
            st_z.mu_s[k], st_z.sd_s[k],
        ]),
    ]).astype(np.float32)

    X_cat = np.column_stack([
        fam, st, cl, panel.state_codes[k], panel.type_codes[k],
    ]).astype(np.int32)
    return X_num, X_cat, sw_anc


def train_predict_step13_global_log_hurdle(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 13 Pillar 3 Global Pooled Exact-Log1p Suite (32 non-SCHOOL clean pool!):
      - `results/step13_gl_hurdle_{fold}.csv`  (Recursive Two-Stage Hurdle `P(y>0) * E[y|y>0]`, LGBM+XGB!)
      - `results/step13_gl_direct_{fold}.csv`  (Non-Recursive Direct-Stacked `h=1..16` Exact-Log1p L2+Huber!)
    Note: `SCHOOL AND OFFICE SUPPLIES` is excluded from global tree training (zero August split
    contamination!) and filled cleanly with `0.0` placeholder here — Step 13 stacker routes `SCHOOL`
    exclusively to Per-Family specialists (`S13_Pure_PFZ_Rec` / `S11_g3`).
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("gl_hurdle", "gl_direct")
    paths = {k: res_dir / f"step13_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 2 file Step 13 Global-Log (Hurdle + Direct) -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t0 = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0

    school_fid = int(np.where(panel.families == "SCHOOL AND OFFICE SUPPLIES")[0][0])
    non_school_s = np.where(panel.family_codes != school_fid)[0].astype(np.int32)
    is_sch_va = panel.family_codes[s_va] == school_fid

    if st_z is None:
        st_z = build_prelaunch_clean_z_state(panel, cutoff, smoke=smoke)
    Y_base = st_z.Y_clean.copy()
    Y_base[:, cutoff + 1 :] = np.nan

    cat_bounds = [
        int(panel.family_codes.max()) + 1,
        len(panel.store_index),
        int(panel.cluster_codes.max()) + 1,
        int(panel.state_codes.max()) + 1,
        int(panel.type_codes.max()) + 1,
    ]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    # ==========================================================================
    # ENGINE A: GLOBAL TWO-STAGE HURDLE IN EXACT RAW LOG1P SPACE (32 FAMILIES!)
    # ==========================================================================
    if need_map["gl_hurdle"]:
        th = time.time()
        all_d = np.arange(45, cutoff + 1, dtype=np.int32)
        all_d = all_d[(all_d < panel.eq_start) | (all_d > panel.eq_end)]
        if smoke:
            tr_days = all_d[all_d >= max(45, cutoff - 180)][::3]
        else:
            tr_days = np.concatenate([all_d[all_d < cutoff - 420][::2], all_d[all_d >= cutoff - 420]])

        s_grid = np.repeat(non_school_s, len(tr_days))
        d_grid = np.tile(tr_days, len(non_school_s))
        y_grid = Y_base[s_grid, d_grid]
        valid = np.isfinite(y_grid) & (d_grid >= st_z.first_pos[s_grid])
        s_tr, d_tr = s_grid[valid], d_grid[valid]
        y_tr = y_grid[valid].astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        X_num, X_cat, anc_pos_tr = _make_global_log_rec_features(panel, aux, st_z, Y_base, s_tr, d_tr)
        n_num = X_num.shape[1]
        X_lgb = np.hstack([X_num, X_cat.astype(np.float32)])
        cat_cols = list(range(n_num, n_num + len(CAT_NAMES)))
        y_bin = (y_tr > 1e-4).astype(np.int32)
        pos_m = y_bin == 1
        y_res_pos = np.clip(y_tr[pos_m] - anc_pos_tr[pos_m], -4.5, 4.5)
        print(f"  {fold:10s} | [Step13 Global-Log-Hurdle] n_all={len(y_tr):,d} n_pos={int(pos_m.sum()):,d} ({time.time()-th:.1f}s)", flush=True)

        # Stage 1: Binary P(y > 0) (LGBM + XGB)
        clf_l = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=80 if smoke else 500,
            learning_rate=0.08 if smoke else 0.050,
            num_leaves=63 if smoke else 127,
            min_child_samples=80,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=15001,
            n_jobs=-1,
            verbosity=-1,
        )
        clf_l.fit(X_lgb, y_bin, sample_weight=w_tr, categorical_feature=cat_cols)

        # Stage 2: Conditional Positive Residual `E[y - anc_pos | y > 0]` (LGBM L2 + LGBM Huber + XGB L2)
        reg_l2 = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=80 if smoke else 650,
            learning_rate=0.08 if smoke else 0.045,
            num_leaves=63 if smoke else 127,
            min_child_samples=80,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=15002,
            n_jobs=-1,
            verbosity=-1,
        )
        reg_l2.fit(X_lgb[pos_m], y_res_pos, sample_weight=w_tr[pos_m], categorical_feature=cat_cols)

        reg_lh = lgb.LGBMRegressor(
            objective="huber",
            alpha=1.2,
            n_estimators=80 if smoke else 650,
            learning_rate=0.08 if smoke else 0.050,
            num_leaves=63 if smoke else 127,
            min_child_samples=80,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=15003,
            n_jobs=-1,
            verbosity=-1,
        )
        reg_lh.fit(X_lgb[pos_m], y_res_pos, sample_weight=w_tr[pos_m], categorical_feature=cat_cols)
        del X_lgb

        df_x_pos = _to_xgb_df(X_num[pos_m], X_cat[pos_m], cat_bounds)
        reg_x = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            max_bin=128,
            n_estimators=70 if smoke else 400,
            learning_rate=0.08 if smoke else 0.050,
            max_depth=6 if smoke else 7,
            min_child_weight=60,
            subsample=0.80,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=15004,
            n_jobs=-1,
            verbosity=0,
        )
        reg_x.fit(df_x_pos, y_res_pos, sample_weight=w_tr[pos_m])
        del df_x_pos, X_num, X_cat

        # Clean own-series recursive Hurdle rollout (ZERO cross-store feedback!)
        Y_sim = Y_base.copy()
        pmat = np.zeros((panel.n_series, HORIZON), dtype=np.float64)
        for hi in range(HORIZON):
            dt = cutoff + 1 + hi
            Xn, Xc, anc_p = _make_global_log_rec_features(panel, aux, st_z, Y_sim, non_school_s, np.full(len(non_school_s), dt, dtype=np.int32))
            Xl = np.hstack([Xn, Xc.astype(np.float32)])
            p_pos = clf_l.predict_proba(Xl)[:, 1]
            res_p = (reg_l2.predict(Xl) + reg_lh.predict(Xl) + reg_x.predict(_to_xgb_df(Xn, Xc, cat_bounds))) / 3.0
            y_pos_hat = np.maximum(anc_p + np.clip(res_p, -4.5, 4.5), 0.0)
            y_hat = np.maximum(p_pos * y_pos_hat, 0.0)
            y_hat[never_sold[non_school_s]] = 0.0
            pmat[non_school_s, hi] = y_hat
            Y_sim[non_school_s, dt] = y_hat

        p_log = np.maximum(pmat[s_va, ld_va - 1], 0.0)
        p_log[never_sold[s_va] | is_sch_va] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step13_gl_hurdle_{fold}"
        df_h = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
        if not smoke:
            tmp = paths["gl_hurdle"].with_suffix(".tmp")
            df_h.to_csv(tmp, index=False)
            tmp.replace(paths["gl_hurdle"])
        out_dfs["gl_hurdle"] = df_h
        if act is not None:
            m32 = ~is_sch_va
            sc32 = float(np.sqrt(np.mean((p_log[m32] - act[m32]) ** 2)))
            sc_e = float(np.sqrt(np.mean((p_log[m32 & (ld_va <= 8)] - act[m32 & (ld_va <= 8)]) ** 2)))
            sc_l = float(np.sqrt(np.mean((p_log[m32 & (ld_va >= 9)] - act[m32 & (ld_va >= 9)]) ** 2)))
            print(
                f"  ==> {fold:10s} [gl_hurdle (32f)] | RMSLE={sc32:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log[m32] - act[m32]):+.4f} ({time.time()-th:.1f}s)",
                flush=True,
            )

    # ==========================================================================
    # ENGINE B: GLOBAL DIRECT-STACKED EXACT-LOG1P RESIDUAL (32 FAMILIES, 0 ROLLOUT!)
    # ==========================================================================
    if need_map["gl_direct"]:
        td = time.time()
        if smoke:
            orig_arr = np.array(sorted(set(list(range(cutoff - 16, max(60, cutoff - 180), -30)) + [cutoff - 8])), dtype=np.int32)
        else:
            base_o = list(range(cutoff - 16, max(60, cutoff - 420), -11)) + list(range(cutoff - 431, 60, -26))
            recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= 60]
            anniv_o = [o for o in range(cutoff - 350, max(60, cutoff - 390), -8)]
            orig_arr = np.array(sorted(set(base_o + recent_o + anniv_o)), dtype=np.int32)

        h_arr = np.arange(1, HORIZON + 1, dtype=np.int32)
        o_p = np.repeat(orig_arr, HORIZON)
        h_p = np.tile(h_arr, len(orig_arr))
        t_p = o_p + h_p
        ok = (t_p <= cutoff) & ((t_p < panel.eq_start) | (t_p > panel.eq_end))
        o_p, h_p, t_p = o_p[ok], h_p[ok], t_p[ok]

        s_grid = np.repeat(non_school_s, len(o_p))
        o_grid = np.tile(o_p, len(non_school_s))
        h_grid = np.tile(h_p, len(non_school_s))
        t_grid = np.tile(t_p, len(non_school_s))
        y_grid = Y_base[s_grid, t_grid]
        valid = np.isfinite(y_grid) & (t_grid >= st_z.first_pos[s_grid])

        s_tr, o_tr, h_tr, t_tr = s_grid[valid], o_grid[valid], h_grid[valid], t_grid[valid]
        y_tr = y_grid[valid].astype(np.float32)
        w_tr = annual_peak_weights(cutoff - t_tr).astype(np.float32)

        X_num, X_cat, anc_tr = _make_global_log_dir_features(panel, aux, st_z, Y_base, s_tr, o_tr, h_tr)
        y_res = np.clip(y_tr - anc_tr, -4.5, 4.5)
        n_num = X_num.shape[1]
        X_lgb = np.hstack([X_num, X_cat.astype(np.float32)])
        cat_cols = list(range(n_num, n_num + len(CAT_NAMES)))
        print(f"  {fold:10s} | [Step13 Global-Log-Direct] X_tr=({len(y_tr):,d}, {n_num}+{len(CAT_NAMES)}cat) ({time.time()-td:.1f}s)", flush=True)

        m_l2 = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=80 if smoke else 700,
            learning_rate=0.08 if smoke else 0.045,
            num_leaves=63 if smoke else 127,
            min_child_samples=80,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=15101,
            n_jobs=-1,
            verbosity=-1,
        )
        m_l2.fit(X_lgb, y_res, sample_weight=w_tr, categorical_feature=cat_cols)

        m_lh = lgb.LGBMRegressor(
            objective="huber",
            alpha=1.2,
            n_estimators=80 if smoke else 700,
            learning_rate=0.08 if smoke else 0.050,
            num_leaves=63 if smoke else 127,
            min_child_samples=80,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=15102,
            n_jobs=-1,
            verbosity=-1,
        )
        m_lh.fit(X_lgb, y_res, sample_weight=w_tr, categorical_feature=cat_cols)
        del X_lgb

        df_x = _to_xgb_df(X_num, X_cat, cat_bounds)
        m_x = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            max_bin=128,
            n_estimators=70 if smoke else 420,
            learning_rate=0.08 if smoke else 0.050,
            max_depth=6 if smoke else 7,
            min_child_weight=60,
            subsample=0.80,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=15103,
            n_jobs=-1,
            verbosity=0,
        )
        m_x.fit(df_x, y_res, sample_weight=w_tr)
        del df_x, X_num, X_cat

        Xn_va, Xc_va, anc_va = _make_global_log_dir_features(panel, aux, st_z, Y_base, s_va, np.full(len(s_va), cutoff, dtype=np.int32), ld_va)
        Xl_va = np.hstack([Xn_va, Xc_va.astype(np.float32)])
        res_va = (m_l2.predict(Xl_va) + m_lh.predict(Xl_va) + m_x.predict(_to_xgb_df(Xn_va, Xc_va, cat_bounds))) / 3.0
        p_log = np.maximum(anc_va + np.clip(res_va, -4.5, 4.5), 0.0)
        p_log[never_sold[s_va] | is_sch_va] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step13_gl_direct_{fold}"
        df_d = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
        if not smoke:
            tmp = paths["gl_direct"].with_suffix(".tmp")
            df_d.to_csv(tmp, index=False)
            tmp.replace(paths["gl_direct"])
        out_dfs["gl_direct"] = df_d
        if act is not None:
            m32 = ~is_sch_va
            sc32 = float(np.sqrt(np.mean((p_log[m32] - act[m32]) ** 2)))
            sc_e = float(np.sqrt(np.mean((p_log[m32 & (ld_va <= 8)] - act[m32 & (ld_va <= 8)]) ** 2)))
            sc_l = float(np.sqrt(np.mean((p_log[m32 & (ld_va >= 9)] - act[m32 & (ld_va >= 9)]) ** 2)))
            print(
                f"  ==> {fold:10s} [gl_direct (32f)] | RMSLE={sc32:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log[m32] - act[m32]):+.4f} ({time.time()-td:.1f}s)",
                flush=True,
            )

    for k in keys:
        if k not in out_dfs:
            out_dfs[k] = pd.read_csv(paths[k])

    print(f"==> HOÀN TẤT {fold} Step 13 Global-Log (Hurdle + Direct) sau {time.time()-t0:.1f}s\n", flush=True)
    return out_dfs
