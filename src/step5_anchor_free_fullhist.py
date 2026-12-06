"""Step 5: Anchor-Free Full-History (2013-2017) Multi-Paradigm Suite:
  1. Raw-Sales Compound-Poisson Tweedie (p=1.80, multiplicative log-link, RMSLE-equalized weights)
  2. Per-Family Direct Level-Space LGBM (33 specialist families x 2 horizon blocks, zero anchor bias, zero recursive drift)
  3. Global Anchor-Free Full-3.7yr Level-Space CatBoost & LGBM
All powered by brand-new Promo-Episode, Store Core-Basket Momentum, and 2-Year Seasonal (`lag728`) features!
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import (
    HORIZON,
    annual_peak_weights,
    fold_frame_v5,
    nonzero_rate,
    row_iqr,
    row_mean,
    row_median,
)
from .step3_direct_v5 import fit_tx_calendar_delta


# ---------------------------------------------------------------------------
# 1. NEW CAUSAL AUXILIARY SIGNALS: PROMO-EPISODE + STORE CORE-BASKET
# ---------------------------------------------------------------------------

def compute_step5_aux(panel: SimpleNamespace) -> SimpleNamespace:
    """Precompute promo-episode dynamics (from known promo) and store core-basket daily sales."""
    n_s, n_d = panel.n_series, panel.n_days
    on_p = (panel.promo > 0).astype(np.float32)

    run_len = np.zeros((n_s, n_d), dtype=np.float32)
    days_since_promo = np.full((n_s, n_d), 60.0, dtype=np.float32)
    cur_r = np.zeros(n_s, dtype=np.float32)
    cur_d = np.full(n_s, 60.0, dtype=np.float32)
    for t in range(n_d):
        m = on_p[:, t] > 0.5
        cur_r = np.where(m, np.minimum(cur_r + 1.0, 60.0), 0.0)
        cur_d = np.where(m, 0.0, np.minimum(cur_d + 1.0, 60.0))
        run_len[:, t] = cur_r
        days_since_promo[:, t] = cur_d

    pr_prev = np.concatenate([on_p[:, :1], on_p[:, :-1]], axis=1)
    pr_next = np.concatenate([on_p[:, 1:], on_p[:, -1:]], axis=1)
    promo_start = ((on_p > 0.5) & (pr_prev < 0.5)).astype(np.float32)
    promo_end = ((on_p < 0.5) & (pr_prev > 0.5)).astype(np.float32)
    promo_ending_tmrw = ((on_p > 0.5) & (pr_next < 0.5)).astype(np.float32)

    # Trailing 14-day promo intensity (known covariate)
    csum_p = np.cumsum(np.concatenate([np.zeros((n_s, 1), dtype=np.float32), panel.promo], axis=1), axis=1)
    idx_hi = np.arange(1, n_d + 1)
    idx_lo = np.maximum(idx_hi - 14, 0)
    promo_ma14 = ((csum_p[:, idx_hi] - csum_p[:, idx_lo]) / np.maximum(idx_hi - idx_lo, 1)[None, :]).astype(np.float32)

    # Store Core Basket daily sales (top 6 traffic-driving staple families)
    core_fams = {"GROCERY I", "BEVERAGES", "DAIRY", "PRODUCE", "CLEANING", "BREAD/BAKERY"}
    core_f_idx = {i for i, name in enumerate(panel.families) if name in core_fams}
    is_core = np.array([fc in core_f_idx for fc in panel.family_codes], dtype=bool)
    n_st = len(panel.store_index)
    core_store = np.full((n_st, n_d), np.nan, dtype=np.float32)
    for s in range(n_st):
        sm = (panel.store_codes == s) & is_core
        vals = panel.y[sm]
        cnt = np.isfinite(vals).sum(axis=0)
        core_store[s] = np.divide(
            np.nansum(vals, axis=0), cnt, out=np.full(n_d, np.nan, dtype=np.float32), where=cnt > 0
        )

    return SimpleNamespace(
        run_len=np.log1p(run_len).astype(np.float32),
        days_since_promo=np.log1p(days_since_promo).astype(np.float32),
        promo_start=promo_start,
        promo_end=promo_end,
        promo_ending_tmrw=promo_ending_tmrw,
        promo_ma14=promo_ma14,
        core_store=core_store,
    )


# ---------------------------------------------------------------------------
# 2. ANCHOR-FREE MULTI-SCALE FEATURE BUILDER (LEVEL-SPACE + 2-YEAR SEASONAL!)
# ---------------------------------------------------------------------------

def make_anchor_free_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    tx_cal_delta: np.ndarray,
    k: np.ndarray,
    d: np.ndarray,
    orig: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build rich LEVEL-SPACE features (zero anchor subtraction!) strictly causal at `orig`:
    - Multi-scale raw levels: 7d, 14d, 28d, 56d, 112d means/medians/IQRs/stds + 8 exact same-weekday lags
    - 1-year (`lag364`) AND 2-year (`lag728`) seasonal levels & YoY DiD (critical for Stores 18/25!)
    - Month-aligned lags (`pm1, pm2, pm3`)
    - Promo-Episode signals (`run_len, days_since_promo, promo_start, promo_end, promo_ma14`)
    - Store Core-Basket momentum + Family & Cluster-Family levels
    Returns (X, ref_scale_log) where the LAST 5 columns of X are categoricals:
      [store_code, family_code, cluster_code, state_code, type_code].
    """
    k = np.asarray(k, dtype=np.int32)
    d = np.asarray(d, dtype=np.int32)
    orig = np.asarray(orig, dtype=np.int32)
    lead = (d - orig).astype(np.int32)

    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]
    cf = panel.cluster_fam_codes[k]

    # Multi-scale trailing history ending at `orig`
    rec112_days = np.maximum(orig[:, None] - np.arange(112, dtype=np.int32), 0)
    rec112 = panel.y[k[:, None], rec112_days]
    rec56 = rec112[:, :56]
    rec28 = rec112[:, :28]
    rec14 = rec112[:, :14]
    rec7 = rec112[:, :7]

    avg28 = row_mean(rec28, 0.0)
    med28 = row_median(rec28, avg28)
    iqr28 = row_iqr(rec28)
    std28 = np.sqrt(row_mean((rec28 - avg28[:, None]) ** 2, 0.0))
    avg7 = row_mean(rec7, avg28)
    avg14 = row_mean(rec14, avg28)
    avg56 = row_mean(rec56, avg28)
    avg112 = row_mean(rec112, avg56)
    nz7 = nonzero_rate(rec7, 0.0)
    nz28 = nonzero_rate(rec28, 0.0)
    nz56 = nonzero_rate(rec56, nz28)
    dsls_v = np.log1p(panel.dsls[k, orig])

    # Last 3 days directly before orig (captures immediate shock/level)
    y_o0 = np.where(np.isfinite(rec7[:, 0]), rec7[:, 0], avg7)
    y_o1 = np.where(np.isfinite(rec7[:, 1]), rec7[:, 1], avg7)
    y_o2 = np.where(np.isfinite(rec7[:, 2]), rec7[:, 2], avg7)

    # 8 exact same-weekday lags <= orig
    fl = ((lead + 6) // 7) * 7
    same_days = np.maximum(d[:, None] - fl[:, None] - 7 * np.arange(8, dtype=np.int32), 0)
    same_v = panel.y[k[:, None], same_days]
    same_mean = row_mean(same_v, avg28)
    same_med = row_median(same_v, med28)
    same_nz = nonzero_rate(same_v, nz28)
    ew = np.where(np.isfinite(same_v), (0.50 ** np.arange(8))[None, :], 0.0)
    same_ema = np.where(
        ew.sum(axis=1) > 0,
        (ew * np.nan_to_num(same_v)).sum(axis=1) / np.maximum(ew.sum(axis=1), 1e-8),
        same_mean,
    )
    ref_scale = (0.50 * same_ema + 0.50 * same_med).astype(np.float32)
    sw_lags = [np.where(np.isfinite(same_v[:, i]), same_v[:, i], ref_scale) for i in range(6)]

    # Positive-only conditional level
    pos_same = panel.y_pos_only[k[:, None], same_days]
    pos_rec28 = panel.y_pos_only[k[:, None], rec112_days[:, :28]]
    pos_lvl = row_mean(pos_same, row_mean(pos_rec28, ref_scale))

    # Month-aligned lags (1, 2, 3 months ago, strictly <= orig)
    pm1 = panel.y[k, np.minimum(panel.prev_month_days[1][d], orig)]
    pm2 = panel.y[k, np.minimum(panel.prev_month_days[2][d], orig)]
    pm3 = panel.y[k, np.minimum(panel.prev_month_days[3][d], orig)]
    pm1 = np.where(np.isfinite(pm1), pm1, ref_scale)
    pm2 = np.where(np.isfinite(pm2), pm2, ref_scale)
    pm3 = np.where(np.isfinite(pm3), pm3, ref_scale)

    # 1-Year Seasonal (`lag364`) + YoY Difference-in-Differences
    yr1_days = np.maximum(d[:, None] - 364 + np.array([-7, 0, 7], dtype=np.int32), 0)
    yr1_ok = d[:, None] >= 371
    yr1_exact = np.where(d >= 364, panel.y[k, np.maximum(d - 364, 0)], np.nan)
    yr1_avg = row_mean(np.where(yr1_ok, panel.y[k[:, None], yr1_days], np.nan), np.nan)
    yr1_pre_days = np.maximum((orig - 364)[:, None] - np.arange(14, dtype=np.int32), 0)
    yr1_pre = row_mean(np.where(orig[:, None] >= 378, panel.y[k[:, None], yr1_pre_days], np.nan), np.nan)
    yoy1_did = np.where(np.isfinite(yr1_avg) & np.isfinite(yr1_pre), np.clip(yr1_avg - yr1_pre, -6.5, 6.5), 0.0)
    yr1_lvl = np.where(np.isfinite(yr1_exact), yr1_exact, np.where(np.isfinite(yr1_avg), yr1_avg, ref_scale))

    # 2-Year Seasonal (`lag728`) — rescues Store 18 & Store 25 closed in Aug 2016!
    yr2_days = np.maximum(d[:, None] - 728 + np.array([-7, 0, 7], dtype=np.int32), 0)
    yr2_ok = d[:, None] >= 735
    yr2_avg = row_mean(np.where(yr2_ok, panel.y[k[:, None], yr2_days], np.nan), np.nan)
    yr2_pre_days = np.maximum((orig - 728)[:, None] - np.arange(14, dtype=np.int32), 0)
    yr2_pre = row_mean(np.where(orig[:, None] >= 742, panel.y[k[:, None], yr2_pre_days], np.nan), np.nan)
    yoy2_did = np.where(np.isfinite(yr2_avg) & np.isfinite(yr2_pre), np.clip(yr2_avg - yr2_pre, -6.5, 6.5), 0.0)
    yr2_lvl = np.where(np.isfinite(yr2_avg), yr2_avg, yr1_lvl)

    # Family YoY DiD (for Sierra SCHOOL wave!)
    fam_yr1 = row_mean(np.where(yr1_ok, panel.family_daily[fam[:, None], yr1_days], np.nan), np.nan)
    fam_yr1_pre = row_mean(np.where(orig[:, None] >= 378, panel.family_daily[fam[:, None], yr1_pre_days], np.nan), np.nan)
    fam_yoy_did = np.where(np.isfinite(fam_yr1) & np.isfinite(fam_yr1_pre), np.clip(fam_yr1 - fam_yr1_pre, -5.0, 5.0), 0.0)

    # Cross-sectional levels & Store Core-Basket momentum
    fam_same = row_mean(panel.family_daily[fam[:, None], same_days[:, :4]], avg28)
    fam_28 = row_mean(panel.family_daily[fam[:, None], rec112_days[:, :28]], avg28)
    cf_same = row_mean(panel.cluster_fam_daily[cf[:, None], same_days[:, :4]], fam_same)
    st_28 = row_mean(panel.store_daily[st[:, None], rec112_days[:, :28]], avg28)
    st_7 = row_mean(panel.store_daily[st[:, None], rec112_days[:, :7]], st_28)
    core_28 = row_mean(aux.core_store[st[:, None], rec112_days[:, :28]], st_28)
    core_7 = row_mean(aux.core_store[st[:, None], rec112_days[:, :7]], core_28)

    # Series share inside store & inside family (ratio in log space = difference!)
    share_in_store = avg28 - st_28
    share_in_fam = avg28 - fam_28

    # Promo & Promo-Episode Dynamics (100% known future covariate!)
    pr_d = panel.promo[k, d]
    pr_prev = panel.promo[k, np.maximum(d - 1, 0)]
    pr_next = panel.promo[k, np.minimum(d + 1, panel.n_days - 1)]
    pr_same = panel.promo[k[:, None], same_days[:, :4]].mean(axis=1)
    pr_ma14 = aux.promo_ma14[k, d]
    pr_run = aux.run_len[k, d]
    pr_dsp = aux.days_since_promo[k, d]
    pr_st = aux.promo_start[k, d]
    pr_en = aux.promo_end[k, d]
    pr_tmrw = aux.promo_ending_tmrw[k, d]
    fam_pr_d = panel.family_promo_daily[fam, d]
    st_pr_d = panel.store_promo_daily[st, d]
    fam_pr_28 = panel.family_promo_daily[fam[:, None], rec112_days[:, :28]].mean(axis=1)

    # Transactions & Oil
    tx_28 = row_mean(panel.tx_log[st[:, None], rec112_days[:, :28]], 0.0)
    tx_7 = row_mean(panel.tx_log[st[:, None], rec112_days[:, :7]], tx_28)
    tx_cal = tx_cal_delta[st, d]
    oil_o = panel.oil_ma7[orig] / 50.0
    oil_tr = (panel.oil_ma7[orig] - panel.oil_ma28[orig]) / 10.0

    # Calendar, Holidays, Puente, Sierra
    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d]
    dte = panel.days_to_eom[d]
    sierra_aug = panel.is_sierra[k] * ((doy >= 210) & (doy <= 265)).astype(np.float32)

    X = np.column_stack([
        # Multi-scale levels & volatility (20)
        ref_scale, same_ema, same_med, same_mean, pos_lvl,
        avg7, avg14, avg28, med28, avg56, avg112, std28, iqr28,
        avg7 - avg28, avg28 - avg112, y_o0, y_o1, y_o2,
        nz7, nz28, nz56, same_nz, dsls_v,
        # Exact same-weekday lags (6)
        *sw_lags,
        # Monthly + 1yr + 2yr seasonal (9)
        pm1, pm2, pm3, yr1_lvl, yoy1_did, yr2_lvl, yoy2_did, fam_yoy_did,
        np.isfinite(yr1_exact).astype(np.float32),
        # Cross-sectional & Core Basket (8)
        fam_same, fam_28, cf_same, st_28, st_7 - st_28, core_7 - core_28,
        share_in_store, share_in_fam,
        # Promo & Promo-Episode (13)
        pr_d, pr_d - pr_same, pr_d - pr_ma14, pr_d - pr_prev, pr_d - pr_next,
        pr_ma14, pr_run, pr_dsp, pr_st, pr_en, pr_tmrw,
        fam_pr_d, fam_pr_d - fam_pr_28, st_pr_d,
        # Traffic & Oil (4)
        tx_28, tx_7 - tx_28, tx_cal, oil_o, oil_tr,
        # Calendar & Holiday (17)
        lead.astype(np.float32), dow,
        np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
        md.astype(np.float32), (md == 1).astype(np.float32), (md == 2).astype(np.float32),
        dte.astype(np.float32), (dte == 0).astype(np.float32),
        panel.is_payday[d].astype(np.float32), panel.days_since_payday[d],
        panel.national_day[d], panel.national_event[d], panel.local_day[st, d],
        panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
        panel.is_puente_sat[d], panel.is_puente_sun[d],
        sierra_aug,
        # LAST 5 COLUMNS = CATEGORICALS! (indices -5, -4, -3, -2, -1)
        st.astype(np.float32),
        fam.astype(np.float32),
        cl.astype(np.float32),
        panel.state_codes[k].astype(np.float32),
        panel.type_codes[k].astype(np.float32),
    ]).astype(np.float32)
    return X, ref_scale


# ---------------------------------------------------------------------------
# 3. TRAIN & PREDICT STEP 5 SUITE (4 DIVERSE ANCHOR-FREE MODELS PER FOLD)
# ---------------------------------------------------------------------------

def train_predict_step5_suite(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    fold: str,
    history_days: int = 1350,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache 4 Global Anchor-Free Full-3.7yr (2013-2017) models on `fold`:
      1. `step5_level_cat_{fold}.csv`   : Global Anchor-Free CatBoost (RMSE in level log1p)
      2. `step5_level_lgbm_{fold}.csv`  : Global Anchor-Free LightGBM (L2 in level log1p, native categoricals)
      3. `step5_level_xgb_{fold}.csv`   : Global Anchor-Free XGBoost (hist in level log1p)
      4. `step5_tweedie_raw_{fold}.csv` : Global Direct Raw-Sales Compound-Poisson Tweedie (p=1.80)
    All strictly causal, ZERO anchor subtraction, with Promo-Episode + Core-Basket + 2-yr seasonal (`lag728`)!
    """
    res_dir = panel.results_dir
    model_keys = ("level_cat", "level_lgbm", "level_xgb", "tweedie_raw")
    paths = {k: res_dir / f"step5_{k}_{fold}.csv" for k in model_keys}

    if (not smoke) and (not force_retrain) and all(p.exists() for p in paths.values()):
        print(f"{fold:11s} | Đã có đủ 4 file Step 5 -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(p) for k, p in paths.items()}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = d_va - cutoff

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    tx_cal = fit_tx_calendar_delta(panel, cutoff, smoke=smoke)

    preds = {k: np.zeros(len(frame), dtype=np.float64) for k in model_keys}
    all_s = np.arange(panel.n_series, dtype=np.int32)

    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in model_keys}

    for bi, (lo, hi) in enumerate(((1, 8), (9, 16))):
        t_b = time.time()
        mv = (ld_va >= lo) & (ld_va <= hi)
        if smoke:
            origs = sorted(set(
                list(range(cutoff - lo, cutoff - lo - 18, -6))
                + list(range(cutoff - lo - 24, max(95, cutoff - 600), -35))
            ), reverse=True)
            sample_leads = (lo, hi)
        else:
            # Full 3.7-year 2013-2017 history + dense recent + dense 1yr & 2yr anniversaries!
            origs = sorted(set(
                list(range(cutoff - lo, cutoff - lo - 24, -4))
                + list(range(cutoff - lo - 28, max(95, cutoff - history_days), -16))
                + list(range(cutoff - lo - 350, cutoff - lo - 386, -5))
                + list(range(cutoff - lo - 714, cutoff - lo - 750, -7))
            ), reverse=True)
            sample_leads = (lo, (lo + hi) // 2, hi)
        origs = [o for o in origs if o >= 95]

        ds_l, ks_l, os_l = [], [], []
        for o in origs:
            for l_c in sample_leads:
                dc = o + l_c
                if dc <= cutoff and not (panel.eq_start <= dc <= panel.eq_end):
                    ds_l.append(np.full(panel.n_series, dc, dtype=np.int32))
                    ks_l.append(all_s)
                    os_l.append(np.full(panel.n_series, o, dtype=np.int32))
        ds_a = np.concatenate(ds_l)
        ks_a = np.concatenate(ks_l)
        os_a = np.concatenate(os_l)
        y_log = panel.y[ks_a, ds_a]
        keep = np.isfinite(y_log)
        ds_k, ks_k, os_k = ds_a[keep], ks_a[keep], os_a[keep]
        y_log_k = y_log[keep].astype(np.float32)
        y_raw_k = np.expm1(y_log_k).astype(np.float32)

        X_tr, ref_tr = make_anchor_free_features(panel, aux, tx_cal, ks_k, ds_k, os_k)
        w_tr = annual_peak_weights(cutoff - ds_k)
        n_feat = X_tr.shape[1]
        cat_cols = [n_feat - 5, n_feat - 4, n_feat - 3, n_feat - 2, n_feat - 1]

        X_va, _ = make_anchor_free_features(
            panel, aux, tx_cal, s_va[mv], d_va[mv], np.full(int(mv.sum()), cutoff, dtype=np.int32)
        )

        # 1. Anchor-Free Full-3.7yr CatBoost (level log1p)
        if need_map["level_cat"]:
            m_cat = CatBoostRegressor(
                loss_function="RMSE",
                iterations=160 if smoke else 900,
                learning_rate=0.08 if smoke else 0.06,
                depth=7,
                l2_leaf_reg=8.0,
                border_count=128,
                random_seed=42 + bi,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_cat.fit(X_tr, y_log_k, sample_weight=w_tr)
            preds["level_cat"][mv] = np.maximum(m_cat.predict(X_va), 0.0)

        # 2. Anchor-Free Full-3.7yr LightGBM (level log1p, leaf-wise + native categoricals)
        if need_map["level_lgbm"]:
            m_lgb = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=160 if smoke else 850,
                learning_rate=0.06 if smoke else 0.035,
                num_leaves=63 if smoke else 111,
                min_child_samples=60,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=142 + bi,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lgb.fit(X_tr, y_log_k, sample_weight=w_tr, categorical_feature=cat_cols)
            preds["level_lgbm"][mv] = np.maximum(m_lgb.predict(X_va), 0.0)

        # 3. Anchor-Free Full-3.7yr XGBoost (hist, depth-wise in level log1p)
        if need_map["level_xgb"]:
            m_xgb = xgb.XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                n_estimators=160 if smoke else 750,
                learning_rate=0.06 if smoke else 0.035,
                max_depth=7,
                min_child_weight=50,
                subsample=0.80,
                colsample_bytree=0.72,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=242 + bi,
                n_jobs=-1,
                verbosity=0,
            )
            m_xgb.fit(X_tr, y_log_k, sample_weight=w_tr)
            preds["level_xgb"][mv] = np.maximum(m_xgb.predict(X_va), 0.0)

        # 4. Raw-Sales Compound-Poisson Tweedie (p=1.80) with RMSLE-equalized weights
        if need_map["tweedie_raw"]:
            scale_raw = 1.0 + np.expm1(np.clip(ref_tr, 0.0, 11.0))
            w_tw = (w_tr / (scale_raw ** 0.20)).astype(np.float32)
            m_tw = lgb.LGBMRegressor(
                objective="tweedie",
                tweedie_variance_power=1.80,
                n_estimators=140 if smoke else 700,
                learning_rate=0.06 if smoke else 0.04,
                num_leaves=63 if smoke else 95,
                min_child_samples=80,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=42 + bi,
                n_jobs=-1,
                verbosity=-1,
            )
            m_tw.fit(X_tr, y_raw_k, sample_weight=w_tw, categorical_feature=cat_cols)
            preds["tweedie_raw"][mv] = np.log1p(np.maximum(m_tw.predict(X_va), 0.0))

        print(
            f"  {fold:10s} | Global block h{lo}..{hi} ({len(y_log_k):,d} rows) xong sau {time.time() - t_b:.1f}s",
            flush=True,
        )

    # Mask never-sold series, save CSVs atomically, and print fold metrics!
    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in model_keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step5_{k}_{fold}"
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
            print(f"  ==> {fold:10s} [step5_{k:11s}] | RMSLE={sc:.5f} (h1..8={sc_e:.5f} | h9..16={sc_l:.5f})", flush=True)

    print(f"==> HOÀN TẤT {fold} Step 5 sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
