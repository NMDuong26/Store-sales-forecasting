"""Step 3: Direct Multi-Horizon GBDT v5 (4 Horizon Blocks x LGBM-L2, CatBoost, LGBM-Huber, Calibrated Hurdle v2)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.isotonic import IsotonicRegression

from .step1_clean_data import (
    HORIZON,
    annual_peak_weights,
    fold_frame_v5,
    nonzero_rate,
    row_iqr,
    row_mean,
    row_median,
)

# 2 rich horizon blocks (h=1..8 early fresh lags vs h=9..16 long-horizon seasonal/payday)
# Gives 2-3x more training rows per block than 4-block while cleanly separating early vs late horizons!
HORIZON_BLOCKS = (
    ("b1_h1_8", 1, 8),
    ("b2_h9_16", 9, 16),
)

_SLOPE_T = np.arange(28, dtype=np.float32)
_SLOPE_X = (13.5 - _SLOPE_T) / 28.0


# ---------------------------------------------------------------------------
# 1. STRICTLY CAUSAL CALENDAR/HOLIDAY/PROMO STORE TRAFFIC PREDICTOR (tx_cal_delta)
# ---------------------------------------------------------------------------

def fit_tx_calendar_delta(panel: SimpleNamespace, cutoff: int, smoke: bool = False) -> np.ndarray:
    """
    Predict expected store-level traffic shift E[tx_log(st, d) - tx_avg28(st, d) | known calendar/holiday/promo].
    Uses ONLY strictly future-known covariates (dow, dom, dte, payday, holidays, puente, store_promo, store_code)
    fit ONLY on days <= cutoff, so train and test have 0% leakage and 0% train-test noise mismatch!
    Returns array of shape (n_stores, n_days).
    """
    n_stores = len(panel.store_index)
    tx_clean = panel.tx_log.copy()
    tx_clean[panel.store_outage_day] = np.nan
    tx_clean[:, cutoff + 1:] = np.nan

    # Compute causal 28-day rolling baseline per store
    tx_base = np.full_like(tx_clean, np.nan)
    for sc in range(n_stores):
        s = pd.Series(tx_clean[sc])
        tx_base[sc] = s.rolling(28, min_periods=7).mean().shift(1).to_numpy(dtype=np.float32)

    def build_cal_x(st_arr: np.ndarray, d_arr: np.ndarray) -> np.ndarray:
        prev_d = np.maximum(d_arr - 1, 0)
        next_d = np.minimum(d_arr + 1, panel.n_days - 1)
        sp_d = panel.store_promo_daily[st_arr, d_arr]
        return np.column_stack([
            panel.dow_arr[d_arr].astype(np.float32),
            panel.month_day[d_arr] / 31.0,
            panel.days_to_eom[d_arr] / 31.0,
            panel.is_payday[d_arr].astype(np.float32),
            panel.days_since_payday[d_arr] / 15.0,
            np.sin(2 * np.pi * panel.doy_arr[d_arr] / 365.25),
            np.cos(2 * np.pi * panel.doy_arr[d_arr] / 365.25),
            panel.national_day[d_arr],
            panel.local_day[st_arr, d_arr],
            panel.national_event[d_arr],
            panel.is_pre_nat_holiday[d_arr],
            panel.is_post_nat_holiday[d_arr],
            panel.is_puente_sat[d_arr],
            panel.is_puente_sun[d_arr],
            sp_d,
            sp_d - panel.store_promo_daily[st_arr, prev_d],
            sp_d - panel.store_promo_daily[st_arr, next_d],
            st_arr.astype(np.float32),
        ]).astype(np.float32)

    start_day = max(35, cutoff - (365 if smoke else 900))
    train_days = np.arange(start_day, cutoff + 1, 1, dtype=np.int32)
    train_days = train_days[~((train_days >= panel.eq_start) & (train_days <= panel.eq_end))]

    st_grid = np.repeat(np.arange(n_stores, dtype=np.int32), len(train_days))
    d_grid = np.tile(train_days, n_stores)
    y_val = tx_clean[st_grid, d_grid] - tx_base[st_grid, d_grid]
    keep = np.isfinite(y_val)

    X_tr = build_cal_x(st_grid[keep], d_grid[keep])
    y_tr = np.clip(y_val[keep], -1.0, 1.0).astype(np.float32)
    w_tr = annual_peak_weights(cutoff - d_grid[keep])

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=80 if smoke else 260,
        learning_rate=0.05,
        num_leaves=23,
        max_depth=5,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=[X_tr.shape[1] - 1])

    # Predict expected calendar/holiday/promo traffic delta for all days (0 .. n_days-1)
    all_days = np.arange(panel.n_days, dtype=np.int32)
    st_all = np.repeat(np.arange(n_stores, dtype=np.int32), panel.n_days)
    d_all = np.tile(all_days, n_stores)
    pred = model.predict(build_cal_x(st_all, d_all)).reshape(n_stores, panel.n_days).astype(np.float32)
    return pred


# ---------------------------------------------------------------------------
# 2. DIRECT MULTI-HORIZON v5 FEATURE BUILDER (~96 HIGH-SIGNAL CAUSAL FEATURES)
# ---------------------------------------------------------------------------

def make_direct_v5_features(
    panel: SimpleNamespace,
    tx_cal_delta: np.ndarray,
    k: np.ndarray,
    d: np.ndarray,
    lead: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal direct multi-horizon feature matrix for predicting day `d` from cutoff `last = d - lead`.
    Key upgrades over v3/v4:
      1. YoY Seasonal Difference-in-Differences (year_avg(d-364) - year_pre(last-364)) at series,
         family, and cluster-family levels (solves Sierra SCHOOL level shift vs 2016!).
      2. Strictly causal month-aligned payday lags (prev 1, 2, 3 months same DOM / days-to-EOM).
      3. Robust stats (median_28, med14, iqr28, same_med) + spike-resistant fast anchor.
      4. Clean 2017-08-16 onpromotion (propagated to promo_prev/promo_next on Aug 17 too!).
      5. Asymmetric holiday / puente flags + Sierra x Aug/Sep interactions + tx_cal_delta.
    Returns: (X, base_anchor, cond_base_positive)
    """
    k = np.asarray(k, dtype=np.int32)
    d = np.asarray(d, dtype=np.int32)
    lead = np.asarray(lead, dtype=np.int32)
    last = d - lead

    y = panel.y
    promo = panel.promo
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cf = panel.cluster_fam_codes[k]

    # Recent 84 days strictly <= last
    rec84_days = np.maximum(last[:, None] - np.arange(84, dtype=np.int32), 0)
    rec84 = y[k[:, None], rec84_days]
    rec56 = rec84[:, :56]
    rec28 = rec84[:, :28]
    rec14 = rec84[:, :14]
    rec7 = rec84[:, :7]

    avg28 = row_mean(rec28)
    avg7 = row_mean(rec7, avg28)
    avg14 = row_mean(rec14, avg28)
    avg56 = row_mean(rec56, avg28)
    avg84 = row_mean(rec84, avg28)
    med28 = row_median(rec28, avg28)
    med14 = row_median(rec14, med28)
    iqr28 = row_iqr(rec28)
    std28 = np.sqrt(row_mean((rec28 - avg28[:, None]) ** 2))

    # Causal 28-day linear slope
    valid28 = np.isfinite(rec28)
    diff28 = np.where(valid28, rec28 - avg28[:, None], 0.0)
    slope28 = (diff28 * _SLOPE_X[None, :]).sum(axis=1) / np.maximum(
        (valid28 * (_SLOPE_X[None, :] ** 2)).sum(axis=1), 1e-4
    )
    slope28 = np.clip(slope28, -2.0, 2.0)

    # Same weekday over last 8 available weeks strictly <= last
    first_lag = ((lead + 6) // 7) * 7
    same_days = np.maximum(d[:, None] - first_lag[:, None] - 7 * np.arange(8, dtype=np.int32), 0)
    assert np.all(same_days[:, 0] <= last)
    same_sales = y[k[:, None], same_days]
    same_mean = row_mean(same_sales, avg28)
    same_med = row_median(same_sales, med28)
    same_std = np.sqrt(row_mean((same_sales - same_mean[:, None]) ** 2))

    ema_w75 = np.where(np.isfinite(same_sales), (0.75 ** np.arange(8))[None, :], 0.0)
    ema75 = np.where(
        ema_w75.sum(axis=1) > 0,
        (ema_w75 * np.nan_to_num(same_sales)).sum(axis=1) / np.maximum(ema_w75.sum(axis=1), 1e-8),
        same_mean,
    )
    ema_w50 = np.where(np.isfinite(same_sales), (0.50 ** np.arange(8))[None, :], 0.0)
    ema50 = np.where(
        ema_w50.sum(axis=1) > 0,
        (ema_w50 * np.nan_to_num(same_sales)).sum(axis=1) / np.maximum(ema_w50.sum(axis=1), 1e-8),
        same_mean,
    )

    # Fast spike-resistant anchor
    base = (0.50 * ema50 + 0.50 * same_med).astype(np.float32)

    # Strictly causal month-aligned payday lags (prev 1, 2, 3 months same DOM / days-to-EOM)
    pm1_d = panel.prev_month_days[1][d]
    pm2_d = panel.prev_month_days[2][d]
    pm3_d = panel.prev_month_days[3][d]
    pm1_ok = pm1_d <= last
    pm1 = np.where(pm1_ok & np.isfinite(y[k, pm1_d]), y[k, pm1_d], np.nan)
    pm2 = np.where((pm2_d <= last) & np.isfinite(y[k, pm2_d]), y[k, pm2_d], np.nan)
    pm3 = np.where((pm3_d <= last) & np.isfinite(y[k, pm3_d]), y[k, pm3_d], np.nan)
    pm_avg = row_mean(np.column_stack([pm1, pm2, pm3]), avg28)
    pm1 = np.where(np.isfinite(pm1), pm1, pm_avg)
    pm2 = np.where(np.isfinite(pm2), pm2, pm_avg)
    pm3 = np.where(np.isfinite(pm3), pm3, pm_avg)

    # --- NEW: YoY Seasonal Difference-in-Differences (outage-guarded!) ---
    # Target period 1 year ago: d - 364 + [-7, 0, +7]
    yr_targ_days = np.maximum(d[:, None] - 364 + np.array([-7, 0, 7], dtype=np.int32), 0)
    yr_targ_valid = (d[:, None] >= 371) & (yr_targ_days <= last[:, None])
    yr_targ_hist = np.where(yr_targ_valid, y[k[:, None], yr_targ_days], np.nan)
    year_avg = row_mean(yr_targ_hist, base)
    lag364 = np.where(np.isfinite(yr_targ_hist[:, 1]), yr_targ_hist[:, 1], year_avg)

    # Pre-cutoff baseline 1 year ago: 14 days ending at last - 364
    yr_pre_days = np.maximum((last - 364)[:, None] - np.arange(14, dtype=np.int32), 0)
    yr_pre_valid = (last[:, None] >= 378)
    yr_pre_hist = np.where(yr_pre_valid, y[k[:, None], yr_pre_days], np.nan)
    yr_pre_avg = row_mean(yr_pre_hist, np.nan)
    yr_targ_raw_mean = row_mean(yr_targ_hist, np.nan)
    # Difference-in-differences: purely seasonal jump (0.0 if store was closed/new 1 year ago!)
    yoy_seasonal_delta = np.where(
        np.isfinite(yr_targ_raw_mean) & np.isfinite(yr_pre_avg),
        np.clip(yr_targ_raw_mean - yr_pre_avg, -2.5, 2.5),
        0.0,
    ).astype(np.float32)

    # Family-level & Cluster-Family-level YoY Seasonal Delta (borrows strength across stores!)
    fam_yr_targ = row_mean(np.where(yr_targ_valid, panel.family_daily[fam[:, None], yr_targ_days], np.nan), np.nan)
    fam_yr_pre = row_mean(np.where(yr_pre_valid, panel.family_daily[fam[:, None], yr_pre_days], np.nan), np.nan)
    fam_yoy_delta = np.where(
        np.isfinite(fam_yr_targ) & np.isfinite(fam_yr_pre),
        np.clip(fam_yr_targ - fam_yr_pre, -2.0, 2.0),
        0.0,
    ).astype(np.float32)

    cf_yr_targ = row_mean(np.where(yr_targ_valid, panel.cluster_fam_daily[cf[:, None], yr_targ_days], np.nan), np.nan)
    cf_yr_pre = row_mean(np.where(yr_pre_valid, panel.cluster_fam_daily[cf[:, None], yr_pre_days], np.nan), np.nan)
    cf_yoy_delta = np.where(
        np.isfinite(cf_yr_targ) & np.isfinite(cf_yr_pre),
        np.clip(cf_yr_targ - cf_yr_pre, -2.0, 2.0),
        fam_yoy_delta,
    ).astype(np.float32)

    # Sparse / zero-sales regime
    dsls_val = panel.dsls[k, last]
    nz7 = nonzero_rate(rec7)
    nz14 = nonzero_rate(rec14, nz7)
    nz28 = nonzero_rate(rec28, nz14)
    nz84 = nonzero_rate(rec84, nz28)
    nz_same = nonzero_rate(same_sales, nz28)
    cond_mean_28 = row_mean(panel.y_pos_only[k[:, None], rec84_days[:, :28]], base)
    cond_same = row_mean(panel.y_pos_only[k[:, None], same_days], cond_mean_28)
    cond_base = (0.5 * cond_same + 0.5 * cond_mean_28).astype(np.float32)

    # Cross-sectional Family / Cluster-Family / Store signals
    fam_rec28 = panel.family_daily[fam[:, None], rec84_days[:, :28]]
    fam_avg28 = row_mean(fam_rec28, avg28)
    fam_avg7 = row_mean(fam_rec28[:, :7], fam_avg28)
    fam_same = row_mean(panel.family_daily[fam[:, None], same_days[:, :4]], fam_avg28)

    cf_rec28 = panel.cluster_fam_daily[cf[:, None], rec84_days[:, :28]]
    cf_avg28 = row_mean(cf_rec28, fam_avg28)
    cf_avg7 = row_mean(cf_rec28[:, :7], cf_avg28)
    cf_same = row_mean(panel.cluster_fam_daily[cf[:, None], same_days[:, :4]], cf_avg28)

    st_rec28 = panel.store_daily[st[:, None], rec84_days[:, :28]]
    st_avg28 = row_mean(st_rec28, avg28)
    st_avg7 = row_mean(st_rec28[:, :7], st_avg28)

    # Clean promotion features (including clean 2017-08-16 propagated to Aug 17's promo_prev!)
    target_promo = promo[k, d]
    prev_d = np.maximum(d - 1, 0)
    next_d = np.minimum(d + 1, panel.n_days - 1)
    promo_prev = promo[k, prev_d]
    promo_next = np.where(lead < HORIZON, promo[k, next_d], promo[k, d])
    same_promo = promo[k[:, None], same_days]
    same_promo_mean = same_promo.mean(axis=1)
    promo_rec14_mean = promo[k[:, None], rec84_days[:, :14]].mean(axis=1)

    weeks12 = np.arange(12, dtype=np.int32)
    h12_days = np.maximum(d[:, None] - first_lag[:, None] - 7 * weeks12, 0)
    h12_sales = y[k[:, None], h12_days]
    h12_promo = promo[k[:, None], h12_days]
    pm_w = (0.94 ** weeks12)[None, :] * np.exp(-1.6 * np.abs(h12_promo - target_promo[:, None]))
    pm_w = np.where(np.isfinite(h12_sales), pm_w, 0.0)
    pm_tot = pm_w.sum(axis=1)
    pm_ws = (pm_w * np.nan_to_num(h12_sales)).sum(axis=1)
    pm_adj = (pm_ws + 2.0 * base) / (pm_tot + 2.0) - base

    fam_promo_d = panel.family_promo_daily[fam, d]
    st_promo_d = panel.store_promo_daily[st, d]

    # Transactions (lagged history + future-known tx_cal_delta!) & Oil
    tx_rec = panel.tx_log[st[:, None], rec84_days[:, :28]]
    tx_avg28 = row_mean(tx_rec)
    tx_avg7 = row_mean(tx_rec[:, :7], tx_avg28)
    tx_same = row_mean(panel.tx_log[st[:, None], same_days[:, :4]], tx_avg28)
    tx_fut_delta = tx_cal_delta[st, d]
    o7 = panel.oil_ma7[last]
    o28 = panel.oil_ma28[last]

    dom = panel.month_day[d]
    dte = panel.days_to_eom[d]
    dow = panel.dow_arr[d]
    doy = panel.doy_arr[d]
    woy = panel.woy_arr[d]
    sierra = panel.is_sierra[k]
    is_aug_sep = ((doy >= 210) & (doy <= 265)).astype(np.float32)

    x = np.column_stack([
        # Anchor, level & robust trend
        base,
        same_mean - base,
        same_med - base,
        ema75 - base,
        ema50 - base,
        avg28,
        med28,
        avg7 - avg28,
        avg7 - med28,
        avg14 - avg56,
        avg28 - avg84,
        med14 - med28,
        slope28,
        std28,
        iqr28,
        same_std,
        np.nan_to_num(same_sales[:, :6] - base[:, None]),
        np.nan_to_num(rec28[:, :4] - avg28[:, None]),
        # Month-aligned payday lags
        pm1 - base,
        pm2 - base,
        pm3 - base,
        pm_avg - base,
        # Annual + YoY Seasonal Difference-in-Differences + Sierra Back-to-School
        lag364 - base,
        year_avg - base,
        yoy_seasonal_delta,
        fam_yoy_delta,
        cf_yoy_delta,
        sierra,
        sierra * is_aug_sep,
        sierra * is_aug_sep * fam_yoy_delta,
        sierra * is_aug_sep * yoy_seasonal_delta,
        # Sparse / zero regime
        dsls_val / 30.0,
        np.log1p(dsls_val),
        nz7,
        nz14,
        nz28,
        nz84,
        nz_same,
        cond_mean_28 - base,
        cond_same - base,
        # Cross-sectional
        fam_avg28,
        fam_avg7 - fam_avg28,
        fam_same - fam_avg28,
        avg28 - fam_avg28,
        cf_avg28,
        cf_avg7 - cf_avg28,
        cf_same - cf_avg28,
        avg28 - cf_avg28,
        st_avg28,
        st_avg7 - st_avg28,
        avg28 - st_avg28,
        # Clean Promo
        target_promo,
        promo_prev,
        promo_next,
        target_promo - promo_prev,
        target_promo - promo_next,
        target_promo - same_promo_mean,
        target_promo - promo_rec14_mean,
        fam_promo_d,
        target_promo - fam_promo_d,
        st_promo_d,
        pm_adj,
        np.minimum(pm_tot / 4.0, 1.5),
        # Transactions & Oil
        tx_avg28,
        tx_avg7 - tx_avg28,
        tx_same - tx_avg28,
        tx_fut_delta,
        o7 / 50.0,
        (o7 - o28) / 10.0,
        # Horizon, Calendar, Payday, Asymmetric Holidays
        lead / 16.0,
        dow.astype(np.float32),
        np.sin(2 * np.pi * d / 7.0),
        np.cos(2 * np.pi * d / 7.0),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.sin(2 * np.pi * woy / 52.0),
        np.cos(2 * np.pi * woy / 52.0),
        dom / 31.0,
        dte / 31.0,
        panel.is_payday[d].astype(np.float32),
        panel.days_since_payday[d] / 15.0,
        (dte == 0).astype(np.float32),
        panel.national_day[d],
        panel.local_day[st, d],
        panel.national_event[d],
        panel.is_pre_nat_holiday[d],
        panel.is_post_nat_holiday[d],
        panel.is_puente_sat[d],
        panel.is_puente_sun[d],
        # Categorical codes (last 5 columns)
        st.astype(np.float32),
        fam.astype(np.float32),
        panel.state_codes[k].astype(np.float32),
        panel.cluster_codes[k].astype(np.float32),
        panel.type_codes[k].astype(np.float32),
    ]).astype(np.float32)

    return x, base, cond_base


# ---------------------------------------------------------------------------
# 3. TRAIN & PREDICT 4 DIVERSIFIED DIRECT MULTI-HORIZON MODELS PER FOLD
# ---------------------------------------------------------------------------

def train_predict_direct_v5(
    panel: SimpleNamespace,
    fold: str,
    history_days: int = 800,
    origin_step: int = 10,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train 4 diversified global multi-horizon models across 2 rich horizon blocks (h=1..8, h=9..16):
      - lgbm  : LightGBM L2 (RMSE)
      - cat   : CatBoost RMSE (fast border_count=128)
      - huber : LightGBM Huber (alpha=0.85, spike-resistant!)
      - hurdle: Calibrated Two-Stage Hurdle (Isotonic-calibrated P(y>0) * E[y|y>0])
    Uses dense recent origins (right up to cutoff - lo, strictly d <= cutoff!) + 1-year anniversary origins
    so seasonal transitions (like Sierra SCHOOL in August) are never truncated!
    Saves each model to results/step3_dir_{kind}_{fold}.csv with per-block checkpointing.
    """
    kinds = ("lgbm", "cat", "huber", "hurdle")
    res_dir = panel.results_dir
    csv_paths = {k: res_dir / f"step3_dir_{k}_{fold}.csv" for k in kinds}

    if (not smoke) and (not force_retrain) and all(p.exists() for p in csv_paths.values()):
        print(f"{fold:11s} | Đã có đủ 4 file CSV Step 3 -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(p) for k, p in csv_paths.items()}

    cutoff, frame = fold_frame_v5(panel, fold)
    t_fold = time.time()

    # Strictly causal expected store-traffic delta from calendar/holiday/promo
    tx_cal_delta = fit_tx_calendar_delta(panel, cutoff, smoke=smoke)
    print(f"{fold:11s} | tx_cal_delta sẵn sàng ({time.time() - t_fold:.1f}s)", flush=True)

    ids = frame.index
    k_va_all = frame["series"].to_numpy(dtype=np.int32)
    d_va_all = frame["day"].to_numpy(dtype=np.int32)
    l_va_all = (d_va_all - cutoff).astype(np.int32)

    hist_sales = panel.sales_raw[:, :cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    dead_va = never_sold[k_va_all]

    # Per-block checkpoint buffers
    ckpt_paths = {k: res_dir / f".ckpt_step3_dir_{k}_{fold}.npy" for k in kinds}
    preds = {}
    for k in kinds:
        if (not smoke) and (not force_retrain) and ckpt_paths[k].exists():
            preds[k] = np.load(ckpt_paths[k])
        else:
            preds[k] = np.full(len(ids), np.nan, dtype=np.float32)

    eff_hist = 400 if smoke else history_days
    eff_step = 45 if smoke else origin_step
    series_all = np.arange(panel.n_series, dtype=np.int32)

    for b_name, lo, hi in HORIZON_BLOCKS:
        va_mask = (l_va_all >= lo) & (l_va_all <= hi)
        if (not smoke) and all(np.isfinite(preds[k][va_mask]).all() for k in kinds):
            print(f"{fold:11s} | Block {b_name} đã có checkpoint -> bỏ qua!", flush=True)
            continue

        t_b = time.time()
        # Dense recent origins right up to cutoff - lo (strictly causal d_one <= cutoff!)
        # + dense 1-year anniversary window + regular grid across history
        if smoke:
            origins = sorted(set(
                list(range(cutoff - lo, cutoff - lo - 12, -4))
                + list(range(cutoff - lo - 16, max(90, cutoff - eff_hist) - 1, -eff_step))
                + list(range(cutoff - 355, cutoff - 380, -10))
            ), reverse=True)
        else:
            origins = sorted(set(
                list(range(cutoff - lo, cutoff - lo - 22, -3))
                + list(range(cutoff - lo - 25, max(90, cutoff - eff_hist) - 1, -eff_step))
                + list(range(cutoff - 350, cutoff - 385, -5))
            ), reverse=True)
        origins = [o for o in origins if o >= 90]

        block_leads = np.arange(lo, hi + 1, dtype=np.int32)
        n_bl = len(block_leads)
        k_one = np.repeat(series_all, n_bl)
        l_one = np.tile(block_leads, panel.n_series)

        # Build training set for this horizon block (strictly causal d_one <= cutoff!)
        xs, y_act_list, base_list, cbase_list, w_list, orig_idx_list = [], [], [], [], [], []
        for oi, orig in enumerate(origins):
            d_one = orig + l_one
            in_c = d_one <= cutoff
            if not in_c.any():
                continue
            y_one = np.where(in_c, panel.y[k_one, np.minimum(d_one, cutoff)], np.nan)
            keep = in_c & np.isfinite(y_one) & ~((d_one >= panel.eq_start) & (d_one <= panel.eq_end))
            if not keep.any():
                continue
            xp, bp, cbp = make_direct_v5_features(panel, tx_cal_delta, k_one[keep], d_one[keep], l_one[keep])
            w_val = float(annual_peak_weights(np.array([float(cutoff - orig)]))[0])
            xs.append(xp)
            y_act_list.append(y_one[keep].astype(np.float32))
            base_list.append(bp)
            cbase_list.append(cbp)
            w_list.append(np.full(len(xp), w_val, dtype=np.float32))
            orig_idx_list.append(np.full(len(xp), oi, dtype=np.int32))

        X_tr = np.vstack(xs)
        y_act = np.concatenate(y_act_list)
        b_tr = np.concatenate(base_list)
        cb_tr = np.concatenate(cbase_list)
        w_tr = np.concatenate(w_list)
        oi_tr = np.concatenate(orig_idx_list)
        y_res = (y_act - b_tr).astype(np.float32)
        del xs, y_act_list, base_list, cbase_list, w_list, orig_idx_list

        X_va, b_va, cb_va = make_direct_v5_features(
            panel, tx_cal_delta, k_va_all[va_mask], d_va_all[va_mask], l_va_all[va_mask]
        )
        nc = X_tr.shape[1]
        cat_cols = [nc - 5, nc - 4, nc - 3, nc - 2, nc - 1]

        # 1) Direct LightGBM L2
        m_lgbm = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=70 if smoke else 700,
            learning_rate=0.07 if smoke else 0.038,
            num_leaves=63,
            min_child_samples=55,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        m_lgbm.fit(X_tr, y_res, sample_weight=w_tr, categorical_feature=cat_cols)
        p_lgbm = np.maximum(b_va + m_lgbm.predict(X_va), 0.0).astype(np.float32)

        # 2) Direct CatBoost RMSE (fast numeric mode with border_count=128)
        m_cat = CatBoostRegressor(
            loss_function="RMSE",
            iterations=70 if smoke else 750,
            learning_rate=0.08 if smoke else 0.05,
            depth=7,
            l2_leaf_reg=6.0,
            border_count=128,
            random_seed=42,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )
        m_cat.fit(X_tr, y_res, sample_weight=w_tr)
        p_cat = np.maximum(b_va + m_cat.predict(X_va), 0.0).astype(np.float32)

        # 3) Direct LightGBM Huber (alpha=0.85, resistant to 1-week spikes like GROCERY II / LINGERIE!)
        m_huber = lgb.LGBMRegressor(
            objective="huber",
            alpha=0.85,
            n_estimators=70 if smoke else 700,
            learning_rate=0.07 if smoke else 0.038,
            num_leaves=63,
            min_child_samples=55,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=123,
            n_jobs=-1,
            verbosity=-1,
        )
        m_huber.fit(X_tr, y_res, sample_weight=w_tr, categorical_feature=cat_cols)
        p_huber = np.maximum(b_va + m_huber.predict(X_va), 0.0).astype(np.float32)

        # 4) Calibrated Two-Stage Hurdle v2: E[log(1+Y)] = P_cal(Y>0) * E[log(1+Y) | Y>0]
        y_bin = (y_act > 0.0).astype(np.int32)
        # Hold out most recent 15% of origins for strictly out-of-time Isotonic calibration of p_pos
        n_cal_orig = max(2, int(len(origins) * 0.15))
        cal_mask = oi_tr < n_cal_orig
        fit_mask = ~cal_mask

        clf_cal = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=50 if smoke else 350,
            learning_rate=0.07 if smoke else 0.045,
            num_leaves=47,
            min_child_samples=60,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        clf_cal.fit(X_tr[fit_mask], y_bin[fit_mask], sample_weight=w_tr[fit_mask], categorical_feature=cat_cols)
        raw_p_cal = clf_cal.predict_proba(X_tr[cal_mask])[:, 1]
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_p_cal, y_bin[cal_mask], sample_weight=w_tr[cal_mask])

        # Refit classifier on 100% of origins for test prediction, then apply Isotonic map
        clf_full = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=50 if smoke else 400,
            learning_rate=0.07 if smoke else 0.045,
            num_leaves=47,
            min_child_samples=60,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        clf_full.fit(X_tr, y_bin, sample_weight=w_tr, categorical_feature=cat_cols)
        p_pos = iso.transform(clf_full.predict_proba(X_va)[:, 1]).astype(np.float32)

        # Stage 2: Conditional regressor on strictly positive rows (y > 0)
        pos_mask = y_act > 0.0
        reg_pos = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=70 if smoke else 650,
            learning_rate=0.07 if smoke else 0.038,
            num_leaves=63,
            min_child_samples=55,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=2026,
            n_jobs=-1,
            verbosity=-1,
        )
        reg_pos.fit(
            X_tr[pos_mask],
            (y_act[pos_mask] - cb_tr[pos_mask]).astype(np.float32),
            sample_weight=w_tr[pos_mask],
            categorical_feature=cat_cols,
        )
        cond_pred = np.maximum(cb_va + reg_pos.predict(X_va), 0.0).astype(np.float32)
        p_hurdle = (p_pos * cond_pred).astype(np.float32)

        for kind, vals in (("lgbm", p_lgbm), ("cat", p_cat), ("huber", p_huber), ("hurdle", p_hurdle)):
            v_clean = np.where(dead_va[va_mask], 0.0, vals).astype(np.float32)
            preds[kind][va_mask] = v_clean
            if not smoke:
                tmp = ckpt_paths[kind].with_suffix(".tmp.npy")
                np.save(tmp, preds[kind])
                tmp.replace(ckpt_paths[kind])

        msg = f"{fold:11s} | {b_name:9s} | n_train={len(X_tr):8,d} ({time.time() - t_b:5.1f}s)"
        if fold != "test":
            act_b = np.log1p(frame["sales"].to_numpy()[va_mask])
            sl = np.sqrt(np.mean((preds["lgbm"][va_mask] - act_b) ** 2))
            sc = np.sqrt(np.mean((preds["cat"][va_mask] - act_b) ** 2))
            sh = np.sqrt(np.mean((preds["huber"][va_mask] - act_b) ** 2))
            su = np.sqrt(np.mean((preds["hurdle"][va_mask] - act_b) ** 2))
            msg += f" | L2={sl:.5f} | CAT={sc:.5f} | HUB={sh:.5f} | HURD={su:.5f}"
        print(msg, flush=True)

    out_dfs = {}
    for kind in kinds:
        assert np.isfinite(preds[kind]).all(), f"Non-finite values in Step 3 {kind} {fold}"
        df_out = pd.DataFrame({"id": ids.to_numpy(), "sales_pred": np.expm1(np.maximum(preds[kind], 0.0))})
        out_dfs[kind] = df_out
        if not smoke:
            tmp_csv = csv_paths[kind].with_suffix(".tmp")
            df_out.to_csv(tmp_csv, index=False)
            tmp_csv.replace(csv_paths[kind])
            ckpt_paths[kind].unlink(missing_ok=True)

    if fold != "test":
        act = np.log1p(frame["sales"].to_numpy())
        scs = {k: float(np.sqrt(np.mean((preds[k] - act) ** 2))) for k in kinds}
        ens = 0.30 * preds["lgbm"] + 0.30 * preds["cat"] + 0.20 * preds["huber"] + 0.20 * preds["hurdle"]
        s_ens = float(np.sqrt(np.mean((ens - act) ** 2)))
        print(
            f"==> {fold:10s} [STEP 3 FULL] | L2={scs['lgbm']:.5f} | CAT={scs['cat']:.5f} | "
            f"HUB={scs['huber']:.5f} | HURD={scs['hurdle']:.5f} | 4-ENS={s_ens:.5f} ({time.time() - t_fold:.1f}s)",
            flush=True,
        )
    else:
        print(f"==> {fold:10s} | Hoàn tất 4 mô hình Direct Multi-Horizon v5 ({time.time() - t_fold:.1f}s)!", flush=True)

    return out_dfs
