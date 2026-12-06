"""Step 2: Vectorized Recursive Per-Family Triple-GBDT + Forecasted Store Transactions (tx_hat)."""

from __future__ import annotations

import time
from pathlib import Path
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


# ---------------------------------------------------------------------------
# 1. AUXILIARY STORE TRAFFIC FORECASTER (transactions.csv -> tx_hat)
# ---------------------------------------------------------------------------

def _tx_features(panel: SimpleNamespace, tx_mat: np.ndarray, st: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal store-level transaction features (lags <= d-1 + known calendar/promo)."""
    st = np.asarray(st, dtype=np.int32)
    d = np.asarray(d, dtype=np.int32)
    last = d - 1

    rec28_days = np.maximum(last[:, None] - np.arange(28, dtype=np.int32), 0)
    rec28 = tx_mat[st[:, None], rec28_days]
    avg28 = row_mean(rec28)
    avg7 = row_mean(rec28[:, :7], avg28)
    med28 = row_median(rec28, avg28)

    same_days = np.maximum(d[:, None] - 7 * np.arange(1, 9, dtype=np.int32), 0)
    same_tx = tx_mat[st[:, None], same_days]
    same_mean = row_mean(same_tx, avg28)
    same_med = row_median(same_tx, med28)
    ema_w = np.where(np.isfinite(same_tx), (0.65 ** np.arange(8))[None, :], 0.0)
    ema65 = np.where(
        ema_w.sum(axis=1) > 0,
        (ema_w * np.nan_to_num(same_tx)).sum(axis=1) / np.maximum(ema_w.sum(axis=1), 1e-8),
        same_mean,
    )
    anchor = (0.5 * ema65 + 0.5 * same_med).astype(np.float32)

    lag1 = np.where(np.isfinite(rec28[:, 0]), rec28[:, 0], avg7)
    lag2 = np.where(np.isfinite(rec28[:, 1]), rec28[:, 1], avg7)
    lag3 = np.where(np.isfinite(rec28[:, 2]), rec28[:, 2], avg7)
    lag7 = np.where(np.isfinite(same_tx[:, 0]), same_tx[:, 0], anchor)
    lag14 = np.where(np.isfinite(same_tx[:, 1]), same_tx[:, 1], anchor)
    lag28 = np.where(np.isfinite(same_tx[:, 3]), same_tx[:, 3], anchor)

    pm1 = np.where(np.isfinite(tx_mat[st, panel.prev_month_days[1][d]]), tx_mat[st, panel.prev_month_days[1][d]], avg28)
    pm2 = np.where(np.isfinite(tx_mat[st, panel.prev_month_days[2][d]]), tx_mat[st, panel.prev_month_days[2][d]], avg28)
    pm3 = np.where(np.isfinite(tx_mat[st, panel.prev_month_days[3][d]]), tx_mat[st, panel.prev_month_days[3][d]], avg28)

    yr_days = np.maximum(d[:, None] - 364 + np.array([-7, 0, 7], dtype=np.int32), 0)
    yr_hist = np.where(d[:, None] >= 371, tx_mat[st[:, None], yr_days], np.nan)
    yr_avg = row_mean(yr_hist, anchor)
    lag364 = np.where(np.isfinite(yr_hist[:, 1]), yr_hist[:, 1], yr_avg)

    st_promo_d = panel.store_promo_daily[st, d]
    st_promo_prev = panel.store_promo_daily[st, np.maximum(d - 1, 0)]
    st_promo_next = panel.store_promo_daily[st, np.minimum(d + 1, panel.n_days - 1)]

    x = np.column_stack([
        anchor, avg28, med28, avg7 - avg28, same_mean - anchor,
        lag1 - avg7, lag2 - avg7, lag3 - avg7, lag7 - anchor, lag14 - anchor, lag28 - anchor,
        pm1 - anchor, pm2 - anchor, pm3 - anchor,
        lag364 - anchor, yr_avg - anchor,
        st_promo_d, st_promo_d - st_promo_prev, st_promo_d - st_promo_next,
        panel.oil_ma7[last] / 50.0,
        panel.dow_arr[d].astype(np.float32),
        panel.month_day[d] / 31.0,
        panel.days_to_eom[d] / 31.0,
        panel.is_payday[d].astype(np.float32),
        panel.days_since_payday[d] / 15.0,
        panel.national_day[d],
        panel.local_day[st, d],
        panel.national_event[d],
        panel.is_pre_nat_holiday[d],
        panel.is_post_nat_holiday[d],
        panel.is_puente_sat[d],
        panel.is_puente_sun[d],
        st.astype(np.float32),
    ]).astype(np.float32)
    return x, anchor


def forecast_transactions_recursive(
    panel: SimpleNamespace,
    cutoff: int,
    history_days: int = 850,
    smoke: bool = False,
) -> tuple[np.ndarray, float | None]:
    """
    Forecast log1p(transactions) recursively for all 54 stores over cutoff+1 .. cutoff+16.
    Returns:
      - tx_sim: (54, n_days) matrix with actual tx_log <= cutoff (outage-masked) and
                recursive tx_hat on cutoff+1 .. cutoff+16.
      - val_rmsle: RMSLE on cutoff+1 .. cutoff+16 if actual transactions exist, else None.
    """
    n_stores = len(panel.store_index)
    tx_clean = panel.tx_log.copy()
    tx_clean[panel.store_outage_day] = np.nan

    # Mask everything after cutoff to enforce 100% causality
    tx_sim = tx_clean.copy()
    tx_sim[:, cutoff + 1:] = np.nan

    start_day = max(70, cutoff - (240 if smoke else history_days))
    train_days = np.arange(start_day, cutoff + 1, 2 if smoke else 1, dtype=np.int32)
    stores_all = np.arange(n_stores, dtype=np.int32)

    xs, ys, ws = [], [], []
    for td in train_days:
        if panel.eq_start <= td <= panel.eq_end:
            continue
        target = tx_clean[stores_all, td]
        keep = np.isfinite(target)
        if not keep.any():
            continue
        st_k = stores_all[keep]
        d_k = np.full(len(st_k), td, dtype=np.int32)
        x_p, anc_p = _tx_features(panel, tx_clean, st_k, d_k)
        w_val = float(annual_peak_weights(np.array([float(cutoff - td)]))[0])
        xs.append(x_p)
        ys.append((target[keep] - anc_p).astype(np.float32))
        ws.append(np.full(len(st_k), w_val, dtype=np.float32))

    X_tr = np.vstack(xs)
    y_tr = np.concatenate(ys)
    w_tr = np.concatenate(ws)

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=80 if smoke else 450,
        learning_rate=0.06 if smoke else 0.035,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=3.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=[X_tr.shape[1] - 1])

    # Recursive 16-day rollout for all 54 stores
    for h in range(1, HORIZON + 1):
        d_cur = cutoff + h
        d_arr = np.full(n_stores, d_cur, dtype=np.int32)
        x_h, anc_h = _tx_features(panel, tx_sim, stores_all, d_arr)
        pred_h = np.maximum(anc_h + model.predict(x_h), 0.0).astype(np.float32)
        tx_sim[:, d_cur] = pred_h

    # Evaluate on cutoff+1..cutoff+16 if actual transactions exist
    val_slice = slice(cutoff + 1, cutoff + HORIZON + 1)
    actual_val = tx_clean[:, val_slice]
    pred_val = tx_sim[:, val_slice]
    valid = np.isfinite(actual_val)
    val_rmsle = float(np.sqrt(np.mean((pred_val[valid] - actual_val[valid]) ** 2))) if valid.any() else None
    return tx_sim, val_rmsle


# ---------------------------------------------------------------------------
# 2. VECTORIZED PER-FAMILY RECURSIVE FEATURES (output_chunk_length = 1)
# ---------------------------------------------------------------------------

def make_recursive_family_features(
    panel: SimpleNamespace,
    y_sim: np.ndarray,
    tx_sim: np.ndarray,
    dsls_sim: np.ndarray,
    fam_daily_sim: np.ndarray,
    cf_daily_sim: np.ndarray,
    k: np.ndarray,
    d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal 1-step-ahead features for recursive per-family forecasting.
    Uses ONLY sales/tx/cross-sectional values at <= d-1, plus known future covariates at d (and d+1 promo).
    """
    k = np.asarray(k, dtype=np.int32)
    d = np.asarray(d, dtype=np.int32)
    last = d - 1

    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cf = panel.cluster_fam_codes[k]
    promo = panel.promo

    # Recent 84 days strictly <= d-1
    rec84_days = np.maximum(last[:, None] - np.arange(84, dtype=np.int32), 0)
    rec84 = y_sim[k[:, None], rec84_days]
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

    # Same weekday over last 9 weeks (d-7, d-14, ..., d-63)
    same9_days = np.maximum(d[:, None] - 7 * np.arange(1, 10, dtype=np.int32), 0)
    same9_sales = y_sim[k[:, None], same9_days]
    same8_sales = same9_sales[:, :8]
    same_mean = row_mean(same8_sales, avg28)
    same_med = row_median(same8_sales, med28)
    same_std = np.sqrt(row_mean((same8_sales - same_mean[:, None]) ** 2))

    ema_w75 = np.where(np.isfinite(same8_sales), (0.75 ** np.arange(8))[None, :], 0.0)
    ema75 = np.where(
        ema_w75.sum(axis=1) > 0,
        (ema_w75 * np.nan_to_num(same8_sales)).sum(axis=1) / np.maximum(ema_w75.sum(axis=1), 1e-8),
        same_mean,
    )
    ema_w50 = np.where(np.isfinite(same8_sales), (0.50 ** np.arange(8))[None, :], 0.0)
    ema50 = np.where(
        ema_w50.sum(axis=1) > 0,
        (ema_w50 * np.nan_to_num(same8_sales)).sum(axis=1) / np.maximum(ema_w50.sum(axis=1), 1e-8),
        same_mean,
    )

    # Spike-resistant, extrapolatable anchor (NO MinMaxScaler ceiling!)
    anchor = (0.50 * ema50 + 0.50 * same_med).astype(np.float32)

    # Exact sequential lags 1..8 + weekly lags up to 63 (Darts source-style backbone!)
    lags_seq = []
    for offset in (0, 1, 2, 3, 4, 5, 7, 12, 13):  # rec14 indices -> t-1,t-2,t-3,t-4,t-5,t-6,t-8,t-13,t-14
        col = np.where(np.isfinite(rec14[:, offset]), rec14[:, offset], avg7)
        lags_seq.append(col - avg7)

    lags_wk = []
    for wi in range(9):  # t-7, t-14, t-21, t-28, t-35, t-42, t-49, t-56, t-63
        col = np.where(np.isfinite(same9_sales[:, wi]), same9_sales[:, wi], anchor)
        lags_wk.append(col - anchor)

    # Month-aligned payday lags (1, 2, 3 months ago same DOM / days-to-EOM)
    pm1 = np.where(np.isfinite(y_sim[k, panel.prev_month_days[1][d]]), y_sim[k, panel.prev_month_days[1][d]], avg28)
    pm2 = np.where(np.isfinite(y_sim[k, panel.prev_month_days[2][d]]), y_sim[k, panel.prev_month_days[2][d]], avg28)
    pm3 = np.where(np.isfinite(y_sim[k, panel.prev_month_days[3][d]]), y_sim[k, panel.prev_month_days[3][d]], avg28)
    pm_avg = (pm1 + pm2 + pm3) / 3.0

    # Outage-guarded annual lags + Sierra back-to-school
    yr_days = np.maximum(d[:, None] - 364 + np.array([-7, 0, 7], dtype=np.int32), 0)
    yr_hist = np.where(d[:, None] >= 371, panel.y[k[:, None], yr_days], np.nan)
    year_avg = row_mean(yr_hist, anchor)
    lag364 = np.where(np.isfinite(yr_hist[:, 1]), yr_hist[:, 1], year_avg)

    sierra = panel.is_sierra[k]
    doy = panel.doy_arr[d]
    is_aug_sep = ((doy >= 210) & (doy <= 265)).astype(np.float32)

    # Sparse / zero-sales regime
    dsls_val = dsls_sim[k, last]
    nz7 = nonzero_rate(rec7)
    nz14 = nonzero_rate(rec14, nz7)
    nz28 = nonzero_rate(rec28, nz14)
    nz84 = nonzero_rate(rec84, nz28)
    nz_same = nonzero_rate(same8_sales, nz28)
    pos28 = np.where(rec28 > 0.05, rec28, np.nan)
    cond_mean_28 = row_mean(pos28, anchor)

    # Dynamic Cross-Sectional Family & Cluster-Family signals (updated every rollout step!)
    fam_rec28 = fam_daily_sim[fam[:, None], rec84_days[:, :28]]
    fam_avg28 = row_mean(fam_rec28, avg28)
    fam_avg7 = row_mean(fam_rec28[:, :7], fam_avg28)
    fam_lag1 = np.where(np.isfinite(fam_rec28[:, 0]), fam_rec28[:, 0], fam_avg7)
    fam_same = row_mean(fam_daily_sim[fam[:, None], same9_days[:, :4]], fam_avg28)

    cf_rec28 = cf_daily_sim[cf[:, None], rec84_days[:, :28]]
    cf_avg28 = row_mean(cf_rec28, fam_avg28)
    cf_avg7 = row_mean(cf_rec28[:, :7], cf_avg28)
    cf_same = row_mean(cf_daily_sim[cf[:, None], same9_days[:, :4]], cf_avg28)

    # 14-day clean promotion window + promo-matched sales
    target_promo = promo[k, d]
    prev_d = np.maximum(d - 1, 0)
    prev2_d = np.maximum(d - 2, 0)
    next_d = np.minimum(d + 1, panel.n_days - 1)
    promo_prev = promo[k, prev_d]
    promo_prev2 = promo[k, prev2_d]
    promo_next = promo[k, next_d]
    promo_lag7 = promo[k, same9_days[:, 0]]
    same_promo_mean = promo[k[:, None], same9_days[:, :8]].mean(axis=1)
    promo_rec7_mean = promo[k[:, None], rec84_days[:, :7]].mean(axis=1)
    promo_rec14_mean = promo[k[:, None], rec84_days[:, :14]].mean(axis=1)

    weeks12 = np.arange(12, dtype=np.int32)
    h12_days = np.maximum(d[:, None] - 7 * (weeks12 + 1), 0)
    h12_sales = y_sim[k[:, None], h12_days]
    h12_promo = promo[k[:, None], h12_days]
    pm_w = (0.94 ** weeks12)[None, :] * np.exp(-1.8 * np.abs(h12_promo - target_promo[:, None]))
    pm_w = np.where(np.isfinite(h12_sales), pm_w, 0.0)
    pm_tot = pm_w.sum(axis=1)
    pm_ws = (pm_w * np.nan_to_num(h12_sales)).sum(axis=1)
    pm_adj = (pm_ws + 2.0 * anchor) / (pm_tot + 2.0) - anchor

    fam_promo_d = panel.family_promo_daily[fam, d]
    st_promo_d = panel.store_promo_daily[st, d]

    # Dynamic Store Transactions (history <= cutoff + recursively rolled tx_hat!) & Oil
    tx_rec = tx_sim[st[:, None], rec84_days[:, :28]]
    tx_avg28 = row_mean(tx_rec)
    tx_avg7 = row_mean(tx_rec[:, :7], tx_avg28)
    tx_lag1 = np.where(np.isfinite(tx_rec[:, 0]), tx_rec[:, 0], tx_avg7)
    tx_same = row_mean(tx_sim[st[:, None], same9_days[:, :4]], tx_avg28)
    o7 = panel.oil_ma7[last]
    o28 = panel.oil_ma28[last]

    dom = panel.month_day[d]
    dte = panel.days_to_eom[d]
    dow = panel.dow_arr[d]
    woy = panel.woy_arr[d]

    x = np.column_stack([
        # Anchor & robust level/trend
        anchor,
        same_mean - anchor,
        same_med - anchor,
        ema75 - anchor,
        ema50 - anchor,
        avg28,
        med28,
        avg7 - avg28,
        avg7 - med28,
        avg14 - avg56,
        avg28 - avg84,
        med14 - med28,
        std28,
        iqr28,
        same_std,
        # Exact sequential & weekly lags (up to 63)
        *lags_seq,
        *lags_wk,
        # Month-aligned payday lags
        pm1 - anchor,
        pm2 - anchor,
        pm3 - anchor,
        pm_avg - anchor,
        # Annual & Sierra back-to-school
        lag364 - anchor,
        year_avg - anchor,
        sierra,
        sierra * is_aug_sep,
        sierra * is_aug_sep * (year_avg - anchor),
        # Sparse / zero regime
        dsls_val / 30.0,
        np.log1p(dsls_val),
        nz7,
        nz14,
        nz28,
        nz84,
        nz_same,
        cond_mean_28 - anchor,
        # Dynamic Cross-sectional
        fam_avg28,
        fam_avg7 - fam_avg28,
        fam_lag1 - fam_avg7,
        fam_same - fam_avg28,
        avg28 - fam_avg28,
        cf_avg28,
        cf_avg7 - cf_avg28,
        cf_same - cf_avg28,
        avg28 - cf_avg28,
        # Clean 14-day promo window
        target_promo,
        promo_prev,
        promo_prev2,
        promo_next,
        promo_lag7,
        target_promo - promo_prev,
        target_promo - promo_next,
        target_promo - promo_lag7,
        target_promo - same_promo_mean,
        target_promo - promo_rec7_mean,
        target_promo - promo_rec14_mean,
        fam_promo_d,
        target_promo - fam_promo_d,
        st_promo_d,
        pm_adj,
        np.minimum(pm_tot / 4.0, 1.5),
        # Dynamic Transactions & Oil
        tx_avg28,
        tx_avg7 - tx_avg28,
        tx_lag1 - tx_avg7,
        tx_same - tx_avg28,
        o7 / 50.0,
        (o7 - o28) / 10.0,
        # Calendar, Payday, Asymmetric Holidays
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
        # Categorical store metadata (last 4 columns)
        st.astype(np.float32),
        panel.state_codes[k].astype(np.float32),
        panel.cluster_codes[k].astype(np.float32),
        panel.type_codes[k].astype(np.float32),
    ]).astype(np.float32)

    return x, anchor


# ---------------------------------------------------------------------------
# 3. PER-FAMILY TRAINING + JOINT & INDIVIDUAL 16-DAY RECURSIVE ROLLOUT
# ---------------------------------------------------------------------------

def _update_dsls_step(dsls_mat: np.ndarray, y_step: np.ndarray, series_ids: np.ndarray, day_idx: int) -> None:
    prev = dsls_mat[series_ids, day_idx - 1]
    dsls_mat[series_ids, day_idx] = np.where(y_step > 0.15, 0.0, np.minimum(prev + 1.0, 180.0))


def _update_cross_section_step(
    panel: SimpleNamespace,
    y_mat: np.ndarray,
    fam_daily: np.ndarray,
    cf_daily: np.ndarray,
    fam_idx: int,
    series_ids: np.ndarray,
    day_idx: int,
) -> None:
    vals = y_mat[series_ids, day_idx]
    fam_daily[fam_idx, day_idx] = float(np.nanmean(vals))
    cfs = panel.cluster_fam_codes[series_ids]
    for cf in np.unique(cfs):
        cf_daily[cf, day_idx] = float(np.nanmean(vals[cfs == cf]))


def train_predict_recursive_pf(
    panel: SimpleNamespace,
    fold: str,
    history_days: int = 820,
    day_step: int = 1,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train 33 per-family recursive Triple-GBDT models (LightGBM, CatBoost, XGBoost) for a given fold,
    and roll forward 16 days both individually AND via Joint Triple Rollout (lowest variance compounding!).
    Saves results to results/step2_rec_pf_{kind}_{fold}.csv with per-family checkpointing.
    """
    kinds = ("lgbm", "cat", "xgb", "joint")
    res_dir = panel.results_dir
    csv_paths = {k: res_dir / f"step2_rec_pf_{k}_{fold}.csv" for k in kinds}

    if (not smoke) and (not force_retrain) and all(p.exists() for p in csv_paths.values()):
        print(f"{fold:11s} | Đã có đủ 4 file CSV Step 2 -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(p) for k, p in csv_paths.items()}

    cutoff, frame = fold_frame_v5(panel, fold)
    t_fold = time.time()

    # Step 2A: Forecast store-level transactions recursively (100% causal!)
    tx_sim, tx_rmsle = forecast_transactions_recursive(
        panel, cutoff, history_days=history_days, smoke=smoke
    )
    tx_msg = f"tx_RMSLE={tx_rmsle:.4f}" if tx_rmsle is not None else "test"
    print(f"{fold:11s} | Step 2A Store Transactions xong ({tx_msg}) | {time.time() - t_fold:.1f}s", flush=True)

    # Identify permanently dead series (zero sales across all history <= cutoff)
    hist_sales = panel.sales_raw[:, :cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    # Per-family checkpoint buffers
    ckpt_paths = {k: res_dir / f".ckpt_step2_rec_pf_{k}_{fold}.npy" for k in kinds}
    preds = {}
    for k in kinds:
        if (not smoke) and (not force_retrain) and ckpt_paths[k].exists():
            preds[k] = np.load(ckpt_paths[k])
        else:
            preds[k] = np.full((panel.n_series, HORIZON), np.nan, dtype=np.float32)

    # Strictly causal base matrices (everything > cutoff is NaN)
    y_base = panel.y.copy()
    y_base[:, cutoff + 1:] = np.nan
    dsls_base = panel.dsls.copy()
    fam_daily_base = panel.family_daily.copy()
    fam_daily_base[:, cutoff + 1:] = np.nan
    cf_daily_base = panel.cluster_fam_daily.copy()
    cf_daily_base[:, cutoff + 1:] = np.nan

    start_day = max(90, cutoff - (180 if smoke else history_days))
    eff_step = 4 if smoke else day_step
    train_days = np.arange(start_day, cutoff + 1, eff_step, dtype=np.int32)
    train_days = train_days[~((train_days >= panel.eq_start) & (train_days <= panel.eq_end))]

    if smoke:
        smoke_names = ("AUTOMOTIVE", "GROCERY II", "SCHOOL AND OFFICE SUPPLIES")
        fam_list = [int(np.flatnonzero(panel.families == nm)[0]) for nm in smoke_names]
    else:
        fam_list = list(range(panel.n_families))

    # Allocate 4 rollout state buffers ONCE per fold (avoids 33x 100MB copies)
    sim_states = {
        kind: (
            y_base.copy(),
            dsls_base.copy(),
            fam_daily_base.copy(),
            cf_daily_base.copy(),
        )
        for kind in kinds
    }

    for idx_pos, fam_idx in enumerate(fam_list, start=1):
        series_ids = np.flatnonzero(panel.family_codes == fam_idx).astype(np.int32)
        if (not smoke) and all(np.isfinite(preds[k][series_ids]).all() for k in kinds):
            continue

        # Build per-family training matrix in one clean pass
        n_s = len(series_ids)
        n_t = len(train_days)
        k_grid = np.repeat(series_ids, n_t)
        d_grid = np.tile(train_days, n_s)
        y_target = y_base[k_grid, d_grid]
        keep = np.isfinite(y_target)
        if not keep.any():
            for k in kinds:
                preds[k][series_ids] = 0.0
            continue

        k_tr = k_grid[keep]
        d_tr = d_grid[keep]
        X_tr, anc_tr = make_recursive_family_features(
            panel, y_base, tx_sim, dsls_base, fam_daily_base, cf_daily_base, k_tr, d_tr
        )
        y_res = (y_target[keep] - anc_tr).astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_tr)

        n_cols = X_tr.shape[1]
        cat_cols = [n_cols - 4, n_cols - 3, n_cols - 2, n_cols - 1]

        # 1) LightGBM
        m_lgbm = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=60 if smoke else 420,
            learning_rate=0.07 if smoke else 0.035,
            num_leaves=31,
            min_child_samples=35,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=0.5,
            reg_lambda=4.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        m_lgbm.fit(X_tr, y_res, sample_weight=w_tr, categorical_feature=cat_cols)

        # 2) CatBoost (fast numeric mode with border_count=128 -> 3.4x faster, equal accuracy!)
        m_cat = CatBoostRegressor(
            loss_function="RMSE",
            iterations=60 if smoke else 420,
            learning_rate=0.08 if smoke else 0.05,
            depth=6,
            l2_leaf_reg=5.0,
            border_count=128,
            random_seed=42,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )
        m_cat.fit(X_tr, y_res, sample_weight=w_tr)

        # 3) XGBoost
        m_xgb = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=60 if smoke else 400,
            learning_rate=0.07 if smoke else 0.035,
            max_depth=6,
            min_child_weight=25,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=0.5,
            reg_lambda=4.0,
            random_state=42,
            n_jobs=-1,
        )
        m_xgb.fit(X_tr, y_res, sample_weight=w_tr)

        # --- Recursive 16-day rollout (reset only this family's forecast horizon) ---
        for kind in kinds:
            ys, ds, fds, cfds = sim_states[kind]
            ys[series_ids, cutoff + 1:] = np.nan
            fds[fam_idx, cutoff + 1:] = np.nan
            cfds[np.unique(panel.cluster_fam_codes[series_ids]), cutoff + 1:] = np.nan
            ds[series_ids, cutoff + 1:] = dsls_base[series_ids, cutoff:cutoff + 1]

        dead_fam = never_sold[series_ids]

        for h in range(1, HORIZON + 1):
            d_cur = cutoff + h
            d_arr = np.full(n_s, d_cur, dtype=np.int32)

            # Individual rollouts
            for kind, model in (("lgbm", m_lgbm), ("cat", m_cat), ("xgb", m_xgb)):
                ys, ds, fds, cfds = sim_states[kind]
                x_h, anc_h = make_recursive_family_features(panel, ys, tx_sim, ds, fds, cfds, series_ids, d_arr)
                p_h = np.maximum(anc_h + model.predict(x_h), 0.0).astype(np.float32)
                p_h[dead_fam] = 0.0
                ys[series_ids, d_cur] = p_h
                _update_dsls_step(ds, p_h, series_ids, d_cur)
                _update_cross_section_step(panel, ys, fds, cfds, fam_idx, series_ids, d_cur)
                preds[kind][series_ids, h - 1] = p_h

            # Joint Triple Rollout (feeds average of LGBM+CAT+XGB back at every single step h!)
            ys, ds, fds, cfds = sim_states["joint"]
            x_h, anc_h = make_recursive_family_features(panel, ys, tx_sim, ds, fds, cfds, series_ids, d_arr)
            p_l = np.maximum(anc_h + m_lgbm.predict(x_h), 0.0)
            p_c = np.maximum(anc_h + m_cat.predict(x_h), 0.0)
            p_x = np.maximum(anc_h + m_xgb.predict(x_h), 0.0)
            p_j = ((p_l + p_c + p_x) / 3.0).astype(np.float32)
            p_j[dead_fam] = 0.0
            ys[series_ids, d_cur] = p_j
            _update_dsls_step(ds, p_j, series_ids, d_cur)
            _update_cross_section_step(panel, ys, fds, cfds, fam_idx, series_ids, d_cur)
            preds["joint"][series_ids, h - 1] = p_j

        if not smoke:
            for kind in kinds:
                tmp = ckpt_paths[kind].with_suffix(".tmp.npy")
                np.save(tmp, preds[kind])
                tmp.replace(ckpt_paths[kind])

        if smoke or (idx_pos % 11 == 0) or (idx_pos == len(fam_list)):
            print(
                f"{fold:11s} | {idx_pos:2d}/{len(fam_list)} families ({panel.families[fam_idx]:26s}) | "
                f"{time.time() - t_fold:6.1f}s",
                flush=True,
            )

    # Assemble DataFrames aligned to fold frame IDs
    s_idx = frame["series"].to_numpy()
    h_idx = frame["day"].to_numpy() - cutoff - 1
    out_dfs = {}
    for kind in kinds:
        pred_log = preds[kind][s_idx, h_idx]
        if smoke:
            # Fill uncomputed families with 0 for smoke test return
            pred_log = np.nan_to_num(pred_log, nan=0.0)
        else:
            assert np.isfinite(pred_log).all(), f"Non-finite predictions in {kind} {fold}"
        sales_pred = np.expm1(np.maximum(pred_log, 0.0))
        df_out = pd.DataFrame({"id": frame.index.to_numpy(), "sales_pred": sales_pred})
        out_dfs[kind] = df_out
        if not smoke:
            tmp_csv = csv_paths[kind].with_suffix(".tmp")
            df_out.to_csv(tmp_csv, index=False)
            tmp_csv.replace(csv_paths[kind])

    if not smoke:
        for kind in kinds:
            ckpt_paths[kind].unlink(missing_ok=True)

    if fold != "test":
        actual = np.log1p(frame["sales"].to_numpy())
        mask = np.isin(panel.family_codes[s_idx], fam_list) if smoke else np.ones(len(actual), dtype=bool)
        scores = {
            k: float(np.sqrt(np.mean((np.log1p(out_dfs[k]["sales_pred"].to_numpy()[mask]) - actual[mask]) ** 2)))
            for k in kinds
        }
        late = mask & (h_idx >= 8)
        late_j = float(np.sqrt(np.mean((np.log1p(out_dfs["joint"]["sales_pred"].to_numpy()[late]) - actual[late]) ** 2)))
        tag = "SMOKE(3 fams)" if smoke else "FULL(33 fams)"
        print(
            f"==> {fold:10s} [{tag}] | LGBM={scores['lgbm']:.5f} | CAT={scores['cat']:.5f} | "
            f"XGB={scores['xgb']:.5f} | JOINT={scores['joint']:.5f} (h9..16={late_j:.5f})",
            flush=True,
        )
    else:
        print(f"==> {fold:10s} | Hoàn tất dự báo Recursive Per-Family Triple-GBDT!", flush=True)

    return out_dfs
