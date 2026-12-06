"""Step 4B/5: Fast Causal Aggregate Forecasters (Family x Date & Store x Date) for Hierarchical Reconciliation."""

from __future__ import annotations

from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor

from .step1_clean_data import (
    HORIZON,
    annual_peak_weights,
    row_mean,
    row_median,
)
from .step2_recursive_pf import forecast_transactions_recursive


def _agg_features(
    panel: SimpleNamespace,
    mat: np.ndarray,
    promo_mat: np.ndarray,
    ids: np.ndarray,
    d: np.ndarray,
    is_store: bool,
    tx_sim: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal 1-step-ahead aggregate features for either 33 families or 54 stores."""
    ids = np.asarray(ids, dtype=np.int32)
    d = np.asarray(d, dtype=np.int32)
    last = d - 1

    rec56_days = np.maximum(last[:, None] - np.arange(56, dtype=np.int32), 0)
    rec56 = mat[ids[:, None], rec56_days]
    rec28 = rec56[:, :28]
    rec7 = rec56[:, :7]

    avg28 = row_mean(rec28)
    avg7 = row_mean(rec7, avg28)
    avg56 = row_mean(rec56, avg28)
    med28 = row_median(rec28, avg28)

    same_days = np.maximum(d[:, None] - 7 * np.arange(1, 9, dtype=np.int32), 0)
    same_v = mat[ids[:, None], same_days]
    same_mean = row_mean(same_v, avg28)
    same_med = row_median(same_v, med28)
    ew = np.where(np.isfinite(same_v), (0.55 ** np.arange(8))[None, :], 0.0)
    ema55 = np.where(
        ew.sum(axis=1) > 0,
        (ew * np.nan_to_num(same_v)).sum(axis=1) / np.maximum(ew.sum(axis=1), 1e-8),
        same_mean,
    )
    anchor = (0.5 * ema55 + 0.5 * same_med).astype(np.float32)

    lags = [np.where(np.isfinite(rec7[:, i]), rec7[:, i], avg7) - avg7 for i in range(6)]
    wk_lags = [np.where(np.isfinite(same_v[:, i]), same_v[:, i], anchor) - anchor for i in range(6)]

    pm1 = np.where(np.isfinite(mat[ids, panel.prev_month_days[1][d]]), mat[ids, panel.prev_month_days[1][d]], avg28)
    pm2 = np.where(np.isfinite(mat[ids, panel.prev_month_days[2][d]]), mat[ids, panel.prev_month_days[2][d]], avg28)
    pm3 = np.where(np.isfinite(mat[ids, panel.prev_month_days[3][d]]), mat[ids, panel.prev_month_days[3][d]], avg28)

    # YoY Seasonal Difference-in-Differences
    yr_days = np.maximum(d[:, None] - 364 + np.array([-7, 0, 7], dtype=np.int32), 0)
    yr_ok = d[:, None] >= 371
    yr_targ = row_mean(np.where(yr_ok, mat[ids[:, None], yr_days], np.nan), np.nan)
    yr_pre_days = np.maximum((last - 364)[:, None] - np.arange(14, dtype=np.int32), 0)
    yr_pre = row_mean(np.where(last[:, None] >= 378, mat[ids[:, None], yr_pre_days], np.nan), np.nan)
    yoy_delta = np.where(np.isfinite(yr_targ) & np.isfinite(yr_pre), np.clip(yr_targ - yr_pre, -2.0, 2.0), 0.0)
    lag364 = np.where(np.isfinite(yr_targ), yr_targ, anchor)

    pr_d = promo_mat[ids, d]
    pr_prev = promo_mat[ids, np.maximum(d - 1, 0)]
    pr_next = promo_mat[ids, np.minimum(d + 1, panel.n_days - 1)]
    pr_same = promo_mat[ids[:, None], same_days[:, :4]].mean(axis=1)

    extra = []
    if is_store and tx_sim is not None:
        tx_rec = tx_sim[ids[:, None], rec56_days[:, :28]]
        tx_avg28 = row_mean(tx_rec)
        tx_avg7 = row_mean(tx_rec[:, :7], tx_avg28)
        tx_lag1 = np.where(np.isfinite(tx_rec[:, 0]), tx_rec[:, 0], tx_avg7)
        extra = [tx_avg28, tx_avg7 - tx_avg28, tx_lag1 - tx_avg7, panel.local_day[ids, d]]
    else:
        extra = [np.zeros(len(ids), dtype=np.float32)] * 4

    doy = panel.doy_arr[d]
    x = np.column_stack([
        anchor, avg28, med28, avg7 - avg28, avg28 - avg56, same_mean - anchor,
        *lags, *wk_lags,
        pm1 - anchor, pm2 - anchor, pm3 - anchor,
        lag364 - anchor, yoy_delta,
        pr_d, pr_prev, pr_next, pr_d - pr_prev, pr_d - pr_next, pr_d - pr_same,
        *extra,
        panel.oil_ma7[last] / 50.0,
        panel.dow_arr[d].astype(np.float32),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        panel.month_day[d] / 31.0,
        panel.days_to_eom[d] / 31.0,
        panel.is_payday[d].astype(np.float32),
        panel.days_since_payday[d] / 15.0,
        panel.national_day[d],
        panel.national_event[d],
        panel.is_pre_nat_holiday[d],
        panel.is_post_nat_holiday[d],
        panel.is_puente_sat[d],
        panel.is_puente_sun[d],
        ids.astype(np.float32),
    ]).astype(np.float32)
    return x, anchor


def forecast_aggregates(
    panel: SimpleNamespace,
    cutoff: int,
    history_days: int = 850,
    smoke: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Recursively forecast 16-day Family x Date (33, 16) and Store x Date (54, 16) aggregate log1p means.
    Runs in ~5 seconds per fold!
    """
    tx_sim, _ = forecast_transactions_recursive(panel, cutoff, history_days=history_days, smoke=smoke)

    def fit_roll(mat_orig: np.ndarray, promo_mat: np.ndarray, is_store: bool) -> np.ndarray:
        n_ent = mat_orig.shape[0]
        sim = mat_orig.copy()
        sim[:, cutoff + 1:] = np.nan
        ent_all = np.arange(n_ent, dtype=np.int32)

        start_day = max(70, cutoff - (260 if smoke else history_days))
        tdays = np.arange(start_day, cutoff + 1, 2 if smoke else 1, dtype=np.int32)
        tdays = tdays[~((tdays >= panel.eq_start) & (tdays <= panel.eq_end))]

        e_grid = np.repeat(ent_all, len(tdays))
        d_grid = np.tile(tdays, n_ent)
        y_t = sim[e_grid, d_grid]
        keep = np.isfinite(y_t)

        X_tr, anc_tr = _agg_features(panel, sim, promo_mat, e_grid[keep], d_grid[keep], is_store, tx_sim)
        y_res = (y_t[keep] - anc_tr).astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_grid[keep])
        cat_col = [X_tr.shape[1] - 1]

        m_lgb = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=80 if smoke else 450,
            learning_rate=0.06 if smoke else 0.035,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=4.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        m_lgb.fit(X_tr, y_res, sample_weight=w_tr, categorical_feature=cat_col)

        m_cat = CatBoostRegressor(
            loss_function="RMSE",
            iterations=80 if smoke else 450,
            learning_rate=0.07 if smoke else 0.045,
            depth=6,
            l2_leaf_reg=5.0,
            border_count=128,
            random_seed=42,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )
        m_cat.fit(X_tr, y_res, sample_weight=w_tr)

        out = np.zeros((n_ent, HORIZON), dtype=np.float32)
        for h in range(1, HORIZON + 1):
            dc = cutoff + h
            da = np.full(n_ent, dc, dtype=np.int32)
            xh, ah = _agg_features(panel, sim, promo_mat, ent_all, da, is_store, tx_sim)
            ph = np.maximum(ah + 0.5 * m_lgb.predict(xh) + 0.5 * m_cat.predict(xh), 0.0).astype(np.float32)
            sim[:, dc] = ph
            out[:, h - 1] = ph
        return out

    fam_hat = fit_roll(panel.family_daily, panel.family_promo_daily, is_store=False)
    st_hat = fit_roll(panel.store_daily, panel.store_promo_daily, is_store=True)
    return fam_hat, st_hat
