"""Step 22 (Pillar 1): Puente/Holiday-Despiked Store Traffic Forecaster (`tx_hat_v2`) & Shared State.

Directly fixes the #1 raw-data blind spot discovered across Steps 0-21:
  - National Holidays & 3-day Puente weekends (e.g. Fri 2017-08-11 +0.072, Sat 2017-08-12 -0.109,
    Sun 2017-08-13 -0.124; and identically 2016-08-12..14 right before `aug2016_h2`!) poisoned
    `Step 2 tx_hat`'s `ema65` and `anchor`, dragging `Sat Aug 26` down by -0.065 and `Sun Aug 27`
    down by -0.068!
  - Fix (100% strictly causal <= cutoff, using ONLY known `holidays_events.csv` dates):
      1. Build store-day anomaly mask `anom_st_day = (nat > 0) | (puente_sat > 0) | (puente_sun > 0) | (local > 0)`.
      2. Mask anomaly days out of `same_tx` (`ema65_clean`, `same_med_clean`, `anchor_clean`) and `rec28`
         (`avg7_clean`, `avg28_clean`) so a Puente weekend NEVER drags down normal subsequent weekends!
      3. Pass explicit past-lag holiday/puente/payday flags (`lag1_is_anom`, `lag7_is_nat`,
         `lag7_is_puente`, `lag7_is_local`, `lag7_is_payday`, `lag14_is_puente`, `days_since_puente`).
      4. Dual LGBM-L2 + LGBM-Huber ensemble (~6s/fold on 4 CPU threads).
"""

from __future__ import annotations

from types import SimpleNamespace

import lightgbm as lgb
import numpy as np

from .step1_clean_data import HORIZON, annual_peak_weights, row_mean, row_median
from .step16_dir_2block_v6 import _build_calendar_year_lookup


def build_holiday_anomaly_masks(panel: SimpleNamespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly exogenous holiday/puente masks from `holidays_events.csv` features on `panel`."""
    n_d = panel.n_days
    is_puente_day = (
        (panel.national_day > 0.5) | (panel.is_puente_sat > 0.5) | (panel.is_puente_sun > 0.5)
    )
    anom_st_day = is_puente_day[None, :] | (panel.local_day > 0.5)

    days_since_puente = np.full(n_d, 30.0, dtype=np.float32)
    last_p = -999
    for d in range(n_d):
        if is_puente_day[d]:
            last_p = d
            days_since_puente[d] = 0.0
        elif last_p >= 0:
            days_since_puente[d] = float(min(d - last_p, 30))
    return anom_st_day, is_puente_day, days_since_puente


def _tx_features_v2(
    panel: SimpleNamespace,
    tx_mat: np.ndarray,
    anom_st_day: np.ndarray,
    is_puente_day: np.ndarray,
    days_since_puente: np.ndarray,
    st: np.ndarray,
    d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    st = np.asarray(st, dtype=np.int32)
    d = np.asarray(d, dtype=np.int32)
    last = np.maximum(d - 1, 0)

    rec28_days = np.maximum(last[:, None] - np.arange(28, dtype=np.int32), 0)
    rec28 = tx_mat[st[:, None], rec28_days]
    rec28_anom = anom_st_day[st[:, None], rec28_days]
    rec28_clean = np.where(rec28_anom, np.nan, rec28)

    avg28 = row_mean(rec28)
    avg28_c = row_mean(rec28_clean, avg28)
    avg7 = row_mean(rec28[:, :7], avg28)
    avg7_c = row_mean(rec28_clean[:, :7], avg28_c)
    med28_c = row_median(rec28_clean, avg28_c)

    same_days = np.maximum(d[:, None] - 7 * np.arange(1, 9, dtype=np.int32), 0)
    same_tx = tx_mat[st[:, None], same_days]
    same_anom = anom_st_day[st[:, None], same_days]
    same_tx_clean = np.where(same_anom, np.nan, same_tx)

    same_mean_c = row_mean(same_tx_clean, avg28_c)
    same_med_c = row_median(same_tx_clean, med28_c)
    ema_w = np.where(np.isfinite(same_tx_clean), (0.65 ** np.arange(8, dtype=np.float32))[None, :], 0.0)
    ema65_c = np.where(
        ema_w.sum(axis=1) > 0,
        (ema_w * np.nan_to_num(same_tx_clean)).sum(axis=1) / np.maximum(ema_w.sum(axis=1), 1e-8),
        same_mean_c,
    )
    anchor = (0.50 * ema65_c + 0.50 * same_med_c).astype(np.float32)

    lag1 = np.where(np.isfinite(rec28[:, 0]), rec28[:, 0], avg7_c)
    lag2 = np.where(np.isfinite(rec28[:, 1]), rec28[:, 1], avg7_c)
    lag3 = np.where(np.isfinite(rec28[:, 2]), rec28[:, 2], avg7_c)
    lag7 = np.where(np.isfinite(same_tx[:, 0]), same_tx[:, 0], anchor)
    lag7_c = np.where(np.isfinite(same_tx_clean[:, 0]), same_tx_clean[:, 0], anchor)
    lag14 = np.where(np.isfinite(same_tx[:, 1]), same_tx[:, 1], anchor)
    lag28 = np.where(np.isfinite(same_tx[:, 3]), same_tx[:, 3], anchor)

    pm1 = np.where(np.isfinite(tx_mat[st, panel.prev_month_days[1][d]]), tx_mat[st, panel.prev_month_days[1][d]], avg28_c)
    pm2 = np.where(np.isfinite(tx_mat[st, panel.prev_month_days[2][d]]), tx_mat[st, panel.prev_month_days[2][d]], avg28_c)
    pm3 = np.where(np.isfinite(tx_mat[st, panel.prev_month_days[3][d]]), tx_mat[st, panel.prev_month_days[3][d]], avg28_c)

    yr_days = np.maximum(d[:, None] - 364 + np.array([-7, 0, 7], dtype=np.int32), 0)
    yr_hist = np.where(d[:, None] >= 371, tx_mat[st[:, None], yr_days], np.nan)
    yr_avg = row_mean(yr_hist, anchor)
    lag364 = np.where(np.isfinite(yr_hist[:, 1]), yr_hist[:, 1], yr_avg)

    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    lag1_is_anom = anom_st_day[st, last].astype(np.float32)
    lag7_is_nat = (panel.national_day[d_m7] > 0.5).astype(np.float32)
    lag7_is_puente = ((panel.is_puente_sat[d_m7] > 0.5) | (panel.is_puente_sun[d_m7] > 0.5)).astype(np.float32)
    lag7_is_local = (panel.local_day[st, d_m7] > 0.5).astype(np.float32)
    lag7_is_payday = panel.is_payday[d_m7].astype(np.float32)
    lag14_is_puente = is_puente_day[d_m14].astype(np.float32)

    st_promo_d = panel.store_promo_daily[st, d]
    st_promo_prev = panel.store_promo_daily[st, last]
    st_promo_next = panel.store_promo_daily[st, np.minimum(d + 1, panel.n_days - 1)]

    x = np.column_stack([
        anchor, avg28_c, med28_c, avg7_c - avg28_c, avg7 - avg7_c, same_mean_c - anchor,
        lag1 - avg7_c, lag2 - avg7_c, lag3 - avg7_c, lag7 - anchor, lag7_c - anchor, lag14 - anchor, lag28 - anchor,
        pm1 - anchor, pm2 - anchor, pm3 - anchor,
        lag364 - anchor, yr_avg - anchor,
        lag1_is_anom, lag7_is_nat, lag7_is_puente, lag7_is_local, lag7_is_payday, lag14_is_puente,
        days_since_puente[d] / 15.0,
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


def forecast_transactions_puente_clean_v2(
    panel: SimpleNamespace,
    cutoff: int,
    history_days: int = 850,
    smoke: bool = False,
) -> tuple[np.ndarray, float | None]:
    """Puente/Holiday-Despiked Recursive Store Traffic Forecaster (`tx_hat_v2`)."""
    n_stores = len(panel.store_index)
    tx_clean = panel.tx_log.copy()
    tx_clean[panel.store_outage_day] = np.nan

    tx_sim = tx_clean.copy()
    tx_sim[:, cutoff + 1 :] = np.nan
    anom_st_day, is_puente_day, days_since_puente = build_holiday_anomaly_masks(panel)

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
        x_p, anc_p = _tx_features_v2(panel, tx_clean, anom_st_day, is_puente_day, days_since_puente, st_k, d_k)
        w_val = float(annual_peak_weights(np.array([float(cutoff - td)]))[0])
        xs.append(x_p)
        ys.append((target[keep] - anc_p).astype(np.float32))
        ws.append(np.full(len(st_k), w_val, dtype=np.float32))

    X_tr = np.vstack(xs)
    y_tr = np.concatenate(ys)
    w_tr = np.concatenate(ws)
    cat_col = [X_tr.shape[1] - 1]

    m_l2 = lgb.LGBMRegressor(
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
        random_state=2201,
        n_jobs=-1,
        verbosity=-1,
    )
    m_l2.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_col)

    m_h = lgb.LGBMRegressor(
        objective="huber",
        alpha=0.25,
        n_estimators=80 if smoke else 450,
        learning_rate=0.06 if smoke else 0.038,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=3.0,
        random_state=2202,
        n_jobs=-1,
        verbosity=-1,
    )
    m_h.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_col)

    for h in range(1, HORIZON + 1):
        td = cutoff + h
        if td >= panel.n_days:
            break
        d_k = np.full(n_stores, td, dtype=np.int32)
        x_f, anc_f = _tx_features_v2(panel, tx_sim, anom_st_day, is_puente_day, days_since_puente, stores_all, d_k)
        pred_res = 0.50 * m_l2.predict(x_f) + 0.50 * m_h.predict(x_f)
        tx_sim[:, td] = np.maximum(anc_f + pred_res, 0.0).astype(np.float32)

    end_d = min(cutoff + HORIZON + 1, panel.n_days)
    act = panel.tx_log[:, cutoff + 1 : end_d]
    prd = tx_sim[:, cutoff + 1 : end_d]
    ok = np.isfinite(act) & (~panel.store_outage_day[:, cutoff + 1 : end_d])
    val_rmsle = float(np.sqrt(np.mean((prd[ok] - act[ok]) ** 2))) if ok.any() else None
    return tx_sim, val_rmsle


def build_puente_clean_state_v2(
    panel: SimpleNamespace,
    cutoff: int,
    smoke: bool = False,
) -> SimpleNamespace:
    """Shared strictly-causal Step 22 state (`tx_hat_v2` + `mu180/mu365/sd365` + holiday anomaly masks)."""
    n_s, n_d = panel.n_series, panel.n_days
    end_h = min(cutoff + HORIZON, n_d - 1)

    y_h = panel.y[:, : cutoff + 1].copy()
    eq_lo, eq_hi = max(0, panel.eq_start), min(cutoff + 1, panel.eq_end + 1)
    if eq_lo < eq_hi:
        y_h[:, eq_lo:eq_hi] = np.nan

    w365 = max(0, cutoff - 365)
    w180 = max(0, cutoff - 180)
    mu365 = np.zeros(n_s, dtype=np.float32)
    sd365 = np.ones(n_s, dtype=np.float32)
    mu180 = np.zeros(n_s, dtype=np.float32)
    for s in range(n_s):
        v = y_h[s, w365:]
        v = v[np.isfinite(v)]
        if len(v) < 30:
            v = y_h[s]
            v = v[np.isfinite(v)]
        if len(v) > 0:
            mu365[s] = float(np.mean(v))
            sd365[s] = float(max(np.std(v), 0.25))
        v180 = y_h[s, w180:]
        v180 = v180[np.isfinite(v180)]
        mu180[s] = float(np.mean(v180)) if len(v180) >= 30 else mu365[s]

    tx_sim, tx_val = forecast_transactions_puente_clean_v2(panel, cutoff, smoke=smoke)
    tx_w = tx_sim[:, max(0, cutoff - 365) : cutoff + 1]
    tx_mu = np.nanmean(tx_w, axis=1, keepdims=True)
    tx_sd = np.maximum(np.nanstd(tx_w, axis=1, keepdims=True), 0.15)
    tx_z = np.nan_to_num((tx_sim - tx_mu) / tx_sd, nan=0.0).astype(np.float32)

    anom_st_day, is_puente_day, days_since_puente = build_holiday_anomaly_masks(panel)
    cal_yr = _build_calendar_year_lookup(panel)

    return SimpleNamespace(
        mu365=mu365,
        sd365=sd365,
        mu180=mu180,
        tx_z=tx_z,
        tx_sim=tx_sim,
        tx_val=tx_val,
        anom_st_day=anom_st_day,
        is_puente_day=is_puente_day,
        days_since_puente=days_since_puente,
        cal_yr=cal_yr,
        end_h=end_h,
    )
