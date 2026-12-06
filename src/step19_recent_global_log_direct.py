"""Step 19 (Pillar 1): Post-Promo Global Cross-Family Exact-Log365 Direct-Stacked Quad (`G19D`).

Replaces the stale 2013-2017 Prelaunch-Z Global models (`S12 GR/GD`) with a 100% Post-Promo,
ZERO-prelaunch-mask, EXACT-`log1p` Global Cross-Family Direct-Stacked architecture:
  1. ONE Global Model across ALL 1,782 series (`54 stores x 33 families`) — pools cross-family signal
     for high-MSE spiky/intermittent families (`LINGERIE`, `GROCERY II`, `CELEBRATION`, `HARDWARE`,
     `MAGAZINES`, `BEAUTY`) and newly opened/reopened stores (`Store 18`, `Store 52`, `Store 53`).
  2. Post-Promo-Launch origins ONLY (`o >= max(485, cutoff - 820)`, 2014-05+ -> ZERO 2013/early-2014
     fake `onpromotion == 0.0000` contamination!).
  3. Static 1-year recent centering `y_log(o+h) - mu_365` in EXACT competition `log1p` RMSLE space
     (ZERO `1/sd_s` Z-score distortion & ZERO pre-launch zero masking!).
  4. Upgraded strictly-causal feature suite:
     - Multi-scale recent trend (`a60`, `a90`, `a180`, `a28 - a90`) <= origin `o`
     - Cross-sectional Store & Family momentum (`st_a7 - st_a28`, `fam_a7 - fam_a28`, etc.) <= origin `o`
     - Store-Wide & Family-Wide Promo Halo at target `t = o+h` (known exogenous!)
     - Exact Payday-Cycle lags (`t - 15`, `t - 30` capped `<= o`) + `Step 2 tx_hat` + leap-year calendar
  5. 4 Drift-Free Engines: `lgbm_l2`, `lgbm_h (alpha=1.2)`, `xgb_h (slope=1.2)`, `cat_h (delta=1.2)`.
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
from .step17_recent_pfz365 import build_recent_z365_state


def causal_trailing_mean(mat: np.ndarray, win: int) -> np.ndarray:
    """Fast O(N*D) strictly causal trailing mean over [d-win+1 .. d] (handles NaNs cleanly)."""
    n_r, n_d = mat.shape
    fin = np.isfinite(mat).astype(np.float32)
    val = np.nan_to_num(mat, nan=0.0).astype(np.float32)
    cs_v = np.cumsum(val, axis=1)
    cs_c = np.cumsum(fin, axis=1)
    out = np.full((n_r, n_d), np.nan, dtype=np.float32)
    out[:, :win] = np.where(cs_c[:, :win] > 0, cs_v[:, :win] / np.maximum(cs_c[:, :win], 1.0), np.nan)
    if n_d > win:
        dv = cs_v[:, win:] - cs_v[:, :-win]
        dc = cs_c[:, win:] - cs_c[:, :-win]
        out[:, win:] = np.where(dc > 0, dv / np.maximum(dc, 1.0), np.nan)
    return out


def build_postpromo_cross_stats(panel: SimpleNamespace, Y_full: np.ndarray, cutoff: int) -> SimpleNamespace:
    """Strictly causal (<= cutoff) multi-scale & cross-sectional store/family stats + exogenous promo halo."""
    n_s, n_d = Y_full.shape
    n_st = len(panel.store_index)
    n_fam = int(panel.family_codes.max()) + 1

    # Per-series multi-scale causal trailing means (strictly <= origin o when indexed at o!)
    a60 = causal_trailing_mean(Y_full, 60)
    a90 = causal_trailing_mean(Y_full, 90)
    a180 = causal_trailing_mean(Y_full, 180)

    # Cross-sectional Store & Family daily means strictly <= cutoff
    st_daily = np.full((n_st, n_d), np.nan, dtype=np.float32)
    for st in range(n_st):
        m = panel.store_codes == st
        sub = Y_full[m, : cutoff + 1]
        cnt = np.isfinite(sub).sum(axis=0)
        st_daily[st, : cutoff + 1] = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), np.nan)

    fam_daily = np.full((n_fam, n_d), np.nan, dtype=np.float32)
    for fm in range(n_fam):
        m = panel.family_codes == fm
        sub = Y_full[m, : cutoff + 1]
        cnt = np.isfinite(sub).sum(axis=0)
        fam_daily[fm, : cutoff + 1] = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), np.nan)

    st_a7 = causal_trailing_mean(st_daily, 7)
    st_a28 = causal_trailing_mean(st_daily, 28)
    st_a365 = causal_trailing_mean(st_daily, 365)
    fam_a7 = causal_trailing_mean(fam_daily, 7)
    fam_a28 = causal_trailing_mean(fam_daily, 28)
    fam_a365 = causal_trailing_mean(fam_daily, 365)

    # Exogenous Store-Wide & Family-Wide Promo trailing 28-day baselines (promo is known for all days!)
    st_pr_ma28 = causal_trailing_mean(panel.store_promo_daily.astype(np.float32), 28)
    fam_pr_ma28 = causal_trailing_mean(panel.family_promo_daily.astype(np.float32), 28)

    return SimpleNamespace(
        a60=a60,
        a90=a90,
        a180=a180,
        st_a7=st_a7,
        st_a28=st_a28,
        st_a365=st_a365,
        fam_a7=fam_a7,
        fam_a28=fam_a28,
        fam_a365=fam_a365,
        st_pr_ma28=st_pr_ma28,
        fam_pr_ma28=fam_pr_ma28,
    )


def _make_g19_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_r: SimpleNamespace,
    cs: SimpleNamespace,
    Y_full: np.ndarray,
    s_vec: np.ndarray,
    o_vec: np.ndarray,
    h_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    k = s_vec
    o = o_vec
    h = h_vec
    t = o + h
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    # 1. Origin snapshot lags (strictly <= origin o!)
    d14_o = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    y_snap = Y_full[k[:, None], d14_o]
    d28_o = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    y28_o = Y_full[k[:, None], d28_o]

    a7 = row_mean(y_snap[:, :7], 0.0)
    a14 = row_mean(y_snap, a7)
    a28 = row_mean(y28_o, a14)
    med28 = row_median(y28_o, a28)
    std28 = np.sqrt(row_mean((y28_o - a28[:, None]) ** 2, 0.0))

    # Multi-scale recent trend (strictly <= origin o!)
    a60_v = np.nan_to_num(cs.a60[k, o], nan=a28)
    a90_v = np.nan_to_num(cs.a90[k, o], nan=a60_v)
    a180_v = np.nan_to_num(cs.a180[k, o], nan=a90_v)

    # 2. Same-weekday-of-target lags strictly <= origin o!
    k_wk = ((h + 6) // 7).astype(np.int32)
    sw_d = np.column_stack([np.maximum(t - 7 * (k_wk + j), 0) for j in range(6)])
    sw_v = Y_full[k[:, None], sw_d]
    sw_m = row_mean(sw_v, a28)
    sw_med = row_median(sw_v, sw_m)
    ew = (0.55 ** np.arange(6, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw_v), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_v)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    # Static 1-year recent mean centering in exact log1p units (ZERO 1/sd_s!)
    anc = st_r.mu365[k].astype(np.float32)

    nz7 = np.nanmean((y_snap[:, :7] > 1e-4).astype(np.float32), axis=1)
    nz28 = np.nanmean((y28_o > 1e-4).astype(np.float32), axis=1)
    nz_sw = np.nanmean((sw_v > 1e-4).astype(np.float32), axis=1)

    # 3. Month-aligned, Payday-cycle (t-15, t-30), & Exact Leap-Year Calendar Annual Lags (all <= o!)
    pm1 = Y_full[k, np.minimum(panel.prev_month_days[1][t], o)]
    pm2 = Y_full[k, np.minimum(panel.prev_month_days[2][t], o)]
    pm3 = Y_full[k, np.minimum(panel.prev_month_days[3][t], o)]
    pay15 = Y_full[k, np.maximum(np.minimum(t - 15, o), 0)]
    pay30 = Y_full[k, np.maximum(np.minimum(t - 30, o), 0)]

    y364 = np.where(t >= 375, Y_full[k, np.maximum(t - 364, 0)], np.nan)
    y371 = np.where(t >= 375, Y_full[k, np.maximum(t - 371, 0)], np.nan)
    y357 = np.where(t >= 375, Y_full[k, np.maximum(t - 357, 0)], np.nan)
    y728 = np.where(t >= 735, Y_full[k, np.maximum(t - 728, 0)], np.nan)

    c1 = st_r.cal_yr[1][t]
    c2 = st_r.cal_yr[2][t]
    y1_cal = np.where(c1 >= 0, Y_full[k, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Y_full[k, np.maximum(c2, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Y_full[k[:, None], d_y1_pre], np.nan), np.nan)

    # 4. Cross-sectional Store & Family momentum (strictly <= origin o!)
    st_a7_o = np.nan_to_num(cs.st_a7[st, o], nan=0.0)
    st_a28_o = np.nan_to_num(cs.st_a28[st, o], nan=st_a7_o)
    st_a365_o = np.nan_to_num(cs.st_a365[st, o], nan=st_a28_o)
    fam_a7_o = np.nan_to_num(cs.fam_a7[fam, o], nan=0.0)
    fam_a28_o = np.nan_to_num(cs.fam_a28[fam, o], nan=fam_a7_o)
    fam_a365_o = np.nan_to_num(cs.fam_a365[fam, o], nan=fam_a28_o)

    # 5. Known promo at target t + Store-Wide & Family-Wide Promo Halo + episodes
    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st_r.end_h)
    t_p2 = np.minimum(t + 2, st_r.end_h)
    t_m7 = np.maximum(t - 7, 0)
    pr0 = panel.promo[k, t]
    pr_avg28 = row_mean(panel.promo[k[:, None], d28_o], 0.0)
    pr_sw4 = row_mean(panel.promo[k[:, None], sw_d[:, :4]], 0.0)

    st_pr_t = panel.store_promo_daily[st, t]
    st_pr_d = st_pr_t - np.nan_to_num(cs.st_pr_ma28[st, t], nan=st_pr_t)
    fam_pr_t = panel.family_promo_daily[fam, t]
    fam_pr_d = fam_pr_t - np.nan_to_num(cs.fam_pr_ma28[fam, t], nan=fam_pr_t)

    # 6. Forecasted store traffic (`Step 2 tx_hat`) at target t + origin momentum
    tx0 = st_r.tx_z[st, t]
    tx7 = row_mean(st_r.tx_z[st[:, None], d14_o[:, :7]], 0.0)
    tx28 = row_mean(st_r.tx_z[st[:, None], d28_o], tx7)

    # 7. Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown at target t
    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (t.astype(np.float32) - 1000.0) / 365.25

    X = np.hstack([
        np.column_stack([h.astype(np.float32), (h <= 7).astype(np.float32)]),
        y_snap - anc[:, None],
        sw_v - anc[:, None],
        np.column_stack([
            anc, a7, a14, a28, med28, std28,
            a7 - a28, a28 - a90_v, a60_v - anc, a90_v - anc, a180_v - anc,
            sw_m - anc, sw_med - anc, sw_ema - a28,
            nz7, nz28, nz_sw,
            pm1 - anc, pm2 - anc, pm3 - anc, pay15 - anc, pay30 - anc,
            y364 - anc, y371 - anc, y357 - anc, y728 - anc,
            y1_cal - anc, y2_cal - anc, y1_cal - y1_pre, y364 - y1_pre,
            st_a7_o - st_a28_o, st_a28_o - st_a365_o,
            fam_a7_o - fam_a28_o, fam_a28_o - fam_a365_o,
            pr0, pr0 - panel.promo[k, t_m1], pr0 - panel.promo[k, t_p1], pr0 - panel.promo[k, t_p2],
            pr0 - panel.promo[k, t_m7], pr0 - pr_sw4, pr0 - pr_avg28,
            st_pr_t, st_pr_d, fam_pr_t, fam_pr_d,
            aux.run_len[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            tx0, tx0 - st_r.tx_z[st, t_m1], tx0 - st_r.tx_z[st, t_m7], tx0 - tx7, tx0 - tx28, tx7 - tx28,
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t],
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t],
            sierra_aug, sierra_to_sep1, t_yr,
            st_r.mu365[k], st_r.sd365[k],
            fam.astype(np.float32), st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X, anc


def train_predict_step19_recent_global_log_direct(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_r: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 19 Pillar 1 Post-Promo Global Cross-Family Exact-Log365 Direct-Stacked Quad:
      - `results/step19_g_log365_dir_lgbm_l2_{fold}.csv`
      - `results/step19_g_log365_dir_lgbm_h_{fold}.csv`
      - `results/step19_g_log365_dir_xgb_h_{fold}.csv`
      - `results/step19_g_log365_dir_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step19_g_log365_dir_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 19 Global PF-Log365-Direct -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    active_s = np.where(~never_sold)[0].astype(np.int32)

    if st_r is None:
        st_r = build_recent_z365_state(panel, cutoff, smoke=smoke)

    Y_full = panel.y.copy().astype(np.float32)
    Y_full[:, cutoff + 1 :] = np.nan
    cs = build_postpromo_cross_stats(panel, Y_full, cutoff)

    # Post-Promo-Launch origins ONLY (d_min_o >= 485 = 2014-05-01; ~36 origins -> ~950k global rows!)
    d_min_o = max(485, cutoff - (240 if smoke else 820))
    if smoke:
        orig_arr = np.array(sorted(set(list(range(cutoff - 16, d_min_o - 1, -48)) + [cutoff - 8])), dtype=np.int32)
    else:
        base_o = list(range(cutoff - 16, max(d_min_o, cutoff - 360) - 1, -16))
        older_o = list(range(cutoff - 395, d_min_o - 1, -34)) if cutoff - 395 >= d_min_o else []
        recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= d_min_o]
        anniv_o = [o for o in range(cutoff - 350, max(d_min_o, cutoff - 386) - 1, -9) if o >= d_min_o]
        orig_arr = np.array(sorted(set(base_o + older_o + recent_o + anniv_o)), dtype=np.int32)

    h_arr = np.arange(1, HORIZON + 1, dtype=np.int32)
    o_p = np.repeat(orig_arr, HORIZON)
    h_p = np.tile(h_arr, len(orig_arr))
    t_p = o_p + h_p
    ok = (o_p >= d_min_o) & (t_p <= cutoff) & ((t_p < panel.eq_start) | (t_p > panel.eq_end))
    o_p, h_p, t_p = o_p[ok], h_p[ok], t_p[ok]

    s_grid = np.repeat(active_s, len(o_p))
    o_grid = np.tile(o_p, len(active_s))
    h_grid = np.tile(h_p, len(active_s))
    t_grid = np.tile(t_p, len(active_s))
    y_grid = Y_full[s_grid, t_grid]
    valid = np.isfinite(y_grid)

    s_tr = s_grid[valid]
    o_tr = o_grid[valid]
    h_tr = h_grid[valid]
    t_tr = t_grid[valid]
    y_raw_tr = y_grid[valid].astype(np.float32)
    w_tr = annual_peak_weights(cutoff - t_tr).astype(np.float32)

    print(f"  {fold:10s} | Step 19 Global Log365-Dir: {len(orig_arr)} origins -> {len(s_tr):,d} rows...", flush=True)
    X_tr, anc_tr = _make_g19_dir_features(panel, aux, st_r, cs, Y_full, s_tr, o_tr, h_tr)
    y_tr = np.clip(y_raw_tr - anc_tr, -4.5, 4.5).astype(np.float32)

    o_va = np.full(len(s_va), cutoff, dtype=np.int32)
    X_va, anc_va = _make_g19_dir_features(panel, aux, st_r, cs, Y_full, s_va, o_va, ld_va)
    print(f"  {fold:10s} | Built X_tr {X_tr.shape} in {time.time() - t_fold:.1f}s", flush=True)

    preds_log = {}
    if need_map["lgbm_l2"]:
        t1 = time.time()
        m_l2 = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=70 if smoke else 340,
            learning_rate=0.08 if smoke else 0.052,
            num_leaves=63,
            min_child_samples=80,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=19101,
            n_jobs=-1,
            verbosity=-1,
        )
        m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
        preds_log["lgbm_l2"] = np.maximum(anc_va + np.clip(m_l2.predict(X_va), -4.5, 4.5), 0.0)
        print(f"    [g19_lgbm_l2] done ({time.time() - t1:.1f}s)", flush=True)

    if need_map["lgbm_h"]:
        t1 = time.time()
        m_lh = lgb.LGBMRegressor(
            objective="huber",
            alpha=1.2,
            n_estimators=70 if smoke else 340,
            learning_rate=0.08 if smoke else 0.055,
            num_leaves=63,
            min_child_samples=80,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=19102,
            n_jobs=-1,
            verbosity=-1,
        )
        m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
        preds_log["lgbm_h"] = np.maximum(anc_va + np.clip(m_lh.predict(X_va), -4.5, 4.5), 0.0)
        print(f"    [g19_lgbm_h ] done ({time.time() - t1:.1f}s)", flush=True)

    if need_map["xgb_h"]:
        t1 = time.time()
        m_x = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=1.2,
            tree_method="hist",
            max_bin=128,
            n_estimators=70 if smoke else 260,
            learning_rate=0.08 if smoke else 0.055,
            max_depth=7,
            min_child_weight=50,
            subsample=0.80,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=19103,
            n_jobs=-1,
            verbosity=0,
        )
        m_x.fit(X_tr, y_tr, sample_weight=w_tr)
        preds_log["xgb_h"] = np.maximum(anc_va + np.clip(m_x.predict(X_va), -4.5, 4.5), 0.0)
        print(f"    [g19_xgb_h  ] done ({time.time() - t1:.1f}s)", flush=True)

    if need_map["cat_h"]:
        t1 = time.time()
        m_c = CatBoostRegressor(
            loss_function="Huber:delta=1.2",
            iterations=90 if smoke else 400,
            learning_rate=0.10 if smoke else 0.068,
            depth=7,
            l2_leaf_reg=8.0,
            border_count=128,
            random_seed=19104,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )
        m_c.fit(np.nan_to_num(X_tr, nan=0.0), y_tr, sample_weight=w_tr)
        preds_log["cat_h"] = np.maximum(anc_va + np.clip(m_c.predict(np.nan_to_num(X_va, nan=0.0)), -4.5, 4.5), 0.0)
        print(f"    [g19_cat_h  ] done ({time.time() - t1:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step19_g_log365_dir_{k}_{fold}"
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
                f"  ==> {fold:10s} [s19_gd_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S19_G_LOG365_D] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 19 Global Log365-Direct sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
