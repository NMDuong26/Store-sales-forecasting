"""Step 11 (Pillars 1 & 2): Prelaunch-Cleaned, Leap-Year-Aligned, Damped-Hierarchy PF-ZNorm Quad-Engine.

Directly fixes all 3 structural flaws discovered in the Step 10 forensic audit:
  1. CAUSAL PRE-LAUNCH ZERO MASKING (`mask_prelaunch=True`):
       - Eliminates all 250,887 fake pre-POS-launch 0.0 cells (9.09% of train.csv across 595 series:
         2013 pre-launch for 9 departments, 2013-2014 pre-launch for SCHOOL, 2013-2015 for BABY CARE,
         2013-2016 for BOOKS) strictly causally (`t < first_positive_day <= cutoff -> NaN`).
       - Fixes mu_s/sd_s distortion (e.g., BOOKS 0.159 -> 0.376), lag728 fake negatives, and 2013-2015 hierarchy!
  2. EXACT CALENDAR-DATE LEAP-YEAR ANNUAL LAGS (`d_cal_y1, d_cal_y2, d_cal_y3`):
       - Fixes the 2016 leap-year bug (2017-08-31 minus 2015-08-31 = 731 days, NOT 730 or 728!).
       - Explicitly aligns paydays (15th & 31st) and Sept 1st Sierra Back-to-School countdown (`sierra_to_sep1`).
  3. DAMPED CROSS-STORE Z-HIERARCHY (`0.65 * live + 0.35 * causal_seasonal_prior`):
       - Contraction-stable rollout kills the Step 10 Extra-Trees +0.016 positive-feedback drift on Test
         while retaining the full cross-store seasonal pulse across all 4 engines (`lgbm_h`, `lgbm_et`, `xgb`, `cat`).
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
    row_mean,
)
from .step2_recursive_pf import forecast_transactions_recursive
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import _safe_nanmean, compute_family_hierarchy


# ---------------------------------------------------------------------------
# 1. EXACT CALENDAR-DATE ANNUAL LOOKUP (HANDLES LEAP YEAR 2016 -> d-365, d-731!)
# ---------------------------------------------------------------------------

def build_exact_cal_annual_days(panel: SimpleNamespace) -> dict[int, np.ndarray]:
    """
    For each day index d in 0..n_days-1, compute exact same-(month, day) index
    offset years ago (1, 2, 3 years), returning -1 when before panel.origin.
    Automatically hits d-365 (2016-08-31) and d-731 (2015-08-31 across leap year 2016!).
    """
    cal = pd.date_range(panel.origin, periods=panel.n_days)
    out = {}
    for yrs in (1, 2, 3):
        arr = np.full(panel.n_days, -1, dtype=np.int32)
        for i, dt in enumerate(cal):
            ty = dt.year - yrs
            tm = dt.month
            td = min(dt.day, 28) if (tm == 2 and dt.day == 29 and (ty % 4 != 0)) else dt.day
            src = pd.Timestamp(year=ty, month=tm, day=td)
            idx = int((src - panel.origin).days)
            if 0 <= idx < panel.n_days:
                arr[i] = idx
        out[yrs] = arr
    return out


# ---------------------------------------------------------------------------
# 2. CAUSAL PRE-LAUNCH MASKED Z-STATE + SAME-DAY TX_HAT + EXACT CAL LAGS
# ---------------------------------------------------------------------------

def build_prelaunch_clean_z_state(
    panel: SimpleNamespace,
    cutoff: int,
    smoke: bool = False,
) -> SimpleNamespace:
    """
    Build strictly causal pre-launch-masked sales matrix Y_clean (t < first_pos <= cutoff -> NaN),
    clean per-series Z-score normalization (mu_s, sd_s), same-day forecasted `tx_hat_z`,
    centered promo MA7/MA28 truncated at cutoff+16, and exact leap-year calendar annual lookups.
    """
    n_s, n_d = panel.n_series, panel.n_days
    n_st = len(panel.store_index)
    end_h = min(cutoff + HORIZON, n_d - 1)

    # 1. Strictly causal Pre-Launch Zero Masking (only using days <= cutoff!)
    Y_clean = np.full((n_s, n_d), np.nan, dtype=np.float32)
    y_hist = panel.y[:, : cutoff + 1].copy()
    first_pos = np.full(n_s, cutoff + 1, dtype=np.int32)
    for s in range(n_s):
        pos = np.where(np.isfinite(y_hist[s]) & (y_hist[s] > 0.0))[0]
        if len(pos) > 0:
            fp = int(pos[0])
            first_pos[s] = fp
            if fp > 0:
                y_hist[s, :fp] = np.nan
    Y_clean[:, : cutoff + 1] = y_hist

    # 2. Clean causal sales mean/std per series (exclude earthquake & pre-launch NaNs; prefer recent 2yr window)
    y_stat = y_hist.copy()
    eq_lo = max(0, panel.eq_start)
    eq_hi = min(cutoff + 1, panel.eq_end + 1)
    if eq_lo < eq_hi:
        y_stat[:, eq_lo:eq_hi] = np.nan

    w_lo = max(0, cutoff - 730)
    mu_s = np.zeros(n_s, dtype=np.float32)
    sd_s = np.full(n_s, 1.0, dtype=np.float32)
    for s in range(n_s):
        win_s = y_stat[s, w_lo:]
        v_win = win_s[np.isfinite(win_s)]
        if len(v_win) >= 90:
            v = v_win
        else:
            v = y_stat[s][np.isfinite(y_stat[s])]
        if len(v) > 0:
            mu_s[s] = float(np.mean(v))
            sd_s[s] = float(max(np.std(v), 0.35))

    Z_full = np.full((n_s, n_d), np.nan, dtype=np.float32)
    Z_full[:, : cutoff + 1] = (Y_clean[:, : cutoff + 1] - mu_s[:, None]) / sd_s[:, None]

    # 3. Same-day causal + forecasted store traffic (`tx_hat`)
    tx_sim, tx_rmsle = forecast_transactions_recursive(panel, cutoff=cutoff, smoke=smoke)
    if tx_rmsle is not None:
        print(f"    [Step11] tx_hat recursive val RMSLE = {tx_rmsle:.5f}", flush=True)
    tx_hat_z = np.full((n_st, n_d), np.nan, dtype=np.float32)
    for st in range(n_st):
        v = tx_sim[st, : cutoff + 1]
        vf = v[np.isfinite(v)]
        m = float(np.mean(vf)) if len(vf) else 0.0
        sd = float(max(np.std(vf), 0.10)) if len(vf) else 1.0
        tx_hat_z[st, : end_h + 1] = (tx_sim[st, : end_h + 1] - m) / sd

    # 4. Promo Z-score + centered MA7 / MA28 truncated strictly at end_h = cutoff + 16
    pr_raw = panel.promo[:, : end_h + 1].astype(np.float32)
    pr_mu = pr_raw[:, : cutoff + 1].mean(axis=1, keepdims=True)
    pr_sd = np.maximum(pr_raw[:, : cutoff + 1].std(axis=1, keepdims=True), 0.25)
    pr_z = np.zeros((n_s, n_d), dtype=np.float32)
    pr_z[:, : end_h + 1] = (pr_raw - pr_mu) / pr_sd

    pr_ma7_c = np.zeros((n_s, n_d), dtype=np.float32)
    pr_ma28_c = np.zeros((n_s, n_d), dtype=np.float32)
    cs = np.concatenate([np.zeros((n_s, 1), dtype=np.float32), np.cumsum(pr_z[:, : end_h + 1], axis=1)], axis=1)
    idx = np.arange(end_h + 1, dtype=np.int32)
    for half, out_arr in ((3, pr_ma7_c), (14, pr_ma28_c)):
        lo = np.maximum(idx - half, 0)
        hi = np.minimum(idx + half + 1, end_h + 1)
        out_arr[:, : end_h + 1] = (cs[:, hi] - cs[:, lo]) / (hi - lo)[None, :]

    fp = panel.family_promo_daily[:, : end_h + 1]
    sp = panel.store_promo_daily[:, : end_h + 1]
    fp_cs = np.concatenate([np.zeros((fp.shape[0], 1), dtype=np.float32), np.cumsum(fp, axis=1)], axis=1)
    sp_cs = np.concatenate([np.zeros((sp.shape[0], 1), dtype=np.float32), np.cumsum(sp, axis=1)], axis=1)
    lo28 = np.maximum(idx - 14, 0)
    hi28 = np.minimum(idx + 15, end_h + 1)
    fp_del = np.zeros_like(panel.family_promo_daily)
    sp_del = np.zeros_like(panel.store_promo_daily)
    fp_del[:, : end_h + 1] = fp - (fp_cs[:, hi28] - fp_cs[:, lo28]) / (hi28 - lo28)[None, :]
    sp_del[:, : end_h + 1] = sp - (sp_cs[:, hi28] - sp_cs[:, lo28]) / (hi28 - lo28)[None, :]

    cal_yr = build_exact_cal_annual_days(panel)

    return SimpleNamespace(
        Y_clean=Y_clean,
        first_pos=first_pos,
        mu_s=mu_s,
        sd_s=sd_s,
        Z_full=Z_full,
        tx_z=tx_hat_z,
        pr_z=pr_z,
        pr_ma7_c=pr_ma7_c,
        pr_ma28_c=pr_ma28_c,
        fp_del=fp_del,
        sp_del=sp_del,
        cal_yr=cal_yr,
        end_h=end_h,
    )


# ---------------------------------------------------------------------------
# 3. DAMPED ANTI-DRIFT CROSS-STORE Z-HIERARCHY UPDATE
# ---------------------------------------------------------------------------

def _causal_seasonal_prior(
    arr_1d: np.ndarray,
    day_t: int,
    cutoff: int,
    cal_y1: int,
) -> float:
    """Strictly causal same-weekday (4w) + exact 1-yr calendar prior for rollout day `day_t`."""
    h = day_t - cutoff
    fl = ((h + 6) // 7) * 7
    sw_days = [day_t - fl - 7 * w for w in range(4) if (day_t - fl - 7 * w) >= 0]
    vals = [float(arr_1d[dd]) for dd in sw_days if np.isfinite(arr_1d[dd])]
    sw_p = float(np.mean(vals)) if vals else 0.0
    if cal_y1 >= 0 and np.isfinite(arr_1d[cal_y1]):
        return 0.65 * sw_p + 0.35 * float(arr_1d[cal_y1])
    return sw_p


def update_damped_hierarchy_day(
    Z_sim: np.ndarray,
    cl_codes: np.ndarray,
    is_sierra: np.ndarray,
    fam_z_sim: np.ndarray,
    reg_z_sim: np.ndarray,
    cl_z_sim: np.ndarray,
    fam_z_base: np.ndarray,
    reg_z_base: np.ndarray,
    cl_z_base: np.ndarray,
    day_t: int,
    cutoff: int,
    cal_y1: int,
    damp_live: float = 0.65,
) -> None:
    """
    Contraction-stable hierarchy update:
      h_sim[day_t] = damp_live * mean(Z_sim[:, day_t]) + (1 - damp_live) * causal_prior[day_t].
    Eliminates positive-feedback runaway drift across 16 recursive steps!
    """
    zv = Z_sim[:, day_t]
    live_f = float(_safe_nanmean(zv, axis=0))
    prior_f = _causal_seasonal_prior(fam_z_base, day_t, cutoff, cal_y1)
    fam_z_sim[day_t] = damp_live * (live_f if np.isfinite(live_f) else prior_f) + (1.0 - damp_live) * prior_f

    for r in (0, 1):
        m = (is_sierra == r)
        if m.any():
            lr = float(_safe_nanmean(zv[m], axis=0))
            pr = _causal_seasonal_prior(reg_z_base[r], day_t, cutoff, cal_y1)
            reg_z_sim[r, day_t] = damp_live * (lr if np.isfinite(lr) else pr) + (1.0 - damp_live) * pr

    for c in range(cl_z_sim.shape[0]):
        m = (cl_codes == c)
        if m.any():
            lc = float(_safe_nanmean(zv[m], axis=0))
            pc = _causal_seasonal_prior(cl_z_base[c], day_t, cutoff, cal_y1)
            cl_z_sim[c, day_t] = damp_live * (lc if np.isfinite(lc) else pc) + (1.0 - damp_live) * pc


# ---------------------------------------------------------------------------
# 4. FEATURE BUILDER WITH EXACT LEAP-YEAR CALENDAR LAGS + SIERRA COUNTDOWN
# ---------------------------------------------------------------------------

def make_s11_pfz_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Z_fam: np.ndarray,
    fam_z: np.ndarray,
    reg_z: np.ndarray,
    cl_z: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """
    Strictly causal pre-launch-cleaned Z-normalized features with:
      - Exact leap-year calendar-date lags (Y-1 = d-365, Y-2 = d-731, Y-3 = d-1096)
      - Weekday-aligned annual lags (357, 364, 371, 728)
      - Sierra Sept 1st school-start countdown
      - Damped cross-store Z-hierarchy (National Family + Sierra/Costa + Cluster)
      - Same-day forecasted `tx_hat` + Multi-day promo anticipation (`p1, p2, p3`)
    """
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]
    reg = panel.is_sierra[k].astype(np.int32)

    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)
    d15_28 = np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)
    dwk = np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)
    d7 = d14[:, :7]
    d28 = np.hstack([d14, d15_28])

    lags14 = Z_fam[local_idx[:, None], d14]
    lags15_28 = Z_fam[local_idx[:, None], d15_28]
    wk_lags = Z_fam[local_idx[:, None], dwk]

    avg7_z = row_mean(lags14[:, :7], 0.0)
    avg14_z = row_mean(lags14, avg7_z)
    avg28_z = row_mean(np.hstack([lags14, lags15_28]), avg14_z)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_28[:, 6], lags15_28[:, 13], wk_lags[:, :4]])
    sw_mean = row_mean(sw8, avg14_z)

    zero_z = -st_z.mu_s[k] / st_z.sd_s[k]
    nz7 = np.nanmean((lags14[:, :7] > zero_z[:, None] + 1e-3).astype(np.float32), axis=1)

    pm1 = Z_fam[local_idx, np.minimum(panel.prev_month_days[1][d], d - 1)]
    pm2 = Z_fam[local_idx, np.minimum(panel.prev_month_days[2][d], d - 1)]
    pm3 = Z_fam[local_idx, np.minimum(panel.prev_month_days[3][d], d - 1)]

    # Weekday-aligned 1yr/2yr lags + EXACT CALENDAR-DATE 1yr/2yr/3yr lags (leap-year exact!)
    y1_wk_off = np.array([357, 364, 371], dtype=np.int32)
    y1_wk = np.where(d[:, None] >= 371, Z_fam[local_idx[:, None], np.maximum(d[:, None] - y1_wk_off, 0)], np.nan)
    y2_wk = np.where(d >= 728, Z_fam[local_idx, np.maximum(d - 728, 0)], np.nan)

    cy1_d = st_z.cal_yr[1][d]
    cy2_d = st_z.cal_yr[2][d]
    cy3_d = st_z.cal_yr[3][d]
    y1_cal = np.where(cy1_d >= 0, Z_fam[local_idx, np.maximum(cy1_d, 0)], np.nan)
    y2_cal = np.where(cy2_d >= 0, Z_fam[local_idx, np.maximum(cy2_d, 0)], np.nan)
    y3_cal = np.where(cy3_d >= 0, Z_fam[local_idx, np.maximum(cy3_d, 0)], np.nan)

    y1_pre = np.where(
        d[:, None] >= 380,
        Z_fam[local_idx[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    y1_pre_m = row_mean(y1_pre, np.nan)
    yoy_did_wk = row_mean(y1_wk, np.nan) - y1_pre_m
    yoy_did_cal = y1_cal - y1_pre_m

    # Cross-Store Z-Hierarchy Block (National Family + Sierra/Costa + Cluster)
    fz7 = fam_z[d7]
    fz_avg7 = row_mean(fz7, 0.0)
    fz_avg28 = row_mean(fam_z[d28], fz_avg7)
    fz_sw = row_mean(fam_z[np.column_stack([d14[:, 6], d14[:, 13], d15_28[:, 6], d15_28[:, 13]])], fz_avg7)
    fz_y1_wk = np.where(d >= 371, fam_z[np.maximum(d - 364, 0)], np.nan)
    fz_y1_cal = np.where(cy1_d >= 0, fam_z[np.maximum(cy1_d, 0)], np.nan)
    fz_y2_cal = np.where(cy2_d >= 0, fam_z[np.maximum(cy2_d, 0)], np.nan)
    fz_y1_pre = np.where(
        d[:, None] >= 380,
        fam_z[np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    fz_yoy_did = np.where(
        d >= 380,
        row_mean(fam_z[np.maximum(d[:, None] - y1_wk_off[None, :], 0)], np.nan) - row_mean(fz_y1_pre, np.nan),
        np.nan,
    )

    rz_avg7 = row_mean(reg_z[reg[:, None], d7], fz_avg7)
    rz_avg28 = row_mean(reg_z[reg[:, None], d28], rz_avg7)
    rz_y1_wk = np.where(d >= 371, reg_z[reg, np.maximum(d - 364, 0)], np.nan)
    rz_y1_cal = np.where(cy1_d >= 0, reg_z[reg, np.maximum(cy1_d, 0)], np.nan)
    rz_y2_cal = np.where(cy2_d >= 0, reg_z[reg, np.maximum(cy2_d, 0)], np.nan)
    rz_y1_pre = np.where(
        d[:, None] >= 380,
        reg_z[reg[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    rz_yoy_did = np.where(
        d >= 380,
        row_mean(reg_z[reg[:, None], np.maximum(d[:, None] - y1_wk_off[None, :], 0)], np.nan) - row_mean(rz_y1_pre, np.nan),
        np.nan,
    )

    cz_avg7 = row_mean(cl_z[cl[:, None], d7], fz_avg7)
    cz_avg28 = row_mean(cl_z[cl[:, None], d28], cz_avg7)
    cz_y1 = np.where(d >= 371, cl_z[cl, np.maximum(d - 364, 0)], np.nan)

    # Promo trajectory + multi-day anticipation + centered MA7/MA28 + episode
    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st_z.end_h)
    d_p2 = np.minimum(d + 2, st_z.end_h)
    d_p3 = np.minimum(d + 3, st_z.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr_0 = st_z.pr_z[k, d]
    pr_m1 = st_z.pr_z[k, d_m1]
    pr_p1 = st_z.pr_z[k, d_p1]
    pr_p2 = st_z.pr_z[k, d_p2]
    pr_p3 = st_z.pr_z[k, d_p3]
    pr_m7 = st_z.pr_z[k, d_m7]
    pr_m14 = st_z.pr_z[k, d_m14]
    pr_ma7 = st_z.pr_ma7_c[k, d]
    pr_ma28 = st_z.pr_ma28_c[k, d]

    # Same-day forecasted store traffic (`tx_hat`) + local momentum
    tx_0 = st_z.tx_z[st, d]
    tx_m1 = st_z.tx_z[st, d_m1]
    tx_m7 = st_z.tx_z[st, d_m7]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d7], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28], tx_avg7)

    # Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown, Series age since launch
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
            avg7_z, avg14_z, avg28_z, avg7_z - avg14_z, avg7_z - avg28_z, sw_mean, nz7,
            pm1, pm2, pm3,
        ]),
        y1_wk,
        np.column_stack([y2_wk, y1_cal, y2_cal, y3_cal, yoy_did_wk, yoy_did_cal, t_yr, age_launch]),
        fz7,
        np.column_stack([
            fz_avg7, fz_avg28, fz_avg7 - fz_avg28, fz_sw, fz_y1_wk, fz_y1_cal, fz_y2_cal, fz_yoy_did,
            rz_avg7, rz_avg28, rz_avg7 - rz_avg28, rz_y1_wk, rz_y1_cal, rz_y2_cal, rz_yoy_did,
            cz_avg7, cz_avg28, cz_avg7 - cz_avg28, cz_y1,
            avg28_z - fz_avg28, avg7_z - rz_avg7, avg28_z - cz_avg28,
        ]),
        np.column_stack([
            pr_0, pr_0 - pr_m1, pr_0 - pr_p1, pr_0 - pr_p2, pr_0 - pr_p3, pr_0 - pr_m7, pr_m14,
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28,
            aux.run_len[k, d], aux.days_since_promo[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            st_z.fp_del[fam, d], st_z.sp_del[st, d],
        ]),
        np.column_stack([
            tx_0, tx_0 - tx_m1, tx_0 - tx_m7, tx_0 - tx_avg7, tx_0 - tx_avg28, tx_avg7 - tx_avg28,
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


# ---------------------------------------------------------------------------
# 5. TRAIN & PREDICT STEP 11 PRELAUNCH-CLEAN DAMPED PFZ QUAD SUITE
# ---------------------------------------------------------------------------

def train_predict_step11_pfz(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    smoke: bool = False,
    force_retrain: bool = False,
    damp_live: float = 0.65,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 11 Pillar 2 Prelaunch-Clean Damped-Hierarchy PF-ZNorm Quad-Engine:
      - `step11_pfz_lgbm_h_{fold}.csv`
      - `step11_pfz_lgbm_et_{fold}.csv`
      - `step11_pfz_xgb_{fold}.csv`
      - `step11_pfz_cat_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_h", "lgbm_et", "xgb", "cat")
    paths = {k: res_dir / f"step11_pfz_{k}_{fold}.csv" for k in keys}

    if (not smoke) and (not force_retrain) and all(p.exists() for p in paths.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 11 Clean-Prelaunch PFZ -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(p) for k, p in paths.items()}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = d_va - cutoff

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    st_z = build_prelaunch_clean_z_state(panel, cutoff, smoke=smoke)

    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    preds_log = {k: np.zeros(len(frame), dtype=np.float64) for k in keys}

    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)
    n_fams = int(panel.family_codes.max()) + 1
    days_tr_all = np.arange(70, cutoff + 1, 4 if smoke else 1, dtype=np.int32)
    days_tr_all = days_tr_all[(days_tr_all < panel.eq_start) | (days_tr_all > panel.eq_end)]

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        Z_fam_base = st_z.Z_full[fam_s]
        mu_f = st_z.mu_s[fam_s]
        sd_f = st_z.sd_s[fam_s]
        cl_f = panel.cluster_codes[fam_s]
        sierra_f = panel.is_sierra[fam_s].astype(np.int32)
        ns_f = never_sold[fam_s]

        fam_z_base, reg_z_base, cl_z_base = compute_family_hierarchy(Z_fam_base, cl_f, sierra_f, cutoff)

        m_f = panel.family_codes[s_va] == fam_id
        s_idx = np.searchsorted(fam_s, s_va[m_f])
        h_idx = d_va[m_f] - cutoff - 1

        loc_tr = np.tile(loc_all, len(days_tr_all))
        d_tr = np.repeat(days_tr_all, n_fs)
        y_tr = Z_fam_base[loc_tr, d_tr]
        keep = np.isfinite(y_tr)
        if not keep.any():
            continue
        loc_tr, d_tr, y_tr = loc_tr[keep], d_tr[keep], y_tr[keep]

        X_tr = make_s11_pfz_features(panel, aux, st_z, Z_fam_base, fam_z_base, reg_z_base, cl_z_base, fam_s, loc_tr, d_tr)
        w_tr = annual_peak_weights(cutoff - d_tr)
        if len(y_tr) == 0 or float(np.std(y_tr)) < 1e-7:
            # E.g. BOOKS before its Oct 2016 launch (100% pre-launch zeros -> preds stay 0.0)
            continue

        def _damped_z_rollout(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Z_sim = Z_fam_base.copy()
            fz_sim = fam_z_base.copy()
            rz_sim = reg_z_base.copy()
            cz_sim = cl_z_base.copy()
            pred_mat = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_fs, day_t, dtype=np.int32)
                X_h = make_s11_pfz_features(panel, aux, st_z, Z_sim, fz_sim, rz_sim, cz_sim, fam_s, loc_all, d_vec)
                if fill_nan_zero:
                    X_h = np.nan_to_num(X_h, nan=0.0)
                z_hat = np.clip(predict_fn(X_h), -4.5, 7.5)
                y_hat = np.maximum(mu_f + sd_f * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                pred_mat[:, hi] = y_hat
                Z_sim[:, day_t] = (y_hat - mu_f) / sd_f
                update_damped_hierarchy_day(
                    Z_sim, cl_f, sierra_f,
                    fz_sim, rz_sim, cz_sim,
                    fam_z_base, reg_z_base, cl_z_base,
                    day_t, cutoff, int(st_z.cal_yr[1][day_t]),
                    damp_live=damp_live,
                )
            return pred_mat

        if need_map["lgbm_h"]:
            m_l = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.8,
                n_estimators=60 if smoke else 220,
                learning_rate=0.08 if smoke else 0.052,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=1442 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_h"][m_f] = _damped_z_rollout(m_l.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["lgbm_et"]:
            m_et = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.8,
                extra_trees=True,
                n_estimators=70 if smoke else 280,
                learning_rate=0.08 if smoke else 0.050,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=1542 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_et.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_et"][m_f] = _damped_z_rollout(m_et.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["xgb"]:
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
                random_state=1642 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb"][m_f] = _damped_z_rollout(m_x.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["cat"]:
            X_tr_c = np.nan_to_num(X_tr, nan=0.0)
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.8",
                iterations=80 if smoke else 320,
                learning_rate=0.10 if smoke else 0.060,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=1742 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(X_tr_c, y_tr, sample_weight=w_tr)
            preds_log["cat"][m_f] = _damped_z_rollout(m_c.predict, fill_nan_zero=True)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 11 Clean-Prelaunch PFZ {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step11_pfz_{k}_{fold}"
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
                f"  ==> {fold:10s} [step11_{k:7s}] | RMSLE={sc:.5f} (h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) "
                f"| bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        p_avg = np.mean([np.log1p(out_dfs[k]["sales_pred"].to_numpy()) for k in keys], axis=0)
        sc_a = float(np.sqrt(np.mean((p_avg - act) ** 2)))
        print(f"  ==> {fold:10s} [step11_PFZ_Q ] | RMSLE={sc_a:.5f} | bias={np.mean(p_avg - act):+.4f}", flush=True)

    print(f"==> HOÀN TẤT {fold} Step 11 Clean-Prelaunch PFZ sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
