"""Step 11 (Pillar 3): Prelaunch-Clean, Leap-Year-Aligned, Same-Day-tx_hat N-HiTS/DLinear Joint-16 Hurdle DL.

Upgrades Step 4's blazing-fast BLAS N-HiTS/DLinear Joint-16 Sequence-to-16 Hurdle architecture
with ALL Pillar 1 breakthrough discoveries:
  1. Causal Pre-Launch Zero Masking (`250,887` fake pre-POS-launch zeros -> NaN strictly <= cutoff),
     rebuilding clean `family_daily`, `cluster_fam_daily`, and `store_daily` cross-sectional curves.
  2. Exact Leap-Year Calendar Annual Alignment (`cal_yr[1]` + `cal_yr[2]` in skip bundle) so
     2017-08-31 aligns to exact 2016-08-31 (d-365) and 2015-08-31 (d-731 across leap day 2016-02-29!).
  3. Same-Day Forecasted Store Traffic (`tx_hat_delta` from recursive `tx_hat` model + mild train-time
     Gaussian noise `0.06` so train matches forecasted `tx_hat` at test time!).
  4. Full 3.3-year post-launch history (`history_days=1150`) + Robust Huber (`SmoothL1Loss(beta=1.5)`)
     + Dual Direct/Hurdle + BCE multi-head loss.
  - Zero recursive rollout drift!
  - CPU-blazing: ~2.5-3.0 min/fold for 3 seeds on 4 CPU threads!
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from .step1_clean_data import (
    HORIZON,
    annual_peak_weights,
    fold_frame_v5,
    nonzero_rate,
    row_mean,
    row_median,
)
from .step2_recursive_pf import forecast_transactions_recursive
from .step4_seq_dl import MultiScaleWaveNetHurdle, PAST_LEN, YEAR_LEN
from .step9_hier_pf_hurdle_rec import _safe_nanmean
from .step11_clean_prelaunch_pfz import build_exact_cal_annual_days

SEEDS_S11_DL = (42, 123, 2026)


def _build_clean_dl_view(panel: SimpleNamespace, cutoff: int, smoke: bool = False) -> SimpleNamespace:
    """Strictly causal pre-launch-masked panel view + same-day recursive tx_hat + leap-year calendar."""
    n_s, n_d = panel.y.shape
    Y_clean = panel.y.copy()
    Y_pos_clean = panel.y_pos_only.copy()

    # 1. Causal Pre-Launch Zero Masking (only using history <= cutoff!)
    hist = Y_clean[:, : cutoff + 1]
    pos_hist = np.isfinite(hist) & (hist > 1e-6)
    has_pos = pos_hist.any(axis=1)
    first_pos = np.where(has_pos, np.argmax(pos_hist, axis=1), cutoff + 1).astype(np.int32)
    for s in range(n_s):
        fp = int(first_pos[s])
        if 0 < fp <= cutoff:
            Y_clean[s, :fp] = np.nan
            Y_pos_clean[s, :fp] = np.nan

    # 2. Clean cross-sectional daily means strictly from Y_clean
    n_fams = int(panel.family_codes.max()) + 1
    n_cf = int(panel.cluster_fam_codes.max()) + 1
    n_st = len(panel.store_index)

    fam_daily = np.full((n_fams, n_d), np.nan, dtype=np.float32)
    for f in range(n_fams):
        fam_daily[f] = _safe_nanmean(Y_clean[panel.family_codes == f], axis=0)

    cf_daily = np.full((n_cf, n_d), np.nan, dtype=np.float32)
    for cf in range(n_cf):
        cf_daily[cf] = _safe_nanmean(Y_clean[panel.cluster_fam_codes == cf], axis=0)

    st_daily = np.full((n_st, n_d), np.nan, dtype=np.float32)
    for st in range(n_st):
        st_daily[st] = _safe_nanmean(Y_clean[panel.store_codes == st], axis=0)

    # 3. Real Same-Day Forecasted Store Traffic (`tx_hat`) <= cutoff + HORIZON
    tx_full, tx_val = forecast_transactions_recursive(panel, cutoff, smoke=smoke)
    if tx_val is not None:
        print(f"    [Step11-DL] tx_hat recursive val RMSLE = {tx_val:.5f}", flush=True)
    tx_full = tx_full.astype(np.float32)
    tx_clean = np.where(np.isfinite(tx_full), tx_full, np.nan).astype(np.float32)
    # Compute smooth trailing 28-day baseline for each store & day (strictly causal <= d-1)
    tx_base28 = np.zeros_like(tx_clean)
    cs = np.cumsum(np.nan_to_num(tx_clean, nan=0.0), axis=1)
    cn = np.cumsum(np.isfinite(tx_clean).astype(np.float32), axis=1)
    for d in range(n_d):
        if d == 0:
            tx_base28[:, d] = 0.0
        else:
            lo = max(0, d - 28)
            s_val = cs[:, d - 1] - (cs[:, lo - 1] if lo > 0 else 0.0)
            c_val = cn[:, d - 1] - (cn[:, lo - 1] if lo > 0 else 0.0)
            tx_base28[:, d] = np.where(c_val > 0, s_val / np.maximum(c_val, 1.0), 0.0)
    tx_hat_delta = np.clip(np.nan_to_num(tx_clean - tx_base28, nan=0.0), -2.5, 2.5).astype(np.float32)

    cal_yr = build_exact_cal_annual_days(panel)
    return SimpleNamespace(
        y=Y_clean,
        y_pos_only=Y_pos_clean,
        first_pos=first_pos,
        family_daily=fam_daily,
        cluster_fam_daily=cf_daily,
        store_daily=st_daily,
        tx_hat_delta=tx_hat_delta,
        cal_yr=cal_yr,
    )


def build_clean_seq_windows(
    panel: SimpleNamespace,
    cv: SimpleNamespace,
    origins: list[int],
    cutoff_limit: int,
    is_train: bool = True,
) -> dict[str, np.ndarray]:
    """Build strictly causal pre-launch-clean Joint-16 sequence tensors with leap-year cal & tx_hat."""
    n_s = panel.n_series
    series_all = np.arange(n_s, dtype=np.int32)
    st_all = panel.store_codes
    fam_all = panel.family_codes
    cf_all = panel.cluster_fam_codes
    sierra_all = panel.is_sierra
    school_fid = int(np.where(panel.families == "SCHOOL AND OFFICE SUPPLIES")[0][0])

    past_list, yr_list, fut_list = [], [], []
    skip_list, anc_list, canc_list, scal_list, cat_list = [], [], [], [], []
    y_list, ymask_list, w_list = [], [], []

    past_offsets = np.arange(-PAST_LEN + 1, 1, dtype=np.int32)
    yr_offsets = np.arange(-3, YEAR_LEN - 3, dtype=np.int32)
    fut_offsets = np.arange(1, HORIZON + 1, dtype=np.int32)

    for orig in origins:
        fut_days = orig + fut_offsets
        if is_train:
            in_bounds = fut_days <= cutoff_limit
            safe_fut = np.minimum(fut_days, cutoff_limit)
            y_fut = np.where(in_bounds[None, :], cv.y[:, safe_fut], np.nan)
            eq_mask = (fut_days >= panel.eq_start) & (fut_days <= panel.eq_end)
            y_valid = in_bounds[None, :] & np.isfinite(y_fut) & (~eq_mask[None, :])
            keep_s = y_valid.sum(axis=1) >= 4
            if not keep_s.any():
                continue
        else:
            keep_s = np.ones(n_s, dtype=bool)
            y_fut = np.zeros((n_s, HORIZON), dtype=np.float32)
            y_valid = np.ones((n_s, HORIZON), dtype=bool)

        ks = series_all[keep_s]
        sts = st_all[ks]
        fams = fam_all[ks]
        cfs = cf_all[ks]
        n_k = len(ks)

        # Past 42 days (pre-launch masked!)
        p_days = np.maximum(orig + past_offsets, 0)
        y_p = cv.y[ks[:, None], p_days[None, :]]
        valid_p = np.isfinite(y_p).astype(np.float32)
        pos_p = (np.isfinite(y_p) & (y_p > 0.0)).astype(np.float32)

        rec28 = y_p[:, -28:]
        avg28 = row_mean(rec28, 0.0)
        med28 = row_median(rec28, avg28)
        std28 = np.sqrt(row_mean((rec28 - avg28[:, None]) ** 2, 0.0))
        nz28 = nonzero_rate(rec28, 0.0)
        dsls_v = panel.dsls[ks, orig]

        center = (0.5 * avg28 + 0.5 * med28).astype(np.float32)
        y_p_c = np.where(valid_p > 0.5, y_p - center[:, None], 0.0).astype(np.float32)

        fam_p = cv.family_daily[fams[:, None], p_days[None, :]]
        fam_c = row_mean(fam_p[:, -28:], avg28)
        fam_p_c = np.where(np.isfinite(fam_p), fam_p - fam_c[:, None], 0.0).astype(np.float32)

        cf_p = cv.cluster_fam_daily[cfs[:, None], p_days[None, :]]
        cf_c = row_mean(cf_p[:, -28:], fam_c)
        cf_p_c = np.where(np.isfinite(cf_p), cf_p - cf_c[:, None], 0.0).astype(np.float32)

        st_p = cv.store_daily[sts[:, None], p_days[None, :]]
        st_c = row_mean(st_p[:, -28:], avg28)
        st_p_c = np.where(np.isfinite(st_p), st_p - st_c[:, None], 0.0).astype(np.float32)

        tx_p = panel.tx_log[sts[:, None], p_days[None, :]]
        tx_c = row_mean(tx_p[:, -28:], 0.0)
        tx_p_c = np.where(np.isfinite(tx_p), tx_p - tx_c[:, None], 0.0).astype(np.float32)

        promo_p = panel.promo[ks[:, None], p_days[None, :]]
        hol_p = (panel.national_day[p_days][None, :] + panel.local_day[sts[:, None], p_days[None, :]]).astype(np.float32)
        pay_p = np.broadcast_to(panel.is_payday[p_days].astype(np.float32)[None, :], (n_k, PAST_LEN))

        X_past = np.stack(
            [y_p_c, valid_p, pos_p, promo_p, fam_p_c, cf_p_c, st_p_c, tx_p_c, hol_p, pay_p],
            axis=1,
        ).astype(np.float32)

        # Same-weekday 8-week skips & anchors
        same8_h = np.empty((n_k, HORIZON, 8), dtype=np.float32)
        pr_same_h = np.empty((n_k, HORIZON), dtype=np.float32)
        anc_h = np.empty((n_k, HORIZON), dtype=np.float32)
        canc_h = np.empty((n_k, HORIZON), dtype=np.float32)
        ema_w = (0.50 ** np.arange(8))[None, :]
        for hi, lead_val in enumerate(fut_offsets):
            fl = ((lead_val + 6) // 7) * 7
            s_days = np.maximum(orig + lead_val - fl - 7 * np.arange(8, dtype=np.int32), 0)
            sv = cv.y[ks[:, None], s_days[None, :]]
            sm = row_mean(sv, avg28)
            smd = row_median(sv, med28)
            ew = np.where(np.isfinite(sv), ema_w, 0.0)
            e50 = np.where(ew.sum(1) > 0, (ew * np.nan_to_num(sv)).sum(1) / np.maximum(ew.sum(1), 1e-8), sm)
            a = (0.50 * e50 + 0.50 * smd).astype(np.float32)
            anc_h[:, hi] = a
            sv_pos = cv.y_pos_only[ks[:, None], s_days[None, :]]
            canc_h[:, hi] = row_mean(sv_pos, row_mean(cv.y_pos_only[ks[:, None], p_days[-28:][None, :]], a))
            same8_h[:, hi, :] = np.where(np.isfinite(sv), sv - a[:, None], 0.0)
            pr_same_h[:, hi] = panel.promo[ks[:, None], s_days[:4][None, :]].mean(axis=1)

        # Month-aligned lags
        pm1_d = np.minimum(panel.prev_month_days[1][fut_days], orig)
        pm2_d = np.minimum(panel.prev_month_days[2][fut_days], orig)
        pm3_d = np.minimum(panel.prev_month_days[3][fut_days], orig)
        pm1_v = cv.y[ks[:, None], pm1_d[None, :]]
        pm2_v = cv.y[ks[:, None], pm2_d[None, :]]
        pm3_v = cv.y[ks[:, None], pm3_d[None, :]]
        pm1_del = np.where(np.isfinite(pm1_v), pm1_v - anc_h, 0.0).astype(np.float32)
        pm2_del = np.where(np.isfinite(pm2_v), pm2_v - anc_h, 0.0).astype(np.float32)
        pm3_del = np.where(np.isfinite(pm3_v), pm3_v - anc_h, 0.0).astype(np.float32)

        # Exact Leap-Year Calendar Annual 24-day window (`cal_yr[1][orig]`!) + exact `cal_yr[2]`!
        cy1_orig = int(cv.cal_yr[1][orig]) if orig < len(cv.cal_yr[1]) else -1
        yr_days = np.maximum(cy1_orig + yr_offsets, 0)
        yr_ok = (cy1_orig >= 16) and (yr_days[-1] <= orig)
        if yr_ok:
            yr_pre_days = np.maximum(cy1_orig - np.arange(14, dtype=np.int32), 0)
            y_yr = cv.y[ks[:, None], yr_days[None, :]]
            y_yr_pre = row_mean(cv.y[ks[:, None], yr_pre_days[None, :]], np.nan)
            yr_val = (np.isfinite(y_yr) & np.isfinite(y_yr_pre[:, None])).astype(np.float32)
            y_yr_c = np.where(yr_val > 0.5, np.clip(y_yr - y_yr_pre[:, None], -6.5, 6.5), 0.0).astype(np.float32)

            fy_yr = cv.family_daily[fams[:, None], yr_days[None, :]]
            fy_pre = row_mean(cv.family_daily[fams[:, None], yr_pre_days[None, :]], np.nan)
            fy_c = np.where(
                np.isfinite(fy_yr) & np.isfinite(fy_pre[:, None]),
                np.clip(fy_yr - fy_pre[:, None], -5.0, 5.0),
                0.0,
            ).astype(np.float32)
            pr_yr = panel.promo[ks[:, None], yr_days[None, :]]
            X_yr = np.stack([y_yr_c, yr_val, fy_c, pr_yr], axis=1).astype(np.float32)

            # Exact leap-year calendar lag Y-1 (`cal_yr[1][fut_days]`)
            cy1_f = cv.cal_yr[1][fut_days]
            lag1_v = np.where((cy1_f >= 0)[None, :], cv.y[ks[:, None], np.maximum(cy1_f, 0)[None, :]], np.nan)
            lag1_ok = np.isfinite(lag1_v).astype(np.float32)
            lag1_del = np.where(lag1_ok > 0.5, np.clip(lag1_v - anc_h, -6.5, 6.5), 0.0).astype(np.float32)
            yoy_did = np.clip(0.25 * y_yr_c[:, 3:19] + 0.50 * y_yr_c[:, 4:20] + 0.25 * y_yr_c[:, 5:21], -6.5, 6.5).astype(np.float32)
            fy_did = np.clip(0.25 * fy_c[:, 3:19] + 0.50 * fy_c[:, 4:20] + 0.25 * fy_c[:, 5:21], -5.0, 5.0).astype(np.float32)
        else:
            X_yr = np.zeros((n_k, 4, YEAR_LEN), dtype=np.float32)
            lag1_ok = np.zeros((n_k, HORIZON), dtype=np.float32)
            lag1_del = np.zeros((n_k, HORIZON), dtype=np.float32)
            yoy_did = np.zeros((n_k, HORIZON), dtype=np.float32)
            fy_did = np.zeros((n_k, HORIZON), dtype=np.float32)

        # Exact leap-year Y-2 (`d-731`!) delta in skip bundle
        cy2_f = cv.cal_yr[2][fut_days]
        lag2_v = np.where((cy2_f >= 0)[None, :], cv.y[ks[:, None], np.maximum(cy2_f, 0)[None, :]], np.nan)
        lag2_del = np.where(np.isfinite(lag2_v), np.clip(lag2_v - anc_h, -6.5, 6.5), 0.0).astype(np.float32)

        # Known Future Covariates (with REAL same-day `tx_hat_delta`!)
        pr_f = panel.promo[ks[:, None], fut_days[None, :]]
        pr_prev = panel.promo[ks[:, None], np.maximum(fut_days - 1, 0)[None, :]]
        pr_next_days = np.minimum(fut_days + 1, panel.n_days - 1)
        pr_next = panel.promo[ks[:, None], pr_next_days[None, :]]
        pr_next[:, -1] = pr_f[:, -1]
        pr_avg28 = promo_p[:, -28:].mean(axis=1, keepdims=True)
        pr_del_same = (pr_f - pr_same_h).astype(np.float32)

        fam_pr_f = panel.family_promo_daily[fams[:, None], fut_days[None, :]]
        fam_pr_28 = panel.family_promo_daily[fams[:, None], p_days[-28:][None, :]].mean(axis=1, keepdims=True)
        st_pr_f = panel.store_promo_daily[sts[:, None], fut_days[None, :]]
        st_pr_28 = panel.store_promo_daily[sts[:, None], p_days[-28:][None, :]].mean(axis=1, keepdims=True)
        # Channel 7 in X_fut: REAL same-day recursive tx_hat_delta!
        tx_f = cv.tx_hat_delta[sts[:, None], fut_days[None, :]]

        dow_f = panel.dow_arr[fut_days]
        doy_f = panel.doy_arr[fut_days]
        md_f = panel.month_day[fut_days]
        dte_f = panel.days_to_eom[fut_days]
        is_aug_sep_f = ((doy_f >= 210) & (doy_f <= 265)).astype(np.float32)
        sierra_sch = (sierra_all[ks] * (fams == school_fid).astype(np.float32))[:, None] * is_aug_sep_f[None, :]

        def bcast(arr1d):
            return np.broadcast_to(arr1d.astype(np.float32)[None, :], (n_k, HORIZON))

        X_fut = np.stack(
            [
                pr_f, pr_del_same, pr_f - pr_avg28, pr_f - pr_prev, pr_f - pr_next,
                fam_pr_f - fam_pr_28, st_pr_f - st_pr_28,
                tx_f,
                pm1_del, pm2_del, pm3_del, lag1_del, lag1_ok, yoy_did, fy_did,
                bcast(np.sin(2 * np.pi * dow_f / 7.0)), bcast(np.cos(2 * np.pi * dow_f / 7.0)),
                bcast(np.sin(2 * np.pi * doy_f / 365.25)), bcast(np.cos(2 * np.pi * doy_f / 365.25)),
                bcast(md_f / 31.0), bcast(md_f == 1), bcast(md_f == 2),
                bcast(dte_f / 31.0), bcast(dte_f == 0),
                bcast(panel.is_payday[fut_days]), bcast(panel.days_since_payday[fut_days] / 15.0),
                bcast(panel.national_day[fut_days]), bcast(panel.national_event[fut_days]),
                panel.local_day[sts[:, None], fut_days[None, :]],
                bcast(panel.is_pre_nat_holiday[fut_days]), bcast(panel.is_post_nat_holiday[fut_days]),
                bcast(panel.is_puente_sat[fut_days]), bcast(panel.is_puente_sun[fut_days]),
                sierra_sch.astype(np.float32),
            ],
            axis=2,
        ).astype(np.float32)  # (n_k, 16, 34)

        skip_bundle = np.concatenate(
            [
                same8_h,
                np.stack([pm1_del, pm2_del, pm3_del, lag1_del, lag2_del, yoy_did, pr_del_same], axis=2),
            ],
            axis=2,
        ).astype(np.float32)  # (n_k, 16, 15)

        age_l = np.log1p(np.maximum(orig - cv.first_pos[ks], 0).astype(np.float32)) / 7.5
        scal = np.column_stack(
            [center / 6.0, avg28 / 6.0, med28 / 6.0, std28, nz28, np.log1p(dsls_v) / 5.0, age_l, sierra_all[ks]]
        ).astype(np.float32)  # (n_k, 8)
        cats = np.column_stack(
            [sts, fams, panel.cluster_codes[ks], panel.state_codes[ks], panel.type_codes[ks]]
        ).astype(np.int64)

        w_val = float(annual_peak_weights(np.array([float(max(cutoff_limit - orig, 0))]))[0])
        past_list.append(X_past)
        yr_list.append(X_yr)
        fut_list.append(X_fut)
        skip_list.append(skip_bundle)
        anc_list.append(anc_h)
        canc_list.append(canc_h)
        scal_list.append(scal)
        cat_list.append(cats)
        y_list.append(np.nan_to_num(y_fut[keep_s], nan=0.0).astype(np.float32))
        ymask_list.append(y_valid[keep_s].astype(np.float32))
        w_list.append(np.full(n_k, w_val, dtype=np.float32))

    return dict(
        past=np.concatenate(past_list, axis=0),
        year=np.concatenate(yr_list, axis=0),
        fut=np.concatenate(fut_list, axis=0),
        skip=np.concatenate(skip_list, axis=0),
        anc=np.concatenate(anc_list, axis=0),
        canc=np.concatenate(canc_list, axis=0),
        scal=np.concatenate(scal_list, axis=0),
        cats=np.concatenate(cat_list, axis=0),
        y=np.concatenate(y_list, axis=0),
        ymask=np.concatenate(ymask_list, axis=0),
        weight=np.concatenate(w_list, axis=0),
    )


def _fit_one_seed_s11(
    panel: SimpleNamespace,
    tr_data: dict[str, np.ndarray],
    va_data: dict[str, np.ndarray],
    seed: int,
    epochs: int,
    batch_size: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    model = MultiScaleWaveNetHurdle(
        n_stores=len(panel.store_index),
        n_families=panel.n_families,
        n_clusters=int(panel.cluster_codes.max()) + 1,
        n_states=int(panel.state_codes.max()) + 1,
        n_types=int(panel.type_codes.max()) + 1,
        c_past=10,
        c_year=4,
        c_fut=34,
        c_skip=15,
        c_scal=8,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=1.5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=1e-4)

    n_tr = len(tr_data["y"])
    t_past = torch.from_numpy(tr_data["past"])
    t_year = torch.from_numpy(tr_data["year"])
    t_fut = torch.from_numpy(tr_data["fut"])
    t_skip = torch.from_numpy(tr_data["skip"])
    t_anc = torch.from_numpy(tr_data["anc"])
    t_canc = torch.from_numpy(tr_data["canc"])
    t_scal = torch.from_numpy(tr_data["scal"])
    t_cats = torch.from_numpy(tr_data["cats"])
    t_y = torch.from_numpy(tr_data["y"])
    t_ymask = torch.from_numpy(tr_data["ymask"])
    t_w = torch.from_numpy(tr_data["weight"])

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tot_mse, tot_w = 0.0, 0.0
        for b_idx in perm.split(batch_size):
            bfut = t_fut[b_idx].to(device).clone()
            # Mild Gaussian noise on channel 7 (`tx_hat_delta`) so train matches forecasted tx_hat!
            bfut[:, :, 7] = bfut[:, :, 7] + 0.06 * torch.randn_like(bfut[:, :, 7])

            yh, yd, yu, lp = model(
                t_past[b_idx].to(device),
                t_year[b_idx].to(device),
                bfut,
                t_skip[b_idx].to(device),
                t_anc[b_idx].to(device),
                t_canc[b_idx].to(device),
                t_scal[b_idx].to(device),
                t_cats[b_idx].to(device),
            )
            yb = t_y[b_idx].to(device)
            mb = t_ymask[b_idx].to(device)
            wb = t_w[b_idx].to(device)[:, None] * mb
            w_sum = wb.sum().clamp_min(1.0)

            # Robust SmoothL1 (Huber beta=1.5) in exact log1p space + Hurdle + BCE
            loss_main = (F.smooth_l1_loss(yh, yb, beta=1.5, reduction="none") * wb).sum() / w_sum
            loss_dir = (F.smooth_l1_loss(yd, yb, beta=1.5, reduction="none") * wb).sum() / w_sum
            loss_hurd = (F.smooth_l1_loss(yu, yb, beta=1.5, reduction="none") * wb).sum() / w_sum
            loss_bce = (F.binary_cross_entropy_with_logits(lp, (yb > 0.0).float(), reduction="none") * wb).sum() / w_sum

            loss = loss_main + 0.12 * loss_dir + 0.12 * loss_hurd + 0.12 * loss_bce
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
            with torch.no_grad():
                tot_mse += float(((yh - yb).square() * wb).sum().item())
                tot_w += float(w_sum.item())
        scheduler.step()
        if ep in (1, max(1, epochs // 2), epochs):
            print(f"    seed={seed:4d} | ep {ep:2d}/{epochs} | train_rmsle~{np.sqrt(tot_mse / max(tot_w, 1.0)):.4f} | {time.time() - t0:5.1f}s", flush=True)

    model.eval()
    preds = []
    n_va = len(va_data["anc"])
    with torch.inference_mode():
        for start in range(0, n_va, 512):
            sl = slice(start, min(start + 512, n_va))
            yh, _, _, _ = model(
                torch.from_numpy(va_data["past"][sl]).to(device),
                torch.from_numpy(va_data["year"][sl]).to(device),
                torch.from_numpy(va_data["fut"][sl]).to(device),
                torch.from_numpy(va_data["skip"][sl]).to(device),
                torch.from_numpy(va_data["anc"][sl]).to(device),
                torch.from_numpy(va_data["canc"][sl]).to(device),
                torch.from_numpy(va_data["scal"][sl]).to(device),
                torch.from_numpy(va_data["cats"][sl]).to(device),
            )
            preds.append(yh.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def train_predict_step11_clean_nhits(
    panel: SimpleNamespace,
    fold: str,
    history_days: int = 1150,
    origin_step: int = 12,
    seeds: tuple[int, ...] = SEEDS_S11_DL,
    epochs: int = 10,
    batch_size: int = 1536,
    smoke: bool = False,
    force_retrain: bool = False,
) -> pd.DataFrame:
    """Train & cache Step 11 Pillar 3 Prelaunch-Clean N-HiTS Joint-16 Hurdle DL."""
    res_dir = panel.results_dir
    out_path = res_dir / f"step11_clean_nhits_{fold}.csv"
    if (not smoke) and (not force_retrain) and out_path.exists():
        print(f"{fold:10s} | Đã có file Step 11 Clean-NHiTS-Hurdle -> nạp từ cache!", flush=True)
        return pd.read_csv(out_path)

    t0 = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = d_va - cutoff

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    cv = _build_clean_dl_view(panel, cutoff, smoke=smoke)

    if smoke:
        origins = sorted(set(list(range(cutoff - 16, max(70, cutoff - 240), -35)) + [cutoff - 8]), reverse=True)
        run_seeds = (42,)
        run_epochs = 3
    else:
        lo_o = max(70, cutoff - history_days)
        base_o = list(range(cutoff - 16, lo_o, -origin_step))
        recent_o = [o for o in (cutoff - 6, cutoff - 10, cutoff - 13) if o >= lo_o]
        anniv_o = [o for o in range(cutoff - 350, max(lo_o, cutoff - 392), -6)]
        origins = sorted(set(base_o + recent_o + anniv_o), reverse=True)
        run_seeds = seeds
        run_epochs = epochs

    print(f"{fold:10s} | Step 11 Clean-NHiTS-Hurdle: Dựng {len(origins)} origins joint-16...", flush=True)
    tr_data = build_clean_seq_windows(panel, cv, origins, cutoff, is_train=True)
    va_data = build_clean_seq_windows(panel, cv, [cutoff], cutoff, is_train=False)
    print(f"{fold:10s} | n_windows={len(tr_data['y']):,d} ({time.time() - t0:.1f}s)", flush=True)

    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None
    pred_ens = np.zeros((panel.n_series, HORIZON), dtype=np.float64)

    for seed in run_seeds:
        ckpt = res_dir / f".ckpt_s11_nhits_{fold}_s{seed}.npy"
        if (not smoke) and (not force_retrain) and ckpt.exists():
            y_va = np.load(ckpt)
            print(f"    seed={seed:4d} | nạp từ checkpoint!", flush=True)
        else:
            y_va = _fit_one_seed_s11(panel, tr_data, va_data, seed=seed, epochs=run_epochs, batch_size=batch_size)
            if not smoke:
                np.save(ckpt, y_va)
        if act is not None:
            ps = np.where(never_sold[s_va], 0.0, np.maximum(y_va[s_va, ld_va - 1], 0.0))
            print(f"    seed={seed:4d} | VAL RMSLE={np.sqrt(np.mean((ps - act) ** 2)):.5f} | bias={np.mean(ps - act):+.4f}", flush=True)
        pred_ens += y_va / len(run_seeds)

    if not smoke:
        for seed in run_seeds:
            ckpt = res_dir / f".ckpt_s11_nhits_{fold}_s{seed}.npy"
            if ckpt.exists():
                ckpt.unlink()

    pred_ens[never_sold, :] = 0.0
    p_log = np.maximum(pred_ens[s_va, ld_va - 1], 0.0)
    assert np.isfinite(p_log).all(), f"Non-finite in step11_clean_nhits_{fold}"
    df_out = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
    if not smoke:
        tmp = out_path.with_suffix(".tmp")
        df_out.to_csv(tmp, index=False)
        tmp.replace(out_path)

    if act is not None:
        sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
        sc_e = float(np.sqrt(np.mean((p_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)))
        sc_l = float(np.sqrt(np.mean((p_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)))
        print(
            f"==> {fold:10s} [STEP 11 CLEAN-NHITS] | RMSLE={sc:.5f} (h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) "
            f"| bias={np.mean(p_log - act):+.4f} | {time.time() - t0:.1f}s\n",
            flush=True,
        )
    else:
        print(f"==> {fold:10s} | Hoàn tất Step 11 Clean-NHiTS-Hurdle ({time.time() - t0:.1f}s)!\n", flush=True)

    return df_out
