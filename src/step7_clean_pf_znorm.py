"""Step 7: Clean Anchor-Free Per-Family Z-Normalized Full-History (2013-2017) Recursive Triple-GBDT.

Fills the exact missing structural corner of Steps 1-5:
  - Step 2 (Rec-PF): Per-family recursive residual around 8-week EMA anchor, 540-day window only.
  - Step 5 (AF Full-Hist): Global direct level over 3.7 years (2013-2017), non-recursive, unnormalized.
  - Step 7 (Clean PF-ZNorm Full-Hist — "Clean Darts-V2"):
      * Per-family (33 dedicated family models) x Full 3.7-year history (2013-2017)
      * Strictly causal per-series Z-score normalization (unbounded — fixes old Darts MinMaxScaler ceiling!)
      * 100% ANCHOR-FREE pure autoregressive Z-lags (NO Step 2 EMA50/promo-matched anchor contamination ->
        preserves maximum orthogonality corr_S2 ~ 0.967!)
      * Multi-year lags: daily 1..28 + weekly 35..63 + monthly pm1..3 + 1-yr (357..371) + 2-yr (728,730)
      * Centered known `onpromotion` MA7/MA28 (truncated strictly at cutoff+16) + causal `tx_z[-16..-22]`
      * Compact regularized Triple-GBDT (LGBM 200 + XGB 180 + CatBoost 300) to prevent 16-step drift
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
from .step5_anchor_free_fullhist import compute_step5_aux


# ---------------------------------------------------------------------------
# 1. STRICTLY CAUSAL PER-SERIES Z-SCORE STATE + CENTERED KNOWN PROMO MA
# ---------------------------------------------------------------------------

def build_causal_z_state(
    panel: SimpleNamespace,
    cutoff: int,
) -> SimpleNamespace:
    """
    Build strictly causal per-series Z-score normalization (sales <= cutoff, tx <= cutoff)
    and centered moving averages of known future covariate `onpromotion` (truncated strictly at cutoff+16).
    """
    n_s, n_d = panel.n_series, panel.n_days
    n_st = len(panel.store_index)
    end_h = min(cutoff + HORIZON, n_d - 1)

    # 1. Causal sales mean/std per series (exclude earthquake & outage NaNs; prefer recent 2yr window)
    y_c = panel.y[:, : cutoff + 1].copy()
    eq_lo = max(0, panel.eq_start)
    eq_hi = min(cutoff + 1, panel.eq_end + 1)
    if eq_lo < eq_hi:
        y_c[:, eq_lo:eq_hi] = np.nan

    w_lo = max(0, cutoff - 730)
    y_win = y_c[:, w_lo:]
    cnt_win = np.isfinite(y_win).sum(axis=1)
    mu_s = np.zeros(n_s, dtype=np.float32)
    sd_s = np.full(n_s, 1.0, dtype=np.float32)
    for s in range(n_s):
        arr = y_win[s] if cnt_win[s] >= 120 else y_c[s]
        v = arr[np.isfinite(arr)]
        if len(v) > 0:
            mu_s[s] = float(np.mean(v))
            sd_s[s] = float(max(np.std(v), 0.35))

    Z_full = np.full((n_s, n_d), np.nan, dtype=np.float32)
    Z_full[:, : cutoff + 1] = (panel.y[:, : cutoff + 1] - mu_s[:, None]) / sd_s[:, None]

    # 2. Causal store traffic Z-score (strictly <= cutoff, outage days masked)
    tx_c = panel.tx_log.copy()
    tx_c[panel.store_outage_day] = np.nan
    tx_c[:, cutoff + 1:] = np.nan
    tx_z = np.full((n_st, n_d), np.nan, dtype=np.float32)
    for st in range(n_st):
        v = tx_c[st, : cutoff + 1]
        vf = v[np.isfinite(v)]
        m = float(np.mean(vf)) if len(vf) else 0.0
        sd = float(max(np.std(vf), 0.10)) if len(vf) else 1.0
        tx_z[st, : cutoff + 1] = (tx_c[st, : cutoff + 1] - m) / sd

    # 3. Promo Z-score + centered MA7 / MA28 truncated strictly at end_h = cutoff + 16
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

    # Family & store relative promo waves (truncated strictly at end_h)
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

    return SimpleNamespace(
        mu_s=mu_s,
        sd_s=sd_s,
        Z_full=Z_full,
        tx_z=tx_z,
        pr_z=pr_z,
        pr_ma7_c=pr_ma7_c,
        pr_ma28_c=pr_ma28_c,
        fp_del=fp_del,
        sp_del=sp_del,
        end_h=end_h,
    )


# ---------------------------------------------------------------------------
# 2. PURE ANCHOR-FREE FAMILY-SLICED FULL-HISTORY Z-NORMALIZED FEATURES
# ---------------------------------------------------------------------------

def make_pfz_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Z_fam: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """
    Strictly causal pure anchor-free multi-year Z-normalized autoregressive features for one family.
    Intentionally excludes Step 2's EMA50/promo-matched anchor to keep maximum orthogonality (c_S2 ~ 0.967).
    """
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    # Full 28 daily lags + weekly lags 35..63
    lags14 = Z_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)]
    lags15_28 = Z_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)]
    wk_lags = Z_fam[local_idx[:, None], np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)]

    avg7_z = row_mean(lags14[:, :7], 0.0)
    avg14_z = row_mean(lags14, avg7_z)
    avg28_z = row_mean(np.hstack([lags14, lags15_28]), avg14_z)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_28[:, 6], lags15_28[:, 13], wk_lags[:, :4]])
    sw_mean = row_mean(sw8, avg14_z)

    zero_z = -st_z.mu_s[k] / st_z.sd_s[k]
    nz7 = np.nanmean((lags14[:, :7] > zero_z[:, None] + 1e-3).astype(np.float32), axis=1)

    # Month-aligned lags pm1..pm3
    pm1 = Z_fam[local_idx, np.minimum(panel.prev_month_days[1][d], d - 1)]
    pm2 = Z_fam[local_idx, np.minimum(panel.prev_month_days[2][d], d - 1)]
    pm3 = Z_fam[local_idx, np.minimum(panel.prev_month_days[3][d], d - 1)]

    # 1-Year & 2-Year seasonal lags + YoY DiD in Z-space + gentle linear year index
    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d[:, None] >= 371, Z_fam[local_idx[:, None], np.maximum(d[:, None] - y1_off, 0)], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d[:, None] >= 730, Z_fam[local_idx[:, None], np.maximum(d[:, None] - y2_off, 0)], np.nan)
    y1_pre = np.where(
        d[:, None] >= 380,
        Z_fam[local_idx[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    yoy_did_z = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)
    t_yr = (d.astype(np.float32) - 700.0) / 365.25

    # Known promo trajectory + centered MA7/MA28 + promo episode
    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st_z.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr_0 = st_z.pr_z[k, d]
    pr_m1 = st_z.pr_z[k, d_m1]
    pr_p1 = st_z.pr_z[k, d_p1]
    pr_m7 = st_z.pr_z[k, d_m7]
    pr_m14 = st_z.pr_z[k, d_m14]
    pr_ma7 = st_z.pr_ma7_c[k, d]
    pr_ma28 = st_z.pr_ma28_c[k, d]

    # Causal store traffic lags [-16..-22] (valid across all h=1..16 without recursion)
    tx_lags = st_z.tx_z[st[:, None], np.maximum(d[:, None] - np.arange(16, 23, dtype=np.int32), 0)]
    tx_avg = row_mean(tx_lags, 0.0)

    # Calendar, Holiday, Puente, Oil, Sierra-August, Series scale
    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    sierra_aug = panel.is_sierra[k] * ((doy >= 210) & (doy <= 265)).astype(np.float32)

    X = np.hstack([
        lags14,
        avg7_z[:, None], avg14_z[:, None], (avg7_z - avg14_z)[:, None], nz7[:, None],
        np.column_stack([
            pr_0, pr_0 - pr_m1, pr_0 - pr_p1, pr_0 - pr_m7,
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28,
            aux.run_len[k, d], aux.days_since_promo[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            st_z.fp_del[fam, d], st_z.sp_del[st, d],
        ]),
        tx_lags, tx_avg[:, None],
        np.column_stack([
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow,
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d],
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d], sierra_aug,
            st_z.mu_s[k], st_z.sd_s[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
        lags15_28,
        wk_lags,
        np.column_stack([sw_mean, avg28_z, avg7_z - avg28_z, pm1, pm2, pm3, pr_m14]),
        y1,
        y2,
        np.column_stack([yoy_did_z, t_yr]),
    ]).astype(np.float32)
    return X


# ---------------------------------------------------------------------------
# 3. TRAIN & PREDICT STEP 7 COMPACT TRIPLE-GBDT SUITE (AUTO-RESUME CACHE)
# ---------------------------------------------------------------------------

def train_predict_step7_pfz(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 7 Clean Anchor-Free Per-Family Z-Normalized Full-History Recursive Triple-GBDT:
      - `step7_pfz_lgbm_{fold}.csv`
      - `step7_pfz_xgb_{fold}.csv`
      - `step7_pfz_cat_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm", "xgb", "cat")
    paths = {k: res_dir / f"step7_pfz_{k}_{fold}.csv" for k in keys}

    if (not smoke) and (not force_retrain) and all(p.exists() for p in paths.values()):
        print(f"{fold:10s} | Đã có đủ 3 file Step 7 PF-ZNorm -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(p) for k, p in paths.items()}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = d_va - cutoff

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    st_z = build_causal_z_state(panel, cutoff)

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
        ns_f = never_sold[fam_s]

        m_f = panel.family_codes[s_va] == fam_id
        s_idx = np.searchsorted(fam_s, s_va[m_f])
        h_idx = d_va[m_f] - cutoff - 1

        loc_tr = np.tile(loc_all, len(days_tr_all))
        d_tr = np.repeat(days_tr_all, n_fs)
        y_tr = Z_fam_base[loc_tr, d_tr]
        keep = np.isfinite(y_tr)
        loc_tr, d_tr, y_tr = loc_tr[keep], d_tr[keep], y_tr[keep]

        X_tr = make_pfz_features(panel, aux, st_z, Z_fam_base, fam_s, loc_tr, d_tr)
        w_tr = annual_peak_weights(cutoff - d_tr)

        def _rollout(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Z_sim = Z_fam_base.copy()
            pred_mat = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_fs, day_t, dtype=np.int32)
                X_h = make_pfz_features(panel, aux, st_z, Z_sim, fam_s, loc_all, d_vec)
                if fill_nan_zero:
                    X_h = np.nan_to_num(X_h, nan=0.0)
                z_hat = np.clip(predict_fn(X_h), -4.5, 6.5)
                y_hat = np.maximum(mu_f + sd_f * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                pred_mat[:, hi] = y_hat
                Z_sim[:, day_t] = (y_hat - mu_f) / sd_f
            return pred_mat

        if need_map["lgbm"]:
            m_l = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=60 if smoke else 200,
                learning_rate=0.08 if smoke else 0.055,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=42 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm"][m_f] = _rollout(m_l.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["xgb"]:
            m_x = xgb.XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                max_bin=128,
                n_estimators=60 if smoke else 180,
                learning_rate=0.08 if smoke else 0.055,
                max_depth=6,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.75,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=142 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb"][m_f] = _rollout(m_x.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["cat"]:
            X_tr_c = np.nan_to_num(X_tr, nan=0.0)
            m_c = CatBoostRegressor(
                loss_function="RMSE",
                iterations=80 if smoke else 300,
                learning_rate=0.10 if smoke else 0.060,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=242 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(X_tr_c, y_tr, sample_weight=w_tr)
            preds_log["cat"][m_f] = _rollout(m_c.predict, fill_nan_zero=True)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 7 PF-ZNorm Triple {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step7_pfz_{k}_{fold}"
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
                f"  ==> {fold:10s} [step7_pfz_{k:4s}] | RMSLE={sc:.5f} (h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) "
                f"| bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        p_avg = np.mean([np.log1p(out_dfs[k]["sales_pred"].to_numpy()) for k in keys], axis=0)
        sc_a = float(np.sqrt(np.mean((p_avg - act) ** 2)))
        print(f"  ==> {fold:10s} [step7_pfz_AVG ] | RMSLE={sc_a:.5f} | bias={np.mean(p_avg - act):+.4f}", flush=True)

    print(f"==> HOÀN TẤT {fold} Step 7 PF-ZNorm sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
