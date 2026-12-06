"""Step 9: Hierarchical Cross-Store Per-Family Full-History (2013-2017) Raw-Log1p + Two-Stage Hurdle Recursive.

Completely orthogonal to Steps 7 & 8 (which used per-series Z-score normalization & independent store rollouts):
  1. SYNCHRONIZED HIERARCHICAL CROSS-STORE ROLLOUT (updated LIVE at every step h = 1..16!):
       - National Family Pulse (`fam_y`: mean across all 54 stores in the family) -> daily lags 1..7, avg7/28, 1-yr (364), 2-yr (728), YoY DiD!
       - Regional Sierra vs Costa Family Pulse (`reg_y`) -> crystal-clear Sierra Back-to-School August seasonal wave!
       - Store-Cluster Family Pulse (`cl_y`) -> peer-group local momentum!
       - Store Relative Position (`y - fam_y`, `y - cl_y`) -> cleanly separates store-level noise from family wave!
  2. UNNORMALIZED RAW `log1p(sales)` COMPETITION METRIC SPACE (zero Z-division distortion!)
  3. TRUE TWO-STAGE PER-FAMILY FULL-HISTORY RECURSIVE HURDLE (`P(sales > 0) * E[log1p(sales) | sales > 0]`):
       - Explicitly models zero-inflation on the top high-error intermittent families
         (SCHOOL 55% zero, HARDWARE 40%, LADIESWEAR 29%, MAGAZINES 14%, LINGERIE 10.5%, SEAFOOD 9.4%!).
       - On dense families (< 1% zeros), switches automatically to XGBoost Pseudo-Huber Raw-Log1p for extra tree diversity.
  4. Same-day forecasted store traffic `tx_hat` + Centered `onpromotion` MA7/MA28 + Full 3.7yr (2013-2017) history.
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
from .step8_pf_robust_huber_rec import build_causal_z_txhat_state


# ---------------------------------------------------------------------------
# 1. LIVE CROSS-STORE HIERARCHICAL AGGREGATION FOR ONE FAMILY
# ---------------------------------------------------------------------------

def _safe_nanmean(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    """Zero-warning nanmean returning NaN on all-NaN slices."""
    fin = np.isfinite(arr)
    cnt = fin.sum(axis=axis)
    tot = np.where(fin, arr, 0.0).sum(axis=axis)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).astype(np.float32)


def compute_family_hierarchy(
    Y_fam: np.ndarray,
    cl_codes: np.ndarray,
    is_sierra: np.ndarray,
    max_day: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute causal cross-store family aggregates strictly up to `max_day`:
      - fam_y : (n_days,) national family mean across all 54 stores
      - reg_y : (2, n_days) regional mean (0 = Costa/Oriente, 1 = Sierra)
      - cl_y  : (n_clusters, n_days) cluster-family mean
    """
    n_days = Y_fam.shape[1]
    sl = slice(0, max_day + 1)
    y_sub = Y_fam[:, sl]

    fam_y = np.full(n_days, np.nan, dtype=np.float32)
    fam_y[sl] = _safe_nanmean(y_sub, axis=0)

    reg_y = np.full((2, n_days), np.nan, dtype=np.float32)
    for r in (0, 1):
        m = (is_sierra == r)
        if m.any():
            reg_y[r, sl] = _safe_nanmean(y_sub[m], axis=0)

    n_cl = int(cl_codes.max()) + 1
    cl_y = np.full((n_cl, n_days), np.nan, dtype=np.float32)
    for c in range(n_cl):
        m = (cl_codes == c)
        if m.any():
            cl_y[c, sl] = _safe_nanmean(y_sub[m], axis=0)

    return fam_y, reg_y, cl_y


def update_family_hierarchy_day(
    Y_fam: np.ndarray,
    cl_codes: np.ndarray,
    is_sierra: np.ndarray,
    fam_y: np.ndarray,
    reg_y: np.ndarray,
    cl_y: np.ndarray,
    day_t: int,
) -> None:
    """Update live cross-store aggregates for rollout day `day_t` after all 54 stores predict."""
    yv = Y_fam[:, day_t]
    with np.errstate(all="ignore"):
        fam_y[day_t] = float(np.nanmean(yv))
        for r in (0, 1):
            m = (is_sierra == r)
            if m.any():
                reg_y[r, day_t] = float(np.nanmean(yv[m]))
        for c in range(cl_y.shape[0]):
            m = (cl_codes == c)
            if m.any():
                cl_y[c, day_t] = float(np.nanmean(yv[m]))


# ---------------------------------------------------------------------------
# 2. HIERARCHICAL RAW-LOG1P FEATURE BUILDER
# ---------------------------------------------------------------------------

def make_hier_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Y_fam: np.ndarray,
    fam_y: np.ndarray,
    reg_y: np.ndarray,
    cl_y: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """
    Strictly causal Raw `log1p(sales)` + Live Cross-Store Hierarchical + Same-Day `tx_hat` features.
    """
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]
    reg = panel.is_sierra[k].astype(np.int32)

    # 1. Own-series Raw log1p lags: daily 1..28 + weekly 35..63
    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)
    d15_28 = np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)
    dwk = np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)

    lags14 = Y_fam[local_idx[:, None], d14]
    lags15_28 = Y_fam[local_idx[:, None], d15_28]
    wk_lags = Y_fam[local_idx[:, None], dwk]

    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg28 = row_mean(np.hstack([lags14, lags15_28]), avg14)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_28[:, 6], lags15_28[:, 13], wk_lags[:, :4]])
    sw_mean = row_mean(sw8, avg14)

    # Exact zero-inflation indicators in raw log1p space (crystal clear for Hurdle!)
    nz7 = np.nanmean((lags14[:, :7] > 1e-4).astype(np.float32), axis=1)
    nz28 = np.nanmean((np.hstack([lags14, lags15_28]) > 1e-4).astype(np.float32), axis=1)
    sw_nz = np.nanmean((sw8 > 1e-4).astype(np.float32), axis=1)

    # Month-aligned lags pm1..pm3
    pm1 = Y_fam[local_idx, np.minimum(panel.prev_month_days[1][d], d - 1)]
    pm2 = Y_fam[local_idx, np.minimum(panel.prev_month_days[2][d], d - 1)]
    pm3 = Y_fam[local_idx, np.minimum(panel.prev_month_days[3][d], d - 1)]

    # 1-Year & 2-Year seasonal own lags + YoY DiD in raw log1p space
    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d[:, None] >= 371, Y_fam[local_idx[:, None], np.maximum(d[:, None] - y1_off, 0)], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d[:, None] >= 730, Y_fam[local_idx[:, None], np.maximum(d[:, None] - y2_off, 0)], np.nan)
    y1_pre = np.where(
        d[:, None] >= 380,
        Y_fam[local_idx[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    yoy_did = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)

    # 2. LIVE HIERARCHICAL CROSS-STORE SIGNALS (National Family + Sierra/Costa Region + Cluster!)
    d7 = d14[:, :7]
    fy7 = fam_y[d7]
    fy_avg7 = row_mean(fy7, 0.0)
    fy_avg28 = row_mean(fam_y[np.hstack([d14, d15_28])], fy_avg7)
    fy_sw = row_mean(fam_y[np.column_stack([d14[:, 6], d14[:, 13], d15_28[:, 6], d15_28[:, 13]])], fy_avg7)
    fy_y1 = np.where(d >= 371, fam_y[np.maximum(d - 364, 0)], np.nan)
    fy_y1_pre = np.where(
        d[:, None] >= 380,
        fam_y[np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    fy_yoy_did = np.where(d >= 380, row_mean(fam_y[np.maximum(d[:, None] - y1_off[None, :], 0)][:, [0, 1, 3]], np.nan) - row_mean(fy_y1_pre, np.nan), np.nan)
    fy_y2 = np.where(d >= 730, fam_y[np.maximum(d - 728, 0)], np.nan)

    ry7 = reg_y[reg[:, None], d7]
    ry_avg7 = row_mean(ry7, fy_avg7)
    ry_avg28 = row_mean(reg_y[reg[:, None], np.hstack([d14, d15_28])], ry_avg7)
    ry_y1 = np.where(d >= 371, reg_y[reg, np.maximum(d - 364, 0)], np.nan)
    ry_y1_pre = np.where(
        d[:, None] >= 380,
        reg_y[reg[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    ry_yoy_did = np.where(
        d >= 380,
        row_mean(reg_y[reg[:, None], np.maximum(d[:, None] - np.array([357, 364, 371], dtype=np.int32), 0)], np.nan)
        - row_mean(ry_y1_pre, np.nan),
        np.nan,
    )

    cy_avg7 = row_mean(cl_y[cl[:, None], d7], fy_avg7)
    cy_avg28 = row_mean(cl_y[cl[:, None], np.hstack([d14, d15_28])], cy_avg7)
    cy_y1 = np.where(d >= 371, cl_y[cl, np.maximum(d - 364, 0)], np.nan)

    # 3. Known promo trajectory + centered MA7/MA28 + promo episode
    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st_z.end_h)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    pr_raw = panel.promo[k, d]
    pr_0 = st_z.pr_z[k, d]
    pr_m1 = st_z.pr_z[k, d_m1]
    pr_p1 = st_z.pr_z[k, d_p1]
    pr_m7 = st_z.pr_z[k, d_m7]
    pr_m14 = st_z.pr_z[k, d_m14]
    pr_ma7 = st_z.pr_ma7_c[k, d]
    pr_ma28 = st_z.pr_ma28_c[k, d]

    # 4. Same-day forecasted store traffic (`tx_hat`) + momentum
    tx_0 = st_z.tx_z[st, d]
    tx_m1 = st_z.tx_z[st, d_m1]
    tx_m7 = st_z.tx_z[st, d_m7]
    tx_rec7 = st_z.tx_z[st[:, None], d7]
    tx_rec28 = st_z.tx_z[st[:, None], np.hstack([d14, d15_28])]
    tx_avg7 = row_mean(tx_rec7, 0.0)
    tx_avg28 = row_mean(tx_rec28, tx_avg7)

    # 5. Calendar, Holiday, Puente, Oil, Sierra-August, Store scale
    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    sierra_aug = panel.is_sierra[k] * ((doy >= 210) & (doy <= 265)).astype(np.float32)
    t_yr = (d.astype(np.float32) - 700.0) / 365.25

    X = np.hstack([
        lags14,
        lags15_28,
        wk_lags,
        np.column_stack([
            avg7, avg14, avg28, avg7 - avg14, avg7 - avg28, sw_mean,
            nz7, nz28, sw_nz, pm1, pm2, pm3,
        ]),
        y1,
        y2,
        np.column_stack([yoy_did, t_yr]),
        # Hierarchical Cross-Store Block (National Family + Sierra/Costa Region + Cluster + Relative Share)
        fy7,
        np.column_stack([
            fy_avg7, fy_avg28, fy_avg7 - fy_avg28, fy_sw, fy_y1, fy_yoy_did, fy_y2,
            ry_avg7, ry_avg28, ry_avg7 - ry_avg28, ry_y1, ry_yoy_did,
            cy_avg7, cy_avg28, cy_avg7 - cy_avg28, cy_y1,
            avg28 - fy_avg28, avg28 - ry_avg28, avg28 - cy_avg28,
        ]),
        np.column_stack([
            pr_raw, pr_0, pr_0 - pr_m1, pr_0 - pr_p1, pr_0 - pr_m7, pr_m14,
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
            panel.is_puente_sat[d], panel.is_puente_sun[d], sierra_aug,
            st_z.mu_s[k], st_z.sd_s[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X


# ---------------------------------------------------------------------------
# 3. TRAIN & PREDICT STEP 9 HIERARCHICAL TRIPLE SUITE (AUTO-RESUME CACHE)
# ---------------------------------------------------------------------------

def train_predict_step9_hier(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 9 Hierarchical Cross-Store Raw-Log1p + Two-Stage Hurdle Full-History Recursive:
      - `step9_hier_lgbm_{fold}.csv`   : Raw log1p LightGBM Huber (alpha=1.5) + synchronized hierarchy
      - `step9_hier_cat_{fold}.csv`    : Raw log1p CatBoost RMSE + synchronized hierarchy
      - `step9_hier_hurdle_{fold}.csv` : True 2-Stage Hurdle P(y>0) * E[y|y>0] on intermittent families
                                         (and XGBoost Pseudo-Huber Raw log1p on dense <1%-zero families)
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm", "cat", "hurdle")
    paths = {k: res_dir / f"step9_hier_{k}_{fold}.csv" for k in keys}

    if (not smoke) and (not force_retrain) and all(p.exists() for p in paths.values()):
        print(f"{fold:10s} | Đã có đủ 3 file Step 9 Hier-Raw+Hurdle -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(p) for k, p in paths.items()}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = d_va - cutoff

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    st_z = build_causal_z_txhat_state(panel, cutoff, smoke=smoke)

    # Strictly causal raw log1p sales matrix (masked > cutoff)
    Y_raw_c = panel.y.copy()
    Y_raw_c[:, cutoff + 1:] = np.nan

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
        Y_fam_base = Y_raw_c[fam_s]
        cl_f = panel.cluster_codes[fam_s]
        sierra_f = panel.is_sierra[fam_s].astype(np.int32)
        ns_f = never_sold[fam_s]

        fam_y_base, reg_y_base, cl_y_base = compute_family_hierarchy(Y_fam_base, cl_f, sierra_f, cutoff)

        m_f = panel.family_codes[s_va] == fam_id
        s_idx = np.searchsorted(fam_s, s_va[m_f])
        h_idx = d_va[m_f] - cutoff - 1

        loc_tr = np.tile(loc_all, len(days_tr_all))
        d_tr = np.repeat(days_tr_all, n_fs)
        y_tr = Y_fam_base[loc_tr, d_tr]
        keep = np.isfinite(y_tr)
        loc_tr, d_tr, y_tr = loc_tr[keep], d_tr[keep], y_tr[keep]

        X_tr = make_hier_features(panel, aux, st_z, Y_fam_base, fam_y_base, reg_y_base, cl_y_base, fam_s, loc_tr, d_tr)
        w_tr = annual_peak_weights(cutoff - d_tr)

        def _sync_rollout(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Y_sim = Y_fam_base.copy()
            fy_sim = fam_y_base.copy()
            ry_sim = reg_y_base.copy()
            cy_sim = cl_y_base.copy()
            pred_mat = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_fs, day_t, dtype=np.int32)
                X_h = make_hier_features(panel, aux, st_z, Y_sim, fy_sim, ry_sim, cy_sim, fam_s, loc_all, d_vec)
                if fill_nan_zero:
                    X_h = np.nan_to_num(X_h, nan=0.0)
                y_hat = np.clip(predict_fn(X_h), 0.0, 12.0)
                y_hat[ns_f] = 0.0
                pred_mat[:, hi] = y_hat
                Y_sim[:, day_t] = y_hat
                update_family_hierarchy_day(Y_sim, cl_f, sierra_f, fy_sim, ry_sim, cy_sim, day_t)
            return pred_mat

        if need_map["lgbm"]:
            m_l = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.5,
                n_estimators=60 if smoke else 240,
                learning_rate=0.08 if smoke else 0.050,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=642 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm"][m_f] = _sync_rollout(m_l.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["cat"]:
            X_tr_c = np.nan_to_num(X_tr, nan=0.0)
            m_c = CatBoostRegressor(
                loss_function="RMSE",
                iterations=80 if smoke else 340,
                learning_rate=0.10 if smoke else 0.058,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=742 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(X_tr_c, y_tr, sample_weight=w_tr)
            preds_log["cat"][m_f] = _sync_rollout(m_c.predict, fill_nan_zero=True)[s_idx, h_idx]

        if need_map["hurdle"]:
            pos_mask = y_tr > 1e-4
            zero_rate = float(1.0 - pos_mask.mean())
            if zero_rate >= 0.015 and pos_mask.sum() >= 200 and (~pos_mask).sum() >= 100:
                # True 2-Stage Hurdle: P(y > 0) * E[y | y > 0]
                clf = lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=50 if smoke else 160,
                    learning_rate=0.08 if smoke else 0.050,
                    num_leaves=31,
                    min_child_samples=35,
                    max_bin=127,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.72,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
                    random_state=842 + fam_id,
                    n_jobs=-1,
                    verbosity=-1,
                )
                clf.fit(X_tr, pos_mask.astype(np.int32), sample_weight=w_tr)

                reg_pos = lgb.LGBMRegressor(
                    objective="regression",
                    n_estimators=60 if smoke else 220,
                    learning_rate=0.08 if smoke else 0.050,
                    num_leaves=31,
                    min_child_samples=30,
                    max_bin=127,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.72,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
                    random_state=942 + fam_id,
                    n_jobs=-1,
                    verbosity=-1,
                )
                reg_pos.fit(X_tr[pos_mask], y_tr[pos_mask], sample_weight=w_tr[pos_mask])

                def _pred_hurdle(Xh: np.ndarray, _clf=clf, _reg=reg_pos) -> np.ndarray:
                    p_pos = _clf.predict_proba(Xh)[:, 1]
                    mu_pos = np.maximum(_reg.predict(Xh), 0.0)
                    return p_pos * mu_pos

                preds_log["hurdle"][m_f] = _sync_rollout(_pred_hurdle, fill_nan_zero=False)[s_idx, h_idx]
            else:
                # Dense family (<1.5% zeros): XGBoost hist RMSE Raw-Log1p for extra diversity
                m_x = xgb.XGBRegressor(
                    objective="reg:squarederror",
                    tree_method="hist",
                    max_bin=128,
                    n_estimators=60 if smoke else 200,
                    learning_rate=0.08 if smoke else 0.055,
                    max_depth=6,
                    min_child_weight=25,
                    subsample=0.80,
                    colsample_bytree=0.72,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
                    random_state=842 + fam_id,
                    n_jobs=-1,
                    verbosity=0,
                )
                m_x.fit(X_tr, y_tr, sample_weight=w_tr)
                preds_log["hurdle"][m_f] = _sync_rollout(m_x.predict, fill_nan_zero=False)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 9 Hier-Raw+Hurdle {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step9_hier_{k}_{fold}"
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
                f"  ==> {fold:10s} [step9_hier_{k:6s}] | RMSLE={sc:.5f} (h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) "
                f"| bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        p_avg = np.mean([np.log1p(out_dfs[k]["sales_pred"].to_numpy()) for k in keys], axis=0)
        sc_a = float(np.sqrt(np.mean((p_avg - act) ** 2)))
        print(f"  ==> {fold:10s} [step9_hier_TRIPLE] | RMSLE={sc_a:.5f} | bias={np.mean(p_avg - act):+.4f}", flush=True)

    print(f"==> HOÀN TẤT {fold} Step 9 Hier-Raw+Hurdle sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
