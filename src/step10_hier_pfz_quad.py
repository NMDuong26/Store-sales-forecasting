"""Step 10: Hierarchical Cross-Store Z-Normalized Full-History (2013-2017) Quad-Engine Recursive + tx_hat.

Fuses the 3 highest-impact proven discoveries from Steps 7-9 into ONE zero-drift architecture:
  1. CAUSAL PER-SERIES Z-SCORE NORMALIZATION (`z = (y - mu_s) / sd_s`) from Steps 7 & 8:
       - Eliminates the +0.011 upward drift seen in raw log1p (Step 9) and global models (Steps 4-5),
         keeping Test mean_log locked at ~3.596-3.598 while extrapolating freely above historical peaks!
  2. LIVE SYNCHRONIZED CROSS-STORE HIERARCHY IN Z-SPACE (updated at every rollout day h = 1..16!):
       - National Family Z-Wave (`fam_z`, equal-weighted across all 54 stores) -> daily 1..7, avg7/28, sw, 1-yr (364), 2-yr (728), YoY DiD!
       - Regional Sierra vs Costa Z-Wave (`reg_z`) -> crystal-clear dimensionless Back-to-School August seasonal pulse!
       - Store-Cluster Z-Wave (`cl_z`) -> peer-group momentum!
       - Store Relative Z-Deviation (`avg28_z - fam_z_avg28`, `avg7_z - reg_z_avg7`)!
  3. SAME-DAY FORECASTED STORE TRAFFIC (`tx_hat`) + MULTI-DAY PROMO ANTICIPATION (`pr_p1, pr_p2, pr_p3` + centered MA7/MA28).
  4. QUAD-ENGINE ROBUST HUBER DIVERSITY (`delta = 1.8`):
       - `lgbm_h`  : LightGBM Huber (standard greedy splits)
       - `lgbm_et` : LightGBM Extra-Trees Huber (`extra_trees=True` — randomized split thresholds for lower recursive variance!)
       - `xgb`     : XGBoost Pseudo-Huber (`reg:pseudohubererror`)
       - `cat`     : CatBoost Oblivious Trees Huber (`Huber:delta=1.8`)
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
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day


# ---------------------------------------------------------------------------
# 1. LIVE Z-SPACE HIERARCHICAL + TX_HAT + PROMO-ANTICIPATION FEATURE BUILDER
# ---------------------------------------------------------------------------

def make_pfzh_features(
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
    Strictly causal Z-normalized own lags + Live Cross-Store Z-Hierarchy + Same-Day `tx_hat`
    + Multi-Day Promo Anticipation features for one family.
    """
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]
    reg = panel.is_sierra[k].astype(np.int32)

    # 1. Own-series Z-lags: daily 1..28 + weekly 35..63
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

    # Month-aligned lags pm1..pm3
    pm1 = Z_fam[local_idx, np.minimum(panel.prev_month_days[1][d], d - 1)]
    pm2 = Z_fam[local_idx, np.minimum(panel.prev_month_days[2][d], d - 1)]
    pm3 = Z_fam[local_idx, np.minimum(panel.prev_month_days[3][d], d - 1)]

    # 1-Year & 2-Year seasonal own Z-lags + YoY DiD in Z-space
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

    # 2. LIVE HIERARCHICAL CROSS-STORE Z-WAVES (Equal-weighted dimensionless seasonal/promo pulse!)
    fz7 = fam_z[d7]
    fz_avg7 = row_mean(fz7, 0.0)
    fz_avg28 = row_mean(fam_z[d28], fz_avg7)
    fz_sw = row_mean(fam_z[np.column_stack([d14[:, 6], d14[:, 13], d15_28[:, 6], d15_28[:, 13]])], fz_avg7)
    fz_y1 = np.where(d >= 371, fam_z[np.maximum(d - 364, 0)], np.nan)
    fz_y1_pre = np.where(
        d[:, None] >= 380,
        fam_z[np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    fz_yoy_did = np.where(
        d >= 380,
        row_mean(fam_z[np.maximum(d[:, None] - y1_off[None, :], 0)][:, [0, 1, 3]], np.nan) - row_mean(fz_y1_pre, np.nan),
        np.nan,
    )
    fz_y2 = np.where(d >= 730, fam_z[np.maximum(d - 728, 0)], np.nan)

    rz_avg7 = row_mean(reg_z[reg[:, None], d7], fz_avg7)
    rz_avg28 = row_mean(reg_z[reg[:, None], d28], rz_avg7)
    rz_y1 = np.where(d >= 371, reg_z[reg, np.maximum(d - 364, 0)], np.nan)
    rz_y1_pre = np.where(
        d[:, None] >= 380,
        reg_z[reg[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    rz_yoy_did = np.where(
        d >= 380,
        row_mean(reg_z[reg[:, None], np.maximum(d[:, None] - np.array([357, 364, 371], dtype=np.int32), 0)], np.nan)
        - row_mean(rz_y1_pre, np.nan),
        np.nan,
    )

    cz_avg7 = row_mean(cl_z[cl[:, None], d7], fz_avg7)
    cz_avg28 = row_mean(cl_z[cl[:, None], d28], cz_avg7)
    cz_y1 = np.where(d >= 371, cl_z[cl, np.maximum(d - 364, 0)], np.nan)

    # 3. Known promo trajectory + multi-day anticipation (p1, p2, p3) + centered MA7/MA28 + episode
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

    # 4. Same-day forecasted store traffic (`tx_hat`) + local traffic momentum
    tx_0 = st_z.tx_z[st, d]
    tx_m1 = st_z.tx_z[st, d_m1]
    tx_m7 = st_z.tx_z[st, d_m7]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d7], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28], tx_avg7)

    # 5. Calendar, Holiday, Puente, Oil, Sierra-August, Series scale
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
            avg7_z, avg14_z, avg28_z, avg7_z - avg14_z, avg7_z - avg28_z, sw_mean, nz7,
            pm1, pm2, pm3,
        ]),
        y1,
        y2,
        np.column_stack([yoy_did_z, t_yr]),
        # Live Cross-Store Z-Hierarchy Block
        fz7,
        np.column_stack([
            fz_avg7, fz_avg28, fz_avg7 - fz_avg28, fz_sw, fz_y1, fz_yoy_did, fz_y2,
            rz_avg7, rz_avg28, rz_avg7 - rz_avg28, rz_y1, rz_yoy_did,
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
            panel.is_puente_sat[d], panel.is_puente_sun[d], sierra_aug,
            st_z.mu_s[k], st_z.sd_s[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X


# ---------------------------------------------------------------------------
# 2. TRAIN & PREDICT STEP 10 QUAD-ENGINE SUITE (AUTO-RESUME ATOMIC CACHE)
# ---------------------------------------------------------------------------

def train_predict_step10_pfzh(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 10 Hierarchical Cross-Store Z-Normalized Quad-Engine Recursive + tx_hat:
      - `step10_pfzh_lgbm_h_{fold}.csv`  : LightGBM Huber (delta=1.8) + live Z-Hierarchy
      - `step10_pfzh_lgbm_et_{fold}.csv` : LightGBM Extra-Trees Huber (extra_trees=True) + live Z-Hierarchy
      - `step10_pfzh_xgb_{fold}.csv`     : XGBoost Pseudo-Huber (huber_slope=1.8) + live Z-Hierarchy
      - `step10_pfzh_cat_{fold}.csv`     : CatBoost Oblivious Trees Huber (delta=1.8) + live Z-Hierarchy
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_h", "lgbm_et", "xgb", "cat")
    paths = {k: res_dir / f"step10_pfzh_{k}_{fold}.csv" for k in keys}

    if (not smoke) and (not force_retrain) and all(p.exists() for p in paths.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 10 Hier-PFZ Quad -> nạp từ cache!", flush=True)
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
        loc_tr, d_tr, y_tr = loc_tr[keep], d_tr[keep], y_tr[keep]

        X_tr = make_pfzh_features(panel, aux, st_z, Z_fam_base, fam_z_base, reg_z_base, cl_z_base, fam_s, loc_tr, d_tr)
        w_tr = annual_peak_weights(cutoff - d_tr)

        def _sync_z_rollout(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Z_sim = Z_fam_base.copy()
            fz_sim = fam_z_base.copy()
            rz_sim = reg_z_base.copy()
            cz_sim = cl_z_base.copy()
            pred_mat = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_fs, day_t, dtype=np.int32)
                X_h = make_pfzh_features(panel, aux, st_z, Z_sim, fz_sim, rz_sim, cz_sim, fam_s, loc_all, d_vec)
                if fill_nan_zero:
                    X_h = np.nan_to_num(X_h, nan=0.0)
                z_hat = np.clip(predict_fn(X_h), -4.5, 7.5)
                y_hat = np.maximum(mu_f + sd_f * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                pred_mat[:, hi] = y_hat
                Z_sim[:, day_t] = (y_hat - mu_f) / sd_f
                update_family_hierarchy_day(Z_sim, cl_f, sierra_f, fz_sim, rz_sim, cz_sim, day_t)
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
                random_state=1042 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_h"][m_f] = _sync_z_rollout(m_l.predict, fill_nan_zero=False)[s_idx, h_idx]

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
                random_state=1142 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_et.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_et"][m_f] = _sync_z_rollout(m_et.predict, fill_nan_zero=False)[s_idx, h_idx]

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
                random_state=1242 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb"][m_f] = _sync_z_rollout(m_x.predict, fill_nan_zero=False)[s_idx, h_idx]

        if need_map["cat"]:
            X_tr_c = np.nan_to_num(X_tr, nan=0.0)
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.8",
                iterations=80 if smoke else 320,
                learning_rate=0.10 if smoke else 0.060,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=1342 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(X_tr_c, y_tr, sample_weight=w_tr)
            preds_log["cat"][m_f] = _sync_z_rollout(m_c.predict, fill_nan_zero=True)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 10 Hier-PFZ Quad {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step10_pfzh_{k}_{fold}"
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
                f"  ==> {fold:10s} [step10_{k:7s}] | RMSLE={sc:.5f} (h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) "
                f"| bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        p_avg = np.mean([np.log1p(out_dfs[k]["sales_pred"].to_numpy()) for k in keys], axis=0)
        sc_a = float(np.sqrt(np.mean((p_avg - act) ** 2)))
        print(f"  ==> {fold:10s} [step10_QUAD   ] | RMSLE={sc_a:.5f} | bias={np.mean(p_avg - act):+.4f}", flush=True)

    print(f"==> HOÀN TẤT {fold} Step 10 Hier-PFZ Quad sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
