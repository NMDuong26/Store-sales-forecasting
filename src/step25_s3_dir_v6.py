"""Step 25 (Pillar 1): Modernized Multi-Year 3.3-Yr Post-Promo Global Direct + Calibrated Hurdle (`P25S3_DIR_V6`).

Directly modernizes `S3_DIR` (#2 highest positive 25D Hilbert direction from sub24=0.36585: cos=+0.1204,
#1 HighVol model CV3=0.27193, untouched since Step 3!) with ALL Steps 18-24 breakthroughs:
  1. Full 3.3-Year Post-Promo Window (`d >= 485`, 05/2014 -> cutoff: all 3 clean Augusts 2014, 2015, 2016!).
  2. Global Cross-Family 2-Horizon-Block Direct (`h=1..8`, `h=9..16`) around S3's fast spike-resistant anchor
     `0.5*ema50 + 0.5*same_med` (100% orthogonal to Per-Family static `mu_730` Z-norm!).
  3. Retains S3's `tx_cal_delta` (0% train-test noise mismatch) + 3-level YoY DiD + robust `med28/iqr28`,
     AND appends:
       - Own-series Standardized Centered Known-Future Promo Waves (`pr_z, pr_ma7_c, pr_ma28_c`)
       - Step 22 Puente-clean `tx_hat_v2` (same-day + momentum)
       - Static `mu_730, sd_730, base - mu_730` + Step 23's 10 Static Cutoff Same-Family Peer & Intermittency/Jensen
         features indexed strictly at origin `o = d - lead` (0% leakage!).
  4. 4 Pure-Huber + Calibrated Hurdle Engines (`xgb_h`, `lgbm_h`, `cat_h`, `hurdle`).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.isotonic import IsotonicRegression

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5
from .step3_direct_v5 import HORIZON_BLOCKS, fit_tx_calendar_delta, make_direct_v5_features
from .step22_clean_txhat_v2 import build_puente_clean_state_v2
from .step23_pf_peer_dir4b import compute_store_total_daily, precompute_family_peer_grid
from .step24_pf_z_multiyear_rec import build_step24_z_state


def _precompute_all_peer_grid(panel: SimpleNamespace, st24: SimpleNamespace, cutoff: int) -> np.ndarray:
    """Precompute 10 Static Cutoff Peer & Jensen features for ALL 1,782 series up to cutoff: (n_series, cutoff+1, 10)."""
    st_tot = compute_store_total_daily(panel, cutoff)
    n_s = panel.n_series
    grid = np.zeros((n_s, cutoff + 1, 10), dtype=np.float32)
    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        Y_obs = panel.y[s_idx, : cutoff + 1].astype(np.float32)
        grid[s_idx] = precompute_family_peer_grid(
            Y_obs, st24.mu_s[s_idx], st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx]
        )
    return grid


def _make_v6_features(
    panel: SimpleNamespace,
    tx_cal_delta: np.ndarray,
    st24: SimpleNamespace,
    peer_all: np.ndarray,
    k: np.ndarray,
    d: np.ndarray,
    lead: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Append Step 22-24 Centered Promo Waves, Puente-clean tx_hat_v2, and Static Peer/Jensen onto S3 v5 features."""
    X_v5, base, cond_base = make_direct_v5_features(panel, tx_cal_delta, k, d, lead)
    o = np.maximum(d - lead, 0)
    st = panel.store_codes[k]
    d_m1 = np.maximum(d - 1, 0)
    d_m7 = np.maximum(d - 7, 0)

    pr0 = st24.pr_z[k, d]
    pr7 = st24.pr_ma7_c[k, d]
    pr28 = st24.pr_ma28_c[k, d]
    tx0 = st24.tx_z[st, d]
    tx_m1 = st24.tx_z[st, d_m1]
    tx_m7 = st24.tx_z[st, d_m7]

    extra = np.column_stack([
        pr0, pr7, pr28, pr0 - pr7, pr0 - pr28, pr7 - pr28,
        tx0, tx0 - tx_m1, tx0 - tx_m7,
        st24.mu_s[k], st24.sd_s[k], base - st24.mu_s[k],
    ]).astype(np.float32)

    X = np.hstack([X_v5, extra, peer_all[k, o]]).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X, base, cond_base, X_v5.shape[1]


def train_predict_step25_s3_dir_v6(
    panel: SimpleNamespace,
    fold: str,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 25 Pillar 1 (`P25S3_DIR_V6` Multi-Year Post-Promo Global Direct + Calibrated Hurdle Quad)."""
    t0 = time.time()
    cutoff, fr = fold_frame_v5(panel, fold)
    if st24 is None:
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    tx_cal = fit_tx_calendar_delta(panel, cutoff=cutoff, smoke=smoke)
    peer_all = _precompute_all_peer_grid(panel, st24, cutoff)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    active_series = np.where(~never_sold)[0].astype(np.int32)

    k_va = fr["series"].to_numpy(dtype=np.int32)
    d_va = fr["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)
    ns_va = never_sold[k_va]

    keys = ("xgb_h", "lgbm_h", "cat_h", "hurdle")
    preds_log = {k: np.zeros(len(fr), dtype=np.float64) for k in keys}

    # Full 3.3-year Post-Promo window (d >= 485 -> all 3 clean Augusts 2014, 2015, 2016!)
    # Match S3's exact dense recent origins (right up to cutoff - lo) + 1-year anniversary window!
    d_lo = 485

    for b_idx, (b_name, h_lo, h_hi) in enumerate(HORIZON_BLOCKS):
        if smoke:
            origins = sorted(set(
                list(range(cutoff - h_lo, cutoff - h_lo - 12, -4))
                + list(range(cutoff - h_lo - 16, d_lo - 1, -45))
                + list(range(cutoff - 355, cutoff - 380, -10))
            ))
        else:
            origins = sorted(set(
                list(range(cutoff - h_lo, cutoff - h_lo - 22, -3))
                + list(range(cutoff - h_lo - 25, d_lo - 1, -12))
                + list(range(cutoff - 350, cutoff - 385, -5))
            ))
        origins = np.array([o for o in origins if o >= d_lo], dtype=np.int32)
        hs = np.arange(h_lo, h_hi + 1, 2 if smoke else 1, dtype=np.int32)
        if hs[-1] != h_hi:
            hs = np.append(hs, h_hi)

        o_rep = np.repeat(origins, len(hs))
        h_rep = np.tile(hs, len(origins))
        d_rep = o_rep + h_rep
        ok_d = (d_rep <= cutoff) & ((d_rep < panel.eq_start) | (d_rep > panel.eq_end))
        o_rep, h_rep, d_rep = o_rep[ok_d], h_rep[ok_d], d_rep[ok_d]

        k_g = np.tile(active_series, len(d_rep))
        d_g = np.repeat(d_rep, len(active_series))
        h_g = np.repeat(h_rep, len(active_series))
        y_raw = panel.y[k_g, d_g]
        valid = np.isfinite(y_raw)
        k_tr, d_tr, h_tr, y_tr = k_g[valid], d_g[valid], h_g[valid], y_raw[valid].astype(np.float32)

        X_tr, base_tr, cond_base_tr, n_v5 = _make_v6_features(panel, tx_cal, st24, peer_all, k_tr, d_tr, h_tr)
        cat_cols = list(range(n_v5 - 5, n_v5))
        res_tr = np.clip(y_tr - base_tr, -4.5, 5.5).astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        m_va = (ld_va >= h_lo) & (ld_va <= h_hi)
        X_va, base_va, cond_base_va, _ = _make_v6_features(panel, tx_cal, st24, peer_all, k_va[m_va], d_va[m_va], ld_va[m_va])

        seed = 2510 + b_idx * 100
        # 1. XGBoost Pseudo-Huber (our #1 Hilbert engine family!)
        m_xgb = xgb.XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=0.95,
            n_estimators=90 if smoke else 420, learning_rate=0.07 if smoke else 0.045,
            max_depth=7, min_child_weight=50, max_bin=127,
            subsample=0.80, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
        )
        m_xgb.fit(X_tr, res_tr, sample_weight=w_tr)
        preds_log["xgb_h"][m_va] = np.maximum(base_va + m_xgb.predict(X_va), 0.0)

        # 2. LightGBM Huber (with exact categorical_feature!)
        m_lgb = lgb.LGBMRegressor(
            objective="huber", alpha=0.95,
            n_estimators=100 if smoke else 500, learning_rate=0.07 if smoke else 0.045,
            num_leaves=63, min_child_samples=60, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=8.0, n_jobs=4, random_state=seed + 10, verbose=-1,
        )
        m_lgb.fit(X_tr, res_tr, sample_weight=w_tr, categorical_feature=cat_cols)
        preds_log["lgbm_h"][m_va] = np.maximum(base_va + m_lgb.predict(X_va), 0.0)

        # 3. CatBoost Oblivious Huber (fill NaN cleanly for CatBoost)
        X_tr_c = np.nan_to_num(X_tr, nan=0.0)
        X_va_c = np.nan_to_num(X_va, nan=0.0)
        m_cat = CatBoostRegressor(
            loss_function="Huber:delta=0.95",
            iterations=100 if smoke else 520, learning_rate=0.08 if smoke else 0.055,
            depth=7, l2_leaf_reg=8.0, random_strength=1.0,
            thread_count=4, random_seed=seed + 20, verbose=False,
        )
        m_cat.fit(X_tr_c, res_tr, sample_weight=w_tr)
        preds_log["cat_h"][m_va] = np.maximum(base_va + m_cat.predict(X_va_c), 0.0)

        # 4. Calibrated Hurdle (Isotonic-calibrated P(sales > 0) x Positive-Only Huber Regressor)
        y_pos_bin = (y_tr > 1e-4).astype(np.int32)
        cal_cut = np.quantile(d_tr, 0.88)
        m_fit = d_tr <= cal_cut
        m_cal = d_tr > cal_cut
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=90 if smoke else 360, learning_rate=0.07 if smoke else 0.05,
            num_leaves=47, min_child_samples=60, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=8.0, n_jobs=4, random_state=seed + 30, verbose=-1,
        )
        clf.fit(X_tr[m_fit], y_pos_bin[m_fit], sample_weight=w_tr[m_fit], categorical_feature=cat_cols)
        p_cal_raw = clf.predict_proba(X_tr[m_cal])[:, 1]
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p_cal_raw, y_pos_bin[m_cal], sample_weight=w_tr[m_cal])
        p_va = iso.predict(clf.predict_proba(X_va)[:, 1])

        pos_m = y_tr > 1e-4
        reg_pos = lgb.LGBMRegressor(
            objective="huber", alpha=0.95,
            n_estimators=100 if smoke else 460, learning_rate=0.07 if smoke else 0.045,
            num_leaves=63, min_child_samples=60, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=8.0, n_jobs=4, random_state=seed + 40, verbose=-1,
        )
        reg_pos.fit(X_tr[pos_m], np.clip(y_tr[pos_m] - cond_base_tr[pos_m], -4.5, 5.5).astype(np.float32), sample_weight=w_tr[pos_m], categorical_feature=cat_cols)
        y_pos_hat = np.maximum(cond_base_va + reg_pos.predict(X_va), 0.0)
        preds_log["hurdle"][m_va] = np.maximum(p_va * y_pos_hat, 0.0)

    ids = fr.index.to_numpy()
    out_dfs = {}
    for k in keys:
        preds_log[k][ns_va] = 0.0
        out_dfs[k] = pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds_log[k], 0.0))})

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds_log[k] - act)**2)):.5f}" for k in keys)
            q_log = np.mean([preds_log[k] for k in keys], axis=0)
            q_sc = float(np.sqrt(np.mean((q_log - act) ** 2)))
            q_bs = float(np.mean(act - q_log))
            print(f"[P25S3_V6] {fold:10s} ({dt:5.1f}s) | {sc_str} | QUAD={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds_log[k] for k in keys], axis=0)
            print(f"[P25S3_V6] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
