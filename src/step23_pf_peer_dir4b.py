"""Step 23 (Pillar 1): Per-Family 4-Bucket Fine-Horizon Exact-L2 Direct + Static Cutoff Peer (`P23D4B`).

Directly fixes the two structural weaknesses of our Post-Promo Direct line (`P20D`/`P22D`):
  1. Fine 4-Bucket Horizon Specialization (`h=1..4`, `5..8`, `9..12`, `13..16`) instead of 2 coarse
     buckets, eliminating long-horizon (`h=11..16`) recursive variance without losing short-horizon sharpness.
  2. Static Cutoff Cross-Store Same-Family Peer + Intermittency/Jensen features (`loo_fam_a7/28/90`,
     `loo_type_fam_a7/28`, `own28 - peer28`, `store_tot_mom`, `zr28`, `jensen28`) — precomputed in
     O(T) via prefix sums and strictly indexed at origin `o` (ZERO recursive feedback loop!).
  3. 100% Pure Per-Family, Post-Promo (`o >= max(485, cutoff - 780)`), Exact-`log1p` static `mu_180`
     centering, Puente-clean `tx_hat_v2` (`st_v2`, shared with Pillar 2!), ZERO cross-family promo halo,
     ZERO pre-launch mask, and 4 Exact-L2 + Tight-Huber engines (`lgbm_l2`, `xgb_l2`, `cat_l2`, `xgb_ht`).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5
from .step5_anchor_free_fullhist import compute_step5_aux
from .step20_recent_pf_log180_rec import _compute_mu180
from .step22_clean_txhat_v2 import build_puente_clean_state_v2
from .step22_puente_clean_pf_log_dir2b import _make_p22_dir2b_features

BUCKETS_4 = ((1, 5), (6, 10), (11, 16))


def _rolling_mean_2d(arr: np.ndarray, valid: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal O(N*T) rolling mean ending at day t (inclusive) via cumsum."""
    n, t_len = arr.shape
    a0 = np.where(valid, arr, 0.0).astype(np.float64)
    v0 = valid.astype(np.float64)
    cs_a = np.concatenate([np.zeros((n, 1)), np.cumsum(a0, axis=1)], axis=1)
    cs_v = np.concatenate([np.zeros((n, 1)), np.cumsum(v0, axis=1)], axis=1)
    idx_hi = np.arange(1, t_len + 1)
    idx_lo = np.maximum(idx_hi - win, 0)
    s_a = cs_a[:, idx_hi] - cs_a[:, idx_lo]
    s_v = cs_v[:, idx_hi] - cs_v[:, idx_lo]
    return np.where(s_v > 0.0, s_a / np.maximum(s_v, 1.0), 0.0).astype(np.float32)


def compute_store_total_daily(panel: SimpleNamespace, cutoff: int) -> np.ndarray:
    """Strictly causal store-wide daily mean log1p sales up to cutoff (n_stores, cutoff + 1)."""
    n_st = len(panel.store_index)
    Y_obs = panel.y[:, : cutoff + 1]
    st_tot = np.full((n_st, cutoff + 1), np.nan, dtype=np.float32)
    for s_i in range(n_st):
        m = panel.store_codes == s_i
        with np.errstate(all="ignore"):
            st_tot[s_i] = np.nanmean(Y_obs[m], axis=0).astype(np.float32)
    return st_tot


def precompute_family_peer_grid(
    Y_obs: np.ndarray,
    mu_fam: np.ndarray,
    st_tot: np.ndarray,
    st_f: np.ndarray,
    tp_f: np.ndarray,
) -> np.ndarray:
    """Precompute all 10 Static Cutoff Peer + Intermittency/Jensen features in O(n_f * T).

    Returns array of shape (n_f, T, 10) float32 so any (loc_v, o_v) lookup is O(1)!
    """
    n_f, t_len = Y_obs.shape
    fin = np.isfinite(Y_obs)
    Yc = np.where(fin, Y_obs - mu_fam[:, None], 0.0).astype(np.float32)
    fin_f = fin.astype(np.float32)

    # 1. Leave-one-store-out centered family daily mean (n_f, T)
    s_sum = Yc.sum(axis=0, keepdims=True)
    s_cnt = fin_f.sum(axis=0, keepdims=True)
    loo_fam_day = (s_sum - Yc) / np.maximum(s_cnt - fin_f, 1.0)
    loo_fam_ok = (s_cnt - fin_f) > 0.5

    pa7 = _rolling_mean_2d(loo_fam_day, loo_fam_ok, 7)
    pa28 = _rolling_mean_2d(loo_fam_day, loo_fam_ok, 28)
    pa90 = _rolling_mean_2d(loo_fam_day, loo_fam_ok, 90)

    # 2. Leave-one-store-out same-store-type centered family daily mean (n_f, T)
    loo_tp_day = np.zeros((n_f, t_len), dtype=np.float32)
    loo_tp_ok = np.zeros((n_f, t_len), dtype=bool)
    for ti in np.unique(tp_f):
        m = tp_f == ti
        ts = Yc[m].sum(axis=0, keepdims=True)
        tc = fin_f[m].sum(axis=0, keepdims=True)
        loo_tp_day[m] = (ts - Yc[m]) / np.maximum(tc - fin_f[m], 1.0)
        loo_tp_ok[m] = (tc - fin_f[m]) > 0.5

    tpa7 = _rolling_mean_2d(loo_tp_day, loo_tp_ok, 7)
    tpa28 = _rolling_mean_2d(loo_tp_day, loo_tp_ok, 28)

    # 3. Own centered 28d mean minus peer 28d mean
    own28 = _rolling_mean_2d(Yc, fin, 28)

    # 4. Store total sales momentum (7d - 28d)
    st_sub = st_tot[st_f]
    st_ok = np.isfinite(st_sub)
    st7 = _rolling_mean_2d(np.where(st_ok, st_sub, 0.0), st_ok, 7)
    st28 = _rolling_mean_2d(np.where(st_ok, st_sub, 0.0), st_ok, 28)
    st_mom = st7 - st28

    # 5. Intermittency (zero-rate 28d) & Jensen gap (log1p(E[y]) - E[log1p(y)] over 28d)
    is_zero = (fin & (Y_obs <= 1e-4)).astype(np.float32)
    zr28 = _rolling_mean_2d(is_zero, fin, 28)
    mean_log28 = _rolling_mean_2d(np.where(fin, Y_obs, 0.0), fin, 28)
    raw_y = np.where(fin, np.expm1(np.clip(Y_obs, 0.0, 13.0)), 0.0).astype(np.float32)
    mean_raw28 = _rolling_mean_2d(raw_y, fin, 28)
    jensen28 = (np.log1p(np.maximum(mean_raw28, 0.0)) - mean_log28).astype(np.float32)

    return np.stack(
        [pa7, pa28, pa90, pa7 - pa28, tpa7, tpa28, own28 - pa28, st_mom, zr28, jensen28],
        axis=-1,
    ).astype(np.float32)


def train_predict_step23_pf_peer_dir4b(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 23 Pillar 1 (4-Bucket Fine-Horizon Peer Direct Quad) for one fold."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st_v2 is None:
        st_v2 = build_puente_clean_state_v2(panel, cutoff)
    mu180 = _compute_mu180(panel, st_v2, cutoff)
    st_tot = compute_store_total_daily(panel, cutoff)

    n_s = panel.n_series
    keys = ("lgbm_l2", "xgb_l2", "cat_l2", "xgb_ht")
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in keys}

    d_lo = max(485, cutoff - (420 if smoke else 780))
    stride = 14 if smoke else 8
    n_lgb = 50 if smoke else 210
    n_xgb = 50 if smoke else 190
    n_cat = 50 if smoke else 210
    lr_g = 0.08 if smoke else 0.050
    lr_c = 0.09 if smoke else 0.058

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        is_sch_fam = bool(panel.families[f_i] == "SCHOOL AND OFFICE SUPPLIES") if hasattr(panel, "families") else (
            str(fr.loc[fr["series"] == s_idx[0], "family"].iloc[0]) == "SCHOOL AND OFFICE SUPPLIES"
        )
        Y_obs = panel.y[s_idx, : cutoff + 1].copy().astype(np.float32)
        st_f = panel.store_codes[s_idx]
        tp_f = panel.type_codes[s_idx]
        anc_fam_vec = st_v2.mu365 if is_sch_fam else mu180
        peer_grid = precompute_family_peer_grid(Y_obs, anc_fam_vec[s_idx], st_tot, st_f, tp_f)
        fam_stride = (4 if smoke else 2) if is_sch_fam else stride

        for b_i, (lo, hi) in enumerate(BUCKETS_4):
            hs = np.arange(lo, hi + 1, dtype=np.int32)
            origs = np.arange(d_lo, cutoff - hi + 1, fam_stride, dtype=np.int32)
            n_o = len(origs)
            n_h = len(hs)

            s_g = np.repeat(s_idx, n_o * n_h)
            l_g = np.repeat(np.arange(n_f, dtype=np.int32), n_o * n_h)
            o_g = np.tile(np.repeat(origs, n_h), n_f)
            h_g = np.tile(hs, n_f * n_o)
            d_g = o_g + h_g

            y_raw = Y_obs[l_g, d_g]
            is_eq = (d_g >= panel.eq_start) & (d_g <= panel.eq_end)
            valid = np.isfinite(y_raw) & (~is_eq)

            sv = np.repeat(s_idx, n_h)
            lv = np.repeat(np.arange(n_f, dtype=np.int32), n_h)
            ov = np.full(len(sv), cutoff, dtype=np.int32)
            hv = np.tile(hs, n_f)

            Xvb, ancvb = _make_p22_dir2b_features(panel, aux, st_v2, Y_obs, sv, lv, ov, hv)
            anc_v = anc_fam_vec[sv].astype(np.float32)
            X_va = np.hstack([Xvb, (ancvb - anc_v)[:, None], peer_grid[lv, ov]]).astype(np.float32)
            X_va = np.nan_to_num(X_va, nan=0.0, posinf=0.0, neginf=0.0)

            if valid.sum() < 80 or float(np.std(y_raw[valid])) < 1e-6:
                fb = np.maximum(anc_v, 0.0).reshape(n_f, n_h)
                for k in keys:
                    preds[k][s_idx, lo - 1 : hi] = fb
                continue

            s_tr, l_tr, o_tr, d_tr, h_tr = s_g[valid], l_g[valid], o_g[valid], d_g[valid], h_g[valid]
            Xtb, anctb = _make_p22_dir2b_features(panel, aux, st_v2, Y_obs, s_tr, l_tr, o_tr, h_tr)
            anc_tr = anc_fam_vec[s_tr].astype(np.float32)
            X_tr = np.hstack([Xtb, (anctb - anc_tr)[:, None], peer_grid[l_tr, o_tr]]).astype(np.float32)
            X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)

            y_tr = (y_raw[valid] - anc_tr).astype(np.float32)
            age_d = (cutoff - d_tr).astype(np.float64)
            w_tr = annual_peak_weights(age_d)
            seed = 2310 + f_i * 10 + b_i

            # 1. LightGBM Exact-L2
            m_lgb = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=n_lgb,
                learning_rate=lr_g,
                num_leaves=23,
                min_child_samples=40,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=1.0,
                reg_lambda=10.0,
                n_jobs=4,
                random_state=seed,
                verbose=-1,
            )
            m_lgb.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["lgbm_l2"][s_idx, lo - 1 : hi] = np.clip(anc_v + m_lgb.predict(X_va), 0.0, 12.5).reshape(n_f, n_h)

            # 2. XGBoost Exact-L2
            m_xgb = xgb.XGBRegressor(
                objective="reg:squarederror",
                n_estimators=n_xgb,
                learning_rate=lr_g,
                max_depth=5,
                min_child_weight=25.0,
                max_bin=128,
                subsample=0.80,
                colsample_bytree=0.65,
                reg_alpha=1.0,
                reg_lambda=12.0,
                tree_method="hist",
                n_jobs=4,
                random_state=seed + 1,
                verbosity=0,
            )
            m_xgb.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["xgb_l2"][s_idx, lo - 1 : hi] = np.clip(anc_v + m_xgb.predict(X_va), 0.0, 12.5).reshape(n_f, n_h)

            # 3. CatBoost Exact-L2
            m_cat = CatBoostRegressor(
                loss_function="RMSE",
                iterations=n_cat,
                depth=5,
                learning_rate=lr_c,
                l2_leaf_reg=12.0,
                random_strength=1.0,
                bootstrap_type="Bernoulli",
                subsample=0.80,
                thread_count=4,
                random_seed=seed + 2,
                verbose=0,
            )
            m_cat.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["cat_l2"][s_idx, lo - 1 : hi] = np.clip(anc_v + m_cat.predict(X_va), 0.0, 12.5).reshape(n_f, n_h)

            # 4. XGBoost Tight-Huber (centered base_score=0.0)
            m_xht = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=0.75,
                base_score=0.0,
                n_estimators=n_xgb,
                learning_rate=lr_g,
                max_depth=5,
                min_child_weight=25.0,
                max_bin=128,
                subsample=0.80,
                colsample_bytree=0.65,
                reg_alpha=1.0,
                reg_lambda=12.0,
                tree_method="hist",
                n_jobs=4,
                random_state=seed + 3,
                verbosity=0,
            )
            m_xht.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["xgb_ht"][s_idx, lo - 1 : hi] = np.clip(anc_v + m_xht.predict(X_va), 0.0, 12.5).reshape(n_f, n_h)

        if verbose and ((f_i + 1) % 11 == 0 or f_i + 1 == panel.n_families):
            print(f"  {fold:10s} | Step 23 Peer-Dir4B {f_i + 1:2d}/{panel.n_families} families ({time.time() - t0:.1f}s)", flush=True)

    s_col = fr["series"].to_numpy(dtype=np.int32)
    h_col = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    ns_mask = never_sold[s_col]

    out = {}
    for k in keys:
        p_log = preds[k][s_col, h_col].copy()
        p_log[ns_mask] = 0.0
        out[k] = pd.DataFrame({"id": fr.index.to_numpy(), "sales_pred": np.expm1(np.maximum(p_log, 0.0))})

    if verbose and fold != "test":
        act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
        logs = {k: np.log1p(out[k]["sales_pred"].to_numpy()) for k in keys}
        quad = np.mean([logs[k] for k in keys], axis=0)
        h9 = h_col >= 8
        print(
            f"==> HOÀN TẤT {fold} Step 23 Peer-Dir4B sau {time.time() - t0:.1f}s | "
            f"QUAD={np.sqrt(np.mean((quad - act) ** 2)):.5f} (h9..16={np.sqrt(np.mean((quad[h9] - act[h9]) ** 2)):.5f}) | "
            + " ".join(f"{k}={np.sqrt(np.mean((logs[k] - act) ** 2)):.5f}" for k in keys),
            flush=True,
        )
    elif verbose:
        print(f"==> HOÀN TẤT {fold} Step 23 Peer-Dir4B sau {time.time() - t0:.1f}s", flush=True)

    return out
