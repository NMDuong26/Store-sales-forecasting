"""Step 33 (Pillars 1 & 2): Recent 2016-2017 Exact-L2 (`RMSLE`) Per-Family Champions on ETL-Cleaned Panel V2:
  - Pillar 1 (`P33_RECENT_365_L2_S9`): 365-day post-earthquake clean window (`mu365` centered)
  - Pillar 2 (`P33_RECENT_180_L2_S9`): 180-day pure-2017 window (`mu180` centered)

Motivated by 33D Hilbert from `sub32 = 0.36545`:
  - All Top-15 models in the 199-model vault are Recent 180d-365d + Exact-L2 (`xgb_l2, lgbm_l2, cat_rmse`)!
  - In the clean 2016-08..2017-08 window (ZERO 2014-2015 ETL outages, ZERO Sunday liquor ban, ZERO earthquake),
    Exact L2 (`RMSE on log1p`) optimizes the EXACT Kaggle RMSLE metric with ZERO Huber median-vs-mean bias!
  - Upgrades Recent L2 with ALL Step 32 breakthroughs:
    1. `ETL-Cleaned Panel V2` (clean `y1/y2/yoy_did/y1_cal` annual lookups!).
    2. Live Cross-Store Sierra/Costa Regional Hierarchy (`S9_HIER`: `fam_r, reg_r, cl_r` updated live at h=1..16!).
    3. Cross-Store & Store-Total Future Promo Wave (`fam_promo, store_promo, pr_z[t+1..t+3]`).
    4. 3 Exact-L2 engines (`xgb_l2`, `cat_rmse`, `lgbm_l2`).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, fold_frame_v5
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day
from .step23_pf_peer_dir4b import compute_store_total_daily, precompute_family_peer_grid
from .step24_pf_z_multiyear_rec import build_step24_z_state
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _make_s32_features, _precompute_cross_promo

KEYS_S33 = ("xgb_l2", "cat_rmse", "lgbm_l2")


def _train_predict_s33_recent_l2(
    panel: SimpleNamespace,
    fold: str,
    win_days: int,
    aux: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    tag = f"P33_REC{win_days}_L2"
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    p_clean = apply_etl_clean_v2(panel, cutoff)
    st24 = build_step24_z_state(p_clean, cutoff)
    st_tot = compute_store_total_daily(p_clean, cutoff)
    end_h = cutoff + HORIZON
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)

    # Strictly causal recent-window anchor `mu_win` on ETL-Cleaned Panel V2
    lo_mu = max(0, cutoff - win_days + 1)
    with np.errstate(all="ignore"):
        mu_w = np.nanmean(p_clean.y[:, lo_mu : cutoff + 1], axis=1)
    mu_win = np.where(np.isfinite(mu_w), mu_w, st24.mu_s).astype(np.float32)

    st_win = SimpleNamespace(**vars(st24))
    st_win.mu_s = mu_win

    n_s = panel.n_series
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_S33}

    d_lo = max(485, cutoff - win_days + 1)
    stride = 2 if smoke else 1
    n_xgb = 55 if smoke else 240
    n_cat = 60 if smoke else 320
    n_lgb = 60 if smoke else 260
    lr_g = 0.08 if smoke else 0.042
    lr_c = 0.09 if smoke else 0.048
    half_life = 220.0 if win_days >= 300 else 120.0

    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        ns_f = never_sold[s_idx]
        cl_f = panel.cluster_codes[s_idx]
        sierra_f = panel.is_sierra[s_idx].astype(np.int32)
        mu_f = mu_win[s_idx]

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan

        R_base = (Y_fam - mu_f[:, None]).astype(np.float32)
        R_base[:, cutoff + 1 :] = np.nan

        fam_r_b, reg_r_b, cl_r_b = compute_family_hierarchy(R_base, cl_f, sierra_f, cutoff)
        peer_grid = precompute_family_peer_grid(Y_fam[:, : cutoff + 1], mu_f, st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx])

        ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        rv = R_base[l_g, d_g]
        valid = np.isfinite(rv)

        if valid.sum() < 60 or float(np.std(rv[valid])) < 1e-6:
            fb = np.maximum(mu_f[:, None], 0.0)
            fb[ns_f] = 0.0
            for k in KEYS_S33:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        r_tr = rv[valid].astype(np.float32)
        Xb = _make_s32_features(
            p_clean, aux, st_win, R_base, fam_r_b, reg_r_b, cl_r_b, pr_mat, fam_pr, store_pr, s_idx, l_tr, d_tr, f_i, z_mode=False
        )
        X_tr = np.hstack([Xb, peer_grid[l_tr, np.maximum(d_tr - HORIZON, 0)]]).astype(np.float32)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        age = (cutoff - d_tr).astype(np.float32)
        w_tr = np.power(0.5, age / half_life).astype(np.float32)
        if win_days >= 300:
            # Mild +15% weight on 1-year anniversary window
            w_tr *= np.where(np.abs(age - 355.0) <= 20.0, 1.15, 1.0).astype(np.float32)

        seed = (3350 if win_days < 250 else 3300) + f_i
        models = {
            "xgb_l2": xgb.XGBRegressor(
                objective="reg:squarederror", n_estimators=n_xgb, learning_rate=lr_g,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "cat_rmse": CatBoostRegressor(
                loss_function="RMSE", iterations=n_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=10.0, random_strength=1.0, thread_count=4, random_seed=seed + 100, verbose=False,
            ),
            "lgbm_l2": lgb.LGBMRegressor(
                objective="regression", n_estimators=n_lgb, learning_rate=lr_g,
                num_leaves=31, min_child_samples=40, max_bin=127,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=8.0, n_jobs=4, random_state=seed + 200, verbose=-1,
            ),
        }

        for k, mdl in models.items():
            mdl.fit(X_tr, r_tr, sample_weight=w_tr)
            R_sim = R_base.copy()
            fr_s, rr_s, cr_s = fam_r_b.copy(), reg_r_b.copy(), cl_r_b.copy()
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xbh = _make_s32_features(
                    p_clean, aux, st_win, R_sim, fr_s, rr_s, cr_s, pr_mat, fam_pr, store_pr, s_idx, loc_all, d_vec, f_i, z_mode=False
                )
                p_day = min(max(day_t - HORIZON, 0), cutoff)
                Xh = np.hstack([Xbh, peer_grid[loc_all, p_day]]).astype(np.float32)
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)
                y_hat = np.maximum(mu_f + mdl.predict(Xh), 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, hi] = y_hat
                R_sim[:, day_t] = (y_hat - mu_f).astype(np.float32)
                update_family_hierarchy_day(R_sim, cl_f, sierra_f, fr_s, rr_s, cr_s, day_t)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in KEYS_S33}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in KEYS_S33)
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_S33], axis=0)
            q_sc = float(np.sqrt(np.mean((tri - act) ** 2)))
            q_bs = float(np.mean(act - tri))
            print(f"[{tag:14s}] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_S33], axis=0)
            print(f"[{tag:14s}] {fold:10s} ({dt:5.1f}s) | test mean_log={tri.mean():.4f}", flush=True)
    return out_dfs


def train_predict_step33_rec365_l2(panel, fold, aux=None, smoke=False, verbose=True):
    return _train_predict_s33_recent_l2(panel, fold, win_days=365, aux=aux, smoke=smoke, verbose=verbose)


def train_predict_step33_rec180_l2(panel, fold, aux=None, smoke=False, verbose=True):
    return _train_predict_s33_recent_l2(panel, fold, win_days=180, aux=aux, smoke=smoke, verbose=verbose)
