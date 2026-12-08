"""Step 36 (Pillars 1 & 2): Multi-Scale Z-Normalized Boosted Hybrid (`ZERO st24` + `ETL-Cleaned Panel V2`):
  - Pillar 1 (`P36_HYB_Z_RECENT365_NO_ST24`): Stage-1 on multi-year `d >= 485` + Stage-2 on clean recent 365d
    (`cutoff - 365 .. cutoff`, recency-weighted Pure Pseudo-Huber / Soft-Huber) -> fuses `#1` (`step18_365d_xgb_h`)
    with `#3/#4/#7` (`step35b_hyb_z_clean`)!
  - Pillar 2 (`P36_HYB_Z_FULLHIST_NO_ST24`):  Stage-1 & Stage-2 on full 4.3-year `ETL-Cleaned Panel V2` (`d >= 120`),
    seeing all 4 clean Augusts (`2013, 2014, 2015, 2016`) with ZERO `st24`!
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5
from .step3_direct_v5 import fit_tx_calendar_delta
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _precompute_cross_promo
from .step34_hyb_v2_nost24 import _fit_continuous_stage1, _make_hyb_v2_features
from .step34_pf_dir4b_nost24 import _rolling_promo_means
from .step35_hyb_z_v3_nost24 import KEYS_HYB_Z, compute_clean_sd


def _train_predict_step36_hyb_z(
    panel: SimpleNamespace,
    fold: str,
    mode: str,
    aux: SimpleNamespace | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    assert mode in ("rec365", "fullhist")
    t0 = time.time()
    tag = "P36_HZ_R365" if mode == "rec365" else "P36_HZ_FULLH"
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    p_clean = apply_etl_clean_v2(panel, cutoff)
    tx_cal = fit_tx_calendar_delta(p_clean, cutoff, smoke=False)
    end_h = cutoff + HORIZON
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)
    pr_ma7, pr_ma28 = _rolling_promo_means(pr_mat)
    sd_all = compute_clean_sd(p_clean, cutoff)

    n_s = panel.n_series
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_HYB_Z}

    if mode == "rec365":
        d_lo_s1 = 485 if cutoff >= 900 else 200
        d_lo_s2 = max(485, cutoff - 365 + 1)
        seed_base = 3600
    else:
        d_lo_s1 = 120
        d_lo_s2 = 120
        seed_base = 3650

    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        ns_f = never_sold[s_idx]
        cl_f = panel.cluster_codes[s_idx]
        sierra_f = panel.is_sierra[s_idx].astype(np.int32)
        sd_f = sd_all[s_idx]

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan
        Y_s1 = _fit_continuous_stage1(p_clean, Y_fam, s_idx, cutoff, d_lo_s1)

        Z_base = ((Y_fam - Y_s1) / sd_f[:, None]).astype(np.float32)
        Z_base[:, cutoff + 1 :] = np.nan
        fam_r_b, reg_r_b, cl_r_b = compute_family_hierarchy(Z_base, cl_f, sierra_f, cutoff)

        ds = np.arange(d_lo_s2, cutoff + 1, 1, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        zv = Z_base[l_g, d_g]
        valid = np.isfinite(zv)

        if valid.sum() < 80 or float(np.std(zv[valid])) < 1e-6:
            fb = np.maximum(Y_s1[:, cutoff + 1 :], 0.0)
            fb[ns_f] = 0.0
            for k in KEYS_HYB_Z:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        z_tr = zv[valid].astype(np.float32)
        Xb = _make_hyb_v2_features(
            p_clean, aux, tx_cal, Z_base, Y_s1, fam_r_b, reg_r_b, cl_r_b,
            pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, l_tr, d_tr, f_i, end_h
        )
        X_tr = np.hstack([Xb, sd_f[l_tr, None]]).astype(np.float32)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)

        age = (cutoff - d_tr).astype(np.float32)
        if mode == "rec365":
            w_tr = np.power(0.5, age / 220.0).astype(np.float32)
            w_tr *= np.where(np.abs(age - 355.0) <= 20.0, 1.15, 1.0).astype(np.float32)
        else:
            w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        seed = seed_base + f_i
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=1.80, n_estimators=240, learning_rate=0.044,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "cat_h": CatBoostRegressor(
                loss_function="Huber:delta=1.80", iterations=320, learning_rate=0.052, depth=6,
                l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 100, verbose=False,
            ),
            "xgb_soft": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=3.20, n_estimators=260, learning_rate=0.044,
                max_depth=5, min_child_weight=30, max_bin=127,
                subsample=0.80, colsample_bytree=0.65,
                reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed + 200, verbosity=0,
            ),
        }

        for k, mdl in models.items():
            mdl.fit(X_tr, z_tr, sample_weight=w_tr)
            Z_sim = Z_base.copy()
            fr_s, rr_s, cr_s = fam_r_b.copy(), reg_r_b.copy(), cl_r_b.copy()
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xbh = _make_hyb_v2_features(
                    p_clean, aux, tx_cal, Z_sim, Y_s1, fr_s, rr_s, cr_s,
                    pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, loc_all, d_vec, f_i, end_h
                )
                Xh = np.hstack([Xbh, sd_f[:, None]]).astype(np.float32)
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)
                z_hat = np.clip(mdl.predict(Xh), -5.0, 5.0)
                y_hat = np.maximum(Y_s1[:, day_t] + sd_f * z_hat, 0.0)
                y_hat[ns_f] = 0.0
                preds[k][s_idx, hi] = y_hat
                Z_sim[:, day_t] = ((y_hat - Y_s1[:, day_t]) / sd_f).astype(np.float32)
                update_family_hierarchy_day(Z_sim, cl_f, sierra_f, fr_s, rr_s, cr_s, day_t)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in KEYS_HYB_Z}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in KEYS_HYB_Z)
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_HYB_Z], axis=0)
            print(f"[{tag:12s}] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={np.sqrt(np.mean((tri-act)**2)):.5f} (bias={np.mean(act-tri):+.4f})", flush=True)
        else:
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_HYB_Z], axis=0)
            print(f"[{tag:12s}] {fold:10s} ({dt:5.1f}s) | test mean_log={tri.mean():.4f}", flush=True)
    return out_dfs


def train_predict_step36_hyb_z_rec365(panel, fold, aux=None, verbose=True):
    return _train_predict_step36_hyb_z(panel, fold, mode="rec365", aux=aux, verbose=verbose)


def train_predict_step36_hyb_z_fullhist(panel, fold, aux=None, verbose=True):
    return _train_predict_step36_hyb_z(panel, fold, mode="fullhist", aux=aux, verbose=verbose)
