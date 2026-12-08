"""Step 38 (Pillars 1 & 2): Continuous 21-Day Live-Level Calibrated Boosted Hybrid (`ZERO st24`):
  - Pillar 1 (`P38_HYB_LIVE_LOG`): Exact Log-Space `r = y - Y_s1_live` (`xgb_h`, `cat_h`, `xgb_soft`)
  - Pillar 2 (`P38_HYB_LIVE_Z`):   Z-Normalized `z = (y - Y_s1_live) / sd_clean` (`xgb_h`, `cat_h`, `xgb_soft`)

Directly fuses the `#1/#2/#3` models in the entire 231-model vault from `sub37 = 0.36507`
(`step31_boosted_hybrid_{cat_h,lgbm_h,xgb_h}`, `c5 = +0.191 / +0.142 / +0.142`, `O5 = 47-57%`)
with the exact continuous Stage-1 + Z-Norm + `xgb_soft` breakthroughs of Steps 34-36:
  - Fixes Step 31's cutoff jump bug via a 100% strictly causal, 100% continuous 21-day live-level
    calibration (`0.65 * rolling_21d_mean(Y - Y_s1_raw)` ending at `min(d - 1, cutoff)`).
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
from .step35_hyb_z_v3_nost24 import compute_clean_sd

KEYS_S38 = ("xgb_h", "cat_h", "xgb_soft")


def _fit_continuous_live_stage1(
    p_clean: SimpleNamespace,
    Y_fam: np.ndarray,
    s_idx: np.ndarray,
    cutoff: int,
    d_lo: int,
    alpha_live: float = 0.65,
    win: int = 21,
) -> np.ndarray:
    """Continuous Stage-1 Ridge-Huber + 100% strictly causal, zero-jump 21-day live-level calibration."""
    Y_s1_raw = _fit_continuous_stage1(p_clean, Y_fam, s_idx, cutoff, d_lo)
    n_f, n_t = Y_s1_raw.shape

    err_hist = np.full((n_f, cutoff + 1), np.nan, dtype=np.float32)
    obs = np.isfinite(Y_fam[:, : cutoff + 1])
    err_hist[obs] = Y_fam[:, : cutoff + 1][obs] - Y_s1_raw[:, : cutoff + 1][obs]

    fin = np.isfinite(err_hist).astype(np.float32)
    val = np.where(np.isfinite(err_hist), np.clip(err_hist, -2.5, 2.5), 0.0).astype(np.float32)
    cs_v = np.zeros((n_f, cutoff + 2), dtype=np.float32)
    cs_c = np.zeros((n_f, cutoff + 2), dtype=np.float32)
    cs_v[:, 1:] = np.cumsum(val, axis=1)
    cs_c[:, 1:] = np.cumsum(fin, axis=1)

    all_d = np.arange(n_t, dtype=np.int32)
    hi = np.minimum(all_d, cutoff + 1)
    lo = np.maximum(hi - win, 0)
    cnt = cs_c[:, hi] - cs_c[:, lo]
    shift = np.where(cnt >= 5.0, alpha_live * (cs_v[:, hi] - cs_v[:, lo]) / np.maximum(cnt, 1.0), 0.0).astype(np.float32)
    return np.maximum(Y_s1_raw + shift, 0.0).astype(np.float32)


def _train_predict_step38(
    panel: SimpleNamespace,
    fold: str,
    mode: str,
    aux: SimpleNamespace | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    assert mode in ("live_log", "live_z")
    z_mode = (mode == "live_z")
    t0 = time.time()
    tag = "P38_LIVE_Z" if z_mode else "P38_LIVE_LOG"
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
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_S38}

    d_lo = 485 if cutoff >= 900 else 200
    h_delta = 1.80 if z_mode else 1.15
    s_delta = 3.20 if z_mode else 2.20
    seed_base = 3850 if z_mode else 3800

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
        Y_s1 = _fit_continuous_live_stage1(p_clean, Y_fam, s_idx, cutoff, d_lo)

        R_base = ((Y_fam - Y_s1) / sd_f[:, None]).astype(np.float32) if z_mode else (Y_fam - Y_s1).astype(np.float32)
        R_base[:, cutoff + 1 :] = np.nan
        fam_r_b, reg_r_b, cl_r_b = compute_family_hierarchy(R_base, cl_f, sierra_f, cutoff)

        ds = np.arange(d_lo, cutoff + 1, 1, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        rv = R_base[l_g, d_g]
        valid = np.isfinite(rv)

        if valid.sum() < 80 or float(np.std(rv[valid])) < 1e-6:
            fb = np.maximum(Y_s1[:, cutoff + 1 :], 0.0)
            fb[ns_f] = 0.0
            for k in KEYS_S38:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        y_tr = rv[valid].astype(np.float32)
        Xb = _make_hyb_v2_features(
            p_clean, aux, tx_cal, R_base, Y_s1, fam_r_b, reg_r_b, cl_r_b,
            pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, l_tr, d_tr, f_i, end_h
        )
        X_tr = np.hstack([Xb, sd_f[l_tr, None]]).astype(np.float32) if z_mode else Xb
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        seed = seed_base + f_i
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=h_delta, n_estimators=240, learning_rate=0.044,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "cat_h": CatBoostRegressor(
                loss_function=f"Huber:delta={h_delta}", iterations=340, learning_rate=0.055,
                depth=6, l2_leaf_reg=6.0, random_seed=seed, thread_count=4, verbose=0,
            ),
            "xgb_soft": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=s_delta, n_estimators=260, learning_rate=0.042,
                max_depth=5, min_child_weight=30, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed + 100, verbosity=0,
            ),
        }

        for mk, mdl in models.items():
            mdl.fit(X_tr, y_tr, sample_weight=w_tr)
            R_cur = R_base.copy()
            fam_r_c = fam_r_b.copy()
            reg_r_c = reg_r_b.copy()
            cl_r_c = cl_r_b.copy()

            for h, d_f in enumerate(fut_days):
                d_vec = np.full(n_f, d_f, dtype=np.int32)
                Xb_te = _make_hyb_v2_features(
                    p_clean, aux, tx_cal, R_cur, Y_s1, fam_r_c, reg_r_c, cl_r_c,
                    pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, loc_all, d_vec, f_i, end_h
                )
                X_te = np.hstack([Xb_te, sd_f[:, None]]).astype(np.float32) if z_mode else Xb_te
                X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
                r_hat = mdl.predict(X_te).astype(np.float32)
                y_hat = np.maximum(Y_s1[:, d_f] + sd_f * r_hat, 0.0) if z_mode else np.maximum(Y_s1[:, d_f] + r_hat, 0.0)
                y_hat[ns_f] = 0.0
                R_cur[:, d_f] = ((y_hat - Y_s1[:, d_f]) / sd_f) if z_mode else (y_hat - Y_s1[:, d_f])
                update_family_hierarchy_day(R_cur, cl_f, sierra_f, fam_r_c, reg_r_c, cl_r_c, d_f)
                preds[mk][s_idx, h] = y_hat.astype(np.float64)

    ser_fr = fr["series"].to_numpy(dtype=np.int32)
    h_fr = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    out = {}
    for k in KEYS_S38:
        plog = preds[k][ser_fr, h_fr]
        out[k] = pd.DataFrame({"id": fr.index.to_numpy(dtype=np.int64), "sales_pred": np.maximum(np.expm1(plog), 0.0)})

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            scs = {k: float(np.sqrt(np.mean((np.log1p(out[k]["sales_pred"].to_numpy()) - act) ** 2))) for k in KEYS_S38}
            tri = np.mean([np.log1p(out[k]["sales_pred"].to_numpy()) for k in KEYS_S38], axis=0)
            tri_sc = float(np.sqrt(np.mean((tri - act) ** 2)))
            bias = float(np.mean(tri - act))
            print(
                f"[{tag:12s}] {fold:10s} ({dt:5.1f}s) | "
                f"xgb_h={scs['xgb_h']:.5f} cat_h={scs['cat_h']:.5f} xgb_soft={scs['xgb_soft']:.5f} | "
                f"TRI={tri_sc:.5f} (bias={bias:+.4f})",
                flush=True,
            )
        else:
            ml = float(np.mean([np.log1p(out[k]["sales_pred"].to_numpy()).mean() for k in KEYS_S38]))
            print(f"[{tag:12s}] {fold:10s} ({dt:5.1f}s) | test mean_log={ml:.4f}", flush=True)
    return out


def train_predict_step38_live_log(panel: SimpleNamespace, fold: str, aux: SimpleNamespace | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    return _train_predict_step38(panel, fold, mode="live_log", aux=aux, verbose=verbose)


def train_predict_step38_live_z(panel: SimpleNamespace, fold: str, aux: SimpleNamespace | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    return _train_predict_step38(panel, fold, mode="live_z", aux=aux, verbose=verbose)
