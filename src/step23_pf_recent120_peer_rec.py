"""Step 23 (Pillar 2): Ultra-Recent `mu120` + Static-Peer (Zero-Feedback!) Exact-L2 Recursive Quad (`P23R_PEER`).

Directly extends our #1 all-time 23D Hilbert champion (`S20_P20R`, cos_23D = +0.2085) along 3
genuinely complementary, 100% Per-Family axes:
  1. Ultra-Recent 4-Month Static Anchor (`mu_120`, earthquake-excluded, fallback to `mu_180` if <30 days)
     + multi-scale regime drift (`mu_180 - mu_120`, `mu_365 - mu_120`) + `annual_peak_weights`.
  2. Zero-Feedback Static-Snapshot Cross-Store Same-Family Peer + Intermittency/Jensen features:
     indexed strictly at `min(d - 16, cutoff)` — 100% observed real data on BOTH training AND
     16-step rollout (ZERO recursive positive-feedback loop on `MAGAZINES`, full cross-store
     denoising on `GROCERY II`, `HOME AND KITCHEN I`, `LAWN AND GARDEN`, `BEAUTY`!).
  3. 4 Diverse 100% Exact-L2 Engines (ZERO Huber median bias on low-count discrete sales!),
     including `lgbm_et` (`extra_trees=True`, randomized thresholds for low variance):
     `lgbm_et`, `lgbm_l2`, `xgb_l2`, `cat_l2`.
  4. Shares `st_v2` (Puente-clean `tx_hat_v2` + leap-year `cal_yr`) with Pillar 1 (`P23D4B`).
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
from .step20_recent_pf_log180_rec import _compute_mu180, _make_pf_log180_rec_features
from .step22_clean_txhat_v2 import build_puente_clean_state_v2
from .step23_pf_peer_dir4b import compute_store_total_daily, precompute_family_peer_grid


def _compute_mu120(panel: SimpleNamespace, mu180: np.ndarray, cutoff: int) -> np.ndarray:
    """Strictly causal 120-day recent static mean (earthquake-excluded, fallback to mu_180)."""
    n_s = panel.n_series
    y_h = panel.y[:, : cutoff + 1].copy()
    eq_lo, eq_hi = max(0, panel.eq_start), min(cutoff + 1, panel.eq_end + 1)
    if eq_lo < eq_hi:
        y_h[:, eq_lo:eq_hi] = np.nan

    w_lo = max(0, cutoff - 120)
    mu120 = mu180.copy().astype(np.float32)
    for s in range(n_s):
        v = y_h[s, w_lo:]
        v = v[np.isfinite(v)]
        if len(v) >= 30:
            mu120[s] = float(np.mean(v))
    return mu120


def train_predict_step23_pf_recent120_peer_rec(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 23 Pillar 2 (`P23R_PEER` Ultra-Recent Exact-L2 Recursive Quad)."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st_v2 is None:
        st_v2 = build_puente_clean_state_v2(panel, cutoff)
    mu180 = _compute_mu180(panel, st_v2, cutoff)
    mu120 = _compute_mu120(panel, mu180, cutoff)
    st_tot = compute_store_total_daily(panel, cutoff)

    n_s = panel.n_series
    keys = ("lgbm_et", "lgbm_l2", "xgb_l2", "cat_l2")
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in keys}

    d_lo = max(485, cutoff - (360 if smoke else 600))
    n_lgb = 55 if smoke else 320
    n_et = 55 if smoke else 360
    n_xgb = 55 if smoke else 280
    n_cat = 55 if smoke else 360
    lr_g = 0.08 if smoke else 0.045
    lr_c = 0.09 if smoke else 0.055

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        Y_fam = panel.y[s_idx, : cutoff + HORIZON + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan
        Y_obs = Y_fam[:, : cutoff + 1]

        st_f = panel.store_codes[s_idx]
        tp_f = panel.type_codes[s_idx]
        # Strictly causal O(T) static peer grid up to cutoff (NEVER updated with predictions!)
        peer_grid = precompute_family_peer_grid(Y_obs, mu120[s_idx], st_tot, st_f, tp_f)

        ds = np.arange(d_lo, cutoff + 1, dtype=np.int32)
        s_g = np.repeat(s_idx, len(ds))
        l_g = np.repeat(np.arange(n_f, dtype=np.int32), len(ds))
        d_g = np.tile(ds, n_f)

        y_raw = Y_fam[l_g, d_g]
        is_eq = (d_g >= panel.eq_start) & (d_g <= panel.eq_end)
        valid = np.isfinite(y_raw) & (~is_eq)

        if valid.sum() < 80 or float(np.std(y_raw[valid])) < 1e-6:
            fb = np.maximum(mu120[s_idx, None], 0.0)
            for k in keys:
                preds[k][s_idx] = fb
            continue

        s_tr, l_tr, d_tr = s_g[valid], l_g[valid], d_g[valid]
        X_base, anc180_tr = _make_pf_log180_rec_features(panel, aux, st_v2, mu180, Y_fam, s_tr, l_tr, d_tr)
        anc_tr = mu120[s_tr].astype(np.float32)
        # Strictly observed 16-day lagged peer snapshot (matches rollout where min(d-16, cutoff) <= cutoff!)
        p_day_tr = np.maximum(d_tr - HORIZON, 0)
        X_tr = np.hstack([
            X_base,
            (anc180_tr - anc_tr)[:, None],
            peer_grid[l_tr, p_day_tr],
        ]).astype(np.float32)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)

        y_tr = (y_raw[valid] - anc_tr).astype(np.float32)
        age_d = (cutoff - d_tr).astype(np.float64)
        w_tr = (0.55 * (0.5 ** (age_d / 150.0)) + 0.45 * annual_peak_weights(age_d)).astype(np.float32)
        seed = 2350 + f_i

        models = {}
        # 1. LightGBM ExtraTrees Exact-L2 (randomized thresholds -> ultra-low variance!)
        models["lgbm_et"] = lgb.LGBMRegressor(
            objective="regression",
            extra_trees=True,
            n_estimators=n_et,
            learning_rate=lr_g,
            num_leaves=31,
            min_child_samples=35,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=1.0,
            reg_lambda=10.0,
            n_jobs=4,
            random_state=seed,
            verbose=-1,
        ).fit(X_tr, y_tr, sample_weight=w_tr)

        # 2. LightGBM Exact-L2 (strong L2 reg)
        models["lgbm_l2"] = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=n_lgb,
            learning_rate=lr_g,
            num_leaves=23,
            min_child_samples=35,
            max_bin=127,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.60,
            reg_alpha=1.0,
            reg_lambda=12.0,
            n_jobs=4,
            random_state=seed + 1,
            verbose=-1,
        ).fit(X_tr, y_tr, sample_weight=w_tr)

        # 3. XGBoost Exact-L2
        models["xgb_l2"] = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=n_xgb,
            learning_rate=lr_g,
            max_depth=5,
            min_child_weight=25.0,
            max_bin=128,
            subsample=0.80,
            colsample_bytree=0.60,
            reg_alpha=1.0,
            reg_lambda=12.0,
            tree_method="hist",
            n_jobs=4,
            random_state=seed + 2,
            verbosity=0,
        ).fit(X_tr, y_tr, sample_weight=w_tr)

        # 4. CatBoost Exact-L2
        models["cat_l2"] = CatBoostRegressor(
            loss_function="RMSE",
            iterations=n_cat,
            depth=6,
            learning_rate=lr_c,
            l2_leaf_reg=12.0,
            random_strength=1.0,
            bootstrap_type="Bernoulli",
            subsample=0.80,
            thread_count=4,
            random_seed=seed + 3,
            verbose=0,
        ).fit(X_tr, y_tr, sample_weight=w_tr)

        # Independent 16-step recursive rollout per engine (with ZERO-FEEDBACK observed peer snapshot!)
        loc_v = np.arange(n_f, dtype=np.int32)
        anc_v = mu120[s_idx].astype(np.float32)
        for k in keys:
            Yc = Y_fam.copy()
            mdl = models[k]
            for h in range(1, HORIZON + 1):
                dv = np.full(n_f, cutoff + h, dtype=np.int32)
                Xvb, anc180_v = _make_pf_log180_rec_features(panel, aux, st_v2, mu180, Yc, s_idx, loc_v, dv)
                p_day_v = np.minimum(np.maximum(dv - HORIZON, 0), cutoff)
                Xv = np.hstack([
                    Xvb,
                    (anc180_v - anc_v)[:, None],
                    peer_grid[loc_v, p_day_v],
                ]).astype(np.float32)
                Xv = np.nan_to_num(Xv, nan=0.0, posinf=0.0, neginf=0.0)
                p = np.clip(anc_v + mdl.predict(Xv), 0.0, 12.5)
                Yc[:, cutoff + h] = p
                preds[k][s_idx, h - 1] = p

        if verbose and ((f_i + 1) % 11 == 0 or f_i + 1 == panel.n_families):
            print(f"  {fold:10s} | Step 23 Recent120-Peer-Rec {f_i + 1:2d}/{panel.n_families} families ({time.time() - t0:.1f}s)", flush=True)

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
        print(
            f"==> HOÀN TẤT {fold} Step 23 Recent120-Peer-Rec sau {time.time() - t0:.1f}s | "
            f"QUAD={np.sqrt(np.mean((quad - act) ** 2)):.5f} | "
            + " ".join(f"{k}={np.sqrt(np.mean((logs[k] - act) ** 2)):.5f}" for k in keys),
            flush=True,
        )
    elif verbose:
        print(f"==> HOÀN TẤT {fold} Step 23 Recent120-Peer-Rec sau {time.time() - t0:.1f}s", flush=True)

    return out
