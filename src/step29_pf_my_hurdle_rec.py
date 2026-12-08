"""Step 29 (Pillar 1): Multi-Year 3.3-Yr Post-Promo Per-Family Recursive Exact-Bayes Hurdle Triple
(`P29_PF_MY_HURDLE_REC`: Binary LogLoss P(Y>0) x Exact-L2 E[log1p(Y) | Y>0]).

Directly targets the #1 error source found in Step 29 Deep Forensics:
- Rare-Zero (0-10%) + Intermittent (10-40%) + Sparse (40-80%) = 57.8% of total competition MSE!
- Pure-Huber regression (53.6% of sub27) suffers median-vs-mean under-prediction bias (+0.0175 to +0.0691)
  on skewed/low-count families (LINGERIE, GROCERY II, SCHOOL, MAGAZINES) while smearing zeros
  (Actual==0 & Pred>0.3 = 17.8% of total MSE).
- Introduces 10 brand-new strictly-causal Intermittency & Conditional-Positive features
  (`nz_rate_7/28/90`, `same_dow_nz_rate_8w`, `p_lag1`, `p_lag7`, `zero_streak_len`,
  `pos_streak_len`, `days_since_last_sale`, `pos_mean_28`, `pos_ema_sw8`) with exact
  3-buffer probabilistic rollout (`Y_sim`, `P_sim`, `Y_pos_sim`) so zero-streaks never collapse at h=2..16!
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean
from .step5_anchor_free_fullhist import compute_step5_aux
from .step23_pf_peer_dir4b import compute_store_total_daily, precompute_family_peer_grid
from .step24_pf_z_multiyear_rec import build_step24_z_state
from .step25_pf_log_my_huber_rec import _make_p25l_log_features


def _compute_intermittency_block(
    P_fam: np.ndarray,
    Y_pos_fam: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """11 strictly-causal Intermittency & Conditional-Positive features (works for binary 0/1 & rollout p_hat)."""
    p14 = P_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)]
    p28 = P_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 29, dtype=np.int32), 0)]
    p90 = P_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 91, 3, dtype=np.int32), 0)]
    sw_off = np.array([7, 14, 21, 28, 35, 42, 49, 56], dtype=np.int32)
    p_sw8 = P_fam[local_idx[:, None], np.maximum(d[:, None] - sw_off, 0)]

    nz7 = row_mean(p14[:, :7], 0.5)
    nz28 = row_mean(p28, nz7)
    nz90 = row_mean(p90, nz28)
    sw_nz8 = row_mean(p_sw8, nz28)
    p_lag1 = np.where(np.isfinite(p14[:, 0]), p14[:, 0], nz7)
    p_lag7 = np.where(np.isfinite(p14[:, 6]), p14[:, 6], sw_nz8)

    # Smooth expected consecutive zero-streak & positive-streak (exact integer for 0/1, smooth for rollout p_hat!)
    p14_c = np.clip(np.where(np.isfinite(p14), p14, nz7[:, None]), 0.0, 1.0)
    p28_c = np.clip(np.where(np.isfinite(p28), p28, nz28[:, None]), 0.0, 1.0)
    zero_streak = np.cumprod(1.0 - p14_c, axis=1).sum(axis=1)
    pos_streak = np.cumprod(p14_c, axis=1).sum(axis=1)
    days_since_sale = np.log1p(np.cumprod(1.0 - p28_c, axis=1).sum(axis=1))

    # Conditional positive severity lags (strictly uncontaminated by Y==0 days!)
    yp28 = Y_pos_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 29, dtype=np.int32), 0)]
    yp_sw8 = Y_pos_fam[local_idx[:, None], np.maximum(d[:, None] - sw_off, 0)]
    pos_mean28 = row_mean(yp28, 0.0)
    ew_f = (0.48 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(yp_sw8), ew_f, 0.0)
    pos_ema_sw8 = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(yp_sw8)).sum(1) / np.maximum(wm.sum(1), 1e-8), pos_mean28)

    return np.column_stack([
        nz7, nz28, nz90, sw_nz8, p_lag1, p_lag7,
        zero_streak, pos_streak, days_since_sale,
        pos_mean28, pos_ema_sw8,
    ]).astype(np.float32)


def train_predict_step29_pf_my_hurdle_rec(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 29 Pillar 1 (`P29_PF_MY_HURDLE_REC`: Exact-Bayes Hurdle Triple)."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st24 is None:
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    st_tot = compute_store_total_daily(panel, cutoff)

    n_s = panel.n_series
    keys = ("xgb_hur", "lgbm_hur", "cat_hur")
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in keys}

    d_lo = 485
    stride = 3 if smoke else 1
    n_clf_xgb = 50 if smoke else 160
    n_clf_lgb = 55 if smoke else 180
    n_clf_cat = 55 if smoke else 220
    n_reg_xgb = 55 if smoke else 210
    n_reg_lgb = 60 if smoke else 240
    n_reg_cat = 60 if smoke else 280
    lr_g = 0.08 if smoke else 0.048
    lr_c = 0.09 if smoke else 0.055

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    # Precompute static 2-year conditional positive mean mu_pos per series (strictly <= cutoff)
    win730 = panel.y[:, max(0, cutoff - 729) : cutoff + 1].astype(np.float32)
    pos730 = np.where(np.isfinite(win730) & (win730 > 1e-4), win730, np.nan)
    with np.errstate(all="ignore"):
        mu_pos_all = np.nanmean(pos730, axis=1).astype(np.float32)
    mu_pos_all = np.where(np.isfinite(mu_pos_all), mu_pos_all, st24.mu_s).astype(np.float32)

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)

        Y_fam_base = panel.y[s_idx, : cutoff + HORIZON + 1].copy().astype(np.float32)
        Y_fam_base[:, cutoff + 1 :] = np.nan
        mu_f = st24.mu_s[s_idx]
        mu_pos_f = mu_pos_all[s_idx]
        ns_f = never_sold[s_idx]

        # Probabilistic & conditional-positive history buffers
        P_fam_base = np.where(np.isfinite(Y_fam_base), (Y_fam_base > 1e-4).astype(np.float32), np.nan)
        Y_pos_base = np.where(np.isfinite(Y_fam_base) & (Y_fam_base > 1e-4), Y_fam_base - mu_pos_f[:, None], np.nan)

        Y_obs = Y_fam_base[:, : cutoff + 1]
        peer_grid = precompute_family_peer_grid(Y_obs, mu_f, st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx])

        ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        y_raw = Y_fam_base[l_g, d_g]
        valid = np.isfinite(y_raw)

        if valid.sum() < 80 or float(np.std(y_raw[valid])) < 1e-6:
            fb = np.maximum(mu_f[:, None], 0.0)
            fb[ns_f] = 0.0
            for k in keys:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        y_v = y_raw[valid]
        z_pos = (y_v > 1e-4).astype(np.int32)
        pos_rate = float(z_pos.mean())
        n_zeros = int((z_pos == 0).sum())
        n_pos = int(z_pos.sum())

        X_base = _make_p25l_log_features(panel, aux, st24, Y_fam_base, s_idx, l_tr, d_tr)
        X_int = _compute_intermittency_block(P_fam_base, Y_pos_base, l_tr, d_tr)
        p_day_tr = np.maximum(d_tr - HORIZON, 0)
        X_tr = np.hstack([X_base, X_int, peer_grid[l_tr, p_day_tr]]).astype(np.float32)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        need_clf = (n_zeros >= 30) and (n_pos >= 50) and (pos_rate < 0.996)
        # Fallback per-series positive rate for nearly-always-positive families (e.g. GROCERY I)
        with np.errstate(all="ignore"):
            ser_nz365 = np.nanmean(P_fam_base[:, max(0, cutoff - 364) : cutoff + 1], axis=1).astype(np.float64)
        ser_nz365 = np.where(np.isfinite(ser_nz365), ser_nz365, pos_rate)
        p_const = np.clip(0.85 * ser_nz365 + 0.15 * pos_rate, 0.0, 1.0)
        p_const[ns_f] = 0.0

        pos_mask = z_pos == 1
        X_pos = X_tr[pos_mask]
        y_pos_tr = (y_v[pos_mask] - mu_pos_f[l_tr[pos_mask]]).astype(np.float32)
        w_pos = w_tr[pos_mask]

        seed = 2900 + f_i
        clfs = {}
        if need_clf:
            clfs = {
                "xgb_hur": xgb.XGBClassifier(
                    objective="binary:logistic", eval_metric="logloss",
                    n_estimators=n_clf_xgb, learning_rate=lr_g, max_depth=5, min_child_weight=25, max_bin=127,
                    subsample=0.80, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=6.0,
                    tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
                ),
                "lgbm_hur": lgb.LGBMClassifier(
                    objective="binary", n_estimators=n_clf_lgb, learning_rate=lr_g,
                    num_leaves=23, min_child_samples=40, max_bin=127,
                    subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                    reg_alpha=1.0, reg_lambda=6.0, n_jobs=4, random_state=seed + 100, verbose=-1,
                ),
                "cat_hur": CatBoostClassifier(
                    loss_function="Logloss", iterations=n_clf_cat, learning_rate=lr_c, depth=5,
                    l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 200, verbose=False,
                ),
            }

        # Exact-L2 (MSE) conditional severity regressors on Y > 0!
        regs = {
            "xgb_hur": xgb.XGBRegressor(
                objective="reg:squarederror", n_estimators=n_reg_xgb, learning_rate=lr_g,
                max_depth=6, min_child_weight=30, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed + 300, verbosity=0,
            ),
            "lgbm_hur": lgb.LGBMRegressor(
                objective="regression", n_estimators=n_reg_lgb, learning_rate=lr_g,
                num_leaves=31, min_child_samples=45, max_bin=127,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                reg_alpha=1.0, reg_lambda=8.0, n_jobs=4, random_state=seed + 400, verbose=-1,
            ),
            "cat_hur": CatBoostRegressor(
                loss_function="RMSE", iterations=n_reg_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=10.0, random_strength=1.0, thread_count=4, random_seed=seed + 500, verbose=False,
            ),
        }

        for k in keys:
            if need_clf:
                clfs[k].fit(X_tr, z_pos, sample_weight=w_tr)
            if len(y_pos_tr) >= 50 and float(np.std(y_pos_tr)) > 1e-6:
                regs[k].fit(X_pos, y_pos_tr, sample_weight=w_pos)
                has_reg = True
            else:
                has_reg = False

            Y_sim = Y_fam_base.copy()
            P_sim = P_fam_base.copy()
            Y_pos_sim = Y_pos_base.copy()

            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xb = _make_p25l_log_features(panel, aux, st24, Y_sim, s_idx, loc_all, d_vec)
                Xi = _compute_intermittency_block(P_sim, Y_pos_sim, loc_all, d_vec)
                p_day = min(max(day_t - HORIZON, 0), cutoff)
                Xh = np.hstack([Xb, Xi, peer_grid[loc_all, p_day]]).astype(np.float32)
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)

                p_hat = np.clip(clfs[k].predict_proba(Xh)[:, 1], 0.0, 1.0) if need_clf else p_const.copy()
                p_hat[ns_f] = 0.0
                mu_pos_hat = np.maximum(mu_pos_f + (regs[k].predict(Xh) if has_reg else 0.0), 0.0)
                y_hat = np.maximum(p_hat * mu_pos_hat, 0.0)
                y_hat[ns_f] = 0.0

                preds[k][s_idx, hi] = y_hat
                Y_sim[:, day_t] = y_hat.astype(np.float32)
                P_sim[:, day_t] = p_hat.astype(np.float32)
                Y_pos_sim[:, day_t] = (mu_pos_hat - mu_pos_f).astype(np.float32)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in keys}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in keys)
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            q_sc = float(np.sqrt(np.mean((q_log - act) ** 2)))
            q_bs = float(np.mean(act - q_log))
            print(f"[P29_PF_HUR] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            print(f"[P29_PF_HUR] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
