"""Step 29 (Pillar 2): Global Direct Full-History 4.6-Yr (d >= 28, All 4 Augusts 2013-2016)
Exact-Bayes Hurdle Triple (`P29_GLOBAL_FH_HURDLE_DIR`: Binary LogLoss P(Y>0) x Exact-L2 E[log1p(Y) | Y>0]).

Directly upgrades our #1 highest-cosine model in the entire 28-step repository (`S3_HURDLE`, cos_29D = +0.0746!):
- Full-History 4.6-Yr (`d >= 28`, all 4 Augusts 2013-2016) across 3 HZ3-aligned Direct horizon buckets
  `(1, 4), (5, 10), (11, 16)` -> ZERO recursive drift at h=12..16!
- Cross-family sharing across all 33 families x 54 stores for sparse/intermittent transitions.
- Equipped with our brand-new 11 Intermittency & Conditional-Positive features + `tx_hat_v2` +
  Centered Own-Promo Waves + `has_promo_regime` + `pr_excess_28` + Exact-L2 conditional severity head!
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
from .step24_pf_z_multiyear_rec import build_step24_z_state
from .step28_pf_fullhist_huber_rec import _compute_promo_excess_28

HORIZON_BUCKETS = ((1, 4), (5, 10), (11, 16))


def _make_global_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st24: SimpleNamespace,
    pr_excess_28: np.ndarray,
    Y_obs: np.ndarray,
    P_obs: np.ndarray,
    Y_pos_obs: np.ndarray,
    mu_pos_all: np.ndarray,
    s_idx: np.ndarray,
    c_arr: np.ndarray,
    h_arr: np.ndarray,
) -> np.ndarray:
    """Strictly causal Global Direct features for `(series=s_idx, origin=c_arr, lead=h_arr)` -> target `t = c + h`."""
    t = c_arr + h_arr
    st = panel.store_codes[s_idx]
    cl = panel.cluster_codes[s_idx]
    fm = panel.family_codes[s_idx]
    mu = st24.mu_s[s_idx]
    mu_pos = mu_pos_all[s_idx]

    # Origin-causal sales lags (c, c-1, ..., c-27)
    lags14 = Y_obs[s_idx[:, None], np.maximum(c_arr[:, None] - np.arange(0, 14, dtype=np.int32), 0)] - mu[:, None]
    lags28 = Y_obs[s_idx[:, None], np.maximum(c_arr[:, None] - np.arange(0, 28, dtype=np.int32), 0)] - mu[:, None]
    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg28 = row_mean(lags28, avg14)

    # Target-DOW matched weekly lags strictly <= c_arr!
    # Nearest past same-DOW day before or at c_arr: t - 7 * ceil(h / 7)
    k_wk = ((h_arr - 1) // 7) + 1
    d_sw1 = np.maximum(t - 7 * k_wk, 0)
    sw_offs = np.arange(0, 8, dtype=np.int32)[None, :] * 7
    sw_days = np.maximum(d_sw1[:, None] - sw_offs, 0)
    sw8 = Y_obs[s_idx[:, None], sw_days] - mu[:, None]
    sw_m = row_mean(sw8, avg14)
    ew = (0.50 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw8), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw8)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    # 11 Origin-causal Intermittency & Conditional-Positive features!
    p14 = P_obs[s_idx[:, None], np.maximum(c_arr[:, None] - np.arange(0, 14, dtype=np.int32), 0)]
    p28 = P_obs[s_idx[:, None], np.maximum(c_arr[:, None] - np.arange(0, 28, dtype=np.int32), 0)]
    p90 = P_obs[s_idx[:, None], np.maximum(c_arr[:, None] - np.arange(0, 90, 3, dtype=np.int32), 0)]
    p_sw8 = P_obs[s_idx[:, None], sw_days]
    nz7 = row_mean(p14[:, :7], 0.5)
    nz28 = row_mean(p28, nz7)
    nz90 = row_mean(p90, nz28)
    sw_nz8 = row_mean(p_sw8, nz28)
    p_c0 = np.where(np.isfinite(p14[:, 0]), p14[:, 0], nz7)
    p_sw1 = np.where(np.isfinite(p_sw8[:, 0]), p_sw8[:, 0], sw_nz8)
    p14_c = np.clip(np.where(np.isfinite(p14), p14, nz7[:, None]), 0.0, 1.0)
    p28_c = np.clip(np.where(np.isfinite(p28), p28, nz28[:, None]), 0.0, 1.0)
    zero_streak = np.cumprod(1.0 - p14_c, axis=1).sum(axis=1)
    pos_streak = np.cumprod(p14_c, axis=1).sum(axis=1)
    days_since_sale = np.log1p(np.cumprod(1.0 - p28_c, axis=1).sum(axis=1))

    yp28 = Y_pos_obs[s_idx[:, None], np.maximum(c_arr[:, None] - np.arange(0, 28, dtype=np.int32), 0)]
    yp_sw8 = Y_pos_obs[s_idx[:, None], sw_days]
    pos_mean28 = row_mean(yp28, 0.0)
    wm_p = np.where(np.isfinite(yp_sw8), ew, 0.0)
    pos_ema_sw8 = np.where(wm_p.sum(1) > 0, (wm_p * np.nan_to_num(yp_sw8)).sum(1) / np.maximum(wm_p.sum(1), 1e-8), pos_mean28)

    # YoY lags & prev-month lag at target day t (strictly <= c_arr!)
    pm1_day = np.minimum(panel.prev_month_days[1][t], c_arr)
    pm1 = np.where(t >= 31, Y_obs[s_idx, np.maximum(pm1_day, 0)] - mu, np.nan)
    y1_364 = np.where(t >= 364, Y_obs[s_idx, np.maximum(t - 364, 0)] - mu, np.nan)
    y1_365 = np.where(t >= 365, Y_obs[s_idx, np.maximum(t - 365, 0)] - mu, np.nan)
    y1_371 = np.where(t >= 371, Y_obs[s_idx, np.maximum(t - 371, 0)] - mu, np.nan)
    y2_728 = np.where(t >= 728, Y_obs[s_idx, np.maximum(t - 728, 0)] - mu, np.nan)
    y1_pre = np.where(
        t[:, None] >= 380,
        Y_obs[s_idx[:, None], np.maximum(t[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)] - mu[:, None],
        np.nan,
    )
    yoy_did = row_mean(np.column_stack([y1_364, y1_371]), np.nan) - row_mean(y1_pre, np.nan)
    c1 = st24.cal_yr[1][t]
    y1_cal = np.where(c1 >= 0, Y_obs[s_idx, np.maximum(c1, 0)] - mu, np.nan)
    t_yr = (t.astype(np.float32) - 1000.0) / 365.25

    # Target-day known-future Promo & tx_hat_v2!
    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st24.end_h)
    pr_0 = st24.pr_z[s_idx, t]
    pr_ma7 = st24.pr_ma7_c[s_idx, t]
    pr_ma28 = st24.pr_ma28_c[s_idx, t]
    has_promo_regime = (t >= 485).astype(np.float32)
    pr_ex = pr_excess_28[s_idx, t]
    pr_log = np.log1p(np.maximum(panel.promo[s_idx, t], 0.0)).astype(np.float32)

    tx_t = st24.tx_z[st, t]
    tx_c0 = st24.tx_z[st, c_arr]
    tx_c28 = row_mean(st24.tx_z[st[:, None], np.maximum(c_arr[:, None] - np.arange(0, 28, dtype=np.int32), 0)], 0.0)

    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    days_to_payday = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[s_idx] * in_b2s

    return np.hstack([
        lags14[:, :7],
        sw8[:, :4],
        np.column_stack([
            avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m, sw_m - avg28, sw_ema - avg28,
            nz7, nz28, nz90, sw_nz8, p_c0, p_sw1, zero_streak, pos_streak, days_since_sale,
            pos_mean28, pos_ema_sw8,
            pm1, y1_364, y1_365, y1_371, y2_728, yoy_did, y1_cal, t_yr,
            mu, mu_pos, st24.sd_s[s_idx], st24.mu365[s_idx] - mu,
            h_arr.astype(np.float32),
            has_promo_regime, pr_ex, pr_log,
            pr_0, pr_0 - st24.pr_z[s_idx, t_m1], pr_0 - st24.pr_z[s_idx, t_p1],
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28,
            aux.run_len[s_idx, t], aux.promo_start[s_idx, t], aux.promo_end[s_idx, t],
            tx_t, tx_t - tx_c0, tx_t - tx_c28,
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow, (dow == 4).astype(np.float32), (dow == 5).astype(np.float32), (dow == 6).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t], days_to_payday,
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t],
            sierra_aug,
            fm.astype(np.float32), st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[s_idx].astype(np.float32), panel.type_codes[s_idx].astype(np.float32),
        ]),
    ]).astype(np.float32)


def _select_origins(cutoff: int, eq_start: int, eq_end: int, smoke: bool) -> np.ndarray:
    """Full-History 4.6-Yr origin grid: stride 10 across full history + dense stride 3 on recent 90d & Augusts."""
    if smoke:
        base = np.arange(60, cutoff - HORIZON, 28, dtype=np.int32)
        rec = np.arange(max(60, cutoff - 60), cutoff - 1, 7, dtype=np.int32)
    else:
        base = np.arange(28, cutoff - HORIZON, 10, dtype=np.int32)
        rec = np.arange(max(28, cutoff - 95), cutoff - 1, 3, dtype=np.int32)
        # Extra density around August anniversaries (365, 730, 1095 days before cutoff!)
        anns = []
        for yr in (1, 2, 3):
            c_yr = cutoff - 365 * yr
            if c_yr >= 45:
                anns.append(np.arange(max(28, c_yr - 21), min(cutoff - HORIZON, c_yr + 22), 4, dtype=np.int32))
        base = np.unique(np.concatenate([base, rec, *anns])) if anns else np.unique(np.concatenate([base, rec]))
    origins = np.unique(np.concatenate([base, rec])) if smoke else base
    origins = origins[(origins + HORIZON < eq_start) | (origins > eq_end)]
    return origins.astype(np.int32)


def train_predict_step29_global_fh_hurdle_dir(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 29 Pillar 2 (`P29_GLOBAL_FH_HURDLE_DIR`: Global Direct Full-History Hurdle Triple)."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st24 is None:
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    pr_excess_28 = _compute_promo_excess_28(panel.promo, st24.end_h)

    n_s = panel.n_series
    keys = ("lgbm_hur", "xgb_hur", "cat_hur")
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in keys}

    Y_obs = panel.y[:, : cutoff + 1].astype(np.float32)
    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    win730 = Y_obs[:, max(0, cutoff - 729) : cutoff + 1]
    pos730 = np.where(np.isfinite(win730) & (win730 > 1e-4), win730, np.nan)
    with np.errstate(all="ignore"):
        mu_pos_all = np.nanmean(pos730, axis=1).astype(np.float32)
    mu_pos_all = np.where(np.isfinite(mu_pos_all), mu_pos_all, st24.mu_s).astype(np.float32)

    P_obs = np.where(np.isfinite(Y_obs), (Y_obs > 1e-4).astype(np.float32), np.nan)
    Y_pos_obs = np.where(np.isfinite(Y_obs) & (Y_obs > 1e-4), Y_obs - mu_pos_all[:, None], np.nan)

    origins = _select_origins(cutoff, panel.eq_start, panel.eq_end, smoke=smoke)
    rng = np.random.default_rng(2929)
    max_rows = 120_000 if smoke else 420_000

    n_clf_lgb = 90 if smoke else 300
    n_clf_xgb = 80 if smoke else 260
    n_clf_cat = 90 if smoke else 300
    n_reg_lgb = 110 if smoke else 450
    n_reg_xgb = 95 if smoke else 360
    n_reg_cat = 110 if smoke else 420
    lr_g = 0.08 if smoke else 0.055
    lr_c = 0.09 if smoke else 0.065

    # Categorical columns at the tail of feature matrix: fm, st, cl, state, type (last 5 cols!)
    cat_cols_tail = 5

    for b_idx, (h_lo, h_hi) in enumerate(HORIZON_BUCKETS):
        hs = np.arange(h_lo, h_hi + 1, dtype=np.int32)
        # Build (origin, h) pairs where t = c + h <= cutoff
        oc_list, oh_list = [], []
        for c_o in origins:
            valid_h = hs[c_o + hs <= cutoff]
            if len(valid_h):
                oc_list.append(np.full(len(valid_h), c_o, dtype=np.int32))
                oh_list.append(valid_h)
        c_pair = np.concatenate(oc_list)
        h_pair = np.concatenate(oh_list)

        # Cross with all 1,782 series, filter finite targets, subsample cleanly if > max_rows
        n_pairs = len(c_pair)
        s_all = np.tile(np.arange(n_s, dtype=np.int32), n_pairs)
        c_all = np.repeat(c_pair, n_s)
        h_all = np.repeat(h_pair, n_s)
        t_all = c_all + h_all
        y_all = Y_obs[s_all, t_all]
        valid = np.isfinite(y_all) & (~never_sold[s_all])

        s_v, c_v, h_v, y_v = s_all[valid], c_all[valid], h_all[valid], y_all[valid]
        if len(y_v) > max_rows:
            # Stratified-by-age importance subsample using annual_peak_weights!
            w_raw = annual_peak_weights(cutoff - (c_v + h_v)).astype(np.float64)
            prob = w_raw / w_raw.sum()
            take = rng.choice(len(y_v), size=max_rows, replace=False, p=prob)
            s_v, c_v, h_v, y_v = s_v[take], c_v[take], h_v[take], y_v[take]
            w_tr = np.ones(len(y_v), dtype=np.float32)
        else:
            w_tr = annual_peak_weights(cutoff - (c_v + h_v)).astype(np.float32)

        X_tr = _make_global_dir_features(
            panel, aux, st24, pr_excess_28, Y_obs, P_obs, Y_pos_obs, mu_pos_all, s_v, c_v, h_v
        )
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        z_pos = (y_v > 1e-4).astype(np.int32)

        pos_mask = z_pos == 1
        X_pos = X_tr[pos_mask]
        y_pos_tr = (y_v[pos_mask] - mu_pos_all[s_v[pos_mask]]).astype(np.float32)
        w_pos = w_tr[pos_mask]

        n_feat = X_tr.shape[1]
        cat_idx = list(range(n_feat - cat_cols_tail, n_feat))

        # Test/val features for this horizon bucket (all n_s x len(hs))
        s_te = np.tile(np.arange(n_s, dtype=np.int32), len(hs))
        c_te = np.full(len(s_te), cutoff, dtype=np.int32)
        h_te = np.repeat(hs, n_s)
        X_te = _make_global_dir_features(
            panel, aux, st24, pr_excess_28, Y_obs, P_obs, Y_pos_obs, mu_pos_all, s_te, c_te, h_te
        )
        X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
        mu_pos_te = mu_pos_all[s_te]
        ns_te = never_sold[s_te]

        seed = 2950 + 10 * b_idx
        clfs = {
            "lgbm_hur": lgb.LGBMClassifier(
                objective="binary", n_estimators=n_clf_lgb, learning_rate=lr_g,
                num_leaves=47, min_child_samples=60, max_bin=127,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                reg_alpha=1.0, reg_lambda=8.0, n_jobs=4, random_state=seed, verbose=-1,
            ),
            "xgb_hur": xgb.XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                n_estimators=n_clf_xgb, learning_rate=lr_g, max_depth=6, min_child_weight=40, max_bin=127,
                subsample=0.80, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=8.0,
                tree_method="hist", n_jobs=4, random_state=seed + 100, verbosity=0,
            ),
            "cat_hur": CatBoostClassifier(
                loss_function="Logloss", iterations=n_clf_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=10.0, random_strength=1.0, thread_count=4, random_seed=seed + 200, verbose=False,
            ),
        }
        regs = {
            "lgbm_hur": lgb.LGBMRegressor(
                objective="regression", n_estimators=n_reg_lgb, learning_rate=lr_g,
                num_leaves=63, min_child_samples=60, max_bin=127,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
                reg_alpha=1.0, reg_lambda=10.0, n_jobs=4, random_state=seed + 300, verbose=-1,
            ),
            "xgb_hur": xgb.XGBRegressor(
                objective="reg:squarederror", n_estimators=n_reg_xgb, learning_rate=lr_g,
                max_depth=7, min_child_weight=40, max_bin=127,
                subsample=0.80, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=10.0,
                tree_method="hist", n_jobs=4, random_state=seed + 400, verbosity=0,
            ),
            "cat_hur": CatBoostRegressor(
                loss_function="RMSE", iterations=n_reg_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=12.0, random_strength=1.0, thread_count=4, random_seed=seed + 500, verbose=False,
            ),
        }

        for k in keys:
            if k == "lgbm_hur":
                clfs[k].fit(X_tr, z_pos, sample_weight=w_tr, categorical_feature=cat_idx)
                regs[k].fit(X_pos, y_pos_tr, sample_weight=w_pos, categorical_feature=cat_idx)
            else:
                clfs[k].fit(X_tr, z_pos, sample_weight=w_tr)
                regs[k].fit(X_pos, y_pos_tr, sample_weight=w_pos)

            p_hat = np.clip(clfs[k].predict_proba(X_te)[:, 1], 0.0, 1.0)
            mu_hat = np.maximum(mu_pos_te + regs[k].predict(X_te), 0.0)
            y_hat = np.maximum(p_hat * mu_hat, 0.0)
            y_hat[ns_te] = 0.0
            preds[k][:, h_lo - 1 : h_hi] = y_hat.reshape(len(hs), n_s).T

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
            print(f"[P29_GLB_HUR] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            q_log = np.mean([preds[k][s_va, h_va] for k in keys], axis=0)
            print(f"[P29_GLB_HUR] {fold:10s} ({dt:5.1f}s) | test mean_log={q_log.mean():.4f}", flush=True)
    return out_dfs
