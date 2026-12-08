"""Step 40 (Grand Finale — Pillars 1 & 2): Exact Count-Space Poisson-Jensen & Tweedie Forecasting
(`ZERO st24`, `ETL-Cleaned Panel V2`, Equal-RMSLE Inverse-Scale Weighting `w / (1 + scale_s)`):

  - Pillar 1 (`P40_PF_POISSON_JENSEN`): Per-Family Recursive Count-Space Triple (`xgb_pois`, `cat_pois`, `lgbm_tw`)
      on raw sales `y >= 0` with multiplicative `base_margin = log(scale_s)` and exact inverse-scale
      RMSLE weighting `w_tr / (1.0 + scale_s)` so every series (from BOOKS=0.5 to GROCERY I=5000)
      receives equal RMSLE importance under multiplicative Poisson/Tweedie deviance!
      Maps predicted rate `lambda` on integer-count families via the exact Bayes-optimal RMSLE
      Poisson-Jensen expectation `E_{Y ~ Poisson(lambda)}[log(1 + Y)]`, directly fixing the universal
      3/3-fold `+0.0195` positive Jensen bias in `pred in [0.50, 0.80)`.
  - Pillar 2 (`P40_GZ_POISSON_DIR`): Global Pooled Direct-16 Count-Space Dual (`xgb_pois_dir`, `lgbm_tw_dir`)
      on ~2.08M pooled rows (`ZERO recursive drift`, `ZERO st24`, Cross-Store Future Promo Wave) with
      exact inverse-scale RMSLE weighting + Bayes-Jensen integer mapping!
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5
from .step3_direct_v5 import fit_tx_calendar_delta
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day
from .step11_clean_prelaunch_pfz import build_prelaunch_clean_z_state
from .step12_global_z_direct import make_global_dir_features
from .step12_global_z_rec import CAT_NAMES, _to_xgb_df
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _precompute_cross_promo
from .step34_pf_dir4b_nost24 import _rolling_promo_means
from .step35_hyb_z_v3_nost24 import compute_clean_sd
from .step37_pf_etl_v2_nost24 import _make_s37_nost24_features
from .step39_gz_dir_etl_v2 import _append_cross_promo_features

KEYS_S40_PF = ("xgb_pois", "cat_pois", "lgbm_tw")
KEYS_S40_GD = ("xgb_pois_dir", "lgbm_tw_dir")

# ---------------------------------------------------------------------------
# 1. EXACT ANALYTICAL BAYES-OPTIMAL POISSON-JENSEN EXPECTATION E[log(1 + Y)]
# ---------------------------------------------------------------------------

def _build_poisson_jensen_lut(lam_max: float = 30.0, n_pts: int = 6001) -> tuple[np.ndarray, np.ndarray]:
    lams = np.linspace(0.0, lam_max, n_pts, dtype=np.float64)
    ks = np.arange(0, 95, dtype=np.float64)
    log_fact = np.array([math.lgamma(k + 1.0) for k in ks], dtype=np.float64)
    log1p_k = np.log1p(ks)
    vals = np.zeros_like(lams)
    pos = lams > 0.0
    lp = lams[pos, None]
    log_p = -lp + ks[None, :] * np.log(lp) - log_fact[None, :]
    probs = np.exp(np.clip(log_p, -700.0, 0.0))
    vals[pos] = probs @ log1p_k
    return lams, vals


_PJ_GRID, _PJ_VALS = _build_poisson_jensen_lut()


def poisson_jensen_log1p(lam: np.ndarray) -> np.ndarray:
    """Exact Bayes-optimal RMSLE predictor E_{Y ~ Poisson(lam)}[log(1 + Y)]."""
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 0.0)
    out = np.empty_like(lam)
    small = lam <= 30.0
    if small.any():
        out[small] = np.interp(lam[small], _PJ_GRID, _PJ_VALS)
    if (~small).any():
        ls = lam[~small]
        out[~small] = np.log1p(ls) - ls / (2.0 * (1.0 + ls) ** 2)
    return np.maximum(out, 0.0)


def detect_integer_families(panel: SimpleNamespace, cutoff: int) -> np.ndarray:
    """Strictly causal detection of strictly integer-count families (<= cutoff)."""
    is_int = np.zeros(panel.n_families, dtype=bool)
    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0]
        vals = panel.sales_raw[s_idx, : cutoff + 1]
        pos = vals[np.isfinite(vals) & (vals > 0.0)]
        if len(pos) > 20:
            frac_int = float(np.mean(np.abs(pos - np.round(pos)) < 1e-4))
            is_int[f_i] = frac_int > 0.995
    return is_int


def _compute_clean_postlaunch_scale(p_clean: SimpleNamespace, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal post-launch clean log-mean `mu_s` and raw scale `scale_s` (ZERO mu_365 overshoot!)."""
    n_s = p_clean.n_series
    mu = np.zeros(n_s, dtype=np.float32)
    scale = np.ones(n_s, dtype=np.float32)
    for s in range(n_s):
        yh = p_clean.y[s, : cutoff + 1]
        pos = np.where(np.isfinite(yh) & (yh > 0.0))[0]
        if len(pos) == 0:
            mu[s] = 0.0
            scale[s] = 0.05
            continue
        fp = int(pos[0])
        sub = yh[fp : cutoff + 1]
        sub = sub[np.isfinite(sub)]
        if len(sub) == 0:
            mu[s] = 0.0
            scale[s] = 0.05
            continue
        m_log = float(np.mean(sub))
        mu[s] = m_log
        raw_sub = np.expm1(np.clip(sub, 0.0, 12.0))
        scale[s] = float(max(np.mean(raw_sub), 0.05))
    return mu, scale


# ---------------------------------------------------------------------------
# 2. PILLAR 1: PER-FAMILY RECURSIVE COUNT-SPACE POISSON-JENSEN / TWEEDIE TRIPLE
# ---------------------------------------------------------------------------

def train_predict_step40_pf_poisson(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    p_clean = apply_etl_clean_v2(panel, cutoff)
    tx_cal = fit_tx_calendar_delta(p_clean, cutoff, smoke=False)
    end_h = cutoff + HORIZON
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)
    pr_ma7, pr_ma28 = _rolling_promo_means(pr_mat)
    mu_all, scale_all = _compute_clean_postlaunch_scale(p_clean, cutoff)
    sd_all = compute_clean_sd(p_clean, cutoff)
    is_int_fam = detect_integer_families(panel, cutoff)

    n_s = panel.n_series
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_S40_PF}
    d_lo = 485 if cutoff >= 900 else 200
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        ns_f = never_sold[s_idx]
        cl_f = panel.cluster_codes[s_idx]
        sierra_f = panel.is_sierra[s_idx].astype(np.int32)
        mu_f = mu_all[s_idx]
        sd_f = sd_all[s_idx]
        sc_f = scale_all[s_idx]
        base_m_f = np.log(np.maximum(sc_f, 0.05)).astype(np.float32)
        use_jensen = bool(is_int_fam[f_i])

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan
        R_base = (Y_fam - mu_f[:, None]).astype(np.float32)
        R_base[:, cutoff + 1 :] = np.nan
        fam_r_b, reg_r_b, cl_r_b = compute_family_hierarchy(R_base, cl_f, sierra_f, cutoff)

        ds = np.arange(d_lo, cutoff + 1, 1, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        yv_log = Y_fam[l_g, d_g]
        valid = np.isfinite(yv_log)

        if valid.sum() < 80 or float(np.std(yv_log[valid])) < 1e-6:
            fb = np.repeat(np.maximum(mu_f, 0.0)[:, None], HORIZON, axis=1)
            fb[ns_f] = 0.0
            for k in KEYS_S40_PF:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        sc_tr = sc_f[l_tr]
        # Raw count target >= 0, softly clipped at 12*scale + 50 to guard extreme wholesale outliers
        y_raw_tr = np.minimum(np.expm1(np.clip(yv_log[valid], 0.0, 12.0)), 12.0 * sc_tr + 50.0).astype(np.float32)
        bm_tr = base_m_f[l_tr]
        # Exact Equal-RMSLE Inverse-Scale Weighting!
        w_tr = (annual_peak_weights(cutoff - d_tr) / (1.0 + sc_tr)).astype(np.float32)
        w_tr = (w_tr / np.maximum(np.mean(w_tr), 1e-8)).astype(np.float32)

        X_tr = _make_s37_nost24_features(
            p_clean, aux, tx_cal, R_base, mu_f, sd_f, fam_r_b, reg_r_b, cl_r_b,
            pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, l_tr, d_tr, f_i, end_h, z_mode=False
        )
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)

        seed = 4000 + f_i

        # Fit 3 diverse multiplicative count-space engines
        fitted = {}

        m_xp = xgb.XGBRegressor(
            objective="count:poisson", max_delta_step=0.7, n_estimators=250, learning_rate=0.044,
            max_depth=6, min_child_weight=20, max_bin=127,
            subsample=0.80, colsample_bytree=0.70, reg_alpha=0.8, reg_lambda=6.0,
            tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
        )
        m_xp.fit(X_tr, y_raw_tr, sample_weight=w_tr, base_margin=bm_tr)
        fitted["xgb_pois"] = m_xp

        pool_tr = Pool(X_tr, label=y_raw_tr, weight=w_tr, baseline=bm_tr)
        m_cp = CatBoostRegressor(
            loss_function="Poisson", iterations=340, learning_rate=0.055,
            depth=6, l2_leaf_reg=6.0, random_seed=seed, thread_count=4, verbose=0,
            allow_writing_files=False,
        )
        m_cp.fit(pool_tr)
        fitted["cat_pois"] = m_cp

        m_lt = lgb.LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.25, n_estimators=280, learning_rate=0.044,
            num_leaves=47, min_child_samples=30, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=0.8, reg_lambda=6.0, random_state=seed, n_jobs=4, verbosity=-1,
        )
        m_lt.fit(X_tr, y_raw_tr, sample_weight=w_tr, init_score=bm_tr)
        fitted["lgbm_tw"] = m_lt

        for mk, mdl in fitted.items():
            R_cur = R_base.copy()
            fam_r_c = fam_r_b.copy()
            reg_r_c = reg_r_b.copy()
            cl_r_c = cl_r_b.copy()

            for h, d_f in enumerate(fut_days):
                d_vec = np.full(n_f, d_f, dtype=np.int32)
                X_te = _make_s37_nost24_features(
                    p_clean, aux, tx_cal, R_cur, mu_f, sd_f, fam_r_c, reg_r_c, cl_r_c,
                    pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, loc_all, d_vec, f_i, end_h, z_mode=False
                )
                X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
                if mk == "xgb_pois":
                    lam_hat = mdl.predict(X_te, base_margin=base_m_f)
                elif mk == "cat_pois":
                    lam_hat = mdl.predict(Pool(X_te, baseline=base_m_f))
                else:
                    # LGBM tweedie raw_score + init_score -> exp()
                    raw_eta = mdl.predict(X_te, raw_score=True) + base_m_f
                    lam_hat = np.exp(np.clip(raw_eta, -12.0, 12.0))
                lam_hat = np.clip(np.nan_to_num(lam_hat, nan=0.0, posinf=1e5, neginf=0.0), 0.0, 1e5)
                # Exact Bayes-Optimal Poisson-Jensen mapping for integer-count families!
                y_hat = poisson_jensen_log1p(lam_hat) if use_jensen else np.log1p(lam_hat)
                y_hat[ns_f] = 0.0
                R_cur[:, d_f] = (y_hat - mu_f).astype(np.float32)
                update_family_hierarchy_day(R_cur, cl_f, sierra_f, fam_r_c, reg_r_c, cl_r_c, d_f)
                preds[mk][s_idx, h] = y_hat

    ser_fr = fr["series"].to_numpy(dtype=np.int32)
    h_fr = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    out = {}
    for k in KEYS_S40_PF:
        plog = preds[k][ser_fr, h_fr]
        out[k] = pd.DataFrame({"id": fr.index.to_numpy(dtype=np.int64), "sales_pred": np.maximum(np.expm1(plog), 0.0)})

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            scs = {k: float(np.sqrt(np.mean((np.log1p(out[k]["sales_pred"].to_numpy()) - act) ** 2))) for k in KEYS_S40_PF}
            tri = np.mean([np.log1p(out[k]["sales_pred"].to_numpy()) for k in KEYS_S40_PF], axis=0)
            print(
                f"[P40_PF_POIS ] {fold:10s} ({dt:5.1f}s) | "
                f"xgb_p={scs['xgb_pois']:.5f} cat_p={scs['cat_pois']:.5f} lgb_tw={scs['lgbm_tw']:.5f} | "
                f"TRI={np.sqrt(np.mean((tri - act) ** 2)):.5f} (bias={np.mean(tri - act):+.4f})",
                flush=True,
            )
        else:
            ml = float(np.mean([np.log1p(out[k]["sales_pred"].to_numpy()).mean() for k in KEYS_S40_PF]))
            print(f"[P40_PF_POIS ] {fold:10s} ({dt:5.1f}s) | test mean_log={ml:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. PILLAR 2: GLOBAL POOLED DIRECT-16 COUNT-SPACE POISSON / TWEEDIE DUAL
# ---------------------------------------------------------------------------

def train_predict_step40_gz_poisson_dir(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)

    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    is_int_fam = detect_integer_families(panel, cutoff)
    is_int_va = is_int_fam[panel.family_codes[s_va]]

    p_clean = apply_etl_clean_v2(panel, cutoff)
    st_z = build_prelaunch_clean_z_state(p_clean, cutoff, smoke=False)
    Z_base = st_z.Z_full.copy()
    Z_base[:, cutoff + 1 :] = np.nan

    _, scale_all = _compute_clean_postlaunch_scale(p_clean, cutoff)
    base_m_all = np.log(np.maximum(scale_all, 0.05)).astype(np.float32)

    end_h = st_z.end_h
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)

    base_o = list(range(cutoff - 16, max(60, cutoff - 420), -11)) + list(range(cutoff - 431, 60, -26))
    recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= 60]
    anniv_o = [o for o in range(cutoff - 350, max(60, cutoff - 390), -8)]
    orig_arr = np.array(sorted(set(base_o + recent_o + anniv_o)), dtype=np.int32)

    h_arr = np.arange(1, HORIZON + 1, dtype=np.int32)
    o_p = np.repeat(orig_arr, HORIZON)
    h_p = np.tile(h_arr, len(orig_arr))
    t_p = o_p + h_p
    ok = (t_p <= cutoff) & ((t_p < panel.eq_start) | (t_p > panel.eq_end))
    o_p, h_p, t_p = o_p[ok], h_p[ok], t_p[ok]

    s_grid = np.repeat(np.arange(panel.n_series, dtype=np.int32), len(o_p))
    o_grid = np.tile(o_p, panel.n_series)
    h_grid = np.tile(h_p, panel.n_series)
    t_grid = np.tile(t_p, panel.n_series)
    y_log_grid = p_clean.y[s_grid, t_grid]
    valid = np.isfinite(y_log_grid) & (t_grid >= st_z.first_pos[s_grid])

    s_tr, o_tr, h_tr, t_tr = s_grid[valid], o_grid[valid], h_grid[valid], t_grid[valid]
    sc_tr = scale_all[s_tr]
    y_raw_tr = np.minimum(np.expm1(np.clip(y_log_grid[valid], 0.0, 12.0)), 12.0 * sc_tr + 50.0).astype(np.float32)
    bm_tr = base_m_all[s_tr]
    bm_va = base_m_all[s_va]
    w_tr = (annual_peak_weights(cutoff - t_tr) / (1.0 + sc_tr)).astype(np.float32)
    w_tr = (w_tr / np.maximum(np.mean(w_tr), 1e-8)).astype(np.float32)

    X_num_b, X_cat = make_global_dir_features(p_clean, aux, st_z, Z_base, s_tr, o_tr, h_tr)
    X_num = _append_cross_promo_features(X_num_b, p_clean, pr_mat, fam_pr, store_pr, s_tr, t_tr, end_h)
    del X_num_b

    Xn_va_b, Xc_va = make_global_dir_features(p_clean, aux, st_z, Z_base, s_va, np.full(len(s_va), cutoff, dtype=np.int32), ld_va)
    Xn_va = _append_cross_promo_features(Xn_va_b, p_clean, pr_mat, fam_pr, store_pr, s_va, d_va, end_h)
    del Xn_va_b

    n_num = X_num.shape[1]
    cat_bounds = [
        int(panel.family_codes.max()) + 1,
        len(panel.store_index),
        int(panel.cluster_codes.max()) + 1,
        int(panel.state_codes.max()) + 1,
        int(panel.type_codes.max()) + 1,
    ]
    if verbose:
        print(f"  [P40_GD_POIS] {fold:8s} | X_tr=({len(y_raw_tr):,d}, {n_num}+5cat) ({time.time()-t0:.1f}s)", flush=True)

    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    def _finish(k: str, lam_hat: np.ndarray) -> pd.DataFrame:
        lam_hat = np.clip(np.nan_to_num(lam_hat, nan=0.0, posinf=1e5, neginf=0.0), 0.0, 1e5)
        p_log = np.where(is_int_va, poisson_jensen_log1p(lam_hat), np.log1p(lam_hat))
        p_log[never_sold[s_va]] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step40_{k}_{fold}"
        return pd.DataFrame({"id": ids, "sales_pred": np.maximum(np.expm1(p_log), 0.0)})

    # 1. XGBoost Global Direct-16 Poisson
    df_x = _to_xgb_df(X_num, X_cat, cat_bounds)
    df_va = _to_xgb_df(Xn_va, Xc_va, cat_bounds)
    m_xp = xgb.XGBRegressor(
        objective="count:poisson", max_delta_step=0.7, tree_method="hist",
        enable_categorical=True, max_cat_to_onehot=4, max_bin=128,
        n_estimators=420, learning_rate=0.050, max_depth=7, min_child_weight=50,
        subsample=0.80, colsample_bytree=0.72, reg_alpha=1.0, reg_lambda=8.0,
        random_state=40101, n_jobs=4, verbosity=0,
    )
    m_xp.fit(df_x, y_raw_tr, sample_weight=w_tr, base_margin=bm_tr)
    out_dfs["xgb_pois_dir"] = _finish("xgb_pois_dir", m_xp.predict(df_va, base_margin=bm_va))
    del m_xp, df_x, df_va

    # 2. LightGBM Global Direct-16 Tweedie (p=1.25)
    X_lgb = np.hstack([X_num, X_cat.astype(np.float32)])
    X_lgb_va = np.hstack([Xn_va, Xc_va.astype(np.float32)])
    cat_cols = list(range(n_num, n_num + len(CAT_NAMES)))
    m_lt = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.25,
        n_estimators=600, learning_rate=0.048, num_leaves=127,
        min_child_samples=80, max_bin=127, subsample=0.80, subsample_freq=1,
        colsample_bytree=0.72, reg_alpha=1.0, reg_lambda=8.0,
        random_state=40102, n_jobs=4, verbosity=-1,
    )
    m_lt.fit(X_lgb, y_raw_tr, sample_weight=w_tr, init_score=bm_tr, categorical_feature=cat_cols)
    raw_eta = m_lt.predict(X_lgb_va, raw_score=True) + bm_va
    out_dfs["lgbm_tw_dir"] = _finish("lgbm_tw_dir", np.exp(np.clip(raw_eta, -12.0, 12.0)))
    del m_lt, X_lgb, X_lgb_va

    if verbose:
        dt = time.time() - t0
        if act is not None:
            scs = {k: float(np.sqrt(np.mean((np.log1p(out_dfs[k]["sales_pred"].to_numpy()) - act) ** 2))) for k in KEYS_S40_GD}
            duo = 0.50 * np.log1p(out_dfs["xgb_pois_dir"]["sales_pred"].to_numpy()) + 0.50 * np.log1p(out_dfs["lgbm_tw_dir"]["sales_pred"].to_numpy())
            print(
                f"[P40_GD_POIS ] {fold:10s} ({dt:5.1f}s) | "
                f"xgb_p={scs['xgb_pois_dir']:.5f} lgb_tw={scs['lgbm_tw_dir']:.5f} | "
                f"DUO={np.sqrt(np.mean((duo - act) ** 2)):.5f} (bias={np.mean(duo - act):+.4f})",
                flush=True,
            )
        else:
            ml = float(np.mean([np.log1p(out_dfs[k]["sales_pred"].to_numpy()).mean() for k in KEYS_S40_GD]))
            print(f"[P40_GD_POIS ] {fold:10s} ({dt:5.1f}s) | test mean_log={ml:.4f}", flush=True)
    return out_dfs
