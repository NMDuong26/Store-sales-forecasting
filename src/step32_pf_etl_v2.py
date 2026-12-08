"""Step 32 (Pillars 1 & 2): ETL-Cleaned Panel V2 Core Per-Family Champions:
  - Pillar 1 (`P32_PF_LOG_ETL_V2`): Unscaled Exact-log1p (`y - mu_730`)
  - Pillar 2 (`P32_PF_Z_ETL_V2`):   Z-Normalized (`(y - mu_730) / sd_s`)

Upgrades our #1 (`PF_LOG`) & #2 (`PF_Z`) core pillars (>50% of Grand Ensemble weight) with 4 proven gains:
  1. Surgical Causal `ETL-Cleaned Panel V2` (`129,353` family-wide ETL outage zeros + `185` repealed
     Sunday liquor-ban zeros masked strictly <= cutoff; clean `st24` stats & `peer_grid`!).
  2. Live Cross-Store Sierra/Costa Regional Hierarchy (`S9_HIER`: `fam_r, reg_r, cl_r` updated live at h=1..16!).
  3. Full Cross-Store & Store-Total Future Promo Wave (`fam_promo[t, t±1, t-7]`, `store_promo[t, t-7]`,
     `pr_z[t+1..t+3]` — 100% known for all 16 future test days!).
  4. 3 Superior Second-Order / Symmetric Engines (NO constant-Hessian `LGBM_H`!):
     - `xgb_h`:    Exact 2nd-order Pseudo-Huber (`delta=1.15` log / `1.80` z, `depth=6`, `n=260`)
     - `cat_h`:    Symmetric Oblivious Huber (`delta=1.15` log / `1.80` z, `depth=6`, `n=340`)
     - `xgb_soft`: Wide-delta Pseudo-Huber (`delta=2.20` log / `3.20` z, `depth=5`, `n=280`), bridging
                   Huber to exact Kaggle RMSLE (L2) now that ETL-Clean V2 removed the outage zeros!
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day
from .step23_pf_peer_dir4b import compute_store_total_daily, precompute_family_peer_grid
from .step24_pf_z_multiyear_rec import build_step24_z_state
from .step31_clean_panel_v2 import apply_etl_clean_v2

KEYS_S32 = ("xgb_h", "cat_h", "xgb_soft")


def _precompute_cross_promo(panel: SimpleNamespace, end_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute strictly known own, family-mean, and store-mean log1p(onpromotion) through `end_h`."""
    pr_mat = panel.promo[:, : end_h + 1].astype(np.float32)
    fam_pr = np.zeros((panel.n_families, end_h + 1), dtype=np.float32)
    for f_i in range(panel.n_families):
        fam_pr[f_i] = pr_mat[panel.family_codes == f_i].mean(axis=0)
    store_pr = np.zeros((len(panel.store_index), end_h + 1), dtype=np.float32)
    for s_i in range(len(panel.store_index)):
        store_pr[s_i] = pr_mat[panel.store_codes == s_i].mean(axis=0)
    return pr_mat, fam_pr, store_pr


def _make_s32_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st24: SimpleNamespace,
    R_fam: np.ndarray,
    fam_r: np.ndarray,
    reg_r: np.ndarray,
    cl_r: np.ndarray,
    pr_mat: np.ndarray,
    fam_pr: np.ndarray,
    store_pr: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
    f_i: int,
    z_mode: bool,
) -> np.ndarray:
    """Rich multi-year features in either Exact-log1p (`y - mu_s`) or Z-norm (`(y - mu_s) / sd_s`) space."""
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]
    reg = panel.is_sierra[k].astype(np.int32)
    mu = st24.mu_s[k]
    sd = st24.sd_s[k]
    end_h = st24.end_h

    lags14 = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)]
    lags15_28 = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)]
    wk_lags = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)]
    y28 = np.hstack([lags14, lags15_28])

    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg28 = row_mean(y28, avg14)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_28[:, 6], lags15_28[:, 13], wk_lags[:, :4]])
    sw_m = row_mean(sw8, avg14)
    ew_f = (0.48 ** np.arange(8, dtype=np.float32))[None, :]
    wm_f = np.where(np.isfinite(sw8), ew_f, 0.0)
    sw_ema = np.where(wm_f.sum(1) > 0, (wm_f * np.nan_to_num(sw8)).sum(1) / np.maximum(wm_f.sum(1), 1e-8), sw_m)

    raw28 = (y28 * sd[:, None] + mu[:, None]) if z_mode else (y28 + mu[:, None])
    pos28 = (np.isfinite(raw28) & (raw28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    # Live Cross-Store Sierra/Costa Regional Hierarchy (updated at every rollout step!)
    d7 = np.maximum(d[:, None] - np.arange(1, 8, dtype=np.int32)[None, :], 0)
    d_m1 = np.maximum(d - 1, 0)
    d_m7 = np.maximum(d - 7, 0)
    d_m14 = np.maximum(d - 14, 0)
    fam_l1 = fam_r[d_m1]
    fam_l7 = fam_r[d_m7]
    fam_a7 = row_mean(fam_r[d7], 0.0)
    reg_l1 = reg_r[reg, d_m1]
    reg_l7 = reg_r[reg, d_m7]
    reg_a7 = row_mean(reg_r[reg[:, None], d7], 0.0)
    cl_l1 = cl_r[cl, d_m1]
    cl_a7 = row_mean(cl_r[cl[:, None], d7], 0.0)

    # Month-aligned & YoY lags
    pm1 = R_fam[local_idx, np.minimum(panel.prev_month_days[1][d], d_m1)]
    pm2 = R_fam[local_idx, np.minimum(panel.prev_month_days[2][d], d_m1)]
    pm3 = R_fam[local_idx, np.minimum(panel.prev_month_days[3][d], d_m1)]

    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d[:, None] >= 371, R_fam[local_idx[:, None], np.maximum(d[:, None] - y1_off, 0)], np.nan)
    y2_off = np.array([728, 730], dtype=np.int32)
    y2 = np.where(d[:, None] >= 730, R_fam[local_idx[:, None], np.maximum(d[:, None] - y2_off, 0)], np.nan)
    y1_pre = np.where(
        d[:, None] >= 380,
        R_fam[local_idx[:, None], np.maximum(d[:, None] - 364 - np.arange(1, 15, dtype=np.int32), 0)],
        np.nan,
    )
    yoy_did = row_mean(y1[:, [0, 1, 3]], np.nan) - row_mean(y1_pre, np.nan)
    c1 = st24.cal_yr[1][d]
    y1_cal = np.where(c1 >= 0, R_fam[local_idx, np.maximum(c1, 0)], np.nan)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    # Own + Cross-Store + Store-Total Future Promo Wave (known for all 16 test days!)
    d_p1 = np.minimum(d + 1, end_h)
    d_p2 = np.minimum(d + 2, end_h)
    d_p3 = np.minimum(d + 3, end_h)
    pr_0 = st24.pr_z[k, d]
    pr_ma7 = st24.pr_ma7_c[k, d]
    pr_ma28 = st24.pr_ma28_c[k, d]
    pr_raw0 = pr_mat[k, d]
    fp_0 = fam_pr[f_i, d]
    fp_m1 = fam_pr[f_i, d_m1]
    fp_p1 = fam_pr[f_i, d_p1]
    fp_m7 = fam_pr[f_i, d_m7]
    sp_0 = store_pr[st, d]
    sp_m7 = store_pr[st, d_m7]

    d28_idx = np.maximum(d[:, None] - np.arange(1, 29, dtype=np.int32)[None, :], 0)
    tx_0 = st24.tx_z[st, d]
    tx_m1 = st24.tx_z[st, d_m1]
    tx_m7 = st24.tx_z[st, d_m7]
    tx_avg7 = row_mean(st24.tx_z[st[:, None], d7], 0.0)
    tx_avg28 = row_mean(st24.tx_z[st[:, None], d28_idx], tx_avg7)

    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    dtp = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)

    return np.hstack([
        lags14,
        lags15_28[:, :7],
        wk_lags,
        y1,
        y2,
        np.column_stack([
            avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m,
            lags14[:, 0] - lags14[:, 7], lags14[:, 6] - lags14[:, 13],
            nz7, nz28, pm1, pm2, pm3, yoy_did, y1_cal, t_yr,
            mu, sd, st24.mu365[k] - mu,
            fam_l1, fam_l7, fam_a7, reg_l1, reg_l7, reg_a7, cl_l1, cl_a7,
            lags14[:, 0] - fam_l1, avg7 - reg_a7,
            pr_0, pr_0 - st24.pr_z[k, d_m1], pr_0 - st24.pr_z[k, d_p1], pr_0 - st24.pr_z[k, d_p2],
            pr_0 - st24.pr_z[k, d_p3], pr_0 - st24.pr_z[k, d_m7], pr_0 - st24.pr_z[k, d_m14],
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28, pr_ma7 - pr_ma28,
            pr_raw0, pr_raw0 - fp_0, fp_0, fp_0 - fp_m1, fp_0 - fp_p1, fp_0 - fp_m7, sp_0, sp_0 - sp_m7,
            aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            tx_0, tx_0 - tx_m1, tx_0 - tx_m7, tx_0 - tx_avg7, tx_0 - tx_avg28, tx_avg7 - tx_avg28,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, (dow == 4).astype(np.float32), (dow == 5).astype(np.float32), (dow == 6).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d], dtp,
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d],
            sierra_aug, sierra_to_sep1,
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)


def _train_predict_s32_core(
    panel: SimpleNamespace,
    fold: str,
    z_mode: bool,
    aux: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    tag = "P32_PF_Z_ETL" if z_mode else "P32_PF_LOG_ETL"
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    p_clean = apply_etl_clean_v2(panel, cutoff)
    st24 = build_step24_z_state(p_clean, cutoff)
    st_tot = compute_store_total_daily(p_clean, cutoff)
    end_h = cutoff + HORIZON
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)

    n_s = panel.n_series
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_S32}

    d_lo = 485 if cutoff >= 900 else 200
    stride = 3 if smoke else 1
    n_xgb = 55 if smoke else 260
    n_cat = 60 if smoke else 340
    n_soft = 55 if smoke else 280
    lr_g = 0.08 if smoke else 0.044
    lr_c = 0.09 if smoke else 0.052

    delta_h = 1.80 if z_mode else 1.15
    delta_soft = 3.20 if z_mode else 2.20

    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        ns_f = never_sold[s_idx]
        cl_f = panel.cluster_codes[s_idx]
        sierra_f = panel.is_sierra[s_idx].astype(np.int32)
        mu_f = st24.mu_s[s_idx]
        sd_f = st24.sd_s[s_idx]

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan

        R_base = ((Y_fam - mu_f[:, None]) / sd_f[:, None]) if z_mode else (Y_fam - mu_f[:, None])
        R_base = R_base.astype(np.float32)
        R_base[:, cutoff + 1 :] = np.nan

        fam_r_b, reg_r_b, cl_r_b = compute_family_hierarchy(R_base, cl_f, sierra_f, cutoff)
        peer_grid = precompute_family_peer_grid(Y_fam[:, : cutoff + 1], mu_f, st_tot, panel.store_codes[s_idx], panel.type_codes[s_idx])

        ds = np.arange(d_lo, cutoff + 1, stride, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        rv = R_base[l_g, d_g]
        valid = np.isfinite(rv)

        if valid.sum() < 80 or float(np.std(rv[valid])) < 1e-6:
            fb = np.maximum(mu_f[:, None], 0.0)
            fb[ns_f] = 0.0
            for k in KEYS_S32:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        r_tr = rv[valid].astype(np.float32)
        Xb = _make_s32_features(
            p_clean, aux, st24, R_base, fam_r_b, reg_r_b, cl_r_b, pr_mat, fam_pr, store_pr, s_idx, l_tr, d_tr, f_i, z_mode
        )
        X_tr = np.hstack([Xb, peer_grid[l_tr, np.maximum(d_tr - HORIZON, 0)]]).astype(np.float32)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        seed = (3250 if z_mode else 3200) + f_i
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=delta_h, n_estimators=n_xgb, learning_rate=lr_g,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "cat_h": CatBoostRegressor(
                loss_function=f"Huber:delta={delta_h}", iterations=n_cat, learning_rate=lr_c, depth=6,
                l2_leaf_reg=8.0, random_strength=1.0, thread_count=4, random_seed=seed + 100, verbose=False,
            ),
            "xgb_soft": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=delta_soft, n_estimators=n_soft, learning_rate=lr_g,
                max_depth=5, min_child_weight=30, max_bin=127,
                subsample=0.80, colsample_bytree=0.65,
                reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=seed + 200, verbosity=0,
            ),
        }

        for k, mdl in models.items():
            mdl.fit(X_tr, r_tr, sample_weight=w_tr)
            R_sim = R_base.copy()
            fr_s, rr_s, cr_s = fam_r_b.copy(), reg_r_b.copy(), cl_r_b.copy()
            for hi, day_t in enumerate(fut_days):
                d_vec = np.full(n_f, day_t, dtype=np.int32)
                Xbh = _make_s32_features(
                    p_clean, aux, st24, R_sim, fr_s, rr_s, cr_s, pr_mat, fam_pr, store_pr, s_idx, loc_all, d_vec, f_i, z_mode
                )
                p_day = min(max(day_t - HORIZON, 0), cutoff)
                Xh = np.hstack([Xbh, peer_grid[loc_all, p_day]]).astype(np.float32)
                Xh = np.nan_to_num(Xh, nan=0.0, posinf=0.0, neginf=0.0)
                r_hat = mdl.predict(Xh)
                if z_mode:
                    y_hat = np.maximum(mu_f + sd_f * r_hat, 0.0)
                    r_next = (y_hat - mu_f) / sd_f
                else:
                    y_hat = np.maximum(mu_f + r_hat, 0.0)
                    r_next = y_hat - mu_f
                y_hat[ns_f] = 0.0
                if z_mode:
                    r_next[ns_f] = -mu_f[ns_f] / sd_f[ns_f]
                else:
                    r_next[ns_f] = -mu_f[ns_f]
                preds[k][s_idx, hi] = y_hat
                R_sim[:, day_t] = r_next.astype(np.float32)
                update_family_hierarchy_day(R_sim, cl_f, sierra_f, fr_s, rr_s, cr_s, day_t)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in KEYS_S32}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in KEYS_S32)
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_S32], axis=0)
            q_sc = float(np.sqrt(np.mean((tri - act) ** 2)))
            q_bs = float(np.mean(act - tri))
            print(f"[{tag:14s}] {fold:10s} ({dt:5.1f}s) | {sc_str} | TRI={q_sc:.5f} (bias={q_bs:+.4f})", flush=True)
        else:
            tri = np.mean([preds[k][s_va, h_va] for k in KEYS_S32], axis=0)
            print(f"[{tag:14s}] {fold:10s} ({dt:5.1f}s) | test mean_log={tri.mean():.4f}", flush=True)
    return out_dfs


def train_predict_step32_pf_log_etl_v2(
    panel: SimpleNamespace, fold: str, aux: SimpleNamespace | None = None, smoke: bool = False, verbose: bool = True
) -> dict[str, pd.DataFrame]:
    return _train_predict_s32_core(panel, fold, z_mode=False, aux=aux, smoke=smoke, verbose=verbose)


def train_predict_step32_pf_z_etl_v2(
    panel: SimpleNamespace, fold: str, aux: SimpleNamespace | None = None, smoke: bool = False, verbose: bool = True
) -> dict[str, pd.DataFrame]:
    return _train_predict_s32_core(panel, fold, z_mode=True, aux=aux, smoke=smoke, verbose=verbose)
