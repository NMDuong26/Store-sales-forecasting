"""Step 37 (Pillars 1 & 2): ETL-Cleaned Panel V2 Per-Family Recursive GBDT with 100% ZERO `st24`:
  - Pillar 1 (`P37_PF_Z_ETL_V2_NO_ST24`): Multi-Year (`d >= 485`) Z-Normalized `(y - mu_365) / sd_clean`
    -> Directly upgrades `#2` (`step8_pfh_xgb`, `c6=+0.1721`) & `#3` (`step24_pf_z_my_rec_xgb_h`, `c5=+0.1490`)
    with `ETL-Cleaned Panel V2`, Live Sierra/Costa Hierarchy, Cross-Store Future Promo Wave, `tx_cal`, and
    Pure Second-Order Huber / Soft-Huber (`xgb_h`, `cat_h`, `xgb_soft`) — ZERO `st24`!
  - Pillar 2 (`P37_PF_LOG365_ETL_V2_NO_ST24`): Recent 365-Day (`cutoff - 365 .. cutoff`) Exact Log-Space `y - mu_365`
    -> Directly upgrades `#1` in the entire 225-model vault (`step18_pf_log365_rec_xgb_h`, `c5=+0.1548, O5=47.3%`)
    with `ETL-Cleaned Panel V2`, Live Hierarchy, Cross-Store Future Promo Wave, `tx_cal`, and `xgb_h`/`cat_h`/`xgb_soft`!
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean
from .step3_direct_v5 import fit_tx_calendar_delta
from .step5_anchor_free_fullhist import compute_step5_aux
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy, update_family_hierarchy_day
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _precompute_cross_promo
from .step34_pf_dir4b_nost24 import _rolling_promo_means
from .step35_hyb_z_v3_nost24 import compute_clean_sd

KEYS_S37 = ("xgb_h", "cat_h", "xgb_soft")


def compute_clean_mu365(p_clean: SimpleNamespace, cutoff: int) -> np.ndarray:
    """Strictly causal 365-day clean trailing mean per series (excluding earthquake window)."""
    d0 = max(0, cutoff - 364)
    ds = np.arange(d0, cutoff + 1, dtype=np.int32)
    ds = ds[(ds < p_clean.eq_start) | (ds > p_clean.eq_end)]
    sub = p_clean.y[:, ds]
    with np.errstate(all="ignore"):
        mu = np.nanmean(sub, axis=1)
    bad = ~np.isfinite(mu)
    if bad.any():
        with np.errstate(all="ignore"):
            mu_all = np.nanmean(p_clean.y[bad, : cutoff + 1], axis=1)
        mu[bad] = np.where(np.isfinite(mu_all), mu_all, 0.0)
    return mu.astype(np.float32)


def _make_s37_nost24_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    tx_cal: np.ndarray,
    R_fam: np.ndarray,
    mu_f: np.ndarray,
    sd_f: np.ndarray,
    fam_r: np.ndarray,
    reg_r: np.ndarray,
    cl_r: np.ndarray,
    pr_mat: np.ndarray,
    pr_ma7: np.ndarray,
    pr_ma28: np.ndarray,
    fam_pr: np.ndarray,
    store_pr: np.ndarray,
    fam_s: np.ndarray,
    local_idx: np.ndarray,
    d: np.ndarray,
    f_i: int,
    end_h: int,
    z_mode: bool,
) -> np.ndarray:
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]
    reg = panel.is_sierra[k].astype(np.int32)
    mu = mu_f[local_idx]
    sd = sd_f[local_idx]

    lags14 = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32), 0)]
    lags15_28 = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.arange(15, 29, dtype=np.int32), 0)]
    wk_lags = R_fam[local_idx[:, None], np.maximum(d[:, None] - np.array([35, 42, 49, 56, 63], dtype=np.int32), 0)]
    y28 = np.hstack([lags14, lags15_28])

    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg28 = row_mean(y28, avg14)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], lags15_28[:, 6], lags15_28[:, 13], wk_lags[:, :4]])
    sw_m = row_mean(sw8, avg14)
    ew = (0.48 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw8), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw8)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    raw28 = (y28 * sd[:, None] + mu[:, None]) if z_mode else (y28 + mu[:, None])
    pos28 = (np.isfinite(raw28) & (raw28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    d7 = np.maximum(d[:, None] - np.arange(1, 8, dtype=np.int32)[None, :], 0)
    d_m1 = np.maximum(d - 1, 0)
    d_m7 = np.maximum(d - 7, 0)
    fam_l1 = fam_r[d_m1]; fam_l7 = fam_r[d_m7]; fam_a7 = row_mean(fam_r[d7], 0.0)
    reg_l1 = reg_r[reg, d_m1]; reg_l7 = reg_r[reg, d_m7]; reg_a7 = row_mean(reg_r[reg[:, None], d7], 0.0)
    cl_l1 = cl_r[cl, d_m1]; cl_a7 = row_mean(cl_r[cl[:, None], d7], 0.0)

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

    d_p1 = np.minimum(d + 1, end_h); d_p2 = np.minimum(d + 2, end_h); d_p3 = np.minimum(d + 3, end_h)
    pr0 = pr_mat[k, d]; p7 = pr_ma7[k, d]; p28 = pr_ma28[k, d]
    fp0 = fam_pr[f_i, d]; sp0 = store_pr[st, d]

    tx0 = tx_cal[st, d]; tx_m1 = tx_cal[st, d_m1]; tx_m7 = tx_cal[st, d_m7]

    doy = panel.doy_arr[d]; dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32); dte = panel.days_to_eom[d].astype(np.float32)
    dtp = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    return np.hstack([
        lags14, lags15_28[:, :7], wk_lags, y1, y2,
        np.column_stack([
            mu, sd, avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m,
            lags14[:, 0] - lags14[:, 7], lags14[:, 6] - lags14[:, 13],
            nz7, nz28, pm1, pm2, pm3, yoy_did, t_yr,
            fam_l1, fam_l7, fam_a7, reg_l1, reg_l7, reg_a7, cl_l1, cl_a7,
            lags14[:, 0] - fam_l1, avg7 - reg_a7,
            pr0, pr0 - pr_mat[k, d_m1], pr0 - pr_mat[k, d_p1], pr0 - pr_mat[k, d_p2],
            pr0 - pr_mat[k, d_p3], pr0 - pr_mat[k, d_m7], pr0 - p7, pr0 - p28, p7 - p28,
            pr0 - fp0, fp0, fp0 - fam_pr[f_i, d_m1], fp0 - fam_pr[f_i, d_p1], fp0 - fam_pr[f_i, d_m7],
            sp0, sp0 - store_pr[st, d_m7],
            aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            tx0, tx0 - tx_m1, tx0 - tx_m7,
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


def _train_predict_step37(
    panel: SimpleNamespace,
    fold: str,
    mode: str,
    aux: SimpleNamespace | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    assert mode in ("pf_z", "pf_log365")
    z_mode = (mode == "pf_z")
    t0 = time.time()
    tag = "P37_PFZ_NS24" if z_mode else "P37_L365_NS24"
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    p_clean = apply_etl_clean_v2(panel, cutoff)
    tx_cal = fit_tx_calendar_delta(p_clean, cutoff, smoke=False)
    end_h = cutoff + HORIZON
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)
    pr_ma7, pr_ma28 = _rolling_promo_means(pr_mat)
    mu_all = compute_clean_mu365(p_clean, cutoff)
    sd_all = compute_clean_sd(p_clean, cutoff)

    n_s = panel.n_series
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_S37}

    if z_mode:
        d_lo = 485 if cutoff >= 900 else 200
        h_delta = 1.80
        s_delta = 3.20
        seed_base = 3700
    else:
        d_lo = max(485, cutoff - 365 + 1)
        h_delta = 1.15
        s_delta = 2.20
        seed_base = 3750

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

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan
        R_base = ((Y_fam - mu_f[:, None]) / sd_f[:, None]).astype(np.float32) if z_mode else (Y_fam - mu_f[:, None]).astype(np.float32)
        R_base[:, cutoff + 1 :] = np.nan
        fam_r_b, reg_r_b, cl_r_b = compute_family_hierarchy(R_base, cl_f, sierra_f, cutoff)

        ds = np.arange(d_lo, cutoff + 1, 1, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
        l_g = np.tile(loc_all, len(ds))
        d_g = np.repeat(ds, n_f)
        rv = R_base[l_g, d_g]
        valid = np.isfinite(rv)

        if valid.sum() < 80 or float(np.std(rv[valid])) < 1e-6:
            fb = np.repeat(np.maximum(mu_f, 0.0)[:, None], HORIZON, axis=1)
            fb[ns_f] = 0.0
            for k in KEYS_S37:
                preds[k][s_idx] = fb
            continue

        l_tr, d_tr = l_g[valid], d_g[valid]
        y_tr = rv[valid].astype(np.float32)
        X_tr = _make_s37_nost24_features(
            p_clean, aux, tx_cal, R_base, mu_f, sd_f, fam_r_b, reg_r_b, cl_r_b,
            pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, l_tr, d_tr, f_i, end_h, z_mode
        )
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)

        age = (cutoff - d_tr).astype(np.float32)
        if z_mode:
            w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)
        else:
            w_tr = np.power(0.5, age / 220.0).astype(np.float32)
            w_tr *= np.where(np.abs(age - 355.0) <= 20.0, 1.15, 1.0).astype(np.float32)

        seed = seed_base + f_i
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=h_delta, n_estimators=250, learning_rate=0.044,
                max_depth=6, min_child_weight=25, max_bin=127,
                subsample=0.80, colsample_bytree=0.70,
                reg_alpha=0.8, reg_lambda=6.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "cat_h": CatBoostRegressor(
                loss_function=f"Huber:delta={h_delta}", iterations=340, learning_rate=0.055,
                depth=6, l2_leaf_reg=6.0, random_seed=seed, thread_count=4, verbose=0,
            ),
            "xgb_soft": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=s_delta, n_estimators=270, learning_rate=0.042,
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
                X_te = _make_s37_nost24_features(
                    p_clean, aux, tx_cal, R_cur, mu_f, sd_f, fam_r_c, reg_r_c, cl_r_c,
                    pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, loc_all, d_vec, f_i, end_h, z_mode
                )
                X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
                r_hat = mdl.predict(X_te).astype(np.float32)
                y_hat = np.maximum(mu_f + sd_f * r_hat, 0.0) if z_mode else np.maximum(mu_f + r_hat, 0.0)
                y_hat[ns_f] = 0.0
                R_cur[:, d_f] = ((y_hat - mu_f) / sd_f) if z_mode else (y_hat - mu_f)
                update_family_hierarchy_day(R_cur, cl_f, sierra_f, fam_r_c, reg_r_c, cl_r_c, d_f)
                preds[mk][s_idx, h] = y_hat.astype(np.float64)

    ser_fr = fr["series"].to_numpy(dtype=np.int32)
    h_fr = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    out = {}
    for k in KEYS_S37:
        plog = preds[k][ser_fr, h_fr]
        out[k] = pd.DataFrame({"id": fr.index.to_numpy(dtype=np.int64), "sales_pred": np.maximum(np.expm1(plog), 0.0)})

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            scs = {k: float(np.sqrt(np.mean((np.log1p(out[k]["sales_pred"].to_numpy()) - act) ** 2))) for k in KEYS_S37}
            tri = np.mean([np.log1p(out[k]["sales_pred"].to_numpy()) for k in KEYS_S37], axis=0)
            tri_sc = float(np.sqrt(np.mean((tri - act) ** 2)))
            bias = float(np.mean(tri - act))
            print(
                f"[{tag:13s}] {fold:10s} ({dt:5.1f}s) | "
                f"xgb_h={scs['xgb_h']:.5f} cat_h={scs['cat_h']:.5f} xgb_soft={scs['xgb_soft']:.5f} | "
                f"TRI={tri_sc:.5f} (bias={bias:+.4f})",
                flush=True,
            )
        else:
            ml = float(np.mean([np.log1p(out[k]["sales_pred"].to_numpy()).mean() for k in KEYS_S37]))
            print(f"[{tag:13s}] {fold:10s} ({dt:5.1f}s) | test mean_log={ml:.4f}", flush=True)
    return out


def train_predict_step37_pf_z_nost24(panel: SimpleNamespace, fold: str, aux: SimpleNamespace | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    return _train_predict_step37(panel, fold, mode="pf_z", aux=aux, verbose=verbose)


def train_predict_step37_pf_log365_nost24(panel: SimpleNamespace, fold: str, aux: SimpleNamespace | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    return _train_predict_step37(panel, fold, mode="pf_log365", aux=aux, verbose=verbose)
