"""Step 34 (Pillar 1): Per-Family 4-Block Direct Multi-Horizon on ETL-Cleaned Panel V2 (`P34_PF_DIR4B_ETL_NO_ST24`).

100% ZERO `st24`, ZERO recursive rollout drift!
  - 4 tight horizon blocks: `(1..2), (3..6), (7..11), (12..16)` trained per-family on `ETL-Cleaned Panel V2` (`d >= 485`).
  - Uses `tx_cal_delta` (ZERO `st24`!) + full known Cross-Store & Store-Total Future Promo Wave (`own, fam, store` at `t-1..t+3, t-7`).
  - Strictly causal origin lags `o = d - h`, same-DOW multi-week lags `d - 7k <= o`, cross-store family/Sierra-Costa/cluster means at `o`,
    and clean multi-year YoY (`357, 364, 365, 371, 728, 730`, `yoy_did`).
  - 2 superior engines: `xgb_h` (`Pseudo-Huber delta=1.50`) + `cat_h` (`Huber:delta=1.50`).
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
from .step9_hier_pf_hurdle_rec import compute_family_hierarchy
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _precompute_cross_promo

KEYS_DIR4B = ("xgb_h", "cat_h")
BLOCKS_4B = ((1, 2), (3, 6), (7, 11), (12, 16))


def _rolling_promo_means(pr_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized trailing 7d & 28d promo mean for all series & days (strictly causal <= d)."""
    n_s, n_t = pr_mat.shape
    cs = np.zeros((n_s, n_t + 1), dtype=np.float32)
    cs[:, 1:] = np.cumsum(pr_mat, axis=1)
    idx = np.arange(n_t, dtype=np.int32)
    lo7 = np.maximum(idx - 6, 0)
    lo28 = np.maximum(idx - 27, 0)
    ma7 = (cs[:, idx + 1] - cs[:, lo7]) / np.maximum(idx + 1 - lo7, 1).astype(np.float32)
    ma28 = (cs[:, idx + 1] - cs[:, lo28]) / np.maximum(idx + 1 - lo28, 1).astype(np.float32)
    return ma7.astype(np.float32), ma28.astype(np.float32)


def _make_dir4b_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    tx_cal: np.ndarray,
    R_fam: np.ndarray,
    mu_f: np.ndarray,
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
    h: np.ndarray,
    f_i: int,
    end_h: int,
) -> np.ndarray:
    """Strictly causal Direct features at target day `d` from origin `o = d - h` (ZERO `st24`!)."""
    k = fam_s[local_idx]
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]
    reg = panel.is_sierra[k].astype(np.int32)
    o = np.maximum(d - h, 0)

    # 1) Origin-anchored observed lags (o, o-1, ..., o-28)
    o_off = np.array([0, 1, 2, 3, 6, 7, 13, 14, 20, 21, 27, 28], dtype=np.int32)
    o_lags = R_fam[local_idx[:, None], np.maximum(o[:, None] - o_off[None, :], 0)]

    # Rolling 7/14/28 ending at origin o
    d7o = np.maximum(o[:, None] - np.arange(0, 7, dtype=np.int32)[None, :], 0)
    d14o = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    d28o = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    r7o = R_fam[local_idx[:, None], d7o]
    r14o = R_fam[local_idx[:, None], d14o]
    r28o = R_fam[local_idx[:, None], d28o]
    avg7 = row_mean(r7o, 0.0)
    avg14 = row_mean(r14o, avg7)
    avg28 = row_mean(r28o, avg14)

    raw28 = r28o + mu_f[local_idx, None]
    pos28 = (np.isfinite(raw28) & (raw28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    # 2) Exact same-DOW lags strictly <= o: first valid lag is 7 * ceil(h / 7)
    first_w = 7 * ((h + 6) // 7)
    sw_days = np.maximum(d[:, None] - first_w[:, None] - 7 * np.arange(6, dtype=np.int32)[None, :], 0)
    sw6 = R_fam[local_idx[:, None], sw_days]
    sw_m = row_mean(sw6, avg14)
    ew = (0.52 ** np.arange(6, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw6), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw6)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    # 3) Cross-store Sierra/Costa Regional Hierarchy at origin o
    o_m7 = np.maximum(o - 7, 0)
    fam_o = fam_r[o]
    fam_o7 = fam_r[o_m7]
    fam_a7 = row_mean(fam_r[d7o], 0.0)
    reg_o = reg_r[reg, o]
    reg_o7 = reg_r[reg, o_m7]
    reg_a7 = row_mean(reg_r[reg[:, None], d7o], 0.0)
    cl_o = cl_r[cl, o]
    cl_a7 = row_mean(cl_r[cl[:, None], d7o], 0.0)

    # 4) Month-aligned & YoY lags (strictly <= o)
    pm1 = R_fam[local_idx, np.minimum(panel.prev_month_days[1][d], o)]
    pm2 = R_fam[local_idx, np.minimum(panel.prev_month_days[2][d], o)]
    pm3 = R_fam[local_idx, np.minimum(panel.prev_month_days[3][d], o)]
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

    # 5) Full known Own + Cross-Store + Store-Total Future Promo Wave (NO st24!)
    d_m1 = np.maximum(d - 1, 0)
    d_m7 = np.maximum(d - 7, 0)
    d_p1 = np.minimum(d + 1, end_h)
    d_p2 = np.minimum(d + 2, end_h)
    d_p3 = np.minimum(d + 3, end_h)
    pr0 = pr_mat[k, d]
    p7 = pr_ma7[k, d]
    p28 = pr_ma28[k, d]
    fp0 = fam_pr[f_i, d]
    sp0 = store_pr[st, d]

    tx0 = tx_cal[st, d]
    tx_m1 = tx_cal[st, d_m1]
    tx_m7 = tx_cal[st, d_m7]

    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    dtp = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    return np.hstack([
        o_lags,
        sw6,
        y1,
        y2,
        np.column_stack([
            h.astype(np.float32), mu_f[local_idx], avg7, avg14, avg28, avg7 - avg28,
            sw_m, sw_ema, sw_ema - sw_m, sw6[:, 0] - sw6[:, 1],
            nz7, nz28, pm1, pm2, pm3, yoy_did, t_yr,
            fam_o, fam_o7, fam_a7, reg_o, reg_o7, reg_a7, cl_o, cl_a7,
            avg7 - reg_a7, o_lags[:, 0] - fam_o,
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


def train_predict_step34_pf_dir4b_nost24(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    p_clean = apply_etl_clean_v2(panel, cutoff)
    tx_cal = fit_tx_calendar_delta(p_clean, cutoff, smoke=smoke)
    end_h = cutoff + HORIZON
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)
    pr_ma7, pr_ma28 = _rolling_promo_means(pr_mat)

    # Clean static 2-year mean strictly <= cutoff (NO st24!)
    with np.errstate(all="ignore"):
        mu730 = np.nanmean(p_clean.y[:, max(0, cutoff - 729) : cutoff + 1], axis=1)
        muall = np.nanmean(p_clean.y[:, : cutoff + 1], axis=1)
    mu_s = np.where(np.isfinite(mu730), mu730, np.where(np.isfinite(muall), muall, 0.0)).astype(np.float32)

    n_s = panel.n_series
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_DIR4B}
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0

    d_lo = 485 if cutoff >= 900 else 200
    stride_d = 4 if smoke else 2
    n_xgb = 50 if smoke else 185
    n_cat = 55 if smoke else 230
    lr_g = 0.08 if smoke else 0.048
    lr_c = 0.09 if smoke else 0.056

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        loc_all = np.arange(n_f, dtype=np.int32)
        ns_f = never_sold[s_idx]
        cl_f = panel.cluster_codes[s_idx]
        sierra_f = panel.is_sierra[s_idx].astype(np.int32)
        mu_f = mu_s[s_idx]

        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan
        R_base = (Y_fam - mu_f[:, None]).astype(np.float32)
        R_base[:, cutoff + 1 :] = np.nan
        fam_r, reg_r, cl_r = compute_family_hierarchy(R_base, cl_f, sierra_f, cutoff)

        ds = np.arange(d_lo, cutoff + 1, stride_d, dtype=np.int32)
        ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]

        for b_i, (h_lo, h_hi) in enumerate(BLOCKS_4B):
            # Sample 2 horizons per block (endpoints) for fast rich training
            h_reps = [h_lo, h_hi] if h_hi > h_lo else [h_lo]
            l_list, d_list, h_list, r_list = [], [], [], []
            for h_val in h_reps:
                l_g = np.tile(loc_all, len(ds))
                d_g = np.repeat(ds, n_f)
                rv = R_base[l_g, d_g]
                ok = np.isfinite(rv)
                if ok.any():
                    l_list.append(l_g[ok])
                    d_list.append(d_g[ok])
                    h_list.append(np.full(int(ok.sum()), h_val, dtype=np.int32))
                    r_list.append(rv[ok].astype(np.float32))

            if not r_list:
                for hi in range(h_lo, h_hi + 1):
                    fb = np.where(ns_f, 0.0, np.maximum(mu_f, 0.0))
                    for k in KEYS_DIR4B:
                        preds[k][s_idx, hi - 1] = fb
                continue

            l_tr = np.concatenate(l_list)
            d_tr = np.concatenate(d_list)
            h_tr = np.concatenate(h_list)
            r_tr = np.concatenate(r_list)

            if len(r_tr) < 80 or float(np.std(r_tr)) < 1e-6:
                for hi in range(h_lo, h_hi + 1):
                    fb = np.where(ns_f, 0.0, np.maximum(mu_f, 0.0))
                    for k in KEYS_DIR4B:
                        preds[k][s_idx, hi - 1] = fb
                continue

            X_tr = _make_dir4b_features(
                p_clean, aux, tx_cal, R_base, mu_f, fam_r, reg_r, cl_r,
                pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, l_tr, d_tr, h_tr, f_i, end_h
            )
            X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
            w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

            # Build test features for all horizons in this block at once!
            hs_blk = np.arange(h_lo, h_hi + 1, dtype=np.int32)
            l_te = np.tile(loc_all, len(hs_blk))
            h_te = np.repeat(hs_blk, n_f)
            d_te = cutoff + h_te
            X_te = _make_dir4b_features(
                p_clean, aux, tx_cal, R_base, mu_f, fam_r, reg_r, cl_r,
                pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, s_idx, l_te, d_te, h_te, f_i, end_h
            )
            X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

            seed = 3400 + f_i * 10 + b_i
            models = {
                "xgb_h": xgb.XGBRegressor(
                    objective="reg:pseudohubererror", huber_slope=1.50, n_estimators=n_xgb, learning_rate=lr_g,
                    max_depth=6, min_child_weight=25, max_bin=127,
                    subsample=0.80, colsample_bytree=0.70,
                    reg_alpha=0.8, reg_lambda=7.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
                ),
                "cat_h": CatBoostRegressor(
                    loss_function="Huber:delta=1.50", iterations=n_cat, learning_rate=lr_c, depth=6,
                    l2_leaf_reg=9.0, random_strength=1.0, thread_count=4, random_seed=seed + 500, verbose=False,
                ),
            }
            for k, mdl in models.items():
                mdl.fit(X_tr, r_tr, sample_weight=w_tr)
                r_hat = mdl.predict(X_te).reshape(len(hs_blk), n_f)
                for idx_h, hv in enumerate(hs_blk):
                    yh = np.maximum(mu_f + r_hat[idx_h], 0.0)
                    yh[ns_f] = 0.0
                    preds[k][s_idx, hv - 1] = yh

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in KEYS_DIR4B}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in KEYS_DIR4B)
            ens = np.mean([preds[k][s_va, h_va] for k in KEYS_DIR4B], axis=0)
            print(f"[P34_PF_DIR4B] {fold:10s} ({dt:5.1f}s) | {sc_str} | ENS={np.sqrt(np.mean((ens-act)**2)):.5f} (bias={np.mean(act-ens):+.4f})", flush=True)
        else:
            ens = np.mean([preds[k][s_va, h_va] for k in KEYS_DIR4B], axis=0)
            print(f"[P34_PF_DIR4B] {fold:10s} ({dt:5.1f}s) | test mean_log={ens.mean():.4f}", flush=True)
    return out_dfs
