"""Step 35 (Pillar 2): Global Cross-Family 2-Block Direct Boosted Hybrid on Stage-1 Residuals (`P35_HYB_GLOBAL_Z_DIR_NO_ST24`).

Combines ALL 4 winning forces in ONE genuinely orthogonal architecture (ZERO recursive drift + ZERO leaf clipping + ZERO `st24`!):
  1. Continuous Per-Store-Trend Stage-1 Parametric Extrapolator `Y_s1` across all 33 families on `ETL-Cleaned Panel V2`.
  2. Global Cross-Family 2-Block Direct (`b1_h1_8`: h=1..8, `b2_h9_16`: h=9..16) pooling all 1,782 series in Z-Normalized
     residual space `Z = (Y - Y_s1) / sd_s` — ultra-low variance on `main/test` and 0% autoregressive error drift!
  3. Cross-Store Sierra/Costa Regional Hierarchy (`fam_z`, `reg_fam_z`), full known Cross-Store & Store-Total Future Promo Wave,
     and `tx_cal_delta` (100% ZERO `st24`!).
  4. 2 Superior Engines: `xgb_h` (`Pseudo-Huber delta=1.80`, `depth=8`, `n=320`) + `cat_h` (`Huber:delta=1.80`, `depth=7`, `n=400`).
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
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _precompute_cross_promo
from .step34_pf_dir4b_nost24 import _rolling_promo_means
from .step35_hyb_z_v3_nost24 import compute_clean_sd, fit_per_store_stage1

KEYS_GDIR = ("xgb_h", "cat_h")
BLOCKS_2B = ((1, 8, (1, 4, 8)), (9, 16, (9, 12, 16)))


def _make_global_z_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    tx_cal: np.ndarray,
    Z_all: np.ndarray,
    Y_s1_all: np.ndarray,
    sd_all: np.ndarray,
    fam_z: np.ndarray,
    reg_fam_z: np.ndarray,
    pr_mat: np.ndarray,
    pr_ma7: np.ndarray,
    pr_ma28: np.ndarray,
    fam_pr: np.ndarray,
    store_pr: np.ndarray,
    k: np.ndarray,
    d: np.ndarray,
    h: np.ndarray,
    end_h: int,
) -> np.ndarray:
    st = panel.store_codes[k]
    f_c = panel.family_codes[k]
    cl = panel.cluster_codes[k]
    rg = panel.is_sierra[k].astype(np.int32)
    fr_c = f_c * 2 + rg
    o = np.maximum(d - h, 0)

    o_off = np.array([0, 1, 2, 6, 7, 13, 14, 20, 21, 27, 28], dtype=np.int32)
    o_lags = Z_all[k[:, None], np.maximum(o[:, None] - o_off[None, :], 0)]

    d7o = np.maximum(o[:, None] - np.arange(0, 7, dtype=np.int32)[None, :], 0)
    d14o = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    d28o = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    r7o = Z_all[k[:, None], d7o]
    r14o = Z_all[k[:, None], d14o]
    r28o = Z_all[k[:, None], d28o]
    avg7 = row_mean(r7o, 0.0)
    avg14 = row_mean(r14o, avg7)
    avg28 = row_mean(r28o, avg14)

    raw28 = r28o * sd_all[k, None] + Y_s1_all[k[:, None], d28o]
    pos28 = (np.isfinite(raw28) & (raw28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    first_w = 7 * ((h + 6) // 7)
    sw_days = np.maximum(d[:, None] - first_w[:, None] - 7 * np.arange(6, dtype=np.int32)[None, :], 0)
    sw6 = Z_all[k[:, None], sw_days]
    sw_m = row_mean(sw6, avg14)
    ew = (0.52 ** np.arange(6, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw6), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw6)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_m)

    o_m7 = np.maximum(o - 7, 0)
    fz_o = fam_z[f_c, o]; fz_o7 = fam_z[f_c, o_m7]; fz_a7 = row_mean(fam_z[f_c[:, None], d7o], 0.0)
    rz_o = reg_fam_z[fr_c, o]; rz_o7 = reg_fam_z[fr_c, o_m7]; rz_a7 = row_mean(reg_fam_z[fr_c[:, None], d7o], 0.0)

    pm1 = Z_all[k, np.minimum(panel.prev_month_days[1][d], o)]
    pm2 = Z_all[k, np.minimum(panel.prev_month_days[2][d], o)]
    y1_off = np.array([357, 364, 365, 371], dtype=np.int32)
    y1 = np.where(d[:, None] >= 371, Z_all[k[:, None], np.maximum(d[:, None] - y1_off, 0)], np.nan)
    y2_728 = np.where(d >= 728, Z_all[k, np.maximum(d - 728, 0)], np.nan)

    d_m1 = np.maximum(d - 1, 0); d_m7 = np.maximum(d - 7, 0)
    d_p1 = np.minimum(d + 1, end_h); d_p2 = np.minimum(d + 2, end_h)
    pr0 = pr_mat[k, d]; p7 = pr_ma7[k, d]; p28 = pr_ma28[k, d]
    fp0 = fam_pr[f_c, d]; sp0 = store_pr[st, d]
    tx0 = tx_cal[st, d]; tx_m1 = tx_cal[st, d_m1]; tx_m7 = tx_cal[st, d_m7]

    doy = panel.doy_arr[d]; dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32); dte = panel.days_to_eom[d].astype(np.float32)
    dtp = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    t_yr = (d.astype(np.float32) - 1000.0) / 365.25

    return np.hstack([
        o_lags, sw6, y1,
        np.column_stack([
            h.astype(np.float32), Y_s1_all[k, d], sd_all[k],
            avg7, avg14, avg28, avg7 - avg28, sw_m, sw_ema, sw_ema - sw_m,
            nz7, nz28, pm1, pm2, y2_728, t_yr,
            fz_o, fz_o7, fz_a7, rz_o, rz_o7, rz_a7, avg7 - rz_a7,
            pr0, pr0 - pr_mat[k, d_m1], pr0 - pr_mat[k, d_p1], pr0 - pr_mat[k, d_p2],
            pr0 - pr_mat[k, d_m7], pr0 - p7, pr0 - p28, p7 - p28,
            pr0 - fp0, fp0, fp0 - fam_pr[f_c, d_m7], sp0, sp0 - store_pr[st, d_m7],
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
            sierra_aug, panel.is_sierra[k],
            f_c.astype(np.float32), st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)


def train_predict_step35_hyb_global_z_dir_nost24(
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
    sd_all = compute_clean_sd(p_clean, cutoff)

    n_s = panel.n_series
    d_lo = 485 if cutoff >= 900 else 200
    Y_s1_all = np.zeros((n_s, end_h + 1), dtype=np.float32)
    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        Y_fam = p_clean.y[s_idx, : end_h + 1].copy().astype(np.float32)
        Y_fam[:, cutoff + 1 :] = np.nan
        Y_s1_all[s_idx] = fit_per_store_stage1(p_clean, Y_fam, s_idx, cutoff, d_lo)

    Z_all = ((p_clean.y[:, : end_h + 1] - Y_s1_all) / sd_all[:, None]).astype(np.float32)
    Z_all[:, cutoff + 1 :] = np.nan

    # Precompute clean family & region-family Z daily means strictly <= cutoff
    fam_z = np.full((panel.n_families, end_h + 1), np.nan, dtype=np.float32)
    reg_fam_z = np.full((panel.n_families * 2, end_h + 1), np.nan, dtype=np.float32)
    sierra_i = panel.is_sierra.astype(np.int32)
    for f_i in range(panel.n_families):
        mf = panel.family_codes == f_i
        with np.errstate(all="ignore"):
            fam_z[f_i, : cutoff + 1] = np.nanmean(Z_all[mf, : cutoff + 1], axis=0)
            for rg in (0, 1):
                mfr = mf & (sierra_i == rg)
                if mfr.any():
                    reg_fam_z[f_i * 2 + rg, : cutoff + 1] = np.nanmean(Z_all[mfr, : cutoff + 1], axis=0)

    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    preds = {k: np.zeros((n_s, HORIZON), dtype=np.float64) for k in KEYS_GDIR}

    stride_d = 12 if smoke else 3
    n_xgb = 65 if smoke else 320
    n_cat = 75 if smoke else 400
    lr_g = 0.09 if smoke else 0.055
    lr_c = 0.10 if smoke else 0.065

    ds = np.arange(d_lo, cutoff + 1, stride_d, dtype=np.int32)
    ds = ds[(ds < panel.eq_start) | (ds > panel.eq_end)]
    s_all = np.arange(n_s, dtype=np.int32)

    for b_i, (h_lo, h_hi, h_reps) in enumerate(BLOCKS_2B):
        tb = time.time()
        k_list, d_list, h_list, z_list = [], [], [], []
        use_reps = (h_lo, h_hi) if smoke else h_reps
        for hv in use_reps:
            k_g = np.tile(s_all, len(ds))
            d_g = np.repeat(ds, n_s)
            zv = Z_all[k_g, d_g]
            ok = np.isfinite(zv) & (~never_sold[k_g])
            k_list.append(k_g[ok]); d_list.append(d_g[ok])
            h_list.append(np.full(int(ok.sum()), hv, dtype=np.int32))
            z_list.append(zv[ok].astype(np.float32))
        k_tr = np.concatenate(k_list); d_tr = np.concatenate(d_list)
        h_tr = np.concatenate(h_list); z_tr = np.concatenate(z_list)

        X_tr = _make_global_z_dir_features(
            p_clean, aux, tx_cal, Z_all, Y_s1_all, sd_all, fam_z, reg_fam_z,
            pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, k_tr, d_tr, h_tr, end_h
        )
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

        hs_blk = np.arange(h_lo, h_hi + 1, dtype=np.int32)
        k_te = np.tile(s_all, len(hs_blk))
        h_te = np.repeat(hs_blk, n_s)
        d_te = cutoff + h_te
        X_te = _make_global_z_dir_features(
            p_clean, aux, tx_cal, Z_all, Y_s1_all, sd_all, fam_z, reg_fam_z,
            pr_mat, pr_ma7, pr_ma28, fam_pr, store_pr, k_te, d_te, h_te, end_h
        )
        X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

        seed = 3550 + b_i * 100
        models = {
            "xgb_h": xgb.XGBRegressor(
                objective="reg:pseudohubererror", huber_slope=1.80, n_estimators=n_xgb, learning_rate=lr_g,
                max_depth=8, min_child_weight=50, max_bin=127,
                subsample=0.80, colsample_bytree=0.72,
                reg_alpha=1.0, reg_lambda=10.0, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0,
            ),
            "cat_h": CatBoostRegressor(
                loss_function="Huber:delta=1.80", iterations=n_cat, learning_rate=lr_c, depth=7,
                l2_leaf_reg=10.0, random_strength=1.0, thread_count=4, random_seed=seed + 50, verbose=False,
            ),
        }
        for k_m, mdl in models.items():
            mdl.fit(X_tr, z_tr, sample_weight=w_tr)
            z_hat = np.clip(mdl.predict(X_te), -5.0, 5.0).reshape(len(hs_blk), n_s)
            for idx_h, hv in enumerate(hs_blk):
                yh = np.maximum(Y_s1_all[:, cutoff + hv] + sd_all * z_hat[idx_h], 0.0)
                yh[never_sold] = 0.0
                preds[k_m][:, hv - 1] = yh
        if verbose:
            print(f"  [P35_GDIR_Z] {fold:10s} b{b_i+1}_h{h_lo}_{h_hi} | n_tr={len(z_tr):,} ({time.time()-tb:.1f}s)", flush=True)

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    ids = fr.index.to_numpy()
    out_dfs = {k: pd.DataFrame({"id": ids, "sales_pred": np.expm1(np.maximum(preds[k][s_va, h_va], 0.0))}) for k in KEYS_GDIR}

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc_str = " ".join(f"{k}={np.sqrt(np.mean((preds[k][s_va, h_va] - act)**2)):.5f}" for k in KEYS_GDIR)
            ens = np.mean([preds[k][s_va, h_va] for k in KEYS_GDIR], axis=0)
            print(f"==> [P35_GDIR_Z] {fold:10s} ({dt:5.1f}s) | {sc_str} | ENS={np.sqrt(np.mean((ens-act)**2)):.5f} (bias={np.mean(act-ens):+.4f})", flush=True)
        else:
            ens = np.mean([preds[k][s_va, h_va] for k in KEYS_GDIR], axis=0)
            print(f"==> [P35_GDIR_Z] {fold:10s} ({dt:5.1f}s) | test mean_log={ens.mean():.4f}", flush=True)
    return out_dfs
