"""Step 23 (Pillar 1): Per-Family Joint-16 Vector-Valued Multi-Output Direct (`P23M`).

A genuinely new paradigm never built in Steps 0-22:
  1. `cat_mrmse`: Per-Family `CatBoostRegressor(loss_function="MultiRMSE")` jointly predicting
     all 16 future days `[y(o+1), ..., y(o+16)] - base_wk_clean(o+h)` simultaneously in
     vector-valued oblivious trees (16x target signal per split, ZERO recursive rollout drift!).
  2. `ridge16`: Per-Family Multi-Output Exact-`log1p` `Ridge(alpha=400.0)` (non-tree smooth
     linear 16-D partner, 100% Per-Family, ZERO Z-norm `1/sd_s`!).

Key mathematical insight:
  - Target `Y[:, h]` is centered by each horizon's OWN strictly-causal Puente-clean same-weekday
    baseline `base_16[:, h]` (strictly `<= origin o`) so all 16 targets are 100% day-of-week
    invariant regardless of `dow(o)`!
  - Strictly causal Static Cutoff Cross-Store Same-Family Peer features (`loo_fam_a7/28/90`,
    `loo_type_fam_a7/28`, `own28 - peer28`, `store_tot_mom`) — ZERO recursive feedback loop!
  - 100% Pure Per-Family, Post-Promo (`o >= max(485, cutoff - 680)`), Exact-`log1p`, Exact-L2,
    ZERO cross-family promo halo, ZERO pre-launch mask!
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean, row_median
from .step5_anchor_free_fullhist import compute_step5_aux
from .step20_recent_pf_log180_rec import _compute_mu180
from .step22_clean_txhat_v2 import build_puente_clean_state_v2


def compute_store_total_daily(panel: SimpleNamespace, cutoff: int) -> np.ndarray:
    """Strictly causal store-wide daily mean log1p sales up to cutoff (n_stores, cutoff + 1)."""
    n_st = len(panel.store_index)
    Y_obs = panel.y[:, : cutoff + 1]
    st_tot = np.full((n_st, cutoff + 1), np.nan, dtype=np.float32)
    for s_i in range(n_st):
        m = panel.store_codes == s_i
        with np.errstate(all="ignore"):
            st_tot[s_i] = np.nanmean(Y_obs[m], axis=0).astype(np.float32)
    return st_tot


def _build_family_peer_cache(
    Y_obs: np.ndarray,
    mu_fam: np.ndarray,
    tp_f: np.ndarray,
) -> SimpleNamespace:
    """Precompute strictly causal centered leave-one-store-out peer sums for one family."""
    Yc = (Y_obs - mu_fam[:, None]).astype(np.float32)
    s_sum = np.nansum(Yc, axis=0).astype(np.float32)
    s_cnt = np.isfinite(Yc).sum(axis=0).astype(np.float32)

    n_tp = int(tp_f.max()) + 1
    tp_sum = np.zeros((n_tp, Yc.shape[1]), dtype=np.float32)
    tp_cnt = np.zeros((n_tp, Yc.shape[1]), dtype=np.float32)
    for ti in np.unique(tp_f):
        m = tp_f == ti
        tp_sum[ti] = np.nansum(Yc[m], axis=0).astype(np.float32)
        tp_cnt[ti] = np.isfinite(Yc[m]).sum(axis=0).astype(np.float32)

    return SimpleNamespace(Yc=Yc, s_sum=s_sum, s_cnt=s_cnt, tp_sum=tp_sum, tp_cnt=tp_cnt)


def compute_static_peer_features(
    Y_obs: np.ndarray,
    pcache: SimpleNamespace,
    st_tot: np.ndarray,
    st_f: np.ndarray,
    tp_f: np.ndarray,
    loc_v: np.ndarray,
    o_v: np.ndarray,
) -> np.ndarray:
    """10 strictly-causal origin-snapshot Cross-Store Same-Family Peer + Intermittency/Jensen features."""
    Yc = pcache.Yc
    dw7 = np.maximum(o_v[:, None] - np.arange(0, 7, dtype=np.int32)[None, :], 0)
    dw28 = np.maximum(o_v[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    dw90 = np.maximum(o_v[:, None] - np.arange(0, 90, dtype=np.int32)[None, :], 0)

    def _loo_fam(dd: np.ndarray) -> np.ndarray:
        vals = Yc[loc_v[:, None], dd]
        sv = np.nan_to_num(vals, nan=0.0)
        so = np.isfinite(vals).astype(np.float32)
        return ((pcache.s_sum[dd] - sv) / np.maximum(pcache.s_cnt[dd] - so, 1.0)).mean(axis=1)

    pa7 = _loo_fam(dw7)
    pa28 = _loo_fam(dw28)
    pa90 = _loo_fam(dw90)

    tv = tp_f[loc_v]

    def _loo_type(dd: np.ndarray) -> np.ndarray:
        vals = Yc[loc_v[:, None], dd]
        sv = np.nan_to_num(vals, nan=0.0)
        so = np.isfinite(vals).astype(np.float32)
        return ((pcache.tp_sum[tv[:, None], dd] - sv) / np.maximum(pcache.tp_cnt[tv[:, None], dd] - so, 1.0)).mean(axis=1)

    tpa7 = _loo_type(dw7)
    tpa28 = _loo_type(dw28)

    own28 = row_mean(Yc[loc_v[:, None], dw28], 0.0)

    stv = st_f[loc_v]
    st7 = row_mean(st_tot[stv[:, None], dw7], 0.0)
    st28 = row_mean(st_tot[stv[:, None], dw28], st7)
    st_mom = st7 - st28

    y_o28 = Y_obs[loc_v[:, None], dw28]
    zr28 = np.mean(np.isfinite(y_o28) & (y_o28 <= 1e-4), axis=1).astype(np.float32)
    mean_log28 = row_mean(y_o28, 0.0)
    mean_raw28 = row_mean(np.where(np.isfinite(y_o28), np.expm1(np.clip(y_o28, 0.0, 13.0)), np.nan), 0.0)
    jensen28 = (np.log1p(np.maximum(mean_raw28, 0.0)) - mean_log28).astype(np.float32)

    return np.column_stack([
        pa7, pa28, pa90, pa7 - pa28,
        tpa7, tpa28, own28 - pa28,
        st_mom, zr28, jensen28,
    ]).astype(np.float32)


def _make_multi16_features(
    panel: SimpleNamespace,
    st_v2: SimpleNamespace,
    mu180: np.ndarray,
    Y_obs: np.ndarray,
    pcache: SimpleNamespace,
    st_tot: np.ndarray,
    s_idx: np.ndarray,
    origs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized DOW-invariant 16-horizon feature matrix & clean per-horizon baseline `base_16`."""
    n_f = len(s_idx)
    n_o = len(origs)
    s_vec = np.repeat(s_idx, n_o)
    loc_vec = np.repeat(np.arange(n_f, dtype=np.int32), n_o)
    o_vec = np.tile(origs, n_f)

    st = panel.store_codes[s_vec]
    cl = panel.cluster_codes[s_vec]
    tp = panel.type_codes[s_vec]
    st_f = panel.store_codes[s_idx]
    tp_f = panel.type_codes[s_idx]

    anc = mu180[s_vec].astype(np.float32)
    mu365_diff = (st_v2.mu365[s_vec] - anc).astype(np.float32)

    # 1. Origin snapshot lags (last 7d, 14d, 28d, 90d) + Puente-clean rolling means
    d28 = np.maximum(o_vec[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    d90 = np.maximum(o_vec[:, None] - np.arange(0, 90, dtype=np.int32)[None, :], 0)
    y28 = Y_obs[loc_vec[:, None], d28]
    y90 = Y_obs[loc_vec[:, None], d90]

    anom28 = st_v2.anom_st_day[st[:, None], d28]
    y28_c = np.where(anom28, np.nan, y28)

    a7_c = row_mean(y28_c[:, :7], row_mean(y28[:, :7], anc))
    a14_c = row_mean(y28_c[:, :14], a7_c)
    a28_c = row_mean(y28_c, a14_c)
    a90 = row_mean(y90, a28_c)
    med28_c = row_median(y28_c, a28_c)
    std28 = np.sqrt(row_mean((y28 - row_mean(y28, anc)[:, None]) ** 2, 0.0))

    pos28 = (np.isfinite(y28) & (y28 > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)

    # 2. Exact Puente-clean same-weekday baseline for EACH future horizon h=1..16 (strictly <= o!)
    # This makes the 16-D target `Y[:, h] - base_16[:, h]` 100% DOW-invariant!
    wk_base7 = np.zeros((len(s_vec), 7), dtype=np.float32)
    for r in range(1, 8):
        sw_d = np.column_stack([np.maximum(o_vec + r - 7 * (j + 1), 0) for j in range(6)])
        sw_v = Y_obs[loc_vec[:, None], sw_d]
        sw_a = st_v2.anom_st_day[st[:, None], sw_d]
        sw_c = np.where(sw_a, np.nan, sw_v)
        ew = (0.62 ** np.arange(6, dtype=np.float32))[None, :]
        wm = np.where(np.isfinite(sw_c), ew, 0.0)
        ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_c)).sum(1) / np.maximum(wm.sum(1), 1e-8), a28_c)
        # Mild shrinkage toward a28_c for stability on noisy low-count families
        wk_base7[:, r - 1] = (0.75 * ema + 0.25 * a28_c).astype(np.float32)

    # Tile 7-day weekday baseline across h=1..16 (indices 0..15 -> mod 7)
    base_16 = wk_base7[:, np.arange(HORIZON) % 7].astype(np.float32)

    # 3. Static Cutoff Peer + Intermittency/Jensen (10 features!)
    peer_feats = compute_static_peer_features(Y_obs, pcache, st_tot, st_f, tp_f, loc_vec, o_vec)

    # 4. Compact Known Future 16-Day Covariates (aligned h=1..16, strictly own-series promo!)
    fd = np.minimum(o_vec[:, None] + np.arange(1, HORIZON + 1, dtype=np.int32)[None, :], st_v2.end_h)
    pr_f = np.log1p(np.maximum(panel.promo[s_vec[:, None], fd], 0.0)).astype(np.float32)
    pr_avg28 = np.log1p(np.maximum(row_mean(panel.promo[s_vec[:, None], d28], 0.0), 0.0)).astype(np.float32)
    pr_delta = (pr_f - pr_avg28[:, None]).astype(np.float32)

    tx_f = np.clip(st_v2.tx_z[st[:, None], fd], -3.0, 3.0).astype(np.float32)

    # Combined YoY residual (average of d-364 and exact cal_yr[1], centered by base_16!)
    d_y364 = np.maximum(fd - 364, 0)
    y364 = np.where(fd >= 375, Y_obs[loc_vec[:, None], d_y364] - base_16, np.nan)
    c1 = st_v2.cal_yr[1][fd]
    y1c = np.where(c1 >= 0, Y_obs[loc_vec[:, None], np.maximum(c1, 0)] - base_16, np.nan)
    yoy_16 = np.where(
        np.isfinite(y364) & np.isfinite(y1c),
        0.5 * (y364 + y1c),
        np.where(np.isfinite(y364), y364, np.nan_to_num(y1c, nan=0.0)),
    ).astype(np.float32)

    # Holiday & Payday summary + exact indicators
    hol_f = st_v2.anom_st_day[st[:, None], fd].astype(np.float32)
    md_f = panel.month_day[fd]
    dte_f = panel.days_to_eom[fd]
    pay_f = ((md_f == 15) | (dte_f == 0)).astype(np.float32)

    # Origin calendar & Sierra B2S
    dow_o = panel.dow_arr[o_vec].astype(np.float32)
    md_o = panel.month_day[o_vec].astype(np.float32)
    doy_o = panel.doy_arr[o_vec].astype(np.float32)
    in_b2s = ((doy_o >= 195) & (doy_o <= 265)).astype(np.float32)
    sierra_b2s = panel.is_sierra[s_vec].astype(np.float32) * in_b2s
    sierra_sep1 = sierra_b2s * ((doy_o - 244.0) / 30.0)
    t_yr = ((o_vec.astype(np.float32) - 1000.0) / 365.25).astype(np.float32)

    # Compact ~88 features (2x faster & much sharper!)
    X = np.hstack([
        np.column_stack([
            anc, mu365_diff,
            a7_c - anc, a14_c - anc, a28_c - anc, a90 - anc,
            a7_c - a28_c, med28_c - anc, std28, nz7, nz28,
            pr_avg28, hol_f.mean(axis=1), pay_f.mean(axis=1),
            dow_o, np.sin(2.0 * np.pi * dow_o / 7.0), np.cos(2.0 * np.pi * dow_o / 7.0),
            md_o / 31.0, doy_o / 366.0,
            np.sin(2.0 * np.pi * doy_o / 365.25), np.cos(2.0 * np.pi * doy_o / 365.25),
            panel.is_sierra[s_vec].astype(np.float32), sierra_b2s, sierra_sep1, t_yr,
            st.astype(np.float32), cl.astype(np.float32), tp.astype(np.float32),
        ]).astype(np.float32),
        peer_feats,  # 10
        pr_delta,    # 16
        tx_f,        # 16
        yoy_16,      # 16
        hol_f,       # 16 (future holiday/puente days!)
    ]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, base_16, s_vec, o_vec


def train_predict_step23_pf_multi16(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    st_v2: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 23 Pillar 1 (CatBoost MultiRMSE + Per-Family Ridge-16) for one fold."""
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)
    cutoff, fr = fold_frame_v5(panel, fold)
    if st_v2 is None:
        st_v2 = build_puente_clean_state_v2(panel, cutoff)
    mu180 = _compute_mu180(panel, st_v2, cutoff)
    st_tot = compute_store_total_daily(panel, cutoff)

    n_s = panel.n_series
    pred_cat = np.zeros((n_s, HORIZON), dtype=np.float64)
    pred_rdg = np.zeros((n_s, HORIZON), dtype=np.float64)

    stride = 6 if smoke else 3
    d_lo = max(485, cutoff - (360 if smoke else 720))
    origs_all = np.arange(d_lo, cutoff - HORIZON + 1, stride, dtype=np.int32)
    eq_lo, eq_hi = panel.eq_start, panel.eq_end
    origs_clean = origs_all[~((origs_all + HORIZON >= eq_lo) & (origs_all + 1 <= eq_hi))]

    cb_iters = 60 if smoke else 320
    cb_depth = 4 if smoke else 5

    for f_i in range(panel.n_families):
        s_idx = np.where(panel.family_codes == f_i)[0].astype(np.int32)
        n_f = len(s_idx)
        Y_obs = panel.y[s_idx, : cutoff + 1].copy().astype(np.float32)
        tp_f = panel.type_codes[s_idx]
        pcache = _build_family_peer_cache(Y_obs, mu180[s_idx], tp_f)

        X_tr, base_tr, _, o_tr = _make_multi16_features(
            panel, st_v2, mu180, Y_obs, pcache, st_tot, s_idx, origs_clean
        )
        loc_tr = np.repeat(np.arange(n_f, dtype=np.int32), len(origs_clean))
        fd_tr = o_tr[:, None] + np.arange(1, HORIZON + 1, dtype=np.int32)[None, :]
        Y_raw_tr = Y_obs[loc_tr[:, None], fd_tr]
        valid = np.all(np.isfinite(Y_raw_tr), axis=1)

        X_va, base_va, _, _ = _make_multi16_features(
            panel, st_v2, mu180, Y_obs, pcache, st_tot, s_idx, np.array([cutoff], dtype=np.int32)
        )

        if valid.sum() < 50:
            pred_cat[s_idx] = np.maximum(base_va, 0.0)
            pred_rdg[s_idx] = np.maximum(base_va, 0.0)
            continue

        Xv = X_tr[valid]
        Yv = (Y_raw_tr[valid] - base_tr[valid]).astype(np.float32)
        age_mid = (cutoff - (o_tr[valid] + 8)).astype(np.float64)
        Wv = annual_peak_weights(age_mid)

        # 1. CatBoost MultiRMSE (16-D Joint Vector-Valued Oblivious Trees!)
        cb = CatBoostRegressor(
            loss_function="MultiRMSE",
            iterations=cb_iters,
            depth=cb_depth,
            learning_rate=0.045,
            l2_leaf_reg=16.0,
            random_strength=1.0,
            bootstrap_type="Bernoulli",
            subsample=0.80,
            thread_count=4,
            random_seed=2300 + f_i,
            verbose=0,
        )
        cb.fit(Xv, Yv, sample_weight=Wv)
        pred_cat[s_idx] = np.clip(base_va + cb.predict(X_va), 0.0, 12.5)

        # 2. Per-Family Multi-Output Exact-L2 Ridge-16 (Non-Tree Smooth Partner!)
        mu_x = Xv.mean(axis=0, dtype=np.float64)
        sd_x = np.maximum(Xv.std(axis=0, dtype=np.float64), 1e-4)
        Xv_s = ((Xv - mu_x) / sd_x).astype(np.float64)
        Xva_s = np.clip((X_va - mu_x) / sd_x, -6.0, 6.0).astype(np.float64)
        rdg = Ridge(alpha=400.0, fit_intercept=True)
        rdg.fit(Xv_s, Yv.astype(np.float64), sample_weight=Wv.astype(np.float64))
        pred_rdg[s_idx] = np.clip(base_va + rdg.predict(Xva_s), 0.0, 12.5)

        if verbose and ((f_i + 1) % 11 == 0 or f_i + 1 == panel.n_families):
            print(f"  {fold:10s} | Step 23 Multi16 {f_i + 1:2d}/{panel.n_families} families ({time.time() - t0:.1f}s)", flush=True)

    s_col = fr["series"].to_numpy(dtype=np.int32)
    h_col = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    ns_mask = never_sold[s_col]

    out = {}
    for key, mat in [("cat_mrmse", pred_cat), ("ridge16", pred_rdg)]:
        p_log = mat[s_col, h_col].copy()
        p_log[ns_mask] = 0.0
        p_sales = np.expm1(np.maximum(p_log, 0.0))
        out[key] = pd.DataFrame({"id": fr.index.to_numpy(), "sales_pred": p_sales})

    if verbose and fold != "test":
        act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
        p1 = np.log1p(out["cat_mrmse"]["sales_pred"].to_numpy())
        p2 = np.log1p(out["ridge16"]["sales_pred"].to_numpy())
        pb = 0.65 * p1 + 0.35 * p2
        print(
            f"==> HOÀN TẤT {fold} Step 23 Multi16 sau {time.time() - t0:.1f}s | "
            f"cat_mrmse={np.sqrt(np.mean((p1 - act) ** 2)):.5f} | "
            f"ridge16={np.sqrt(np.mean((p2 - act) ** 2)):.5f} | "
            f"blend={np.sqrt(np.mean((pb - act) ** 2)):.5f}",
            flush=True,
        )
    elif verbose:
        print(f"==> HOÀN TẤT {fold} Step 23 Multi16 sau {time.time() - t0:.1f}s", flush=True)

    return out
