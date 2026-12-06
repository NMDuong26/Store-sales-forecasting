"""Step 22 (Pillar 3): Puente/Holiday-Despiked Post-Promo Per-Family 2-Block Direct Quad (`P22D2B`).

Rollout-free partner to Pillar 2 (`P22R`), upgrading `S20_P20D2B` (+0.0720 in 22D) with:
  1. Puente/Holiday-Clean `tx_hat_v2` (`st_v2`, shared with Pillar 2!).
  2. Puente/Holiday-Despiked direct baselines (`sw_clean_ema_f/s`, `sw_clean_med`, `sw0_clean`,
     `a7/14/28_clean`) + explicit past-lag flags (`sw0_is_anom`, `sw0_is_puente`, `sw1_is_puente`,
     `o_is_anom`, `days_since_puente`, `y1_cal_is_anom`).
  3. Two Horizon-Specialized Blocks (`h = 1..7` Week-1 vs `h = 8..16` Week-2), 100% Pure Per-Family,
     Post-Promo `o >= max(485, cutoff - 820)`, static `y - mu_365` exact `log1p`, ZERO Promo Halo chéo,
     ZERO pre-launch mask, 4 drift-free engines (`lgbm_l2`, `lgbm_h`, `xgb_h`, `cat_h`).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean, row_median
from .step5_anchor_free_fullhist import compute_step5_aux
from .step22_clean_txhat_v2 import build_puente_clean_state_v2


def _make_p22_dir2b_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_v2: SimpleNamespace,
    Y_fam: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    o_vec: np.ndarray,
    h_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    k = s_vec
    loc = loc_vec
    o = o_vec
    h = h_vec
    t = o + h
    st = panel.store_codes[k]
    cl = panel.cluster_codes[k]

    # 1. Origin snapshot lags (strictly <= origin o!) + Puente/Holiday-clean rolling means
    d14_o = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    y_snap = Y_fam[loc[:, None], d14_o]
    d28_o = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    y28_o = Y_fam[loc[:, None], d28_o]

    anom28_o = st_v2.anom_st_day[st[:, None], d28_o]
    y28_c = np.where(anom28_o, np.nan, y28_o)

    a7 = row_mean(y_snap[:, :7], 0.0)
    a14 = row_mean(y_snap, a7)
    a28 = row_mean(y28_o, a14)
    a7_c = row_mean(y28_c[:, :7], a7)
    a14_c = row_mean(y28_c[:, :14], a14)
    a28_c = row_mean(y28_c, a28)
    med28_c = row_median(y28_c, a28_c)
    std28 = np.sqrt(row_mean((y28_o - a28[:, None]) ** 2, 0.0))

    # 2. Same-weekday-of-target lags strictly <= origin o! (Puente-Despiked!)
    k_wk = ((h + 6) // 7).astype(np.int32)
    sw_d = np.column_stack([np.maximum(t - 7 * (k_wk + j), 0) for j in range(6)])
    sw_v = Y_fam[loc[:, None], sw_d]
    sw_anom = st_v2.anom_st_day[st[:, None], sw_d]
    sw_c = np.where(sw_anom, np.nan, sw_v)

    sw_m = row_mean(sw_v, a28)
    sw_m_c = row_mean(sw_c, a28_c)
    sw_med_c = row_median(sw_c, sw_m_c)

    ew_f = (0.45 ** np.arange(6, dtype=np.float32))[None, :]
    wm_f = np.where(np.isfinite(sw_c), ew_f, 0.0)
    sw_ema_f_c = np.where(wm_f.sum(1) > 0, (wm_f * np.nan_to_num(sw_c)).sum(1) / np.maximum(wm_f.sum(1), 1e-8), sw_m_c)

    ew_s = (0.72 ** np.arange(6, dtype=np.float32))[None, :]
    wm_s = np.where(np.isfinite(sw_c), ew_s, 0.0)
    sw_ema_s_c = np.where(wm_s.sum(1) > 0, (wm_s * np.nan_to_num(sw_c)).sum(1) / np.maximum(wm_s.sum(1), 1e-8), sw_m_c)

    sw0_clean = np.where(np.isfinite(sw_c[:, 0]), sw_c[:, 0], np.where(np.isfinite(sw_c[:, 1]), sw_c[:, 1], sw_ema_f_c))

    # Static 1-year recent mean centering in exact log1p units (ZERO 1/sd_s!)
    anc = st_v2.mu365[k].astype(np.float32)

    pos28 = (np.isfinite(y28_o) & (y28_o > 1e-4)).astype(np.float32)
    nz7 = pos28[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)
    nz_sw = np.nanmean((sw_v > 1e-4).astype(np.float32), axis=1)
    has_pos28 = pos28.any(axis=1)
    first_p28 = np.argmax(pos28 > 0.5, axis=1).astype(np.float32) + 1.0
    dsls_o = np.where(has_pos28, first_p28, np.maximum(panel.dsls[k, o], 29.0))

    wow_0 = y_snap[:, 0] - y_snap[:, 7]
    pay15 = Y_fam[loc, np.maximum(np.minimum(t - 15, o), 0)]
    pay30 = Y_fam[loc, np.maximum(np.minimum(t - 30, o), 0)]

    # 3. Month-aligned & Exact Leap-Year Calendar Annual Lags at target t (all <= o!)
    pm1 = Y_fam[loc, np.minimum(panel.prev_month_days[1][t], o)]
    pm2 = Y_fam[loc, np.minimum(panel.prev_month_days[2][t], o)]
    pm3 = Y_fam[loc, np.minimum(panel.prev_month_days[3][t], o)]

    y364 = np.where(t >= 375, Y_fam[loc, np.maximum(t - 364, 0)], np.nan)
    y371 = np.where(t >= 375, Y_fam[loc, np.maximum(t - 371, 0)], np.nan)
    y357 = np.where(t >= 375, Y_fam[loc, np.maximum(t - 357, 0)], np.nan)
    y728 = np.where(t >= 735, Y_fam[loc, np.maximum(t - 728, 0)], np.nan)

    c1 = st_v2.cal_yr[1][t]
    c2 = st_v2.cal_yr[2][t]
    y1_cal = np.where(c1 >= 0, Y_fam[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Y_fam[loc, np.maximum(c2, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Y_fam[loc[:, None], d_y1_pre], np.nan), np.nan)
    y1_cal_is_anom = np.where(c1 >= 0, st_v2.anom_st_day[st, np.maximum(c1, 0)].astype(np.float32), 0.0)

    # Explicit strictly-causal past-lag holiday/puente flags!
    sw0_is_anom = sw_anom[:, 0].astype(np.float32)
    sw0_is_puente = st_v2.is_puente_day[sw_d[:, 0]].astype(np.float32)
    sw1_is_puente = st_v2.is_puente_day[sw_d[:, 1]].astype(np.float32)
    o_is_anom = st_v2.anom_st_day[st, o].astype(np.float32)

    # 4. Strictly own-series promo ONLY (ZERO store_promo_daily / family_promo_daily!)
    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st_v2.end_h)
    t_p2 = np.minimum(t + 2, st_v2.end_h)
    t_m7 = np.maximum(t - 7, 0)
    pr0 = panel.promo[k, t]
    pr_avg28 = row_mean(panel.promo[k[:, None], d28_o], 0.0)
    pr_sw4 = row_mean(panel.promo[k[:, None], sw_d[:, :4]], 0.0)

    # 5. Puente-clean store traffic (`tx_hat_v2`) at target t + origin momentum
    tx0 = st_v2.tx_z[st, t]
    tx7 = row_mean(st_v2.tx_z[st[:, None], d14_o[:, :7]], 0.0)
    tx28 = row_mean(st_v2.tx_z[st[:, None], d28_o], tx7)

    # 6. Calendar, Holiday, Puente, Oil, Payday countdown, Sierra Sept-1 at target t
    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    days_to_payday = np.where(md <= 15.0, 15.0 - md, dte).astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (t.astype(np.float32) - 1000.0) / 365.25

    X = np.hstack([
        h.astype(np.float32)[:, None],
        y_snap - anc[:, None],
        sw_v - anc[:, None],
        np.column_stack([
            anc, a7_c, a14_c, a28_c, med28_c, std28,
            a7 - a7_c, a7_c - a28_c, wow_0, sw0_clean - anc,
            sw_m_c - anc, sw_m - sw_m_c, sw_med_c - anc,
            sw_ema_f_c - anc, sw_ema_s_c - anc, sw_ema_f_c - sw_ema_s_c,
            nz7, nz28, nz_sw, np.log1p(dsls_o),
            pay15 - anc, pay30 - anc, pm1 - anc, pm2 - anc, pm3 - anc,
            y364 - anc, y371 - anc, y357 - anc, y728 - anc,
            y1_cal - anc, y2_cal - anc, y1_cal - y1_pre, y364 - y1_pre,
            sw0_is_anom, sw0_is_puente, sw1_is_puente, o_is_anom,
            st_v2.days_since_puente[t] / 15.0, y1_cal_is_anom,
            pr0, pr0 - panel.promo[k, t_m1], pr0 - panel.promo[k, t_p1], pr0 - panel.promo[k, t_p2],
            pr0 - panel.promo[k, t_m7], pr0 - pr_sw4, pr0 - pr_avg28,
            aux.run_len[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            tx0, tx0 - st_v2.tx_z[st, t_m1], tx0 - st_v2.tx_z[st, t_m7], tx0 - tx7, tx0 - tx28, tx7 - tx28,
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow, (dow == 4).astype(np.float32), (dow == 5).astype(np.float32), (dow == 6).astype(np.float32),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t], days_to_payday,
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t],
            sierra_aug, sierra_to_sep1, t_yr,
            st_v2.sd365[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X, anc


def train_predict_step22_puente_clean_pf_log_dir2b(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_v2: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 22 Pillar 3 Puente-Despiked PF-Log365 2-Block Direct Quad (`P22D2B`):
      - `results/step22_pf_puente_dir2b_lgbm_l2_{fold}.csv`
      - `results/step22_pf_puente_dir2b_lgbm_h_{fold}.csv`
      - `results/step22_pf_puente_dir2b_xgb_h_{fold}.csv`
      - `results/step22_pf_puente_dir2b_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step22_pf_puente_dir2b_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 22 Puente-Clean PF-Log-Dir2B -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    f_va = panel.family_codes[s_va]
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    if st_v2 is None:
        st_v2 = build_puente_clean_state_v2(panel, cutoff, smoke=smoke)

    Y_full = panel.y.copy().astype(np.float32)
    Y_full[:, cutoff + 1 :] = np.nan

    d_min_o = max(485, cutoff - (240 if smoke else 820))
    if smoke:
        orig_arr = np.array(sorted(set(list(range(cutoff - 16, d_min_o - 1, -28)) + [cutoff - 8])), dtype=np.int32)
    else:
        base_o = list(range(cutoff - 16, max(d_min_o, cutoff - 380) - 1, -9))
        older_o = list(range(cutoff - 395, d_min_o - 1, -18)) if cutoff - 395 >= d_min_o else []
        recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= d_min_o]
        anniv_o = [o for o in range(cutoff - 350, max(d_min_o, cutoff - 390) - 1, -7) if o >= d_min_o]
        orig_arr = np.array(sorted(set(base_o + older_o + recent_o + anniv_o)), dtype=np.int32)

    h_arr = np.arange(1, HORIZON + 1, dtype=np.int32)
    o_p = np.repeat(orig_arr, HORIZON)
    h_p = np.tile(h_arr, len(orig_arr))
    t_p = o_p + h_p
    ok = (o_p >= d_min_o) & (t_p <= cutoff) & ((t_p < panel.eq_start) | (t_p > panel.eq_end))
    o_p, h_p, t_p = o_p[ok], h_p[ok], t_p[ok]

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1
    blocks = ((0, 1, 7), (1, 8, 16))

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        Y_fam_base = Y_full[fam_s]
        s_f_map = {int(s): i for i, s in enumerate(fam_s)}

        for b_id, h_lo, h_hi in blocks:
            mb_p = (h_p >= h_lo) & (h_p <= h_hi)
            o_b, h_b, t_b = o_p[mb_p], h_p[mb_p], t_p[mb_p]

            s_grid = np.repeat(fam_s, len(o_b))
            loc_grid = np.repeat(loc_all, len(o_b))
            o_grid = np.tile(o_b, n_fs)
            h_grid = np.tile(h_b, n_fs)
            t_grid = np.tile(t_b, n_fs)
            y_grid = Y_fam_base[loc_grid, t_grid]
            valid = np.isfinite(y_grid) & (~never_sold[s_grid])
            if valid.sum() < 20:
                continue

            s_tr, loc_tr = s_grid[valid], loc_grid[valid]
            o_tr, h_tr, t_tr = o_grid[valid], h_grid[valid], t_grid[valid]
            y_raw_tr = y_grid[valid].astype(np.float32)
            w_tr = annual_peak_weights(cutoff - t_tr).astype(np.float32)

            X_tr, anc_tr = _make_p22_dir2b_features(panel, aux, st_v2, Y_fam_base, s_tr, loc_tr, o_tr, h_tr)
            y_tr = np.clip(y_raw_tr - anc_tr, -4.5, 4.5).astype(np.float32)

            m_fb = (f_va == fam_id) & (ld_va >= h_lo) & (ld_va <= h_hi)
            s_vf = s_va[m_fb]
            loc_vf = np.array([s_f_map[int(s)] for s in s_vf], dtype=np.int32)
            o_vf = np.full(len(s_vf), cutoff, dtype=np.int32)
            h_vf = ld_va[m_fb]
            X_va, anc_va = _make_p22_dir2b_features(panel, aux, st_v2, Y_fam_base, s_vf, loc_vf, o_vf, h_vf)

            seed_off = b_id * 50 + fam_id
            if need_map["lgbm_l2"]:
                m_l2 = lgb.LGBMRegressor(
                    objective="regression",
                    n_estimators=55 if smoke else 210,
                    learning_rate=0.08 if smoke else 0.048,
                    num_leaves=27,
                    min_child_samples=35,
                    max_bin=127,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.70,
                    reg_alpha=0.6,
                    reg_lambda=6.0,
                    random_state=22500 + seed_off,
                    n_jobs=-1,
                    verbosity=-1,
                )
                m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
                preds_log["lgbm_l2"][m_fb] = np.maximum(anc_va + np.clip(m_l2.predict(X_va), -4.5, 4.5), 0.0)

            if need_map["lgbm_h"]:
                m_lh = lgb.LGBMRegressor(
                    objective="huber",
                    alpha=1.2,
                    n_estimators=55 if smoke else 210,
                    learning_rate=0.08 if smoke else 0.050,
                    num_leaves=27,
                    min_child_samples=35,
                    max_bin=127,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.70,
                    reg_alpha=0.6,
                    reg_lambda=6.0,
                    random_state=22600 + seed_off,
                    n_jobs=-1,
                    verbosity=-1,
                )
                m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
                preds_log["lgbm_h"][m_fb] = np.maximum(anc_va + np.clip(m_lh.predict(X_va), -4.5, 4.5), 0.0)

            if need_map["xgb_h"]:
                m_x = xgb.XGBRegressor(
                    objective="reg:pseudohubererror",
                    huber_slope=1.2,
                    tree_method="hist",
                    max_bin=128,
                    n_estimators=55 if smoke else 180,
                    learning_rate=0.08 if smoke else 0.052,
                    max_depth=5,
                    min_child_weight=25,
                    subsample=0.80,
                    colsample_bytree=0.70,
                    reg_alpha=0.6,
                    reg_lambda=6.0,
                    random_state=22700 + seed_off,
                    n_jobs=-1,
                    verbosity=0,
                )
                m_x.fit(X_tr, y_tr, sample_weight=w_tr)
                preds_log["xgb_h"][m_fb] = np.maximum(anc_va + np.clip(m_x.predict(X_va), -4.5, 4.5), 0.0)

            if need_map["cat_h"]:
                m_c = CatBoostRegressor(
                    loss_function="Huber:delta=1.2",
                    iterations=65 if smoke else 260,
                    learning_rate=0.10 if smoke else 0.062,
                    depth=6,
                    l2_leaf_reg=7.0,
                    border_count=128,
                    random_seed=22800 + seed_off,
                    thread_count=-1,
                    verbose=False,
                    allow_writing_files=False,
                )
                m_c.fit(np.nan_to_num(X_tr, nan=0.0), y_tr, sample_weight=w_tr)
                preds_log["cat_h"][m_fb] = np.maximum(
                    anc_va + np.clip(m_c.predict(np.nan_to_num(X_va, nan=0.0)), -4.5, 4.5), 0.0
                )

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 22 Puente-Dir2B {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step22_pf_puente_dir2b_{k}_{fold}"
        df_o = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
        if not smoke:
            tmp = paths[k].with_suffix(".tmp")
            df_o.to_csv(tmp, index=False)
            tmp.replace(paths[k])
        out_dfs[k] = df_o
        if act is not None:
            sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
            sc_e = float(np.sqrt(np.mean((p_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)))
            sc_l = float(np.sqrt(np.mean((p_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)))
            print(
                f"  ==> {fold:10s} [s22_d2b_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S22_PUENTE_D2B] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 22 Puente-Clean PF-Log-Dir2B sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
