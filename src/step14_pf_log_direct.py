"""Step 14 (Pillar 2): Pure Per-Family Raw-Log1p Residual Direct-Stacked Multi-Horizon Quad (`PF-Log-Direct`).

Directly upgrades our #3 highest-LB-cosine paradigm (`S3 Dir_v5`, cos_14D = +0.3000 — currently zeroed out at 0%
weight by Ridge because it lacks tx_hat, leap-year calendar, pre-launch masking, and Huber!) into a modern,
rollout-free, exact-`log1p` residual Per-Family Direct-Stacked architecture:
  1. ZERO recursive rollout (`h = 1..16` predicted directly from origin `o`!).
  2. Exact `log1p` residual target (`y_log(o+h) - sw_anc(o, t)`), where `sw_anc` is the causal same-weekday-of-target
     blend strictly <= origin `o` — ZERO `1/sd_s^2` Z-score distortion!
  3. Full modern feature suite: Pre-Launch Zero Masking + Exact Leap-Year Calendar (`d-365/731/1096`) + YoY DiD +
     `sierra_to_sep1` + target-day `tx_hat_z` + target-day promo/anticipation/episodes!
  4. Drift-Free Quad-Engine: `lgbm_l2`, `lgbm_h (alpha=1.2)`, `xgb_h (slope=1.2)`, `cat_h (delta=1.2)`.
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
from .step11_clean_prelaunch_pfz import build_prelaunch_clean_z_state


def make_s14_pf_log_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Y_fam: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    o_vec: np.ndarray,
    h_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-Family Direct-Stacked Raw-`log1p` causal features (strictly <= origin `o` for sales; known exogenous at `t=o+h`)."""
    k = s_vec
    loc = loc_vec
    o = o_vec
    h = h_vec
    t = o + h
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    # 1. Origin snapshot lags (strictly <= origin o!)
    d14_o = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    y_snap = Y_fam[loc[:, None], d14_o]
    d28_o = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    y28_o = Y_fam[loc[:, None], d28_o]

    avg7 = row_mean(y_snap[:, :7], 0.0)
    avg14 = row_mean(y_snap, avg7)
    avg28 = row_mean(y28_o, avg14)
    med28 = row_median(y28_o, avg28)
    std28 = np.sqrt(row_mean((y28_o - avg28[:, None]) ** 2, 0.0))

    # 2. Same-weekday-of-target lags strictly <= origin o!
    # For target t = o + h, the most recent same-weekday <= o is t - 7 * ceil(h / 7)
    k_wk = ((h + 6) // 7).astype(np.int32)
    sw_d = np.column_stack([
        np.maximum(t - 7 * (k_wk + j), 0) for j in range(6)
    ])
    sw_v = Y_fam[loc[:, None], sw_d]
    sw_mean = row_mean(sw_v, avg28)
    sw_med = row_median(sw_v, sw_mean)
    ew = (0.55 ** np.arange(6, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw_v), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_v)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)

    # Static per-series mean centering in exact log1p units (ZERO 1/sd_s distortion & ZERO moving-anchor noise!)
    sw_anc = st_z.mu_s[k].astype(np.float32)

    pos14 = (np.isfinite(y_snap) & (y_snap > 1e-4)).astype(np.float32)
    pos28 = (np.isfinite(y28_o) & (y28_o > 1e-4)).astype(np.float32)
    pos_sw = (np.isfinite(sw_v) & (sw_v > 1e-4)).astype(np.float32)
    nz7 = pos14[:, :7].mean(axis=1)
    nz28 = pos28.mean(axis=1)
    nz_sw = pos_sw.mean(axis=1)
    has_pos28 = pos28.any(axis=1)
    first_p28 = np.argmax(pos28 > 0.5, axis=1).astype(np.float32) + 1.0
    dsls_o = np.where(has_pos28, first_p28, np.maximum(panel.dsls[k, o], 29.0))

    # 3. Month-aligned & Exact Leap-Year Calendar Annual Lags at target t (all <= o!)
    pm1 = Y_fam[loc, np.minimum(panel.prev_month_days[1][t], o)]
    pm2 = Y_fam[loc, np.minimum(panel.prev_month_days[2][t], o)]
    pm3 = Y_fam[loc, np.minimum(panel.prev_month_days[3][t], o)]

    y1_wk = np.where(t >= 375, Y_fam[loc, np.maximum(t - 364, 0)], np.nan)
    y1_wk_p7 = np.where(t >= 375, Y_fam[loc, np.maximum(t - 371, 0)], np.nan)
    y1_wk_m7 = np.where(t >= 375, Y_fam[loc, np.maximum(t - 357, 0)], np.nan)
    y2_wk = np.where(t >= 735, Y_fam[loc, np.maximum(t - 728, 0)], np.nan)

    c1 = st_z.cal_yr[1][t]
    c2 = st_z.cal_yr[2][t]
    c3 = st_z.cal_yr[3][t]
    y1_cal = np.where(c1 >= 0, Y_fam[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Y_fam[loc, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Y_fam[loc, np.maximum(c3, 0)], np.nan)

    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Y_fam[loc[:, None], d_y1_pre], np.nan), np.nan)
    yoy_did_cal = y1_cal - y1_pre
    yoy_did_wk = y1_wk - y1_pre

    # 4. Known promo at target t + anticipation + centered MA7/MA28 + episode
    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st_z.end_h)
    t_p2 = np.minimum(t + 2, st_z.end_h)
    t_p3 = np.minimum(t + 3, st_z.end_h)
    t_m7 = np.maximum(t - 7, 0)
    pr_0 = st_z.pr_z[k, t]
    pr_raw0 = panel.promo[k, t]
    pr_ma7 = st_z.pr_ma7_c[k, t]
    pr_ma28 = st_z.pr_ma28_c[k, t]
    pr_sw4 = row_mean(st_z.pr_z[k[:, None], sw_d[:, :4]], 0.0)

    # 5. Same-day forecasted store traffic (`tx_hat_z`) at target t + origin momentum
    tx_0 = st_z.tx_z[st, t]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d14_o[:, :7]], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28_o], tx_avg7)

    # 6. Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown at target t
    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = panel.is_sierra[k] * in_b2s * ((doy - 244.0) / 30.0)
    t_yr = (t.astype(np.float32) - 700.0) / 365.25
    age_launch = np.log1p(np.maximum(t - st_z.first_pos[k], 0).astype(np.float32))

    X = np.hstack([
        np.column_stack([h.astype(np.float32), (h <= 7).astype(np.float32)]),
        y_snap - sw_anc[:, None],
        sw_v - sw_anc[:, None],
        np.column_stack([
            sw_anc, avg7, avg14, avg28, med28, std28,
            avg7 - avg28, sw_mean - sw_anc, sw_med - sw_anc, sw_ema - avg28,
            nz7, nz28, nz_sw, np.log1p(dsls_o),
            pm1 - sw_anc, pm2 - sw_anc, pm3 - sw_anc,
            y1_wk - sw_anc, y1_wk_p7 - sw_anc, y1_wk_m7 - sw_anc, y2_wk - sw_anc,
            y1_cal - sw_anc, y2_cal - sw_anc, y3_cal - sw_anc,
            yoy_did_cal, yoy_did_wk,
            pr_0, pr_raw0, pr_0 - st_z.pr_z[k, t_m1], pr_0 - st_z.pr_z[k, t_p1],
            pr_0 - st_z.pr_z[k, t_p2], pr_0 - st_z.pr_z[k, t_p3], pr_0 - pr_sw4,
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28,
            aux.run_len[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            st_z.fp_del[fam, t], st_z.sp_del[st, t],
            tx_0, tx_0 - st_z.tx_z[st, t_m1], tx_0 - st_z.tx_z[st, t_m7],
            tx_0 - tx_avg7, tx_0 - tx_avg28, tx_avg7 - tx_avg28,
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t],
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t],
            sierra_aug, sierra_to_sep1, t_yr, age_launch,
            st_z.mu_s[k], st_z.sd_s[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X, sw_anc


def train_predict_step14_pf_log_direct(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 14 Pillar 2 Pure Per-Family Raw-Log1p Residual Direct-Stacked Quad:
      - `results/step14_pf_log_dir_lgbm_l2_{fold}.csv`
      - `results/step14_pf_log_dir_lgbm_h_{fold}.csv`
      - `results/step14_pf_log_dir_xgb_h_{fold}.csv`
      - `results/step14_pf_log_dir_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step14_pf_log_dir_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 14 PF-Log-Direct -> nạp từ cache!", flush=True)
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

    if st_z is None:
        st_z = build_prelaunch_clean_z_state(panel, cutoff, smoke=smoke)

    # Prelaunch-masked exact log1p matrix strictly <= cutoff
    Y_full = st_z.Y_clean.copy().astype(np.float32)
    Y_full[:, cutoff + 1 :] = np.nan

    # Origin sampling grid (dense recent + anniversary + sparse older history!)
    if smoke:
        orig_arr = np.array(sorted(set(list(range(cutoff - 16, max(60, cutoff - 180), -28)) + [cutoff - 8])), dtype=np.int32)
    else:
        base_o = list(range(cutoff - 16, max(60, cutoff - 380), -9)) + list(range(cutoff - 395, 60, -24))
        recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= 60]
        anniv_o = [o for o in range(cutoff - 350, max(60, cutoff - 390), -7)]
        orig_arr = np.array(sorted(set(base_o + recent_o + anniv_o)), dtype=np.int32)

    h_arr = np.arange(1, HORIZON + 1, dtype=np.int32)
    o_p = np.repeat(orig_arr, HORIZON)
    h_p = np.tile(h_arr, len(orig_arr))
    t_p = o_p + h_p
    ok = (t_p <= cutoff) & ((t_p < panel.eq_start) | (t_p > panel.eq_end))
    o_p, h_p, t_p = o_p[ok], h_p[ok], t_p[ok]

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        fp_f = st_z.first_pos[fam_s]
        Y_fam_base = Y_full[fam_s]

        s_grid = np.repeat(fam_s, len(o_p))
        loc_grid = np.repeat(loc_all, len(o_p))
        o_grid = np.tile(o_p, n_fs)
        h_grid = np.tile(h_p, n_fs)
        t_grid = np.tile(t_p, n_fs)
        y_grid = Y_fam_base[loc_grid, t_grid]
        fp_grid = fp_f[loc_grid]
        valid = np.isfinite(y_grid) & (t_grid >= fp_grid)

        s_tr = s_grid[valid]
        if len(s_tr) < 20:
            continue
        loc_tr = loc_grid[valid]
        o_tr = o_grid[valid]
        h_tr = h_grid[valid]
        t_tr = t_grid[valid]
        y_raw_tr = y_grid[valid].astype(np.float32)
        w_tr = annual_peak_weights(cutoff - t_tr).astype(np.float32)

        X_tr, anc_tr = make_s14_pf_log_dir_features(panel, aux, st_z, Y_fam_base, s_tr, loc_tr, o_tr, h_tr)
        y_tr = np.clip(y_raw_tr - anc_tr, -4.5, 4.5).astype(np.float32)

        m_f = f_va == fam_id
        s_f_map = {int(s): i for i, s in enumerate(fam_s)}
        s_vf = s_va[m_f]
        loc_vf = np.array([s_f_map[int(s)] for s in s_vf], dtype=np.int32)
        o_vf = np.full(len(s_vf), cutoff, dtype=np.int32)
        h_vf = ld_va[m_f]
        X_va, anc_va = make_s14_pf_log_dir_features(panel, aux, st_z, Y_fam_base, s_vf, loc_vf, o_vf, h_vf)

        if need_map["lgbm_l2"]:
            m_l2 = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=60 if smoke else 240,
                learning_rate=0.08 if smoke else 0.048,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=14500 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_l2"][m_f] = np.maximum(anc_va + np.clip(m_l2.predict(X_va), -4.5, 4.5), 0.0)

        if need_map["lgbm_h"]:
            m_lh = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.2,
                n_estimators=60 if smoke else 240,
                learning_rate=0.08 if smoke else 0.050,
                num_leaves=31,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=14600 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_h"][m_f] = np.maximum(anc_va + np.clip(m_lh.predict(X_va), -4.5, 4.5), 0.0)

        if need_map["xgb_h"]:
            m_x = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=1.2,
                tree_method="hist",
                max_bin=128,
                n_estimators=60 if smoke else 200,
                learning_rate=0.08 if smoke else 0.052,
                max_depth=6,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=14700 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb_h"][m_f] = np.maximum(anc_va + np.clip(m_x.predict(X_va), -4.5, 4.5), 0.0)

        if need_map["cat_h"]:
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.2",
                iterations=80 if smoke else 320,
                learning_rate=0.10 if smoke else 0.060,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=14800 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(np.nan_to_num(X_tr, nan=0.0), y_tr, sample_weight=w_tr)
            preds_log["cat_h"][m_f] = np.maximum(anc_va + np.clip(m_c.predict(np.nan_to_num(X_va, nan=0.0)), -4.5, 4.5), 0.0)

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 14 PF-Log-Dir {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step14_pf_log_dir_{k}_{fold}"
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
                f"  ==> {fold:10s} [s14_dir_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S14_PF_LOG_DIR] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 14 PF-Log-Direct sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
