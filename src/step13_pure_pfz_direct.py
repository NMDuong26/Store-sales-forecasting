"""Step 13 (Pillar 2): Pure Per-Family Non-Recursive Direct-Stacked Multi-Horizon Z-Norm (`Pure-PFZ-Direct`).

Completes the exact 2x2 Orthogonal Grid (`{Global, Per-Family} x {Recursive, Direct-Stacked}`):
  - Upgrades our #3 highest-LB-cosine paradigm (`S3 Direct v5 cos=+0.306`) into full Prelaunch-Clean
    Leap-Year `tx_hat` Per-Family Z-Score space!
  - ZERO recursive rollout: predicts target day `t = orig + h` (`h = 1..16`) DIRECTLY from strictly
    causal origin-anchored lags `<= orig` + exact target-weekday 8-week history + leap-year calendar
    `cal_yr[1,2,3]` + known future `promo(t)` + same-day `tx_hat(t)` (ZERO live feedback, ZERO Macro-OOF!).
  - 33 dedicated Per-Family stacked models (ZERO `SCHOOL` blowup! ZERO `GROCERY II`/`LADIESWEAR`/`BOOKS`
    cross-family blur unlike Global-Z Direct!), with 16x more training rows per tree than 16 separate
    horizon models!
  - 4 Drift-Free Diverse Engines (NO Extra-Trees):
      - `lgbm_h`   (LightGBM Huber 1.8)
      - `lgbm_l2`  (LightGBM L2 regression)
      - `xgb_h`    (XGBoost Pseudo-Huber 1.8)
      - `cat_h`    (CatBoost Huber 1.8)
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


def make_s13_pure_pfz_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Z_fam: np.ndarray,
    s_vec: np.ndarray,
    loc_vec: np.ndarray,
    orig_vec: np.ndarray,
    h_vec: np.ndarray,
) -> np.ndarray:
    """Strictly causal non-recursive Direct-Stacked features per family (ONLY `<= orig` lags + known future + `tx_hat`)."""
    k = s_vec
    loc = loc_vec
    orig = orig_vec
    h = h_vec
    t = orig + h
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    # 1. Origin-anchored causal state strictly <= orig
    offs = np.array([0, 1, 2, 3, 6, 7, 13, 14], dtype=np.int32)
    z_snap = Z_fam[loc[:, None], np.maximum(orig[:, None] - offs[None, :], 0)]
    d7_o = np.maximum(orig[:, None] - np.arange(0, 7, dtype=np.int32)[None, :], 0)
    d28_o = np.maximum(orig[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    z7_o = Z_fam[loc[:, None], d7_o]
    z28_o = Z_fam[loc[:, None], d28_o]
    avg7 = row_mean(z7_o, 0.0)
    avg14 = row_mean(z28_o[:, :14], avg7)
    avg28 = row_mean(z28_o, avg14)
    std28 = np.sqrt(row_mean((z28_o - avg28[:, None]) ** 2, 0.0))
    z_zero_thr = (1e-4 - st_z.mu_s[k]) / st_z.sd_s[k]
    nz14 = np.nanmean((z28_o[:, :14] > z_zero_thr[:, None]).astype(np.float32), axis=1)
    nz28 = np.nanmean((z28_o > z_zero_thr[:, None]).astype(np.float32), axis=1)

    # 2. Exact target-weekday causal 8-week history strictly <= orig
    fl = ((h + 6) // 7) * 7
    sw_d = np.maximum((t - fl)[:, None] - 7 * np.arange(0, 8, dtype=np.int32)[None, :], 0)
    sw_v = Z_fam[loc[:, None], sw_d]
    sw_mean = row_mean(sw_v, avg28)
    sw_med = row_median(sw_v, sw_mean)
    ew = (0.50 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw_v), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_v)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)
    pr_sw4 = row_mean(st_z.pr_z[k[:, None], sw_d[:, :4]], 0.0)

    # 3. Causal month-aligned (<= orig) & Exact Leap-Year Calendar Annual Lags (d-365, d-731, d-1096!)
    pm1_d = panel.prev_month_days[1][t]
    pm2_d = panel.prev_month_days[2][t]
    pm3_d = panel.prev_month_days[3][t]
    pm1 = np.where(pm1_d <= orig, Z_fam[loc, np.minimum(pm1_d, orig)], np.nan)
    pm2 = np.where(pm2_d <= orig, Z_fam[loc, np.minimum(pm2_d, orig)], np.nan)
    pm3 = np.where(pm3_d <= orig, Z_fam[loc, np.minimum(pm3_d, orig)], np.nan)

    y1_wk_d = np.maximum(t[:, None] - np.array([364, 371, 357], dtype=np.int32)[None, :], 0)
    y1_wk = np.where((t >= 375)[:, None] & (y1_wk_d <= orig[:, None]), Z_fam[loc[:, None], np.minimum(y1_wk_d, orig[:, None])], np.nan)
    y2_wk = np.where(t >= 735, Z_fam[loc, np.maximum(t - 728, 0)], np.nan)

    c1 = st_z.cal_yr[1][t]
    c2 = st_z.cal_yr[2][t]
    c3 = st_z.cal_yr[3][t]
    y1_cal = np.where((c1 >= 0) & (c1 <= orig), Z_fam[loc, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Z_fam[loc, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Z_fam[loc, np.maximum(c3, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Z_fam[loc[:, None], d_y1_pre], np.nan), np.nan)
    yoy_did_cal = y1_cal - y1_pre
    yoy_did_wk = y1_wk[:, 0] - y1_pre

    # 4. Known future promo & same-day forecasted store traffic (`tx_hat_z`) at target day `t`
    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st_z.end_h)
    t_p2 = np.minimum(t + 2, st_z.end_h)
    t_p3 = np.minimum(t + 3, st_z.end_h)
    t_m7 = np.maximum(t - 7, 0)
    pr_0 = st_z.pr_z[k, t]
    pr_ma7 = st_z.pr_ma7_c[k, t]
    pr_ma28 = st_z.pr_ma28_c[k, t]

    tx_0 = st_z.tx_z[st, t]
    tx_avg7_o = row_mean(st_z.tx_z[st[:, None], d7_o], 0.0)
    tx_avg28_o = row_mean(st_z.tx_z[st[:, None], d28_o], tx_avg7_o)

    # 5. Horizon, Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown, Metadata
    h_f = h.astype(np.float32)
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
        np.column_stack([h_f, h_f / 16.0, (h <= 7).astype(np.float32), (h >= 8).astype(np.float32)]),
        z_snap,
        sw_v,
        np.column_stack([
            avg7, avg14, avg28, std28, avg7 - avg14, avg7 - avg28, nz14, nz28,
            sw_mean, sw_med, sw_ema, sw_v[:, 0] - avg28, sw_ema - avg28,
            pm1, pm2, pm3,
        ]),
        y1_wk,
        np.column_stack([y2_wk, y1_cal, y2_cal, y3_cal, yoy_did_cal, yoy_did_wk, t_yr, age_launch]),
        np.column_stack([
            pr_0, pr_0 - st_z.pr_z[k, t_m1], pr_0 - st_z.pr_z[k, t_p1], pr_0 - st_z.pr_z[k, t_p2],
            pr_0 - st_z.pr_z[k, t_p3], pr_0 - pr_sw4,
            pr_ma7, pr_ma28, pr_0 - pr_ma7, pr_0 - pr_ma28,
            aux.run_len[k, t], aux.days_since_promo[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            st_z.fp_del[fam, t], st_z.sp_del[st, t],
        ]),
        np.column_stack([
            tx_0, tx_0 - st_z.tx_z[st, t_m1], tx_0 - st_z.tx_z[st, t_m7],
            tx_0 - tx_avg7_o, tx_0 - tx_avg28_o, tx_avg7_o - tx_avg28_o,
        ]),
        np.column_stack([
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow,
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t],
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t], sierra_aug, sierra_to_sep1,
            st_z.mu_s[k], st_z.sd_s[k],
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X


def train_predict_step13_pure_pfz_direct(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 13 Pillar 2 Pure Per-Family Non-Recursive Direct-Stacked Multi-Horizon Quad:
      - `results/step13_pfz_dir_lgbm_h_{fold}.csv`
      - `results/step13_pfz_dir_lgbm_l2_{fold}.csv`
      - `results/step13_pfz_dir_xgb_h_{fold}.csv`
      - `results/step13_pfz_dir_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_h", "lgbm_l2", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step13_pfz_dir_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 13 Pure-PFZ-Direct -> nạp từ cache!", flush=True)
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

    # Dense recent + strided older + dense anniversary origins (~90 origins x 16h x ~48 stores ≈ 65k rows/family!)
    if smoke:
        orig_arr = np.array(sorted(set(list(range(cutoff - 16, max(60, cutoff - 240), -30)) + [cutoff - 8])), dtype=np.int32)
    else:
        base_o = list(range(cutoff - 16, max(60, cutoff - 420), -11)) + list(range(cutoff - 431, 60, -24))
        recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= 60]
        anniv_o = [o for o in range(cutoff - 348, max(60, cutoff - 392), -6)]
        orig_arr = np.array(sorted(set(base_o + recent_o + anniv_o)), dtype=np.int32)

    h_arr = np.arange(1, HORIZON + 1, dtype=np.int32)
    o_pair = np.repeat(orig_arr, HORIZON)
    h_pair = np.tile(h_arr, len(orig_arr))
    t_pair = o_pair + h_pair
    ok_pair = (t_pair <= cutoff) & ((t_pair < panel.eq_start) | (t_pair > panel.eq_end))
    o_pair, h_pair, t_pair = o_pair[ok_pair], h_pair[ok_pair], t_pair[ok_pair]
    n_pairs = len(o_pair)

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        mu_f = st_z.mu_s[fam_s]
        sd_f = st_z.sd_s[fam_s]
        ns_f = never_sold[fam_s]
        fp_f = st_z.first_pos[fam_s]

        Z_fam_base = st_z.Z_full[fam_s].copy()
        Z_fam_base[:, cutoff + 1 :] = np.nan

        s_grid = np.repeat(fam_s, n_pairs)
        loc_grid = np.repeat(loc_all, n_pairs)
        o_grid = np.tile(o_pair, n_fs)
        h_grid = np.tile(h_pair, n_fs)
        t_grid = np.tile(t_pair, n_fs)

        y_grid = Z_fam_base[loc_grid, t_grid]
        fp_grid = fp_f[loc_grid]
        valid = np.isfinite(y_grid) & (t_grid >= fp_grid)

        s_tr, loc_tr = s_grid[valid], loc_grid[valid]
        o_tr, h_tr, t_tr = o_grid[valid], h_grid[valid], t_grid[valid]
        y_tr = np.clip(y_grid[valid], -4.5, 7.5)
        w_tr = annual_peak_weights(cutoff - t_tr)
        if len(y_tr) == 0 or float(np.std(y_tr)) < 1e-7:
            continue

        X_tr = make_s13_pure_pfz_dir_features(panel, aux, st_z, Z_fam_base, s_tr, loc_tr, o_tr, h_tr)

        m_f = f_va == fam_id
        s_map = np.full(panel.n_series, -1, dtype=np.int32)
        s_map[fam_s] = loc_all
        s_f_va = s_va[m_f]
        loc_f_va = s_map[s_f_va]
        o_f_va = np.full(len(s_f_va), cutoff, dtype=np.int32)
        h_f_va = ld_va[m_f].astype(np.int32)
        X_va = make_s13_pure_pfz_dir_features(panel, aux, st_z, Z_fam_base, s_f_va, loc_f_va, o_f_va, h_f_va)
        mu_va = mu_f[loc_f_va]
        sd_va = sd_f[loc_f_va]
        ns_va = ns_f[loc_f_va]

        def _direct_predict(predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Xv = np.nan_to_num(X_va, nan=0.0) if fill_nan_zero else X_va
            z_hat = np.clip(predict_fn(Xv), -4.5, 7.5)
            y_hat = np.maximum(mu_va + sd_va * z_hat, 0.0)
            y_hat[ns_va] = 0.0
            return y_hat

        if need_map["lgbm_h"]:
            m_lh = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.8,
                n_estimators=60 if smoke else 240,
                learning_rate=0.08 if smoke else 0.050,
                num_leaves=31,
                min_child_samples=40,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=14100 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_h"][m_f] = _direct_predict(m_lh.predict, fill_nan_zero=False)

        if need_map["lgbm_l2"]:
            m_l2 = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=60 if smoke else 240,
                learning_rate=0.08 if smoke else 0.048,
                num_leaves=31,
                min_child_samples=40,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=14200 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["lgbm_l2"][m_f] = _direct_predict(m_l2.predict, fill_nan_zero=False)

        if need_map["xgb_h"]:
            m_x = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=1.8,
                tree_method="hist",
                max_bin=128,
                n_estimators=60 if smoke else 210,
                learning_rate=0.08 if smoke else 0.052,
                max_depth=6,
                min_child_weight=30,
                subsample=0.80,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=14300 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_log["xgb_h"][m_f] = _direct_predict(m_x.predict, fill_nan_zero=False)

        if need_map["cat_h"]:
            X_tr_c = np.nan_to_num(X_tr, nan=0.0)
            m_c = CatBoostRegressor(
                loss_function="Huber:delta=1.8",
                iterations=80 if smoke else 330,
                learning_rate=0.10 if smoke else 0.060,
                depth=6,
                l2_leaf_reg=6.0,
                border_count=128,
                random_seed=14400 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(X_tr_c, y_tr, sample_weight=w_tr)
            preds_log["cat_h"][m_f] = _direct_predict(m_c.predict, fill_nan_zero=True)

        if (fam_id + 1) in (11, 22, 33):
            print(f"  {fold:10s} | Step 13 Pure-PFZ-Direct {fam_id + 1:2d}/33 families ({time.time() - t_fold:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step13_pfz_dir_{k}_{fold}"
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
                f"  ==> {fold:10s} [s13_dir_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S13_PFZ_DIR_Q ] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 13 Pure-PFZ-Direct sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
