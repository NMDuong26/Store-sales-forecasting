"""Step 16 (Pillar 1): 2-Block Horizon-Specialized Per-Family Direct v6 (`Dir-2Block-v6`).

Directly upgrades our #2 highest-16D-cosine paradigm (`S3 Dir_v5`, cos_16D = +0.2632) WITHOUT touching
`build_prelaunch_clean_z_state` (preserving 100% independence from the Step 11-15 Z-pipeline!):
  1. 2 Dedicated Horizon Blocks per Family (`b1_h1_8` fresh-lag specialist vs `b2_h9_16` seasonal/payday specialist)
     -> 33 families x 2 blocks = 66 specialized Per-Family Direct models (0 recursive rollout!).
  2. Local Dynamic Anchor (`anc_local = 0.50 * sw_ema + 0.30 * sw_med + 0.20 * avg28`) strictly <= origin `o`
     -> follows 2017 recent trends on `MAGAZINES`, `LINGERIE`, `GROCERY II`, NEVER drags back to 2015-2016 mean!
  3. Cross-sectional origin context (`family_daily`, `cluster_fam_daily`, `store_daily` strictly <= origin `o`)
     + strictly causal `tx_cal_delta` (ZERO rollout noise!) + exact leap-year calendar (`d-365/731/1096`) + `sierra_to_sep1`.
  4. 4 Drift-Free Engines: `lgbm_l2`, `lgbm_h (alpha=1.2)`, `xgb_h (slope=1.2)`, `cat_h (delta=1.2)`.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, nonzero_rate, row_mean, row_median
from .step3_direct_v5 import fit_tx_calendar_delta
from .step5_anchor_free_fullhist import compute_step5_aux


def _build_calendar_year_lookup(panel: SimpleNamespace) -> dict[int, np.ndarray]:
    """Exact leap-year-aware calendar-date lookup for y-1, y-2, y-3."""
    out: dict[int, np.ndarray] = {}
    dates = pd.date_range(panel.origin, periods=panel.n_days, freq="D")
    for yrs in (1, 2, 3):
        arr = np.full(panel.n_days, -1, dtype=np.int32)
        for i, dt in enumerate(dates):
            ty = dt.year - yrs
            tm = dt.month
            td = min(dt.day, 28) if (tm == 2 and dt.day == 29 and (ty % 4 != 0)) else dt.day
            idx = int((pd.Timestamp(year=ty, month=tm, day=td) - panel.origin).days)
            if 0 <= idx < panel.n_days:
                arr[i] = idx
        out[yrs] = arr
    return out

HORIZON_BLOCKS_V6 = (
    ("b1_h1_8", 1, 8),
    ("b2_h9_16", 9, 16),
)


def make_s16_dir2b_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    tx_cal: np.ndarray,
    cal_yr: dict[int, np.ndarray],
    Y_mat: np.ndarray,
    s_vec: np.ndarray,
    o_vec: np.ndarray,
    h_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal Per-Family Direct features (sales <= origin `o`, known covariates at `t = o + h`)."""
    k = s_vec
    o = o_vec
    h = h_vec
    t = o + h
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cf = panel.cluster_fam_codes[k]
    cl = panel.cluster_codes[k]
    n_d = panel.n_days

    # 1. Origin snapshot lags (raw panel.y, NO pre-launch masking!)
    d14_o = np.maximum(o[:, None] - np.arange(0, 14, dtype=np.int32)[None, :], 0)
    y_snap = Y_mat[k[:, None], d14_o]
    d28_o = np.maximum(o[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    y28_o = Y_mat[k[:, None], d28_o]

    avg7 = row_mean(y_snap[:, :7], 0.0)
    avg14 = row_mean(y_snap, avg7)
    avg28 = row_mean(y28_o, avg14)
    med28 = row_median(y28_o, avg28)
    std28 = np.sqrt(row_mean((y28_o - avg28[:, None]) ** 2, 0.0))

    # 2. Same-weekday-of-target lags strictly <= origin o
    k_wk = ((h + 6) // 7).astype(np.int32)
    sw_d = np.column_stack([np.maximum(t - 7 * (k_wk + j), 0) for j in range(8)])
    sw_v = Y_mat[k[:, None], sw_d]
    sw_mean = row_mean(sw_v, avg28)
    sw_med = row_median(sw_v, med28)
    ew = (0.60 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw_v), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_v)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)

    # Local dynamic anchor (tracks 2017 regime smoothly without 2yr mean reversion!)
    anc_local = (0.50 * sw_ema + 0.30 * sw_med + 0.20 * avg28).astype(np.float32)

    nz7 = nonzero_rate(y_snap[:, :7], 0.0)
    nz28 = nonzero_rate(y28_o, 0.0)
    nz_sw = nonzero_rate(sw_v, 0.0)
    dsls_o = panel.dsls[k, o]

    # 3. Cross-sectional origin momentum (family_daily, cluster_fam_daily, store_daily strictly <= o!)
    fam_o = panel.family_daily[fam[:, None], d14_o[:, :7]]
    fam_avg7 = row_mean(fam_o, avg7)
    fam_sw = row_mean(panel.family_daily[fam[:, None], sw_d[:, :4]], fam_avg7)
    cf_sw = row_mean(panel.cluster_fam_daily[cf[:, None], sw_d[:, :4]], fam_sw)
    st_o = row_mean(panel.store_daily[st[:, None], d14_o[:, :7]], avg7)
    st_sw = row_mean(panel.store_daily[st[:, None], sw_d[:, :4]], st_o)

    # 4. Month-aligned & Exact Leap-Year Calendar Annual Lags at target t
    pm1 = Y_mat[k, np.minimum(panel.prev_month_days[1][t], o)]
    pm2 = Y_mat[k, np.minimum(panel.prev_month_days[2][t], o)]
    pm3 = Y_mat[k, np.minimum(panel.prev_month_days[3][t], o)]

    y1_wk = np.where(t >= 375, Y_mat[k, np.maximum(t - 364, 0)], np.nan)
    y1_wk_p7 = np.where(t >= 375, Y_mat[k, np.maximum(t - 371, 0)], np.nan)
    y1_wk_m7 = np.where(t >= 375, Y_mat[k, np.maximum(t - 357, 0)], np.nan)
    y2_wk = np.where(t >= 735, Y_mat[k, np.maximum(t - 728, 0)], np.nan)

    c1 = cal_yr[1][t]
    c2 = cal_yr[2][t]
    c3 = cal_yr[3][t]
    y1_cal = np.where(c1 >= 0, Y_mat[k, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Y_mat[k, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Y_mat[k, np.maximum(c3, 0)], np.nan)

    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Y_mat[k[:, None], d_y1_pre], np.nan), np.nan)
    yoy_did_cal = y1_cal - y1_pre
    yoy_did_wk = y1_wk - y1_pre

    # 5. Known promo at target t + anticipation + episodes
    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, n_d - 1)
    t_p2 = np.minimum(t + 2, n_d - 1)
    t_p3 = np.minimum(t + 3, n_d - 1)
    pr0 = panel.promo[k, t]
    pr_sw4 = row_mean(panel.promo[k[:, None], sw_d[:, :4]], 0.0)
    pr_o7 = row_mean(panel.promo[k[:, None], d14_o[:, :7]], 0.0)
    sp0 = panel.store_promo_daily[st, t]
    sp_o7 = row_mean(panel.store_promo_daily[st[:, None], d14_o[:, :7]], 0.0)

    # 6. Strictly causal tx_cal_delta (ZERO rollout noise!) + origin tx level
    tx_d0 = tx_cal[st, t]
    tx_dm1 = tx_cal[st, t_m1]
    tx_dp1 = tx_cal[st, t_p1]
    tx_o7 = row_mean(panel.tx_log[st[:, None], d14_o[:, :7]], 0.0)
    tx_o28 = row_mean(panel.tx_log[st[:, None], d28_o], tx_o7)

    # 7. Calendar, Holiday, Puente, Oil, Sierra Sept-1 Countdown
    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_to_sep1 = panel.is_sierra[k] * in_b2s * ((doy - 244.0) / 30.0)
    t_yr = (t.astype(np.float32) - 700.0) / 365.25

    X = np.hstack([
        np.column_stack([h.astype(np.float32)]),
        y_snap[:, :10] - anc_local[:, None],
        sw_v[:, :6] - anc_local[:, None],
        np.column_stack([
            anc_local, avg7, avg14, avg28, med28, std28,
            avg7 - avg28, avg14 - avg28, sw_mean - anc_local, sw_med - anc_local, sw_ema - avg28,
            nz7, nz28, nz_sw, np.log1p(dsls_o),
            fam_sw - fam_avg7, cf_sw - fam_sw, st_sw - st_o,
            pm1 - anc_local, pm2 - anc_local, pm3 - anc_local,
            y1_wk - anc_local, y1_wk_p7 - anc_local, y1_wk_m7 - anc_local, y2_wk - anc_local,
            y1_cal - anc_local, y2_cal - anc_local, y3_cal - anc_local,
            yoy_did_cal, yoy_did_wk,
            pr0, pr0 - panel.promo[k, t_m1], pr0 - panel.promo[k, t_p1],
            pr0 - panel.promo[k, t_p2], pr0 - panel.promo[k, t_p3],
            pr0 - pr_sw4, pr0 - pr_o7, sp0 - sp_o7,
            aux.run_len[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            tx_d0, tx_d0 - tx_dm1, tx_d0 - tx_dp1, tx_o7 - tx_o28,
            panel.oil_ma7[o] / 50.0, (panel.oil_ma7[o] - panel.oil_ma28[o]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t],
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t],
            sierra_aug, sierra_to_sep1, t_yr,
            st.astype(np.float32), cl.astype(np.float32),
            panel.state_codes[k].astype(np.float32), panel.type_codes[k].astype(np.float32),
        ]),
    ]).astype(np.float32)
    return X, anc_local


def train_predict_step16_dir_2block_v6(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    tx_cal: np.ndarray | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 16 Pillar 1 2-Block Horizon-Specialized Per-Family Direct v6 Quad:
      - `results/step16_dir2b_lgbm_l2_{fold}.csv`
      - `results/step16_dir2b_lgbm_h_{fold}.csv`
      - `results/step16_dir2b_xgb_h_{fold}.csv`
      - `results/step16_dir2b_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step16_dir2b_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 16 Dir-2Block-v6 -> nạp từ cache!", flush=True)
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

    # Raw panel.y strictly <= cutoff (NO pre-launch masking -> orthogonal to Step 11-15!)
    Y_mat = panel.y.copy().astype(np.float32)
    Y_mat[:, cutoff + 1 :] = np.nan

    if tx_cal is None:
        tx_cal = fit_tx_calendar_delta(panel, cutoff, smoke=smoke)
    cal_yr = _build_calendar_year_lookup(panel)

    # Dense recent + anniversary origins
    if smoke:
        orig_arr = np.array(sorted(set(list(range(cutoff - 16, max(60, cutoff - 180), -24)) + [cutoff - 8])), dtype=np.int32)
    else:
        base_o = list(range(cutoff - 16, max(60, cutoff - 380), -8)) + list(range(cutoff - 395, 60, -21))
        recent_o = [o for o in (cutoff - 4, cutoff - 8, cutoff - 12) if o >= 60]
        anniv_o = [o for o in range(cutoff - 350, max(60, cutoff - 390), -7)]
        orig_arr = np.array(sorted(set(base_o + recent_o + anniv_o)), dtype=np.int32)

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1

    for b_idx, (b_name, h_lo, h_hi) in enumerate(HORIZON_BLOCKS_V6):
        h_arr = np.arange(h_lo, h_hi + 1, dtype=np.int32)
        o_p = np.repeat(orig_arr, len(h_arr))
        h_p = np.tile(h_arr, len(orig_arr))
        t_p = o_p + h_p
        ok = (t_p <= cutoff) & ((t_p < panel.eq_start) | (t_p > panel.eq_end))
        o_p, h_p, t_p = o_p[ok], h_p[ok], t_p[ok]

        tb = time.time()
        for fam_id in range(n_fams):
            fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
            # Exclude never-sold series from training to keep residual clean
            act_s = fam_s[~never_sold[fam_s]]
            if len(act_s) == 0:
                continue

            s_grid = np.repeat(act_s, len(o_p))
            o_grid = np.tile(o_p, len(act_s))
            h_grid = np.tile(h_p, len(act_s))
            t_grid = np.tile(t_p, len(act_s))
            y_grid = Y_mat[s_grid, t_grid]
            valid = np.isfinite(y_grid)
            if valid.sum() < 20:
                continue

            s_tr, o_tr, h_tr, t_tr = s_grid[valid], o_grid[valid], h_grid[valid], t_grid[valid]
            y_raw_tr = y_grid[valid].astype(np.float32)
            w_tr = annual_peak_weights(cutoff - t_tr).astype(np.float32)

            X_tr, anc_tr = make_s16_dir2b_features(panel, aux, tx_cal, cal_yr, Y_mat, s_tr, o_tr, h_tr)
            y_tr = np.clip(y_raw_tr - anc_tr, -4.0, 4.0).astype(np.float32)

            m_fb = (f_va == fam_id) & (ld_va >= h_lo) & (ld_va <= h_hi)
            s_vf = s_va[m_fb]
            o_vf = np.full(len(s_vf), cutoff, dtype=np.int32)
            h_vf = ld_va[m_fb]
            X_va, anc_va = make_s16_dir2b_features(panel, aux, tx_cal, cal_yr, Y_mat, s_vf, o_vf, h_vf)

            seed_off = b_idx * 1000 + fam_id
            if need_map["lgbm_l2"]:
                m_l2 = lgb.LGBMRegressor(
                    objective="regression",
                    n_estimators=55 if smoke else 220,
                    learning_rate=0.08 if smoke else 0.048,
                    num_leaves=31,
                    min_child_samples=35,
                    max_bin=127,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.72,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
                    random_state=16100 + seed_off,
                    n_jobs=-1,
                    verbosity=-1,
                )
                m_l2.fit(X_tr, y_tr, sample_weight=w_tr)
                preds_log["lgbm_l2"][m_fb] = np.maximum(anc_va + np.clip(m_l2.predict(X_va), -4.0, 4.0), 0.0)

            if need_map["lgbm_h"]:
                m_lh = lgb.LGBMRegressor(
                    objective="huber",
                    alpha=1.2,
                    n_estimators=55 if smoke else 220,
                    learning_rate=0.08 if smoke else 0.050,
                    num_leaves=31,
                    min_child_samples=35,
                    max_bin=127,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.72,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
                    random_state=16200 + seed_off,
                    n_jobs=-1,
                    verbosity=-1,
                )
                m_lh.fit(X_tr, y_tr, sample_weight=w_tr)
                preds_log["lgbm_h"][m_fb] = np.maximum(anc_va + np.clip(m_lh.predict(X_va), -4.0, 4.0), 0.0)

            if need_map["xgb_h"]:
                m_x = xgb.XGBRegressor(
                    objective="reg:pseudohubererror",
                    huber_slope=1.2,
                    tree_method="hist",
                    max_bin=128,
                    n_estimators=55 if smoke else 180,
                    learning_rate=0.08 if smoke else 0.052,
                    max_depth=6,
                    min_child_weight=25,
                    subsample=0.80,
                    colsample_bytree=0.72,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
                    random_state=16300 + seed_off,
                    n_jobs=-1,
                    verbosity=0,
                )
                m_x.fit(X_tr, y_tr, sample_weight=w_tr)
                preds_log["xgb_h"][m_fb] = np.maximum(anc_va + np.clip(m_x.predict(X_va), -4.0, 4.0), 0.0)

            if need_map["cat_h"]:
                m_c = CatBoostRegressor(
                    loss_function="Huber:delta=1.2",
                    iterations=70 if smoke else 240,
                    learning_rate=0.10 if smoke else 0.065,
                    depth=6,
                    l2_leaf_reg=6.0,
                    border_count=64,
                    random_seed=16400 + seed_off,
                    thread_count=-1,
                    verbose=False,
                    allow_writing_files=False,
                )
                m_c.fit(np.nan_to_num(X_tr, nan=0.0), y_tr, sample_weight=w_tr)
                preds_log["cat_h"][m_fb] = np.maximum(anc_va + np.clip(m_c.predict(np.nan_to_num(X_va, nan=0.0)), -4.0, 4.0), 0.0)

        print(f"  {fold:10s} | Step 16 Dir-2Block-v6 [{b_name}] 33/33 families ({time.time() - tb:.1f}s)", flush=True)

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step16_dir2b_{k}_{fold}"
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
                f"  ==> {fold:10s} [s16_d2b_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S16_DIR2B_V6  ] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 16 Dir-2Block-v6 sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
