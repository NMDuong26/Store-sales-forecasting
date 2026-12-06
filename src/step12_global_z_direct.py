"""Step 12 (Pillar 2): Global Pooled Prelaunch-Clean Z-Space Direct-Stacked Multi-Horizon Quad (`Global-Z-Direct`).

Directly crushes the `h = 9..16` recursive compounding wall with ZERO recursive rollout AND 33x
cross-family data pooling (~2.2M stacked `(series, origin, h=1..16)` clean Z-score rows!):
  - ZERO recursive rollout: predicts target day `t = orig + h` directly from strictly causal lags
    `<= orig` + exact target-weekday 8-week history + leap-year calendar `cal_yr[1,2,3]` + known
    future `promo(t)` + same-day `tx_hat(t)`.
  - Massive data richness (`~2.2M` rows) + deep trees (`num_leaves=127` / `depth=7`) + native
    categoricals (`family, store, cluster, state, type`) learn sharp `(h x family x holiday x tx)`
    interactions with ZERO data starvation and ZERO cross-family linear blur!
  - 4 Drift-Free Diverse Engines (NO Extra-Trees):
      - `lgbm_h`   (LightGBM Huber 1.8, `num_leaves=127`)
      - `lgbm_l2`  (LightGBM L2 regression, `num_leaves=127`)
      - `xgb_h`    (XGBoost Pseudo-Huber 1.8, `max_depth=7`, native categoricals)
      - `cat_h`    (CatBoost Huber 1.8, `depth=7`, native categoricals)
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
from .step12_global_z_rec import CAT_NAMES, _to_cat_pool, _to_xgb_df


def make_global_dir_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Z_base: np.ndarray,
    s_vec: np.ndarray,
    orig_vec: np.ndarray,
    h_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(X_num_f32, X_cat_i32)` for strictly causal non-recursive Direct-Stacked prediction."""
    k = s_vec
    orig = orig_vec
    h = h_vec
    t = orig + h
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    offs = np.array([0, 1, 2, 3, 6, 7, 13, 14], dtype=np.int32)
    z_snap = Z_base[k[:, None], np.maximum(orig[:, None] - offs[None, :], 0)]
    d7_o = np.maximum(orig[:, None] - np.arange(0, 7, dtype=np.int32)[None, :], 0)
    d28_o = np.maximum(orig[:, None] - np.arange(0, 28, dtype=np.int32)[None, :], 0)
    z7_o = Z_base[k[:, None], d7_o]
    z28_o = Z_base[k[:, None], d28_o]
    avg7 = row_mean(z7_o, 0.0)
    avg28 = row_mean(z28_o, avg7)
    z_zero_thr = (1e-4 - st_z.mu_s[k]) / st_z.sd_s[k]
    nz14 = np.nanmean((z28_o[:, :14] > z_zero_thr[:, None]).astype(np.float32), axis=1)
    nz28 = np.nanmean((z28_o > z_zero_thr[:, None]).astype(np.float32), axis=1)

    fl = ((h + 6) // 7) * 7
    sw_d = np.maximum((t - fl)[:, None] - 7 * np.arange(0, 8, dtype=np.int32)[None, :], 0)
    sw_v = Z_base[k[:, None], sw_d]
    sw_mean = row_mean(sw_v, avg28)
    sw_med = row_median(sw_v, sw_mean)
    ew = (0.50 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw_v), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw_v)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)
    pr_sw4 = row_mean(st_z.pr_z[k[:, None], sw_d[:, :4]], 0.0)

    pm1_d = panel.prev_month_days[1][t]
    pm2_d = panel.prev_month_days[2][t]
    pm1 = np.where(pm1_d <= orig, Z_base[k, np.minimum(pm1_d, orig)], np.nan)
    pm2 = np.where(pm2_d <= orig, Z_base[k, np.minimum(pm2_d, orig)], np.nan)
    y1_wk = np.where((t >= 375) & (t - 364 <= orig), Z_base[k, np.maximum(t - 364, 0)], np.nan)
    y2_wk = np.where(t >= 735, Z_base[k, np.maximum(t - 728, 0)], np.nan)
    c1 = st_z.cal_yr[1][t]
    c2 = st_z.cal_yr[2][t]
    c3 = st_z.cal_yr[3][t]
    y1_cal = np.where((c1 >= 0) & (c1 <= orig), Z_base[k, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Z_base[k, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Z_base[k, np.maximum(c3, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Z_base[k[:, None], d_y1_pre], np.nan), np.nan)

    t_m1 = np.maximum(t - 1, 0)
    t_p1 = np.minimum(t + 1, st_z.end_h)
    t_p2 = np.minimum(t + 2, st_z.end_h)
    t_m7 = np.maximum(t - 7, 0)
    pr0 = st_z.pr_z[k, t]
    pr_ma7 = st_z.pr_ma7_c[k, t]
    pr_ma28 = st_z.pr_ma28_c[k, t]
    tx0 = st_z.tx_z[st, t]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d7_o], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28_o], tx_avg7)

    doy = panel.doy_arr[t]
    dow = panel.dow_arr[t].astype(np.float32)
    md = panel.month_day[t].astype(np.float32)
    dte = panel.days_to_eom[t].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_cd = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (t.astype(np.float32) - 700.0) / 365.25
    age_l = np.log1p(np.maximum(t - st_z.first_pos[k], 0).astype(np.float32))

    X_num = np.hstack([
        np.column_stack([h.astype(np.float32), (h <= 7).astype(np.float32)]),
        z_snap,
        sw_v,
        np.column_stack([
            avg7, avg28, avg7 - avg28, nz14, nz28, sw_mean, sw_med, sw_ema, sw_ema - avg28,
            pm1, pm2, y1_wk, y2_wk, y1_cal, y2_cal, y3_cal, y1_cal - y1_pre, y1_wk - y1_pre,
            pr0, pr0 - st_z.pr_z[k, t_m1], pr0 - st_z.pr_z[k, t_p1], pr0 - st_z.pr_z[k, t_p2], pr0 - pr_sw4,
            pr_ma7, pr_ma28, pr0 - pr_ma7, pr0 - pr_ma28, aux.run_len[k, t], aux.promo_start[k, t], aux.promo_end[k, t],
            st_z.fp_del[fam, t], st_z.sp_del[st, t],
            tx0, tx0 - st_z.tx_z[st, t_m1], tx0 - st_z.tx_z[st, t_m7], tx0 - tx_avg7, tx0 - tx_avg28,
            panel.oil_ma7[t] / 50.0, (panel.oil_ma7[t] - panel.oil_ma28[t]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[t].astype(np.float32), panel.days_since_payday[t],
            panel.national_day[t], panel.local_day[st, t], panel.national_event[t],
            panel.is_pre_nat_holiday[t], panel.is_post_nat_holiday[t],
            panel.is_puente_sat[t], panel.is_puente_sun[t], sierra_aug, sierra_cd, t_yr, age_l,
            st_z.mu_s[k], st_z.sd_s[k],
        ]),
    ]).astype(np.float32)

    X_cat = np.column_stack([
        fam, st, cl, panel.state_codes[k], panel.type_codes[k],
    ]).astype(np.int32)
    return X_num, X_cat


def train_predict_step12_global_z_direct(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 12 Pillar 2 Global Pooled Prelaunch-Clean Z-Space Direct-Stacked Quad:
      - `results/step12_gz_dir_lgbm_h_{fold}.csv`
      - `results/step12_gz_dir_lgbm_l2_{fold}.csv`
      - `results/step12_gz_dir_xgb_h_{fold}.csv`
      - `results/step12_gz_dir_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_h", "lgbm_l2", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step12_gz_dir_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 12 Global-Z Direct-Stacked -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t0 = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0

    if st_z is None:
        st_z = build_prelaunch_clean_z_state(panel, cutoff, smoke=smoke)
    Z_base = st_z.Z_full.copy()
    Z_base[:, cutoff + 1 :] = np.nan

    if smoke:
        orig_arr = np.array(sorted(set(list(range(cutoff - 16, max(60, cutoff - 180), -30)) + [cutoff - 8])), dtype=np.int32)
    else:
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
    y_grid = Z_base[s_grid, t_grid]
    valid = np.isfinite(y_grid) & (t_grid >= st_z.first_pos[s_grid])

    s_tr, o_tr, h_tr, t_tr = s_grid[valid], o_grid[valid], h_grid[valid], t_grid[valid]
    y_tr = np.clip(y_grid[valid], -4.5, 7.5).astype(np.float32)
    w_tr = annual_peak_weights(cutoff - t_tr).astype(np.float32)

    X_num, X_cat = make_global_dir_features(panel, aux, st_z, Z_base, s_tr, o_tr, h_tr)
    Xn_va, Xc_va = make_global_dir_features(panel, aux, st_z, Z_base, s_va, np.full(len(s_va), cutoff, dtype=np.int32), ld_va)
    n_num = X_num.shape[1]
    cat_bounds = [
        int(panel.family_codes.max()) + 1,
        len(panel.store_index),
        int(panel.cluster_codes.max()) + 1,
        int(panel.state_codes.max()) + 1,
        int(panel.type_codes.max()) + 1,
    ]
    print(f"  {fold:10s} | [Step12 Global-Z-Dir] X_tr=({len(y_tr):,d}, {n_num}+{len(CAT_NAMES)}cat, {len(orig_arr)} origins) ({time.time()-t0:.1f}s)", flush=True)

    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    def _finish(k: str, z_hat: np.ndarray) -> pd.DataFrame:
        z_hat = np.clip(z_hat, -4.5, 7.5)
        p_log = np.maximum(st_z.mu_s[s_va] + st_z.sd_s[s_va] * z_hat, 0.0)
        p_log[never_sold[s_va]] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step12_gz_dir_{k}_{fold}"
        df_o = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
        if not smoke:
            tmp = paths[k].with_suffix(".tmp")
            df_o.to_csv(tmp, index=False)
            tmp.replace(paths[k])
        if act is not None:
            sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
            sc_e = float(np.sqrt(np.mean((p_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)))
            sc_l = float(np.sqrt(np.mean((p_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)))
            print(
                f"  ==> {fold:10s} [gz_dir_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        return df_o

    if need_map["lgbm_h"] or need_map["lgbm_l2"]:
        X_lgb = np.hstack([X_num, X_cat.astype(np.float32)])
        X_lgb_va = np.hstack([Xn_va, Xc_va.astype(np.float32)])
        cat_cols = list(range(n_num, n_num + len(CAT_NAMES)))
        if need_map["lgbm_h"]:
            m_lh = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.8,
                n_estimators=80 if smoke else 700,
                learning_rate=0.08 if smoke else 0.050,
                num_leaves=63 if smoke else 127,
                min_child_samples=80,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=1.0,
                reg_lambda=8.0,
                random_state=13011,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_lgb, y_tr, sample_weight=w_tr, categorical_feature=cat_cols)
            out_dfs["lgbm_h"] = _finish("lgbm_h", m_lh.predict(X_lgb_va))
            del m_lh
        if need_map["lgbm_l2"]:
            m_l2 = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=80 if smoke else 700,
                learning_rate=0.08 if smoke else 0.045,
                num_leaves=63 if smoke else 127,
                min_child_samples=80,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=1.0,
                reg_lambda=8.0,
                random_state=13012,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_lgb, y_tr, sample_weight=w_tr, categorical_feature=cat_cols)
            out_dfs["lgbm_l2"] = _finish("lgbm_l2", m_l2.predict(X_lgb_va))
            del m_l2
        del X_lgb, X_lgb_va

    if need_map["xgb_h"]:
        df_x = _to_xgb_df(X_num, X_cat, cat_bounds)
        m_x = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=1.8,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            max_bin=128,
            n_estimators=70 if smoke else 420,
            learning_rate=0.08 if smoke else 0.052,
            max_depth=6 if smoke else 7,
            min_child_weight=60,
            subsample=0.80,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=13013,
            n_jobs=-1,
            verbosity=0,
        )
        m_x.fit(df_x, y_tr, sample_weight=w_tr)
        del df_x
        out_dfs["xgb_h"] = _finish("xgb_h", m_x.predict(_to_xgb_df(Xn_va, Xc_va, cat_bounds)))
        del m_x

    if need_map["cat_h"]:
        pool_tr = _to_cat_pool(X_num, X_cat, y=y_tr, w=w_tr)
        m_c = CatBoostRegressor(
            loss_function="Huber:delta=1.8",
            iterations=90 if smoke else 500,
            learning_rate=0.10 if smoke else 0.075,
            depth=6,
            l2_leaf_reg=8.0,
            border_count=64,
            one_hot_max_size=60,
            random_seed=13014,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )
        m_c.fit(pool_tr)
        del pool_tr
        out_dfs["cat_h"] = _finish("cat_h", m_c.predict(_to_cat_pool(Xn_va, Xc_va)))
        del m_c

    for k in keys:
        if k not in out_dfs:
            out_dfs[k] = pd.read_csv(paths[k])

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [GZ_DIR_QUAD   ] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 12 Global-Z-Direct sau {time.time()-t0:.1f}s\n", flush=True)
    return out_dfs
