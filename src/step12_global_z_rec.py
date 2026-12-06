"""Step 12 (Pillar 1): Global Pooled Prelaunch-Clean Z-Space Recursive Quad-Engine (`Global-Z-Rec`).

Breaks the 33-separate-small-model bottleneck with 33x cross-family data pooling (~1.44M clean
Z-score rows!) while remaining 100% feedback-free and zero-drift:
  - Pools ALL 1,782 store-family series into one unified Prelaunch-Clean Per-Series Z-Space
    (`250,887` fake pre-launch zeros causally masked -> mean 0, std 1 per series!).
  - Deep trees (`num_leaves=127` / `depth=7`) + native categoricals (`family, store, cluster,
    state, type`) learn universal Holiday, Puente, Payday, Oil, and Same-Day `tx_hat` elasticities
    across all 33 families while specializing cleanly for SCHOOL / GROCERY II / LADIESWEAR!
  - ZERO live cross-store hierarchy feedback (eliminates Step 9/10/11 +0.012 late-horizon drift!).
  - 4 Drift-Free Diverse Engines (NO Extra-Trees):
      - `lgbm_l2`  (LightGBM L2 regression, `num_leaves=127`)
      - `lgbm_h`   (LightGBM Huber 1.8, `num_leaves=127`)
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
from catboost import CatBoostRegressor, Pool

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean
from .step5_anchor_free_fullhist import compute_step5_aux
from .step11_clean_prelaunch_pfz import build_prelaunch_clean_z_state

CAT_NAMES = ("fam_c", "st_c", "cl_c", "state_c", "type_c")


def make_global_rec_features(
    panel: SimpleNamespace,
    aux: SimpleNamespace,
    st_z: SimpleNamespace,
    Z_mat: np.ndarray,
    s_vec: np.ndarray,
    d_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(X_num_f32, X_cat_i32)` for Global Pooled Prelaunch-Clean Z-Space Recursive rollout."""
    k = s_vec
    d = d_vec
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cl = panel.cluster_codes[k]

    d14 = np.maximum(d[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    lags14 = Z_mat[k[:, None], d14]
    d28 = np.maximum(d[:, None] - np.arange(1, 29, dtype=np.int32)[None, :], 0)
    z28 = Z_mat[k[:, None], d28]
    wk_d = np.maximum(d[:, None] - np.array([21, 28, 35, 42, 49, 56], dtype=np.int32)[None, :], 0)
    wk_lags = Z_mat[k[:, None], wk_d]

    avg7 = row_mean(lags14[:, :7], 0.0)
    avg14 = row_mean(lags14, avg7)
    avg28 = row_mean(z28, avg14)
    sw8 = np.column_stack([lags14[:, 6], lags14[:, 13], wk_lags])
    sw_mean = row_mean(sw8, avg28)
    ew = (0.55 ** np.arange(8, dtype=np.float32))[None, :]
    wm = np.where(np.isfinite(sw8), ew, 0.0)
    sw_ema = np.where(wm.sum(1) > 0, (wm * np.nan_to_num(sw8)).sum(1) / np.maximum(wm.sum(1), 1e-8), sw_mean)
    z_zero_thr = (1e-4 - st_z.mu_s[k]) / st_z.sd_s[k]
    nz7 = np.nanmean((lags14[:, :7] > z_zero_thr[:, None]).astype(np.float32), axis=1)
    nz28 = np.nanmean((z28 > z_zero_thr[:, None]).astype(np.float32), axis=1)

    pm1 = Z_mat[k, panel.prev_month_days[1][d]]
    pm2 = Z_mat[k, panel.prev_month_days[2][d]]
    pm3 = Z_mat[k, panel.prev_month_days[3][d]]
    y1_wk = np.where(d >= 375, Z_mat[k, np.maximum(d - 364, 0)], np.nan)
    y2_wk = np.where(d >= 735, Z_mat[k, np.maximum(d - 728, 0)], np.nan)
    c1 = st_z.cal_yr[1][d]
    c2 = st_z.cal_yr[2][d]
    c3 = st_z.cal_yr[3][d]
    y1_cal = np.where(c1 >= 0, Z_mat[k, np.maximum(c1, 0)], np.nan)
    y2_cal = np.where(c2 >= 0, Z_mat[k, np.maximum(c2, 0)], np.nan)
    y3_cal = np.where(c3 >= 0, Z_mat[k, np.maximum(c3, 0)], np.nan)
    d_y1_pre = np.maximum(np.maximum(c1, 0)[:, None] - np.arange(1, 15, dtype=np.int32)[None, :], 0)
    y1_pre = np.where(c1 >= 14, row_mean(Z_mat[k[:, None], d_y1_pre], np.nan), np.nan)

    d_m1 = np.maximum(d - 1, 0)
    d_p1 = np.minimum(d + 1, st_z.end_h)
    d_p2 = np.minimum(d + 2, st_z.end_h)
    d_m7 = np.maximum(d - 7, 0)
    pr0 = st_z.pr_z[k, d]
    pr_ma7 = st_z.pr_ma7_c[k, d]
    pr_ma28 = st_z.pr_ma28_c[k, d]
    tx0 = st_z.tx_z[st, d]
    tx_avg7 = row_mean(st_z.tx_z[st[:, None], d14[:, :7]], 0.0)
    tx_avg28 = row_mean(st_z.tx_z[st[:, None], d28], tx_avg7)

    doy = panel.doy_arr[d]
    dow = panel.dow_arr[d].astype(np.float32)
    md = panel.month_day[d].astype(np.float32)
    dte = panel.days_to_eom[d].astype(np.float32)
    in_b2s = ((doy >= 200) & (doy <= 265)).astype(np.float32)
    sierra_aug = panel.is_sierra[k] * in_b2s
    sierra_cd = sierra_aug * ((doy - 244.0) / 30.0)
    t_yr = (d.astype(np.float32) - 700.0) / 365.25
    age_l = np.log1p(np.maximum(d - st_z.first_pos[k], 0).astype(np.float32))

    X_num = np.hstack([
        lags14,
        wk_lags,
        np.column_stack([
            avg7, avg14, avg28, avg7 - avg14, avg7 - avg28, sw_mean, sw_ema, nz7, nz28,
            pm1, pm2, pm3, y1_wk, y2_wk, y1_cal, y2_cal, y3_cal, y1_cal - y1_pre, y1_wk - y1_pre,
            pr0, pr0 - st_z.pr_z[k, d_m1], pr0 - st_z.pr_z[k, d_p1], pr0 - st_z.pr_z[k, d_p2], pr0 - st_z.pr_z[k, d_m7],
            pr_ma7, pr_ma28, pr0 - pr_ma7, pr0 - pr_ma28, aux.run_len[k, d], aux.promo_start[k, d], aux.promo_end[k, d],
            st_z.fp_del[fam, d], st_z.sp_del[st, d],
            tx0, tx0 - st_z.tx_z[st, d_m1], tx0 - st_z.tx_z[st, d_m7], tx0 - tx_avg7, tx0 - tx_avg28,
            panel.oil_ma7[d] / 50.0, (panel.oil_ma7[d] - panel.oil_ma28[d]) / 10.0,
            dow, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            md, (md == 1).astype(np.float32), dte, (dte == 0).astype(np.float32),
            panel.is_payday[d].astype(np.float32), panel.days_since_payday[d],
            panel.national_day[d], panel.local_day[st, d], panel.national_event[d],
            panel.is_pre_nat_holiday[d], panel.is_post_nat_holiday[d],
            panel.is_puente_sat[d], panel.is_puente_sun[d], sierra_aug, sierra_cd, t_yr, age_l,
            st_z.mu_s[k], st_z.sd_s[k],
        ]),
    ]).astype(np.float32)

    X_cat = np.column_stack([
        fam, st, cl, panel.state_codes[k], panel.type_codes[k],
    ]).astype(np.int32)
    return X_num, X_cat


def _to_xgb_df(X_num: np.ndarray, X_cat: np.ndarray, cat_bounds: list[int]) -> pd.DataFrame:
    df = pd.DataFrame(X_num, columns=[f"f{i}" for i in range(X_num.shape[1])])
    for j, (cn, n_cat) in enumerate(zip(CAT_NAMES, cat_bounds)):
        df[cn] = pd.Categorical.from_codes(X_cat[:, j], categories=np.arange(n_cat, dtype=np.int32))
    return df


def _to_cat_pool(X_num: np.ndarray, X_cat: np.ndarray, y: np.ndarray | None = None, w: np.ndarray | None = None) -> Pool:
    df = pd.DataFrame(np.nan_to_num(X_num, nan=0.0), columns=[f"f{i}" for i in range(X_num.shape[1])])
    for j, cn in enumerate(CAT_NAMES):
        df[cn] = X_cat[:, j]
    cat_idx = list(range(X_num.shape[1], X_num.shape[1] + len(CAT_NAMES)))
    return Pool(df, label=y, weight=w, cat_features=cat_idx)


def train_predict_step12_global_z_rec(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_z: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 12 Pillar 1 Global Pooled Prelaunch-Clean Z-Space Recursive Quad:
      - `results/step12_gz_rec_lgbm_l2_{fold}.csv`
      - `results/step12_gz_rec_lgbm_h_{fold}.csv`
      - `results/step12_gz_rec_xgb_h_{fold}.csv`
      - `results/step12_gz_rec_cat_h_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm_l2", "lgbm_h", "xgb_h", "cat_h")
    paths = {k: res_dir / f"step12_gz_rec_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 4 file Step 12 Global-Z Recursive -> nạp từ cache!", flush=True)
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

    all_d = np.arange(45, cutoff + 1, dtype=np.int32)
    all_d = all_d[(all_d < panel.eq_start) | (all_d > panel.eq_end)]
    if smoke:
        tr_days = all_d[all_d >= max(45, cutoff - 180)][::3]
    else:
        d_old = all_d[all_d < cutoff - 420][::2]
        d_rec = all_d[all_d >= cutoff - 420]
        tr_days = np.concatenate([d_old, d_rec])

    s_grid = np.repeat(np.arange(panel.n_series, dtype=np.int32), len(tr_days))
    d_grid = np.tile(tr_days, panel.n_series)
    y_grid = Z_base[s_grid, d_grid]
    valid = np.isfinite(y_grid) & (d_grid >= st_z.first_pos[s_grid])
    s_tr, d_tr = s_grid[valid], d_grid[valid]
    y_tr = np.clip(y_grid[valid], -4.5, 7.5).astype(np.float32)
    w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)

    X_num, X_cat = make_global_rec_features(panel, aux, st_z, Z_base, s_tr, d_tr)
    n_num = X_num.shape[1]
    cat_bounds = [
        int(panel.family_codes.max()) + 1,
        len(panel.store_index),
        int(panel.cluster_codes.max()) + 1,
        int(panel.state_codes.max()) + 1,
        int(panel.type_codes.max()) + 1,
    ]
    print(f"  {fold:10s} | [Step12 Global-Z-Rec] X_tr=({len(y_tr):,d}, {n_num}+{len(CAT_NAMES)}cat) ({time.time()-t0:.1f}s)", flush=True)

    all_s = np.arange(panel.n_series, dtype=np.int32)
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    def _roll_global(predict_fn) -> np.ndarray:
        Z_sim = Z_base.copy()
        pmat = np.zeros((panel.n_series, HORIZON), dtype=np.float64)
        for hi in range(HORIZON):
            dt = cutoff + 1 + hi
            Xn, Xc = make_global_rec_features(panel, aux, st_z, Z_sim, all_s, np.full(panel.n_series, dt, dtype=np.int32))
            zh = np.clip(predict_fn(Xn, Xc), -4.5, 7.5)
            yh = np.maximum(st_z.mu_s + st_z.sd_s * zh, 0.0)
            yh[never_sold] = 0.0
            pmat[:, hi] = yh
            Z_sim[:, dt] = (yh - st_z.mu_s) / st_z.sd_s
        return pmat[s_va, ld_va - 1]

    def _save_and_log(k: str, p_log: np.ndarray) -> pd.DataFrame:
        p_log = np.maximum(p_log, 0.0)
        p_log[never_sold[s_va]] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step12_gz_rec_{k}_{fold}"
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
                f"  ==> {fold:10s} [gz_rec_{k:7s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        return df_o

    # LightGBM engines share one combined matrix
    if need_map["lgbm_l2"] or need_map["lgbm_h"]:
        X_lgb = np.hstack([X_num, X_cat.astype(np.float32)])
        cat_cols = list(range(n_num, n_num + len(CAT_NAMES)))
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
                random_state=12011,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l2.fit(X_lgb, y_tr, sample_weight=w_tr, categorical_feature=cat_cols)
            out_dfs["lgbm_l2"] = _save_and_log("lgbm_l2", _roll_global(lambda xn, xc: m_l2.predict(np.hstack([xn, xc.astype(np.float32)]))))
            del m_l2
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
                random_state=12012,
                n_jobs=-1,
                verbosity=-1,
            )
            m_lh.fit(X_lgb, y_tr, sample_weight=w_tr, categorical_feature=cat_cols)
            out_dfs["lgbm_h"] = _save_and_log("lgbm_h", _roll_global(lambda xn, xc: m_lh.predict(np.hstack([xn, xc.astype(np.float32)]))))
            del m_lh
        del X_lgb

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
            random_state=12013,
            n_jobs=-1,
            verbosity=0,
        )
        m_x.fit(df_x, y_tr, sample_weight=w_tr)
        del df_x
        out_dfs["xgb_h"] = _save_and_log("xgb_h", _roll_global(lambda xn, xc: m_x.predict(_to_xgb_df(xn, xc, cat_bounds))))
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
            random_seed=12014,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )
        m_c.fit(pool_tr)
        del pool_tr
        out_dfs["cat_h"] = _save_and_log("cat_h", _roll_global(lambda xn, xc: m_c.predict(_to_cat_pool(xn, xc))))
        del m_c

    for k in keys:
        if k not in out_dfs:
            out_dfs[k] = pd.read_csv(paths[k])

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [GZ_REC_QUAD   ] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 12 Global-Z-Rec sau {time.time()-t0:.1f}s\n", flush=True)
    return out_dfs
