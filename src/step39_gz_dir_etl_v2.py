"""Step 39 (Pillar 2): Global Pooled ETL-V2 Z-Space Direct-16 Triple (`P39_GZ_DIR_ETL_V2`, ZERO `st24`).

Directly upgrades our `#1` most irreplaceable pillar (`GD_PLUS`, `+1.82 bps` LOPO CV3 impact):
  - Applies strictly causal `ETL-Cleaned Panel V2` (`129,353` family-wide ETL outage zeros + `185` repealed
    Sunday liquor-ban zeros masked -> NaN strictly <= cutoff) on top of 3.3-year `prelaunch_clean_z`
    normalization (ZERO `st24`, ZERO `mu_365` mean_log inflation!).
  - Appends full Cross-Store & Store-Total Future Promo Wave (`fam_pr[t, t±1, t-7]`, `store_pr[t, t-7]`,
    `pr0 - fam_pr[t]`) known for all 16 future days.
  - 3 Superior Second-Order / Symmetric Direct-16 Engines (ZERO recursive drift, ~2.2M pooled rows):
      - `xgb_h`:    Pseudo-Huber `1.8`, `depth=7`, `n=420`, native categoricals
      - `xgb_soft`: Wide Pseudo-Huber `3.2`, `depth=6`, `n=450`, native categoricals (bridges to exact RMSLE!)
      - `cat_h`:    Symmetric Oblivious Huber `1.8`, `depth=7`, `iterations=520`, native categoricals
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5
from .step5_anchor_free_fullhist import compute_step5_aux
from .step11_clean_prelaunch_pfz import build_prelaunch_clean_z_state
from .step12_global_z_direct import make_global_dir_features
from .step12_global_z_rec import _to_cat_pool, _to_xgb_df
from .step31_clean_panel_v2 import apply_etl_clean_v2
from .step32_pf_etl_v2 import _precompute_cross_promo

KEYS_S39_GD = ("xgb_h", "xgb_soft", "cat_h")


def _append_cross_promo_features(
    X_num: np.ndarray,
    panel: SimpleNamespace,
    pr_mat: np.ndarray,
    fam_pr: np.ndarray,
    store_pr: np.ndarray,
    s_vec: np.ndarray,
    t_vec: np.ndarray,
    end_h: int,
) -> np.ndarray:
    fam = panel.family_codes[s_vec]
    st = panel.store_codes[s_vec]
    t_m1 = np.maximum(t_vec - 1, 0)
    t_p1 = np.minimum(t_vec + 1, end_h)
    t_m7 = np.maximum(t_vec - 7, 0)

    pr0 = pr_mat[s_vec, t_vec]
    fp0 = fam_pr[fam, t_vec]
    sp0 = store_pr[st, t_vec]
    extra = np.column_stack([
        fp0,
        fp0 - fam_pr[fam, t_m1],
        fp0 - fam_pr[fam, t_p1],
        fp0 - fam_pr[fam, t_m7],
        sp0,
        sp0 - store_pr[st, t_m7],
        pr0 - fp0,
    ]).astype(np.float32)
    return np.hstack([X_num, extra]).astype(np.float32)


def train_predict_step39_gz_dir_etl_v2(
    panel: SimpleNamespace,
    fold: str,
    aux: SimpleNamespace | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    if aux is None:
        aux = compute_step5_aux(panel)

    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0

    p_clean = apply_etl_clean_v2(panel, cutoff)
    st_z = build_prelaunch_clean_z_state(p_clean, cutoff, smoke=False)
    Z_base = st_z.Z_full.copy()
    Z_base[:, cutoff + 1 :] = np.nan

    end_h = st_z.end_h
    pr_mat, fam_pr, store_pr = _precompute_cross_promo(p_clean, end_h)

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

    X_num_b, X_cat = make_global_dir_features(p_clean, aux, st_z, Z_base, s_tr, o_tr, h_tr)
    X_num = _append_cross_promo_features(X_num_b, p_clean, pr_mat, fam_pr, store_pr, s_tr, t_tr, end_h)
    del X_num_b

    Xn_va_b, Xc_va = make_global_dir_features(p_clean, aux, st_z, Z_base, s_va, np.full(len(s_va), cutoff, dtype=np.int32), ld_va)
    Xn_va = _append_cross_promo_features(Xn_va_b, p_clean, pr_mat, fam_pr, store_pr, s_va, d_va, end_h)
    del Xn_va_b

    cat_bounds = [
        int(panel.family_codes.max()) + 1,
        len(panel.store_index),
        int(panel.cluster_codes.max()) + 1,
        int(panel.state_codes.max()) + 1,
        int(panel.type_codes.max()) + 1,
    ]
    if verbose:
        print(f"  [P39_GZ_DIR] {fold:8s} | X_tr=({len(y_tr):,d}, {X_num.shape[1]}+5cat) ({time.time()-t0:.1f}s)", flush=True)

    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    def _finish(k: str, z_hat: np.ndarray) -> pd.DataFrame:
        z_hat = np.clip(z_hat, -4.5, 7.5)
        p_log = np.maximum(st_z.mu_s[s_va] + st_z.sd_s[s_va] * z_hat, 0.0)
        p_log[never_sold[s_va]] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step39_gz_dir_etl_v2_{k}_{fold}"
        return pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})

    # 1. xgb_h & xgb_soft (reuse df_x!)
    df_x = _to_xgb_df(X_num, X_cat, cat_bounds)
    df_va = _to_xgb_df(Xn_va, Xc_va, cat_bounds)

    m_xh = xgb.XGBRegressor(
        objective="reg:pseudohubererror", huber_slope=1.8, tree_method="hist",
        enable_categorical=True, max_cat_to_onehot=4, max_bin=128,
        n_estimators=420, learning_rate=0.052, max_depth=7, min_child_weight=60,
        subsample=0.80, colsample_bytree=0.72, reg_alpha=1.0, reg_lambda=8.0,
        random_state=39011, n_jobs=4, verbosity=0,
    )
    m_xh.fit(df_x, y_tr, sample_weight=w_tr)
    out_dfs["xgb_h"] = _finish("xgb_h", m_xh.predict(df_va))
    del m_xh

    m_xs = xgb.XGBRegressor(
        objective="reg:pseudohubererror", huber_slope=3.2, tree_method="hist",
        enable_categorical=True, max_cat_to_onehot=4, max_bin=128,
        n_estimators=450, learning_rate=0.048, max_depth=6, min_child_weight=70,
        subsample=0.80, colsample_bytree=0.72, reg_alpha=1.2, reg_lambda=10.0,
        random_state=39012, n_jobs=4, verbosity=0,
    )
    m_xs.fit(df_x, y_tr, sample_weight=w_tr)
    out_dfs["xgb_soft"] = _finish("xgb_soft", m_xs.predict(df_va))
    del m_xs, df_x, df_va

    # 2. cat_h
    pool_tr = _to_cat_pool(X_num, X_cat, y=y_tr, w=w_tr)
    m_ch = CatBoostRegressor(
        loss_function="Huber:delta=1.8", iterations=520, learning_rate=0.075,
        depth=7, l2_leaf_reg=8.0, border_count=64, one_hot_max_size=60,
        random_seed=39013, thread_count=4, verbose=False, allow_writing_files=False,
    )
    m_ch.fit(pool_tr)
    del pool_tr
    out_dfs["cat_h"] = _finish("cat_h", m_ch.predict(_to_cat_pool(Xn_va, Xc_va)))
    del m_ch

    if verbose:
        dt = time.time() - t0
        if act is not None:
            scs = {k: float(np.sqrt(np.mean((np.log1p(out_dfs[k]["sales_pred"].to_numpy()) - act) ** 2))) for k in KEYS_S39_GD}
            tri = np.mean([np.log1p(out_dfs[k]["sales_pred"].to_numpy()) for k in KEYS_S39_GD], axis=0)
            tri_sc = float(np.sqrt(np.mean((tri - act) ** 2)))
            print(
                f"[P39_GZ_DIR ] {fold:10s} ({dt:5.1f}s) | "
                f"xgb_h={scs['xgb_h']:.5f} xgb_soft={scs['xgb_soft']:.5f} cat_h={scs['cat_h']:.5f} | "
                f"TRI={tri_sc:.5f} (bias={np.mean(tri - act):+.4f})",
                flush=True,
            )
        else:
            ml = float(np.mean([np.log1p(out_dfs[k]["sales_pred"].to_numpy()).mean() for k in KEYS_S39_GD]))
            print(f"[P39_GZ_DIR ] {fold:10s} ({dt:5.1f}s) | test mean_log={ml:.4f}", flush=True)
    return out_dfs
