"""Step 21 (Pillar 2): Pure Feedback-Free Post-Promo Per-Family 2-Stage Hurdle Recursive (`P21H`).

Directly upgrades our 7.1%-weight Hurdle pillar `S9` (which suffered negative 21D cosine `-0.075` due
to 2013 fake `promo=0` + live cross-store hierarchy bleed!) into a clean Post-Promo 2-Stage Hurdle:
  1. 100% Pure Per-Family, ZERO live hierarchy feedback, ZERO cross-series promo halo, ZERO pre-launch mask!
  2. Post-Promo-Launch history ONLY (`d >= max(485, cutoff - 700)`), shares `st_r` (`Step 2 tx_hat`) with Pillar 1.
  3. Adaptive Zero-Inflation Split per Family:
     - Zero-inflated families (`zero_rate >= 0.03`, ~20/33 families incl. `LINGERIE`, `SCHOOL`, `CELEBRATION`,
       `HARDWARE`, `AUTOMOTIVE`, `MAGAZINES`, `LADIESWEAR`, `PET SUPPLIES`, `BEAUTY`, `BOOKS`, `BABY CARE`):
         * Stage 1 (`p_pos`): Calibrated Binary Log-Loss `0.5*LGBMClassifier + 0.5*XGBClassifier` -> `P(y > 0 | X)`
         * Stage 2 (`y_pos`): 3 Conditional Regressors (`lgbm_h`, `xgb_h`, `cat_l2`) trained ONLY on `y > 0`
         * Exact Hurdle Expectation: `y_hat = p_pos * y_pos` (eliminates `max(0, y)` Jensen positive drift!)
     - Dense families (`zero_rate < 0.03`, ~13/33 families):
         * Direct tight-Huber (`0.8`) + RMSE regressors (`p_pos = 1.0`).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5
from .step5_anchor_free_fullhist import compute_step5_aux
from .step17_recent_pfz365 import build_recent_z365_state
from .step21_recent_pf_rawlog_rec import make_pf_rawlog_rec_features


def train_predict_step21_recent_pf_hurdle_rec(
    panel: SimpleNamespace,
    aux: SimpleNamespace | None,
    fold: str,
    st_r: SimpleNamespace | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Train & cache Step 21 Pillar 2 Pure Feedback-Free Post-Promo Per-Family 2-Stage Hurdle (`P21H`):
      - `results/step21_pf_hurdle_rec_lgbm_{fold}.csv`
      - `results/step21_pf_hurdle_rec_xgb_{fold}.csv`
      - `results/step21_pf_hurdle_rec_cat_{fold}.csv`
    """
    if aux is None:
        aux = compute_step5_aux(panel)

    res_dir = panel.results_dir
    keys = ("lgbm", "xgb", "cat")
    paths = {k: res_dir / f"step21_pf_hurdle_rec_{k}_{fold}.csv" for k in keys}
    need_map = {k: (smoke or force_retrain or (not paths[k].exists())) for k in keys}
    if not any(need_map.values()):
        print(f"{fold:10s} | Đã có đủ 3 file Step 21 PF-Hurdle-Rec -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(paths[k]) for k in keys}

    t_fold = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    f_va = panel.family_codes[s_va]
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)
    fut_days = np.arange(cutoff + 1, cutoff + HORIZON + 1, dtype=np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    if st_r is None:
        st_r = build_recent_z365_state(panel, cutoff, smoke=smoke)

    Y_full = panel.y.copy().astype(np.float32)
    Y_full[:, cutoff + 1 :] = np.nan

    d_start = max(485, cutoff - (240 if smoke else 700))
    all_d = np.arange(d_start, cutoff + 1, dtype=np.int32)
    all_d = all_d[(all_d < panel.eq_start) | (all_d > panel.eq_end)]
    if smoke:
        all_d = all_d[::2]

    n_va = len(ids)
    preds_log = {k: np.zeros(n_va, dtype=np.float64) for k in keys}
    n_fams = int(panel.family_codes.max()) + 1
    n_hurdle_fams = 0

    for fam_id in range(n_fams):
        fam_s = np.where(panel.family_codes == fam_id)[0].astype(np.int32)
        n_fs = len(fam_s)
        loc_all = np.arange(n_fs, dtype=np.int32)
        ns_f = never_sold[fam_s]

        Y_fam_base = Y_full[fam_s].copy()
        s_grid = np.repeat(fam_s, len(all_d))
        loc_grid = np.repeat(loc_all, len(all_d))
        d_grid = np.tile(all_d, n_fs)
        y_grid = Y_fam_base[loc_grid, d_grid]
        valid = np.isfinite(y_grid) & (~never_sold[s_grid])
        if valid.sum() < 20:
            continue

        s_tr, loc_tr, d_tr = s_grid[valid], loc_grid[valid], d_grid[valid]
        y_tr = np.maximum(y_grid[valid], 0.0).astype(np.float32)
        w_tr = annual_peak_weights(cutoff - d_tr).astype(np.float32)
        X_tr = make_pf_rawlog_rec_features(panel, aux, st_r, Y_fam_base, s_tr, loc_tr, d_tr)

        m_f = f_va == fam_id
        s_f_map = {int(s): i for i, s in enumerate(fam_s)}
        s_idx = np.array([s_f_map[int(s)] for s in s_va[m_f]], dtype=np.int32)
        h_idx = (ld_va[m_f] - 1).astype(np.int32)

        pos_mask = y_tr > 1e-4
        n_pos = int(pos_mask.sum())
        n_zero = len(y_tr) - n_pos
        use_hurdle = (n_zero / len(y_tr) >= 0.03) and (n_pos >= 50) and (n_zero >= 30)

        if use_hurdle:
            n_hurdle_fams += 1
            y_bin = pos_mask.astype(np.int32)
            clf_l = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=55 if smoke else 180,
                learning_rate=0.08 if smoke else 0.048,
                num_leaves=23,
                min_child_samples=35,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.70,
                reg_alpha=0.8,
                reg_lambda=6.0,
                random_state=21500 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            clf_l.fit(X_tr, y_bin, sample_weight=w_tr)

            clf_x = xgb.XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                max_bin=128,
                n_estimators=55 if smoke else 160,
                learning_rate=0.08 if smoke else 0.050,
                max_depth=5,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.70,
                reg_alpha=0.8,
                reg_lambda=6.0,
                random_state=21600 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            clf_x.fit(X_tr, y_bin, sample_weight=w_tr)

            X_reg, y_reg, w_reg = X_tr[pos_mask], y_tr[pos_mask], w_tr[pos_mask]
            h_slope = 1.5
        else:
            clf_l = clf_x = None
            X_reg, y_reg, w_reg = X_tr, y_tr, w_tr
            h_slope = 1.5

        def _hurdle_rollout(reg_predict_fn, fill_nan_zero: bool = False) -> np.ndarray:
            Y_roll = Y_fam_base.copy()
            out_log = np.zeros((n_fs, HORIZON), dtype=np.float64)
            for h_i, d_cur in enumerate(fut_days):
                Xh_raw = make_pf_rawlog_rec_features(
                    panel, aux, st_r, Y_roll, fam_s, loc_all, np.full(n_fs, d_cur, dtype=np.int32)
                )
                Xh_reg = np.nan_to_num(Xh_raw, nan=0.0) if fill_nan_zero else Xh_raw
                y_pos = np.clip(np.asarray(reg_predict_fn(Xh_reg), dtype=np.float64), 0.0, 12.5)
                if use_hurdle:
                    p1 = clf_l.predict_proba(Xh_raw)[:, 1]
                    p2 = clf_x.predict_proba(Xh_raw)[:, 1]
                    p_pos = np.clip(0.50 * p1 + 0.50 * p2, 0.0, 1.0)
                    y_hat = p_pos * y_pos
                else:
                    y_hat = y_pos
                y_hat[ns_f] = 0.0
                Y_roll[:, d_cur] = y_hat.astype(np.float32)
                out_log[:, h_i] = y_hat
            return out_log

        if need_map["lgbm"]:
            m_l = lgb.LGBMRegressor(
                objective="huber",
                alpha=h_slope,
                n_estimators=60 if smoke else 220,
                learning_rate=0.08 if smoke else 0.048,
                num_leaves=27,
                min_child_samples=30,
                max_bin=127,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.70,
                reg_alpha=0.6,
                reg_lambda=6.0,
                random_state=21700 + fam_id,
                n_jobs=-1,
                verbosity=-1,
            )
            m_l.fit(X_reg, y_reg, sample_weight=w_reg)
            preds_log["lgbm"][m_f] = _hurdle_rollout(m_l.predict, False)[s_idx, h_idx]

        if need_map["xgb"]:
            m_x = xgb.XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=h_slope,
                base_score=float(np.mean(y_reg)),
                tree_method="hist",
                max_bin=128,
                n_estimators=60 if smoke else 190,
                learning_rate=0.08 if smoke else 0.050,
                max_depth=5,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.70,
                reg_alpha=0.6,
                reg_lambda=6.0,
                random_state=21800 + fam_id,
                n_jobs=-1,
                verbosity=0,
            )
            m_x.fit(X_reg, y_reg, sample_weight=w_reg)
            preds_log["xgb"][m_f] = _hurdle_rollout(m_x.predict, False)[s_idx, h_idx]

        if need_map["cat"]:
            m_c = CatBoostRegressor(
                loss_function="RMSE",
                iterations=70 if smoke else 260,
                learning_rate=0.10 if smoke else 0.058,
                depth=6,
                l2_leaf_reg=7.0,
                border_count=128,
                random_seed=21900 + fam_id,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )
            m_c.fit(np.nan_to_num(X_reg, nan=0.0), y_reg, sample_weight=w_reg)
            preds_log["cat"][m_f] = _hurdle_rollout(m_c.predict, True)[s_idx, h_idx]

        if (fam_id + 1) in (11, 22, 33):
            print(
                f"  {fold:10s} | Step 21 PF-Hurdle-Rec {fam_id + 1:2d}/33 families "
                f"(hurdle={n_hurdle_fams}) ({time.time() - t_fold:.1f}s)",
                flush=True,
            )

    mask_ns = never_sold[s_va]
    out_dfs = {}
    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None

    for k in keys:
        if not need_map[k]:
            out_dfs[k] = pd.read_csv(paths[k])
            continue
        p_log = np.maximum(preds_log[k], 0.0)
        p_log[mask_ns] = 0.0
        assert np.isfinite(p_log).all(), f"Non-finite in step21_pf_hurdle_rec_{k}_{fold}"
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
                f"  ==> {fold:10s} [s21_hrd_{k:4s}] | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )

    if act is not None:
        q_log = np.mean([np.log1p(out_dfs[k].set_index("id").reindex(ids)["sales_pred"].to_numpy()) for k in keys], axis=0)
        print(
            f"  ==> {fold:10s} [S21_HURDLE_REC] | RMSLE={np.sqrt(np.mean((q_log - act) ** 2)):.5f} "
            f"(h1..8={np.sqrt(np.mean((q_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)):.5f} | "
            f"h9..16={np.sqrt(np.mean((q_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)):.5f}) | "
            f"bias={np.mean(q_log - act):+.4f}",
            flush=True,
        )
    print(f"==> HOÀN TẤT {fold} Step 21 PF-Hurdle-Rec sau {time.time() - t_fold:.1f}s\n", flush=True)
    return out_dfs
