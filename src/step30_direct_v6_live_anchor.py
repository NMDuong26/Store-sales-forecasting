"""Step 30: Direct Multi-Horizon v6 Live-Anchor Pure-Huber + Isotonic Hurdle (`P30_DIRECT_V6_LIVE_ANCHOR`).

Direct structural successor to our #1-#4 highest-30D-Hilbert pillar (`S3`: `step3_direct_v5.py`,
where S3_HURDLE=+0.0735 #1, S3_CAT=+0.0486 #2, S3_HUBER=+0.0434 #3, S3_LGBM=+0.0405 #4!):
- Preserves 100% of S3's 5 unique secret weapons by reusing `make_direct_v5_features`:
  1. Live fast spike-resistant same-weekday anchor `base = 0.50*ema50 + 0.50*same_med` & `cond_base`
  2. Promo-matched kernel lift `pm_adj` across 12 past same-DOWs
  3. 3-level YoY Seasonal Diff-in-Diff (`yoy_seasonal_delta`, `fam_yoy_delta`, `cf_yoy_delta`)
  4. Out-of-time Isotonic-Calibrated Hurdle (`IsotonicRegression` on most recent 15% origins)
  5. 2 rich horizon blocks (`h=1..8`, `h=9..16`) with NO random subsampling
- Upgrades S3 with our proven Step 22-28 breakthroughs:
  1. `history_days = 1180` (full 3.3-Yr Post-Promo seeing ALL 3 Augusts 2014-2016 + 1-Yr & 2-Yr anniversary origins!)
  2. Puente-clean `tx_hat_v2` (`tx_z`, `tx_z - tx_z_avg28`)
  3. Own-Series Centered Promo Waves (`pr_z`, `pr_ma7_c`, `pr_ma28_c`, `pr_excess_28`)
  4. Multi-scale anchor drift (`mu_365 - base`, `mu_730 - base`)
  5. 4 diversified engines: `lgbm_h`, `xgb_h` (brand-new!), `cat_h` (Pure-Huber!), and `hurdle_iso` (Isotonic Hurdle v3!)
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.isotonic import IsotonicRegression

from .step1_clean_data import HORIZON, annual_peak_weights, fold_frame_v5, row_mean
from .step3_direct_v5 import HORIZON_BLOCKS, fit_tx_calendar_delta, make_direct_v5_features
from .step22_clean_txhat_v2 import build_puente_clean_state_v2
from .step24_pf_z_multiyear_rec import build_step24_z_state
from .step28_pf_fullhist_huber_rec import _compute_promo_excess_28


def make_direct_v6_features(
    panel: SimpleNamespace,
    tx_cal_delta: np.ndarray,
    st24: SimpleNamespace,
    pr_excess_28: np.ndarray,
    k: np.ndarray,
    d: np.ndarray,
    lead: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extend `make_direct_v5_features` cleanly with 10 Step 22-28 features right before the 5 tail categorical cols."""
    x_v5, base, cond_base = make_direct_v5_features(panel, tx_cal_delta, k, d, lead)
    k = np.asarray(k, dtype=np.int32)
    d = np.asarray(d, dtype=np.int32)
    lead = np.asarray(lead, dtype=np.int32)
    last = d - lead
    st = panel.store_codes[k]

    d_clip = np.minimum(d, st24.end_h)
    tx_z_d = st24.tx_z[st, d_clip]
    tx28_days = np.maximum(last[:, None] - np.arange(28, dtype=np.int32), 0)
    tx_z_avg28 = row_mean(st24.tx_z[st[:, None], tx28_days], 0.0)

    pr_0 = st24.pr_z[k, d_clip]
    pr_ma7 = st24.pr_ma7_c[k, d_clip]
    pr_ma28 = st24.pr_ma28_c[k, d_clip]
    pr_ex = pr_excess_28[k, d_clip]

    extra = np.column_stack([
        tx_z_d,
        tx_z_d - tx_z_avg28,
        pr_0,
        pr_ma7,
        pr_ma28,
        pr_0 - pr_ma7,
        pr_0 - pr_ma28,
        pr_ex,
        st24.mu365[k] - base,
        st24.mu_s[k] - base,
    ]).astype(np.float32)
    extra = np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0)

    # Keep the 5 categorical columns at the exact tail [nc-5 .. nc-1]
    x_v6 = np.hstack([x_v5[:, :-5], extra, x_v5[:, -5:]]).astype(np.float32)
    return x_v6, base, cond_base


def train_predict_step30_direct_v6(
    panel: SimpleNamespace,
    fold: str,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    history_days: int = 1180,
    origin_step: int = 14,
    smoke: bool = False,
    force_retrain: bool = False,
) -> dict[str, pd.DataFrame]:
    """Train & predict Step 30 (`P30_DIRECT_V6_LIVE_ANCHOR`: 4 diversified engines x 2 rich horizon blocks)."""
    kinds = ("lgbm_h", "xgb_h", "cat_h", "hurdle_iso")
    res_dir = panel.results_dir
    csv_paths = {k: res_dir / f"step30_dir_v6_{k}_{fold}.csv" for k in kinds}

    if (not smoke) and (not force_retrain) and all(p.exists() for p in csv_paths.values()):
        print(f"{fold:11s} | Đã có đủ 4 file CSV Step 30 -> nạp từ cache!", flush=True)
        return {k: pd.read_csv(p) for k, p in csv_paths.items()}

    cutoff, frame = fold_frame_v5(panel, fold)
    t_fold = time.time()

    if st24 is None:
        if st_v2 is None:
            st_v2 = build_puente_clean_state_v2(panel, cutoff)
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    pr_excess_28 = _compute_promo_excess_28(panel.promo, st24.end_h)
    tx_cal_delta = fit_tx_calendar_delta(panel, cutoff, smoke=smoke)
    print(f"[P30_DIR_V6] {fold:10s} | tx_cal_delta + st24 ready ({time.time() - t_fold:.1f}s)", flush=True)

    ids = frame.index
    k_va_all = frame["series"].to_numpy(dtype=np.int32)
    d_va_all = frame["day"].to_numpy(dtype=np.int32)
    l_va_all = (d_va_all - cutoff).astype(np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    dead_va = never_sold[k_va_all]

    ckpt_paths = {k: res_dir / f".ckpt_step30_dir_v6_{k}_{fold}.npy" for k in kinds}
    preds = {}
    for k in kinds:
        if (not smoke) and (not force_retrain) and ckpt_paths[k].exists():
            preds[k] = np.load(ckpt_paths[k])
        else:
            preds[k] = np.full(len(ids), np.nan, dtype=np.float32)

    eff_hist = 450 if smoke else history_days
    eff_step = 45 if smoke else origin_step
    series_all = np.arange(panel.n_series, dtype=np.int32)

    for b_name, lo, hi in HORIZON_BLOCKS:
        va_mask = (l_va_all >= lo) & (l_va_all <= hi)
        if (not smoke) and all(np.isfinite(preds[k][va_mask]).all() for k in kinds):
            print(f"[P30_DIR_V6] {fold:10s} | Block {b_name} already checkpointed -> skip!", flush=True)
            continue

        t_b = time.time()
        if smoke:
            origins = sorted(set(
                list(range(cutoff - lo, cutoff - lo - 12, -4))
                + list(range(cutoff - lo - 16, max(485, cutoff - eff_hist) - 1, -eff_step))
                + list(range(cutoff - 355, cutoff - 380, -10))
            ), reverse=True)
        else:
            origins = sorted(set(
                list(range(cutoff - lo, cutoff - lo - 22, -3))
                + list(range(cutoff - lo - 25, max(485, cutoff - eff_hist) - 1, -eff_step))
                + list(range(cutoff - 350, cutoff - 385, -5))
                + list(range(cutoff - 715, cutoff - 750, -6))
            ), reverse=True)
        origins = [o for o in origins if o >= 485]

        block_leads = np.arange(lo, hi + 1, dtype=np.int32)
        n_bl = len(block_leads)
        k_one = np.repeat(series_all, n_bl)
        l_one = np.tile(block_leads, panel.n_series)

        xs, y_act_list, base_list, cbase_list, w_list, orig_idx_list = [], [], [], [], [], []
        for oi, orig in enumerate(origins):
            d_one = orig + l_one
            in_c = d_one <= cutoff
            if not in_c.any():
                continue
            y_one = np.where(in_c, panel.y[k_one, np.minimum(d_one, cutoff)], np.nan)
            keep = in_c & np.isfinite(y_one) & ~((d_one >= panel.eq_start) & (d_one <= panel.eq_end))
            if not keep.any():
                continue
            xp, bp, cbp = make_direct_v6_features(
                panel, tx_cal_delta, st24, pr_excess_28, k_one[keep], d_one[keep], l_one[keep]
            )
            w_val = float(annual_peak_weights(np.array([float(cutoff - orig)]))[0])
            xs.append(xp)
            y_act_list.append(y_one[keep].astype(np.float32))
            base_list.append(bp)
            cbase_list.append(cbp)
            w_list.append(np.full(len(xp), w_val, dtype=np.float32))
            orig_idx_list.append(np.full(len(xp), oi, dtype=np.int32))

        X_tr = np.vstack(xs)
        y_act = np.concatenate(y_act_list)
        b_tr = np.concatenate(base_list)
        cb_tr = np.concatenate(cbase_list)
        w_tr = np.concatenate(w_list)
        oi_tr = np.concatenate(orig_idx_list)
        y_res = (y_act - b_tr).astype(np.float32)
        del xs, y_act_list, base_list, cbase_list, w_list, orig_idx_list

        X_va, b_va, cb_va = make_direct_v6_features(
            panel, tx_cal_delta, st24, pr_excess_28, k_va_all[va_mask], d_va_all[va_mask], l_va_all[va_mask]
        )
        nc = X_tr.shape[1]
        cat_cols = [nc - 5, nc - 4, nc - 3, nc - 2, nc - 1]

        # 1) Direct LightGBM Huber (alpha=1.0)
        m_lgbm = lgb.LGBMRegressor(
            objective="huber", alpha=1.0,
            n_estimators=70 if smoke else 680, learning_rate=0.07 if smoke else 0.04,
            num_leaves=63, min_child_samples=55, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.72,
            reg_alpha=1.0, reg_lambda=6.0, random_state=3001, n_jobs=4, verbosity=-1,
        )
        m_lgbm.fit(X_tr, y_res, sample_weight=w_tr, categorical_feature=cat_cols)
        p_lgbm = np.maximum(b_va + m_lgbm.predict(X_va), 0.0).astype(np.float32)

        # 2) Direct XGBoost Pseudo-Huber (brand-new engine for S3!)
        m_xgb = xgb.XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=1.10,
            n_estimators=65 if smoke else 560, learning_rate=0.07 if smoke else 0.042,
            max_depth=7, min_child_weight=40, max_bin=127,
            subsample=0.80, colsample_bytree=0.72,
            reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=3002, verbosity=0,
        )
        m_xgb.fit(X_tr, y_res, sample_weight=w_tr)
        p_xgb = np.maximum(b_va + m_xgb.predict(X_va), 0.0).astype(np.float32)

        # 3) Direct CatBoost Huber (delta=1.15, fast border_count=128)
        m_cat = CatBoostRegressor(
            loss_function="Huber:delta=1.15",
            iterations=70 if smoke else 700, learning_rate=0.08 if smoke else 0.055,
            depth=7, l2_leaf_reg=8.0, border_count=128,
            random_seed=3003, thread_count=4, verbose=False, allow_writing_files=False,
        )
        m_cat.fit(X_tr, y_res, sample_weight=w_tr)
        p_cat = np.maximum(b_va + m_cat.predict(X_va), 0.0).astype(np.float32)

        # 4) Out-of-time Isotonic-Calibrated Hurdle v3 (upgrading #1 S3_HURDLE +0.0735!)
        y_bin = (y_act > 0.0).astype(np.int32)
        n_cal_orig = max(2, int(len(origins) * 0.15))
        cal_mask = oi_tr < n_cal_orig
        fit_mask = ~cal_mask

        clf_cal = lgb.LGBMClassifier(
            objective="binary", n_estimators=50 if smoke else 320, learning_rate=0.07 if smoke else 0.045,
            num_leaves=47, min_child_samples=60, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.72, reg_lambda=6.0,
            random_state=3004, n_jobs=4, verbosity=-1,
        )
        clf_cal.fit(X_tr[fit_mask], y_bin[fit_mask], sample_weight=w_tr[fit_mask], categorical_feature=cat_cols)
        raw_p_cal = clf_cal.predict_proba(X_tr[cal_mask])[:, 1]
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_p_cal, y_bin[cal_mask], sample_weight=w_tr[cal_mask])

        clf_full = lgb.LGBMClassifier(
            objective="binary", n_estimators=50 if smoke else 360, learning_rate=0.07 if smoke else 0.045,
            num_leaves=47, min_child_samples=60, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.72, reg_lambda=6.0,
            random_state=3004, n_jobs=4, verbosity=-1,
        )
        clf_full.fit(X_tr, y_bin, sample_weight=w_tr, categorical_feature=cat_cols)
        p_pos = iso.transform(clf_full.predict_proba(X_va)[:, 1]).astype(np.float32)

        pos_mask = y_act > 0.0
        reg_pos = lgb.LGBMRegressor(
            objective="regression", n_estimators=70 if smoke else 620, learning_rate=0.07 if smoke else 0.04,
            num_leaves=63, min_child_samples=55, max_bin=127,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.72, reg_alpha=1.0, reg_lambda=6.0,
            random_state=3005, n_jobs=4, verbosity=-1,
        )
        reg_pos.fit(
            X_tr[pos_mask], (y_act[pos_mask] - cb_tr[pos_mask]).astype(np.float32),
            sample_weight=w_tr[pos_mask], categorical_feature=cat_cols,
        )
        cond_pred = np.maximum(cb_va + reg_pos.predict(X_va), 0.0).astype(np.float32)
        p_hurdle = (p_pos * cond_pred).astype(np.float32)

        for kind, vals in (("lgbm_h", p_lgbm), ("xgb_h", p_xgb), ("cat_h", p_cat), ("hurdle_iso", p_hurdle)):
            v_clean = np.where(dead_va[va_mask], 0.0, vals).astype(np.float32)
            preds[kind][va_mask] = v_clean
            if not smoke:
                tmp = ckpt_paths[kind].with_suffix(".tmp.npy")
                np.save(tmp, preds[kind])
                tmp.replace(ckpt_paths[kind])

        msg = f"[P30_DIR_V6] {fold:10s} | {b_name:9s} | n_tr={len(X_tr):8,d} ({time.time() - t_b:5.1f}s)"
        if fold != "test":
            act_b = np.log1p(frame["sales"].to_numpy()[va_mask])
            sl = np.sqrt(np.mean((preds["lgbm_h"][va_mask] - act_b) ** 2))
            sx = np.sqrt(np.mean((preds["xgb_h"][va_mask] - act_b) ** 2))
            sc = np.sqrt(np.mean((preds["cat_h"][va_mask] - act_b) ** 2))
            su = np.sqrt(np.mean((preds["hurdle_iso"][va_mask] - act_b) ** 2))
            msg += f" | LGB_H={sl:.5f} XGB_H={sx:.5f} CAT_H={sc:.5f} HURD={su:.5f}"
        print(msg, flush=True)

    out_dfs = {}
    for kind in kinds:
        assert np.isfinite(preds[kind]).all(), f"Non-finite values in Step 30 {kind} {fold}"
        df_out = pd.DataFrame({"id": ids.to_numpy(), "sales_pred": np.expm1(np.maximum(preds[kind], 0.0))})
        out_dfs[kind] = df_out
        if not smoke:
            tmp_csv = csv_paths[kind].with_suffix(".tmp")
            df_out.to_csv(tmp_csv, index=False)
            tmp_csv.replace(csv_paths[kind])
            ckpt_paths[kind].unlink(missing_ok=True)

    if fold != "test":
        act = np.log1p(frame["sales"].to_numpy())
        scs = {k: float(np.sqrt(np.mean((preds[k] - act) ** 2))) for k in kinds}
        ens = np.mean([preds[k] for k in kinds], axis=0)
        s_ens = float(np.sqrt(np.mean((ens - act) ** 2)))
        b_ens = float(np.mean(act - ens))
        print(
            f"==> [P30_DIR_V6] {fold:10s} ({time.time() - t_fold:5.1f}s) | LGB={scs['lgbm_h']:.5f} "
            f"XGB={scs['xgb_h']:.5f} CAT={scs['cat_h']:.5f} HURD={scs['hurdle_iso']:.5f} | 4-ENS={s_ens:.5f} (bias={b_ens:+.4f})",
            flush=True,
        )
    else:
        ens = np.mean([preds[k] for k in kinds], axis=0)
        print(f"==> [P30_DIR_V6] {fold:10s} ({time.time() - t_fold:5.1f}s) | test mean_log={ens.mean():.4f}", flush=True)
    return out_dfs
