"""Reconstruct the frozen 0.37473 reference on the original validation folds."""

import numpy as np
import pandas as pd

from .forecast_v4_data import aligned, fold_frame

def load_v(panel, fn, col, ids):
    return aligned(panel.results_dir / fn, col, ids)

def promo_match_ref(y_raw, promo_raw, k, d, lead, decay=0.95, strength=2.0):
    weeks = np.arange(12)
    first_lag = 7 * ((lead + 6) // 7)
    hist_days = d[:, None] - first_lag[:, None] - 7 * weeks
    hist_sales = y_raw[k[:, None], hist_days]
    hist_promo = promo_raw[k[:, None], hist_days]
    target_promo = promo_raw[k, d][:, None]
    weights = (decay ** weeks) * np.exp(-strength * np.abs(hist_promo - target_promo))
    weights = np.where(np.isfinite(hist_sales), weights, 0.0)
    return (weights * np.nan_to_num(hist_sales)).sum(axis=1), weights.sum(axis=1)

def meta_reference(panel, fold):
    if fold == "test":
        _, frame = fold_frame(panel, fold)
        return pd.Series(np.log1p(aligned(
            panel.results_dir / "submission_37601_meta_v2.csv", "sales", frame.index,
        )), index=frame.index)

    df = panel.df
    n_series, n_days, row, day = panel.n_series, panel.n_days, panel.row, panel.day
    y_raw = np.full((n_series, n_days), np.nan, dtype=np.float32)
    promo_raw = np.zeros_like(y_raw)
    y_raw[row, day] = np.log1p(df["sales"].to_numpy(dtype=np.float32))
    promo_raw[row, day] = np.log1p(df["onpromotion"].to_numpy(dtype=np.float32))
    cday, fr = fold_frame(panel, fold)
    ids = fr.index
    k = fr["series"].to_numpy()
    d = fr["day"].to_numpy()
    lead = d - cday

    nhits = 0.5 * (np.log1p(load_v(panel, f"nhits_holiday540_{fold}.csv", "sales_pred", ids)) + np.log1p(load_v(panel, f"nhits_static_1500_{fold}.csv", "sales_pred", ids)))
    wk = np.mean([load_v(panel, f"mlp_weekday_seed{s}_{fold}.csv", "mlp_log", ids) for s in (42, 123, 2026)], axis=0)
    jt = np.mean([load_v(panel, f"mlp_joint16_seed{s}_{fold}.csv", "mlp_log", ids) for s in (42, 123)], axis=0)
    hd = np.mean([load_v(panel, f"mlp_joint16_hurdle_seed{s}_{fold}.csv", "mlp_log", ids) for s in (42, 123)], axis=0)
    ws, tot = promo_match_ref(y_raw, promo_raw, k, d, lead)
    v2b = 0.75 * wk + 0.25 * nhits
    sim = np.divide(ws, tot, out=v2b.copy(), where=tot > 0)
    v2 = np.maximum(v2b + 0.25 * np.minimum(1.0, tot / 2) * np.clip(sim - v2b, -0.5, 0.5), 0)
    dl = 0.75 * (0.70 * v2 + 0.30 * nhits) + 0.25 * jt + 0.25 * np.where(fr["onpromotion"].to_numpy() > 0, 0.0, hd - jt)

    base = 0.70 * np.log1p(load_v(panel, f"lightgbm_lags_1_2_2_1_{fold}.csv", "sales_pred", ids)) + 0.30 * dl
    res540 = np.log1p(load_v(panel, f"xgboost_direct_residual_540d_{fold}.csv", "sales_pred", ids))
    cap = base + np.clip(0.20 * (res540 - base), -0.10, 0.10)
    darts_lgbm = load_v(panel, f"darts_source_style_lgbm_{fold}.csv", "sales_pred", ids)
    darts_xgb = load_v(panel, f"darts_source_style_xgb_{fold}.csv", "sales_pred", ids)
    darts = 0.25 * darts_lgbm + 0.75 * darts_xgb
    ref840 = 0.80 * cap + 0.20 * np.log1p(darts)
    ag = load_v(panel, f"lightgbm_annual_guard_base_v1_{fold}.csv", "pred_log", ids)
    prot = fr["store_nbr"].isin([18, 25]).to_numpy()
    ref727 = np.maximum(ref840 + np.where(prot, 0.0, np.clip(np.where(lead >= 9, 0.50, 0.30) * (ag - ref840), -0.05, 0.05)), 0)
    cat3 = np.log1p(load_v(panel, f"cat_direct_residual_540d_v3_{fold}.csv", "sales_pred", ids))
    ref680 = np.maximum(ref727 + np.where(lead == 1, 0.0, np.clip(np.where(lead >= 9, 0.35, 0.20) * (cat3 - ref727), -0.05, 0.05)), 0)

    hurdle_file = f"hurdle_gbdt_v1_{fold}.csv"
    h_log = np.log1p(load_v(panel, hurdle_file, "sales_pred", ids))
    p_pos = load_v(panel, hurdle_file, "p_pos", ids)
    assert (p_pos <= 1).all()
    ref676 = np.maximum(ref680 + np.where(lead == 1, 0.0, np.clip(np.where((ref680 < 3.0) | (p_pos < 0.98), 0.30, 0.20) * (h_log - ref680), -0.04, 0.04)), 0)

    pf1 = 0.55 * np.log1p(load_v(panel, f"pf_hybrid_lgbm_v1_{fold}.csv", "sales_pred", ids)) + 0.45 * np.log1p(load_v(panel, f"pf_hybrid_xgb_v1_{fold}.csv", "sales_pred", ids))
    ref601 = np.maximum(ref676 + np.where(lead == 1, 0.0, np.clip(np.where(lead >= 9, 0.40, 0.15) * (pf1 - ref676), -0.08, 0.08)), 0)

    p2_l = np.log1p(load_v(panel, f"pf_clean_lgbm_v2_{fold}.csv", "sales_pred", ids))

    guard = np.where(prot, ref601, ag)
    meta = np.where(
        lead == 1,
        0.350 * ref601 + 0.150 * p2_l + 0.320 * np.log1p(darts_xgb)
        + 0.180 * np.log1p(darts_lgbm),
        np.where(
            lead <= 8,
            0.157 * ref601 + 0.098 * p2_l + 0.332 * np.log1p(darts_xgb)
            + 0.182 * np.log1p(darts_lgbm) + 0.180 * guard + 0.051 * cat3,
            0.292 * ref601 + 0.031 * p2_l + 0.093 * np.log1p(darts_xgb)
            + 0.088 * np.log1p(darts_lgbm) + 0.307 * guard + 0.189 * cat3,
        ),
    )
    assert np.isfinite(meta).all()
    return pd.Series(meta, index=ids)
