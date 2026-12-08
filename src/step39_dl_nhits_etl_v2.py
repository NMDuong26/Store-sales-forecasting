"""Step 39 (Pillar 1): ETL-Cleaned Panel V2 Joint-16 Hurdle Deep Learning (`P39_DL_NHITS_ETL_V2`, 5 seeds).

Directly upgrades our `#2` most irreplaceable orthogonal pillar (`DL`, `+1.39 bps` LOPO CV3 impact):
  - Applies causal `ETL-Cleaned Panel V2` (`129,353` family-wide ETL outage zeros + `185` repealed
    Sunday liquor-ban zeros masked -> NaN strictly <= cutoff) to BOTH `y` & `y_pos_only`, cleaning
    `fam_daily`, `cf_daily`, `st_daily`, anchors, and the Joint-16 Hurdle training loss mask!
  - Trains a 5-seed ensemble (`42, 123, 2026, 777, 999`) with 12 epochs per seed (ZERO recursive drift,
    100% non-tree neural function class, directly targeting `Lead 5-16` & `actual==0` hurdle regime!).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .step1_clean_data import HORIZON, fold_frame_v5
from .step11_clean_nhits_dl import (
    _build_clean_dl_view,
    _fit_one_seed_s11,
    build_clean_seq_windows,
)
from .step31_clean_panel_v2 import apply_etl_clean_v2

SEEDS_S39_DL = (42, 123, 2026, 777, 999)


def train_predict_step39_dl_nhits_etl_v2(
    panel: SimpleNamespace,
    fold: str,
    history_days: int = 1200,
    origin_step: int = 12,
    seeds: tuple[int, ...] = SEEDS_S39_DL,
    epochs: int = 11,
    batch_size: int = 1536,
    verbose: bool = True,
) -> pd.DataFrame:
    t0 = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = d_va - cutoff

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    # Apply strictly causal ETL-Cleaned Panel V2 to BOTH y and y_pos_only!
    p_clean = apply_etl_clean_v2(panel, cutoff)
    p_clean.y_pos_only = np.where(np.isfinite(p_clean.y) & (p_clean.y > 0.0), p_clean.y, np.nan).astype(np.float32)

    cv = _build_clean_dl_view(p_clean, cutoff, smoke=False)

    lo_o = max(70, cutoff - history_days)
    base_o = list(range(cutoff - 16, lo_o, -origin_step))
    recent_o = [o for o in (cutoff - 6, cutoff - 10, cutoff - 13) if o >= lo_o]
    anniv_o = [o for o in range(cutoff - 350, max(lo_o, cutoff - 392), -6)]
    origins = sorted(set(base_o + recent_o + anniv_o), reverse=True)

    tr_data = build_clean_seq_windows(p_clean, cv, origins, cutoff, is_train=True)
    va_data = build_clean_seq_windows(p_clean, cv, [cutoff], cutoff, is_train=False)

    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None
    pred_ens = np.zeros((panel.n_series, HORIZON), dtype=np.float64)

    for seed in seeds:
        y_va = _fit_one_seed_s11(p_clean, tr_data, va_data, seed=seed, epochs=epochs, batch_size=batch_size)
        if verbose and act is not None:
            ps = np.where(never_sold[s_va], 0.0, np.maximum(y_va[s_va, ld_va - 1], 0.0))
            print(f"    [P39_DL] {fold:8s} seed={seed:4d} | RMSLE={np.sqrt(np.mean((ps - act) ** 2)):.5f} | bias={np.mean(ps - act):+.4f}", flush=True)
        pred_ens += y_va / len(seeds)

    pred_ens[never_sold, :] = 0.0
    p_log = np.maximum(pred_ens[s_va, ld_va - 1], 0.0)
    assert np.isfinite(p_log).all(), f"Non-finite in step39_dl_nhits_etl_v2_{fold}"
    df_out = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})

    if verbose:
        dt = time.time() - t0
        if act is not None:
            sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
            sc_e = float(np.sqrt(np.mean((p_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)))
            sc_l = float(np.sqrt(np.mean((p_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)))
            print(
                f"[P39_DL_V2  ] {fold:10s} ({dt:5.1f}s) | RMSLE={sc:.5f} "
                f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f}",
                flush=True,
            )
        else:
            print(f"[P39_DL_V2  ] {fold:10s} ({dt:5.1f}s) | test mean_log={float(p_log.mean()):.4f}", flush=True)
    return df_out
