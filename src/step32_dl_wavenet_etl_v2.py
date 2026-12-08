"""Step 32 (Pillar 3): ETL-Cleaned Panel V2 Multi-Output 16-Horizon WaveNet-Hurdle DL (`P32_DL_WAVENET_ETL_V2`).

Upgrades our fastest & strongest non-tree Multi-Output 16-Horizon architecture (`MultiScaleWaveNetHurdle`,
0% recursive drift!) onto `ETL-Cleaned Panel V2`:
  1. Replaces leaky single-series pre-launch masking with surgical `apply_etl_clean_v2` (masks `129,353`
     family-wide ETL database outage zeros + `185` repealed Sunday liquor-ban zeros strictly <= cutoff,
     preserving genuine sparse coastal/intermittent zeros!).
  2. Denser multi-year origins (`origin_step=10`) + 5-seed ensemble (`42, 123, 2026, 777, 999`) for ultra-low variance.
  3. Per-seed checkpointing + atomic CSV caching (`results/step32_dl_wavenet_etl_v2_{fold}.csv`).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .step1_clean_data import HORIZON, fold_frame_v5
from .step2_recursive_pf import forecast_transactions_recursive
from .step11_clean_nhits_dl import _fit_one_seed_s11, build_clean_seq_windows
from .step11_clean_prelaunch_pfz import build_exact_cal_annual_days
from .step31_clean_panel_v2 import apply_etl_clean_v2

SEEDS_S32_DL = (42, 123, 2026, 777, 999)


def _build_etl_v2_dl_view(panel: SimpleNamespace, cutoff: int, smoke: bool = False) -> SimpleNamespace:
    """Strictly causal ETL-Cleaned Panel V2 view + recursive tx_hat + leap-year calendar."""
    p_clean = apply_etl_clean_v2(panel, cutoff)
    Y_clean = p_clean.y
    n_s, n_d = Y_clean.shape

    hist = Y_clean[:, : cutoff + 1]
    pos_hist = np.isfinite(hist) & (hist > 1e-6)
    has_pos = pos_hist.any(axis=1)
    first_pos = np.where(has_pos, np.argmax(pos_hist, axis=1), cutoff + 1).astype(np.int32)

    tx_full, tx_val = forecast_transactions_recursive(p_clean, cutoff, smoke=smoke)
    if tx_val is not None:
        print(f"    [P32_DL_ETL] tx_hat recursive val RMSLE = {tx_val:.5f}", flush=True)
    tx_clean = np.where(np.isfinite(tx_full), tx_full, np.nan).astype(np.float32)

    tx_base28 = np.zeros_like(tx_clean)
    cs = np.cumsum(np.nan_to_num(tx_clean, nan=0.0), axis=1)
    cn = np.cumsum(np.isfinite(tx_clean).astype(np.float32), axis=1)
    for d in range(n_d):
        if d > 0:
            lo = max(0, d - 28)
            s_val = cs[:, d - 1] - (cs[:, lo - 1] if lo > 0 else 0.0)
            c_val = cn[:, d - 1] - (cn[:, lo - 1] if lo > 0 else 0.0)
            tx_base28[:, d] = np.where(c_val > 0, s_val / np.maximum(c_val, 1.0), 0.0)
    tx_hat_delta = np.clip(np.nan_to_num(tx_clean - tx_base28, nan=0.0), -2.5, 2.5).astype(np.float32)

    cal_yr = build_exact_cal_annual_days(panel)
    return SimpleNamespace(
        y=Y_clean,
        y_pos_only=p_clean.y_pos_only,
        first_pos=first_pos,
        family_daily=p_clean.family_daily,
        cluster_fam_daily=p_clean.cluster_fam_daily,
        store_daily=p_clean.store_daily,
        tx_hat_delta=tx_hat_delta,
        cal_yr=cal_yr,
    )


def train_predict_step32_dl_wavenet_etl_v2(
    panel: SimpleNamespace,
    fold: str,
    history_days: int = 1150,
    origin_step: int = 10,
    seeds: tuple[int, ...] = SEEDS_S32_DL,
    epochs: int = 11,
    batch_size: int = 1536,
    smoke: bool = False,
    force_retrain: bool = False,
) -> pd.DataFrame:
    res_dir = panel.results_dir
    out_path = res_dir / f"step32_dl_wavenet_etl_v2_{fold}.csv"
    if (not smoke) and (not force_retrain) and out_path.exists():
        print(f"[P32_DL_ETL] {fold:10s} | cached -> skipping", flush=True)
        return pd.read_csv(out_path)

    t0 = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = d_va - cutoff

    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0
    cv = _build_etl_v2_dl_view(panel, cutoff, smoke=smoke)

    if smoke:
        origins = sorted(set(list(range(cutoff - 16, max(70, cutoff - 240), -40)) + [cutoff - 8]), reverse=True)
        run_seeds = (42,)
        run_epochs = 2
    else:
        lo_o = max(70, cutoff - history_days)
        base_o = list(range(cutoff - 16, lo_o, -origin_step))
        recent_o = [o for o in (cutoff - 6, cutoff - 10, cutoff - 13) if o >= lo_o]
        anniv_o = [o for o in range(cutoff - 350, max(lo_o, cutoff - 392), -6)]
        origins = sorted(set(base_o + recent_o + anniv_o), reverse=True)
        run_seeds = seeds
        run_epochs = epochs

    print(f"[P32_DL_ETL] {fold:10s} | Building {len(origins)} joint-16 origins...", flush=True)
    tr_data = build_clean_seq_windows(panel, cv, origins, cutoff, is_train=True)
    va_data = build_clean_seq_windows(panel, cv, [cutoff], cutoff, is_train=False)
    print(f"[P32_DL_ETL] {fold:10s} | n_windows={len(tr_data['y']):,d} ({time.time() - t0:.1f}s)", flush=True)

    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None
    pred_ens = np.zeros((panel.n_series, HORIZON), dtype=np.float64)

    for seed in run_seeds:
        ckpt = res_dir / f".ckpt_s32_dl_{fold}_s{seed}.npy"
        if (not smoke) and (not force_retrain) and ckpt.exists():
            y_va = np.load(ckpt)
            print(f"    seed={seed:4d} | loaded from checkpoint", flush=True)
        else:
            y_va = _fit_one_seed_s11(panel, tr_data, va_data, seed=seed, epochs=run_epochs, batch_size=batch_size)
            if not smoke:
                np.save(ckpt, y_va)
        if act is not None:
            ps = np.where(never_sold[s_va], 0.0, np.maximum(y_va[s_va, ld_va - 1], 0.0))
            print(f"    seed={seed:4d} | VAL RMSLE={np.sqrt(np.mean((ps - act) ** 2)):.5f} | bias={np.mean(act - ps):+.4f}", flush=True)
        pred_ens += y_va / len(run_seeds)

    if not smoke:
        for seed in run_seeds:
            ckpt = res_dir / f".ckpt_s32_dl_{fold}_s{seed}.npy"
            if ckpt.exists():
                ckpt.unlink()

    pred_ens[never_sold, :] = 0.0
    p_log = np.maximum(pred_ens[s_va, ld_va - 1], 0.0)
    assert np.isfinite(p_log).all(), f"Non-finite in step32_dl_wavenet_etl_v2_{fold}"
    df_out = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
    if not smoke:
        tmp = out_path.with_suffix(".tmp")
        df_out.to_csv(tmp, index=False)
        tmp.replace(out_path)

    if act is not None:
        sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
        print(f"==> [P32_DL_ETL] {fold:10s} ({time.time() - t0:.1f}s) | 5-SEED RMSLE={sc:.5f} (bias={np.mean(act - p_log):+.4f})", flush=True)
    else:
        print(f"==> [P32_DL_ETL] {fold:10s} ({time.time() - t0:.1f}s) | test mean_log={p_log.mean():.4f}", flush=True)
    return df_out
