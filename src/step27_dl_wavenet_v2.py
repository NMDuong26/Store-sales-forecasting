"""Step 27 (Pillar 2 — Deep Learning v2): Modernized Multi-Year 3.3-Yr Post-Promo Multi-Scale WaveNet-Hurdle v2 (`P27_DL_WAVENET_V2`).

Directly modernizes our core Deep Learning pillar (`Step 4 MultiScaleWaveNetHurdle`, untouched for 23 steps!)
which was positive on LowVol (+0.0335) yet suffered -0.2200 HighVol drag due to missing `tx_hat_v2`, missing
Centered Promo Waves, missing Static Peer, and MSE loss:
  1. Strictly Post-Promo 3.3-Year Window (`d >= 485`, all 3 clean Augusts 2014-2016, earthquake excluded!).
  2. Upgrades Future Covariate tensor (`fut`, +9 channels) with:
       - Puente-clean same-day `tx_hat_v2` + `tx_d1` + `tx_d7` across all 16 future days!
       - Own-series Standardized Centered Known-Future Promo Waves (`pr_z, pr_ma7_c, pr_ma28_c` & deltas)!
  3. Upgrades Static Context tensor (`scal`, +13 channels) with:
       - Causal `mu_730, sd_730, mu_365 - mu_730` + Step 23's 10 Static Cutoff Same-Family Peer & Jensen features!
  4. Switches loss from MSE -> SmoothL1 / Huber (`beta=1.0`) across Joint-16 output + Direct + Hurdle dual head!
  5. 3-seed ensemble (`42, 123, 2026`), fast CPU-optimized training (~3-4 min/fold on 4 CPU threads!).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .step1_clean_data import HORIZON, fold_frame_v5
from .step3_direct_v5 import fit_tx_calendar_delta
from .step4_seq_dl import MultiScaleWaveNetHurdle, SEEDS_DEFAULT, build_seq_windows
from .step22_clean_txhat_v2 import build_puente_clean_state_v2
from .step24_pf_z_multiyear_rec import build_step24_z_state
from .step25_s3_dir_v6 import _precompute_all_peer_grid


def _augment_seq_tensors_v2(
    panel: SimpleNamespace,
    st24: SimpleNamespace,
    peer_all: np.ndarray,
    tx_cal: np.ndarray,
    origins: list[int],
    cutoff_limit: int,
    is_train: bool,
) -> dict[str, np.ndarray]:
    """Reuse Step 4's exact vectorized sequence builder and append Step 22-24 tx_hat_v2, Centered Promo Waves & Peer."""
    base = build_seq_windows(panel, tx_cal, origins, cutoff_limit=cutoff_limit, is_train=is_train)

    # Reconstruct exact (orig, k) alignment matching build_seq_windows!
    n_s = panel.n_series
    series_all = np.arange(n_s, dtype=np.int32)
    fut_offsets = np.arange(1, HORIZON + 1, dtype=np.int32)
    fut_extra_list, scal_extra_list = [], []

    for orig in origins:
        fut_days = orig + fut_offsets
        if is_train:
            in_bounds = fut_days <= cutoff_limit
            safe_fut = np.minimum(fut_days, cutoff_limit)
            y_fut = np.where(in_bounds[None, :], panel.y[:, safe_fut], np.nan)
            eq_mask = (fut_days >= panel.eq_start) & (fut_days <= panel.eq_end)
            y_valid = in_bounds[None, :] & np.isfinite(y_fut) & (~eq_mask[None, :])
            keep_s = y_valid.sum(axis=1) >= 4
            if not keep_s.any():
                continue
        else:
            keep_s = np.ones(n_s, dtype=bool)

        ks = series_all[keep_s]
        sts = panel.store_codes[ks]
        fd = np.minimum(fut_days, st24.end_h)
        fd_m1 = np.maximum(fd - 1, 0)
        fd_m7 = np.maximum(fd - 7, 0)

        # +9 Future channels: tx_hat_v2 (3) + Centered Own-Promo Waves (6)
        tx0 = st24.tx_z[sts[:, None], fd[None, :]]
        tx_d1 = tx0 - st24.tx_z[sts[:, None], fd_m1[None, :]]
        tx_d7 = tx0 - st24.tx_z[sts[:, None], fd_m7[None, :]]
        pr0 = st24.pr_z[ks[:, None], fd[None, :]]
        pr7 = st24.pr_ma7_c[ks[:, None], fd[None, :]]
        pr28 = st24.pr_ma28_c[ks[:, None], fd[None, :]]
        fut_ex = np.stack(
            [tx0, tx_d1, tx_d7, pr0, pr7, pr28, pr0 - pr7, pr0 - pr28, pr7 - pr28],
            axis=-1,
        ).astype(np.float32)
        fut_ex = np.clip(np.nan_to_num(fut_ex, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
        fut_extra_list.append(fut_ex)

        # +13 Static context channels (O(1) scaled): mu_730/5, sd_730, mu_365 - mu_730 + 10 Static Cutoff Peer/Jensen!
        o_safe = min(max(orig, 0), cutoff_limit)
        sc_ex = np.hstack([
            np.column_stack([st24.mu_s[ks] / 5.0, st24.sd_s[ks], st24.mu365[ks] - st24.mu_s[ks]]),
            peer_all[ks, o_safe],
        ]).astype(np.float32)
        sc_ex = np.clip(np.nan_to_num(sc_ex, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
        scal_extra_list.append(sc_ex)

    fut_extra = np.concatenate(fut_extra_list, axis=0)
    scal_extra = np.concatenate(scal_extra_list, axis=0)
    assert fut_extra.shape[0] == base["fut"].shape[0], f"Shape mismatch: {fut_extra.shape[0]} vs {base['fut'].shape[0]}"

    base["fut"] = np.concatenate([base["fut"], fut_extra], axis=2).astype(np.float32)
    base["scal"] = np.concatenate([base["scal"], scal_extra], axis=1).astype(np.float32)
    return base


def _fit_one_seed_huber(
    panel: SimpleNamespace,
    tr: dict[str, np.ndarray],
    va: dict[str, np.ndarray],
    seed: int,
    epochs: int,
    batch_size: int = 1024,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    model = MultiScaleWaveNetHurdle(
        n_stores=len(panel.store_index),
        n_families=panel.n_families,
        n_clusters=int(panel.cluster_codes.max()) + 1,
        n_states=int(panel.state_codes.max()) + 1,
        n_types=int(panel.type_codes.max()) + 1,
        c_past=tr["past"].shape[1],
        c_year=tr["year"].shape[1],
        c_fut=tr["fut"].shape[2],
        c_skip=tr["skip"].shape[2],
        c_scal=tr["scal"].shape[1],
    )

    opt = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-4)

    n_tr = tr["past"].shape[0]
    t_past = torch.from_numpy(tr["past"])
    t_year = torch.from_numpy(tr["year"])
    t_fut = torch.from_numpy(tr["fut"])
    t_skip = torch.from_numpy(tr["skip"])
    t_anc = torch.from_numpy(tr["anc"])
    t_canc = torch.from_numpy(tr["canc"])
    t_scal = torch.from_numpy(tr["scal"])
    t_cats = torch.from_numpy(tr["cats"]).long()
    t_y = torch.from_numpy(tr["y"])
    t_ym = torch.from_numpy(tr["ymask"])
    t_w = torch.from_numpy(tr["weight"])

    rng = np.random.default_rng(seed)
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n_tr)
        for i0 in range(0, n_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            opt.zero_grad(set_to_none=True)
            yh, yd, yhur, logit = model(
                t_past[idx], t_year[idx], t_fut[idx], t_skip[idx],
                t_anc[idx], t_canc[idx], t_scal[idx], t_cats[idx],
            )
            y_b = t_y[idx]
            m_b = t_ym[idx]
            w_b = t_w[idx].unsqueeze(1) * m_b
            denom = w_b.sum().clamp_min(1e-6)

            # SmoothL1 / Huber (beta=1.15) with Step 4's proven dual-head & BCE balance!
            l_main = (F.smooth_l1_loss(yh, y_b, reduction="none", beta=1.15) * w_b).sum() / denom
            l_dir = (F.smooth_l1_loss(yd, y_b, reduction="none", beta=1.15) * w_b).sum() / denom
            l_hur = (F.smooth_l1_loss(yhur, y_b, reduction="none", beta=1.15) * w_b).sum() / denom
            l_bce = (F.binary_cross_entropy_with_logits(logit, (y_b > 1e-4).float(), reduction="none") * w_b).sum() / denom
            loss = l_main + 0.12 * l_dir + 0.12 * l_hur + 0.15 * l_bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        yh_va, _, _, _ = model(
            torch.from_numpy(va["past"]),
            torch.from_numpy(va["year"]),
            torch.from_numpy(va["fut"]),
            torch.from_numpy(va["skip"]),
            torch.from_numpy(va["anc"]),
            torch.from_numpy(va["canc"]),
            torch.from_numpy(va["scal"]),
            torch.from_numpy(va["cats"]).long(),
        )
    return yh_va.numpy().astype(np.float64)


def train_predict_step27_dl_wavenet_v2(
    panel: SimpleNamespace,
    fold: str,
    st_v2: SimpleNamespace | None = None,
    st24: SimpleNamespace | None = None,
    smoke: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Train & predict Step 27 Pillar 2 (`P27_DL_WAVENET_V2` 3-seed Post-Promo Huber Multi-Scale WaveNet-Hurdle)."""
    t0 = time.time()
    cutoff, fr = fold_frame_v5(panel, fold)
    if st24 is None:
        st24 = build_step24_z_state(panel, cutoff, st_v2=st_v2)
    tx_cal = fit_tx_calendar_delta(panel, cutoff=cutoff, smoke=smoke)
    peer_all = _precompute_all_peer_grid(panel, st24, cutoff)

    # Post-Promo 3.3-Year window (`d >= 485`) with dense recent + 1-year anniversary origins!
    d_lo = 485
    if smoke:
        origins = sorted(set(
            list(range(cutoff - 16, cutoff - 40, -6))
            + list(range(cutoff - 48, d_lo - 1, -48))
            + list(range(cutoff - 355, cutoff - 385, -10))
        ))
    else:
        origins = sorted(set(
            list(range(cutoff - 16, cutoff - 48, -4))
            + list(range(cutoff - 54, d_lo - 1, -14))
            + list(range(cutoff - 345, cutoff - 395, -6))
        ))
    origins = [o for o in origins if o >= d_lo]

    tr_data = _augment_seq_tensors_v2(panel, st24, peer_all, tx_cal, origins, cutoff_limit=cutoff, is_train=True)
    va_data = _augment_seq_tensors_v2(panel, st24, peer_all, tx_cal, [cutoff], cutoff_limit=cutoff, is_train=False)

    seeds = (42,) if smoke else SEEDS_DEFAULT
    epochs = 6 if smoke else 18
    pred_mats = [_fit_one_seed_huber(panel, tr_data, va_data, seed=sd, epochs=epochs) for sd in seeds]
    pred_mat = np.mean(pred_mats, axis=0)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0
    pred_mat[never_sold] = 0.0

    s_va = fr["series"].to_numpy(dtype=np.int32)
    h_va = (fr["day"].to_numpy(dtype=np.int32) - cutoff - 1).astype(np.int32)
    p_log = np.maximum(pred_mat[s_va, h_va], 0.0)
    ids = fr.index.to_numpy()

    if verbose:
        dt = time.time() - t0
        if fold != "test":
            act = np.log1p(fr["sales"].to_numpy(dtype=np.float64))
            sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
            bs = float(np.mean(act - p_log))
            print(f"[P27_DL_V2] {fold:10s} ({dt:5.1f}s) | {len(seeds)}-seed Huber WaveNet-v2 = {sc:.5f} (bias={bs:+.4f})", flush=True)
        else:
            print(f"[P27_DL_V2] {fold:10s} ({dt:5.1f}s) | test mean_log={p_log.mean():.4f}", flush=True)

    return pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
