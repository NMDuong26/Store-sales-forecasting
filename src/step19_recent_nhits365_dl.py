"""Step 19 (Pillar 3): Post-Promo Exact-Log365 Joint-16 Deep Neural N-HiTS (`DL365`).

Upgrades our Non-Tree Deep Learning pillar (`DL`, which holds 5.3-11.3% weight — especially 11.3%
at h=11..16!) into the exact winning Post-Promo regime:
  1. Trains EXCLUSIVELY on Post-Promo-Launch history (`o >= max(485, cutoff - 820)`, 2014-05+ ->
     ZERO 2013/early-2014 fake `onpromotion == 0.0000` contamination!).
  2. ZERO pre-launch zero masking (uses raw `panel.y` & `panel.y_pos_only` strictly <= cutoff!).
  3. Shares `st_r = build_recent_z365_state(panel, cutoff)` (`Step 2 tx_hat` + leap-year `cal_yr`)
     with Pillars 1 & 2!
  4. Fast CPU-blazing 3-seed PyTorch `MultiScaleWaveNetHurdle` Joint-16 (~2.0 min/fold on 4 threads),
     exact `log1p` SmoothL1 + MSE loss, zero temporary checkpoint files left behind!
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .step1_clean_data import HORIZON, fold_frame_v5
from .step4_seq_dl import MultiScaleWaveNetHurdle
from .step9_hier_pf_hurdle_rec import _safe_nanmean
from .step11_clean_nhits_dl import build_clean_seq_windows
from .step17_recent_pfz365 import build_recent_z365_state

SEEDS_S19_DL = (191, 192, 193)


def _build_postpromo_dl_view(
    panel: SimpleNamespace,
    cutoff: int,
    st_r: SimpleNamespace,
) -> SimpleNamespace:
    """Strictly causal Post-Promo DL view (ZERO pre-launch zero masking, reuses st_r tx_z & cal_yr!)."""
    n_s, n_d = panel.y.shape
    Y_raw = panel.y.copy().astype(np.float32)
    Y_raw[:, cutoff + 1 :] = np.nan
    Y_pos_raw = panel.y_pos_only.copy().astype(np.float32)
    Y_pos_raw[:, cutoff + 1 :] = np.nan

    n_fams = int(panel.family_codes.max()) + 1
    n_cf = int(panel.cluster_fam_codes.max()) + 1
    n_st = len(panel.store_index)

    fam_daily = np.full((n_fams, n_d), np.nan, dtype=np.float32)
    for f in range(n_fams):
        fam_daily[f, : cutoff + 1] = _safe_nanmean(Y_raw[panel.family_codes == f, : cutoff + 1], axis=0)

    cf_daily = np.full((n_cf, n_d), np.nan, dtype=np.float32)
    for cf in range(n_cf):
        cf_daily[cf, : cutoff + 1] = _safe_nanmean(Y_raw[panel.cluster_fam_codes == cf, : cutoff + 1], axis=0)

    st_daily = np.full((n_st, n_d), np.nan, dtype=np.float32)
    for st in range(n_st):
        st_daily[st, : cutoff + 1] = _safe_nanmean(Y_raw[panel.store_codes == st, : cutoff + 1], axis=0)

    # Reuse Step 2 recursive tx_hat from st_r.tx_z (clipped to [-2.5, 2.5])
    tx_hat_delta = np.clip(st_r.tx_z.astype(np.float32), -2.5, 2.5)

    # Neutral first_pos = 0 (NO pre-launch masking!)
    first_pos = np.zeros(n_s, dtype=np.int32)

    return SimpleNamespace(
        y=Y_raw,
        y_pos_only=Y_pos_raw,
        first_pos=first_pos,
        family_daily=fam_daily,
        cluster_fam_daily=cf_daily,
        store_daily=st_daily,
        tx_hat_delta=tx_hat_delta,
        cal_yr=st_r.cal_yr,
    )


def _fit_one_seed_s19(
    panel: SimpleNamespace,
    tr_data: dict[str, np.ndarray],
    va_data: dict[str, np.ndarray],
    seed: int,
    epochs: int,
    batch_size: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    model = MultiScaleWaveNetHurdle(
        n_stores=len(panel.store_index),
        n_families=panel.n_families,
        n_clusters=int(panel.cluster_codes.max()) + 1,
        n_states=int(panel.state_codes.max()) + 1,
        n_types=int(panel.type_codes.max()) + 1,
        c_past=10,
        c_year=4,
        c_fut=34,
        c_skip=15,
        c_scal=8,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=1.5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=1e-4)

    n_tr = len(tr_data["y"])
    t_past = torch.from_numpy(tr_data["past"])
    t_year = torch.from_numpy(tr_data["year"])
    t_fut = torch.from_numpy(tr_data["fut"])
    t_skip = torch.from_numpy(tr_data["skip"])
    t_anc = torch.from_numpy(tr_data["anc"])
    t_canc = torch.from_numpy(tr_data["canc"])
    t_scal = torch.from_numpy(tr_data["scal"])
    t_cats = torch.from_numpy(tr_data["cats"])
    t_y = torch.from_numpy(tr_data["y"])
    t_ymask = torch.from_numpy(tr_data["ymask"])
    t_w = torch.from_numpy(tr_data["weight"])

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tot_mse, tot_w = 0.0, 0.0
        for b_idx in perm.split(batch_size):
            bfut = t_fut[b_idx].to(device).clone()
            bfut[:, :, 7] = bfut[:, :, 7] + 0.08 * torch.randn_like(bfut[:, :, 7])

            yh, yd, yu, lp = model(
                t_past[b_idx].to(device),
                t_year[b_idx].to(device),
                bfut,
                t_skip[b_idx].to(device),
                t_anc[b_idx].to(device),
                t_canc[b_idx].to(device),
                t_scal[b_idx].to(device),
                t_cats[b_idx].to(device),
            )
            yb = t_y[b_idx].to(device)
            mb = t_ymask[b_idx].to(device)
            wb = t_w[b_idx].to(device)[:, None] * mb
            w_sum = wb.sum().clamp_min(1.0)

            loss_main = (
                0.60 * F.smooth_l1_loss(yh, yb, beta=1.2, reduction="none")
                + 0.40 * (yh - yb).square()
            )
            loss_main = (loss_main * wb).sum() / w_sum
            loss_dir = (F.smooth_l1_loss(yd, yb, beta=1.2, reduction="none") * wb).sum() / w_sum
            loss_hurd = (F.smooth_l1_loss(yu, yb, beta=1.2, reduction="none") * wb).sum() / w_sum
            loss_bce = (F.binary_cross_entropy_with_logits(lp, (yb > 0.0).float(), reduction="none") * wb).sum() / w_sum

            loss = loss_main + 0.10 * loss_dir + 0.10 * loss_hurd + 0.10 * loss_bce
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
            with torch.no_grad():
                tot_mse += float(((yh - yb).square() * wb).sum().item())
                tot_w += float(w_sum.item())
        scheduler.step()
        if ep in (1, max(1, epochs // 2), epochs):
            print(f"    seed={seed:4d} | ep {ep:2d}/{epochs} | train_rmsle~{np.sqrt(tot_mse / max(tot_w, 1.0)):.4f} | {time.time() - t0:5.1f}s", flush=True)

    model.eval()
    preds = []
    n_va = len(va_data["anc"])
    with torch.inference_mode():
        for start in range(0, n_va, 512):
            sl = slice(start, min(start + 512, n_va))
            yh, _, _, _ = model(
                torch.from_numpy(va_data["past"][sl]).to(device),
                torch.from_numpy(va_data["year"][sl]).to(device),
                torch.from_numpy(va_data["fut"][sl]).to(device),
                torch.from_numpy(va_data["skip"][sl]).to(device),
                torch.from_numpy(va_data["anc"][sl]).to(device),
                torch.from_numpy(va_data["canc"][sl]).to(device),
                torch.from_numpy(va_data["scal"][sl]).to(device),
                torch.from_numpy(va_data["cats"][sl]).to(device),
            )
            preds.append(yh.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def train_predict_step19_recent_nhits365_dl(
    panel: SimpleNamespace,
    fold: str,
    st_r: SimpleNamespace | None = None,
    origin_step: int = 12,
    seeds: tuple[int, ...] = SEEDS_S19_DL,
    epochs: int = 10,
    batch_size: int = 1536,
    smoke: bool = False,
    force_retrain: bool = False,
) -> pd.DataFrame:
    """Train & cache Step 19 Pillar 3 Post-Promo Joint-16 N-HiTS Deep Learning (`DL365`)."""
    res_dir = panel.results_dir
    out_path = res_dir / f"step19_nhits365_dl_{fold}.csv"
    if (not smoke) and (not force_retrain) and out_path.exists():
        print(f"{fold:10s} | Đã có file Step 19 Post-Promo NHiTS-365 DL -> nạp từ cache!", flush=True)
        return pd.read_csv(out_path)

    t0 = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    d_va = frame["day"].to_numpy(dtype=np.int32)
    ld_va = (d_va - cutoff).astype(np.int32)

    hist_sales = panel.sales_raw[:, : cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    if st_r is None:
        st_r = build_recent_z365_state(panel, cutoff, smoke=smoke)
    cv = _build_postpromo_dl_view(panel, cutoff, st_r)

    # Post-Promo-Launch origins ONLY (lo_o >= 485 = 2014-05-01; ZERO 2013/early-2014 fake promo=0!)
    lo_o = max(485, cutoff - (240 if smoke else 820))
    if smoke:
        origins = sorted(set(list(range(cutoff - 16, lo_o - 1, -40)) + [cutoff - 8]), reverse=True)
        run_seeds = (191,)
        run_epochs = 3
    else:
        base_o = list(range(cutoff - 16, lo_o - 1, -origin_step))
        recent_o = [o for o in (cutoff - 6, cutoff - 10, cutoff - 13) if o >= lo_o]
        anniv_o = [o for o in range(cutoff - 350, max(lo_o, cutoff - 392) - 1, -6) if o >= lo_o]
        origins = sorted(set(base_o + recent_o + anniv_o), reverse=True)
        run_seeds = seeds
        run_epochs = epochs

    print(f"{fold:10s} | Step 19 Post-Promo NHiTS-365 DL: Dựng {len(origins)} origins joint-16...", flush=True)
    tr_data = build_clean_seq_windows(panel, cv, origins, cutoff, is_train=True)
    va_data = build_clean_seq_windows(panel, cv, [cutoff], cutoff, is_train=False)
    print(f"{fold:10s} | n_windows={len(tr_data['y']):,d} ({time.time() - t0:.1f}s)", flush=True)

    act = np.log1p(frame["sales"].to_numpy()) if fold != "test" else None
    pred_ens = np.zeros((panel.n_series, HORIZON), dtype=np.float64)

    for seed in run_seeds:
        y_va = _fit_one_seed_s19(panel, tr_data, va_data, seed=seed, epochs=run_epochs, batch_size=batch_size)
        if act is not None:
            ps = np.where(never_sold[s_va], 0.0, np.maximum(y_va[s_va, ld_va - 1], 0.0))
            print(f"    seed={seed:4d} | VAL RMSLE={np.sqrt(np.mean((ps - act) ** 2)):.5f} | bias={np.mean(ps - act):+.4f}", flush=True)
        pred_ens += y_va / len(run_seeds)

    pred_ens[never_sold, :] = 0.0
    p_log = np.maximum(pred_ens[s_va, ld_va - 1], 0.0)
    assert np.isfinite(p_log).all(), f"Non-finite in step19_nhits365_dl_{fold}"
    df_out = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
    if not smoke:
        tmp = out_path.with_suffix(".tmp")
        df_out.to_csv(tmp, index=False)
        tmp.replace(out_path)

    if act is not None:
        sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
        sc_e = float(np.sqrt(np.mean((p_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)))
        sc_l = float(np.sqrt(np.mean((p_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)))
        print(
            f"==> {fold:10s} [STEP 19 NHITS-365] | RMSLE={sc:.5f} (h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) "
            f"| bias={np.mean(p_log - act):+.4f} | {time.time() - t0:.1f}s\n",
            flush=True,
        )
    else:
        print(f"==> {fold:10s} | Hoàn tất Step 19 Post-Promo NHiTS-365 DL ({time.time() - t0:.1f}s)!\n", flush=True)

    return df_out
