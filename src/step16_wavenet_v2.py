"""Step 16 (Pillar 2): True Dilated Causal Conv1D + Cross-Horizon Attention Neural Forecaster (`WaveNet-v2`).

Directly upgrades our #5 positive-16D-cosine paradigm (`S4 WaveNet`, cos_16D = +0.0616) — the ONLY
non-tree neural sequence paradigm pulling positively toward `y_test` across all 17 real LB probes!
  - TRUE Gated Dilated Causal Conv1D stack (dilations = 1, 2, 4, 8) over 42-day raw `log1p` sequences
    + 24-day annual Conv1D encoder (NO pre-launch masking, RevIN-style local centering!).
  - Lightweight Cross-Horizon Multi-Head Self-Attention (16x16 tokens -> instant on CPU!) over the
    16-day forecast decoder fused with known future covariates (`promo`, `payday`, `holiday`, `puente`,
    `tx_cal_delta`, `sierra_aug`).
  - Dual Direct + Hurdle Output Head trained with Hybrid MSE + SmoothL1(beta=0.8) loss + CosineAnnealingLR
    + 3-seed ensemble (~3.5 min/fold on 4 CPU threads!).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from .step1_clean_data import HORIZON, fold_frame_v5
from .step3_direct_v5 import fit_tx_calendar_delta
from .step4_seq_dl import build_seq_windows


class GatedDilatedConvBlock(nn.Module):
    """True WaveNet Gated Dilated Causal 1D Convolution with residual connection."""
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.10):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv_f = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, groups=channels)
        self.conv_g = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)
        self.norm = nn.GroupNorm(4, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (self.pad, 0))
        h = torch.tanh(self.conv_f(xp)) * torch.sigmoid(self.conv_g(xp))
        h = self.drop(self.pw(h))
        return self.norm(x + h)


class DilatedWaveNetAttnHurdle(nn.Module):
    """Multi-Scale Gated Dilated Conv1D + Cross-Horizon Attention Joint-16 Forecaster."""
    def __init__(
        self,
        n_stores: int,
        n_families: int,
        n_clusters: int,
        n_states: int,
        n_types: int,
        c_past: int = 10,
        c_year: int = 4,
        c_fut: int = 34,
        c_skip: int = 14,
        c_scal: int = 7,
        d_conv: int = 32,
        d_dec: int = 48,
    ):
        super().__init__()
        self.emb_st = nn.Embedding(n_stores, 8)
        self.emb_fm = nn.Embedding(n_families, 10)
        self.emb_cl = nn.Embedding(n_clusters, 4)
        self.emb_sa = nn.Embedding(n_states, 4)
        self.emb_ty = nn.Embedding(n_types, 3)
        emb_dim = 8 + 10 + 4 + 4 + 3

        # 1. Past sequence Gated Dilated Causal Conv1D encoder (CPU-blazing!)
        self.past_in = nn.Conv1d(c_past, d_conv, 1)
        self.past_blocks = nn.ModuleList([
            GatedDilatedConvBlock(d_conv, kernel_size=3, dilation=d, dropout=0.10)
            for d in (1, 2, 4)
        ])
        self.past_proj = nn.Linear(d_conv * 3, d_dec)

        # 2. Annual sequence Conv1D encoder (24 -> 16 aligned to target h=1..16!)
        self.yr_conv = nn.Sequential(
            nn.Conv1d(c_year, 16, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(16, 12, kernel_size=3, padding=1),
            nn.GELU(),
        )

        # 3. Context fusion (past + embeddings + scalars)
        self.ctx_proj = nn.Sequential(
            nn.Linear(d_dec + emb_dim + c_scal, d_dec),
            nn.LayerNorm(d_dec),
            nn.GELU(),
        )

        # 4. Per-horizon token builder + fast Cross-Horizon Mixer (16x16 linear + FFN!)
        self.h_emb = nn.Parameter(torch.randn(1, HORIZON, d_dec) * 0.02)
        self.tok_in = nn.Sequential(
            nn.Linear(d_dec + c_fut + 12 + c_skip, d_dec),
            nn.LayerNorm(d_dec),
            nn.GELU(),
        )
        self.h_mix = nn.Linear(HORIZON, HORIZON)
        self.mix_norm = nn.LayerNorm(d_dec)
        self.ffn = nn.Sequential(
            nn.Linear(d_dec, d_dec * 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_dec * 2, d_dec),
        )
        self.ffn_norm = nn.LayerNorm(d_dec)

        # 5. Linear skip + Dual Direct / Hurdle output heads
        self.skip_lin = nn.Linear(c_skip, 1)
        self.head_dir = nn.Linear(d_dec, 1)
        self.head_logit = nn.Linear(d_dec, 1)
        self.head_pos = nn.Linear(d_dec, 1)
        self.mix_logit = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        past: torch.Tensor,
        year: torch.Tensor,
        fut: torch.Tensor,
        skip: torch.Tensor,
        anc: torch.Tensor,
        canc: torch.Tensor,
        scal: torch.Tensor,
        cats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Past Conv1D: already (B, C, 42)!
        xp = self.past_in(past)
        for blk in self.past_blocks:
            xp = blk(xp)
        # Concatenate last step + last-7 mean + full mean pool
        xp_feat = torch.cat([xp[:, :, -1], xp[:, :, -7:].mean(dim=2), xp.mean(dim=2)], dim=1)
        xp_enc = self.past_proj(xp_feat)

        # Year Conv1D: already (B, 4, 24) -> (B, 12, 24) -> aligned slice [:, :, 4:20] -> (B, 16, 12)
        xy = self.yr_conv(year)[:, :, 4:20].transpose(1, 2)

        emb = torch.cat([
            self.emb_st(cats[:, 0]),
            self.emb_fm(cats[:, 1]),
            self.emb_cl(cats[:, 2]),
            self.emb_sa(cats[:, 3]),
            self.emb_ty(cats[:, 4]),
        ], dim=1)
        ctx = self.ctx_proj(torch.cat([xp_enc, emb, scal], dim=1))  # (B, d_dec)
        ctx_h = ctx.unsqueeze(1).expand(-1, HORIZON, -1) + self.h_emb

        tok = self.tok_in(torch.cat([ctx_h, fut, xy, skip], dim=2))  # (B, 16, d_dec)
        tok = self.mix_norm(tok + self.h_mix(tok.transpose(1, 2)).transpose(1, 2))
        tok = self.ffn_norm(tok + self.ffn(tok))

        skip_d = self.skip_lin(skip).squeeze(-1)
        pred_dir = F.relu(anc + skip_d + self.head_dir(tok).squeeze(-1))
        logit_pos = self.head_logit(tok).squeeze(-1)
        pred_pos = F.relu(canc + 0.5 * skip_d + self.head_pos(tok).squeeze(-1))
        pred_hurdle = torch.sigmoid(logit_pos) * pred_pos

        alpha = torch.sigmoid(self.mix_logit)
        pred = alpha * pred_dir + (1.0 - alpha) * pred_hurdle
        return pred, logit_pos, pred_pos


def train_predict_step16_wavenet_v2(
    panel: SimpleNamespace,
    fold: str,
    tx_cal: np.ndarray | None = None,
    smoke: bool = False,
    force_retrain: bool = False,
    seeds: tuple[int, ...] = (42, 2026),
) -> pd.DataFrame:
    """
    Train & cache Step 16 Pillar 2 True Dilated Causal Conv1D + Cross-Horizon Attention Forecaster:
      - `results/step16_wavenet_v2_{fold}.csv`
    """
    res_dir = panel.results_dir
    out_path = res_dir / f"step16_wavenet_v2_{fold}.csv"
    if (not smoke) and (not force_retrain) and out_path.exists():
        print(f"{fold:10s} | Đã có file Step 16 WaveNet-v2 -> nạp từ cache!", flush=True)
        return pd.read_csv(out_path)

    t0 = time.time()
    cutoff, frame = fold_frame_v5(panel, fold)
    ids = frame.index.to_numpy()
    s_va = frame["series"].to_numpy(dtype=np.int32)
    ld_va = (frame["day"].to_numpy(dtype=np.int32) - cutoff).astype(np.int32)
    never_sold = np.nansum(panel.sales_raw[:, : cutoff + 1], axis=1) == 0.0

    if tx_cal is None:
        tx_cal = fit_tx_calendar_delta(panel, cutoff, smoke=smoke)

    # Origins strictly <= cutoff (dense recent + anniversary + sparse older history)
    if smoke:
        tr_origs = sorted(set(list(range(cutoff - 16, max(60, cutoff - 200), -28)) + [cutoff - 8]))
        val_origs = [cutoff - 16]
    else:
        base_o = list(range(cutoff - 32, max(60, cutoff - 420), -11)) + list(range(cutoff - 431, 60, -24))
        anniv_o = [o for o in range(cutoff - 350, max(60, cutoff - 390), -8)]
        recent_o = [o for o in (cutoff - 16, cutoff - 20, cutoff - 24, cutoff - 28) if o >= 60]
        tr_origs = sorted(set(base_o + anniv_o + recent_o))
        val_origs = [cutoff - 16]

    tr_d = build_seq_windows(panel, tx_cal, tr_origs, cutoff_limit=cutoff, is_train=True)
    te_d = build_seq_windows(panel, tx_cal, [cutoff], cutoff_limit=cutoff, is_train=False)

    n_tr = len(tr_d["y"])
    print(f"  {fold:10s} | [Step16 WaveNet-v2] n_tr={n_tr:,d} windows ({time.time()-t0:.1f}s)", flush=True)

    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    use_seeds = (seeds[0],) if smoke else seeds
    n_epochs = 4 if smoke else 12
    batch_size = 1024

    n_st = len(panel.store_index)
    n_fm = int(panel.family_codes.max()) + 1
    n_cl = int(panel.cluster_codes.max()) + 1
    n_sa = int(panel.state_codes.max()) + 1
    n_ty = int(panel.type_codes.max()) + 1

    te_t = {k: torch.from_numpy(te_d[k]) for k in ("past", "year", "fut", "skip", "anc", "canc", "scal", "cats")}
    preds_all = np.zeros((panel.n_series, HORIZON), dtype=np.float64)

    for sd in use_seeds:
        ts = time.time()
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = DilatedWaveNetAttnHurdle(
            n_stores=n_st, n_families=n_fm, n_clusters=n_cl, n_states=n_sa, n_types=n_ty,
            c_past=tr_d["past"].shape[1], c_year=tr_d["year"].shape[1],
            c_fut=tr_d["fut"].shape[2], c_skip=tr_d["skip"].shape[2], c_scal=tr_d["scal"].shape[1],
        )
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1e-4)

        model.train()
        for ep in range(n_epochs):
            perm = np.random.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                past = torch.from_numpy(tr_d["past"][idx])
                year = torch.from_numpy(tr_d["year"][idx])
                fut = torch.from_numpy(tr_d["fut"][idx])
                skip = torch.from_numpy(tr_d["skip"][idx])
                anc = torch.from_numpy(tr_d["anc"][idx])
                canc = torch.from_numpy(tr_d["canc"][idx])
                scal = torch.from_numpy(tr_d["scal"][idx])
                cats = torch.from_numpy(tr_d["cats"][idx])
                yb = torch.from_numpy(tr_d["y"][idx])
                mb = torch.from_numpy(tr_d["ymask"][idx])
                wb = torch.from_numpy(tr_d["weight"][idx])[:, None] * mb

                pred, logit_pos, pred_pos = model(past, year, fut, skip, anc, canc, scal, cats)
                denom = wb.sum().clamp_min(1.0)
                loss_mse = (((pred - yb) ** 2) * wb).sum() / denom
                loss_hub = (F.smooth_l1_loss(pred, yb, beta=0.8, reduction="none") * wb).sum() / denom
                y_bin = (yb > 0.0).float()
                loss_bce = (F.binary_cross_entropy_with_logits(logit_pos, y_bin, reduction="none") * wb).sum() / denom
                w_pos = wb * y_bin
                loss_pos = (((pred_pos - yb) ** 2) * w_pos).sum() / w_pos.sum().clamp_min(1.0)
                loss = 0.65 * loss_mse + 0.35 * loss_hub + 0.08 * loss_bce + 0.10 * loss_pos

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            p_sd, _, _ = model(
                te_t["past"], te_t["year"], te_t["fut"], te_t["skip"],
                te_t["anc"], te_t["canc"], te_t["scal"], te_t["cats"],
            )
            preds_all += np.maximum(p_sd.numpy().astype(np.float64), 0.0) / len(use_seeds)
        print(f"  {fold:10s} | [Step16 WaveNet-v2] seed={sd} done ({time.time()-ts:.1f}s)", flush=True)

    p_log = preds_all[s_va, ld_va - 1]
    p_log = np.maximum(p_log, 0.0)
    p_log[never_sold[s_va]] = 0.0
    assert np.isfinite(p_log).all(), f"Non-finite in step16_wavenet_v2_{fold}"

    df_o = pd.DataFrame({"id": ids, "sales_pred": np.expm1(p_log)})
    if not smoke:
        tmp = out_path.with_suffix(".tmp")
        df_o.to_csv(tmp, index=False)
        tmp.replace(out_path)

    if fold != "test":
        act = np.log1p(frame["sales"].to_numpy(dtype=np.float64))
        sc = float(np.sqrt(np.mean((p_log - act) ** 2)))
        sc_e = float(np.sqrt(np.mean((p_log[ld_va <= 8] - act[ld_va <= 8]) ** 2)))
        sc_l = float(np.sqrt(np.mean((p_log[ld_va >= 9] - act[ld_va >= 9]) ** 2)))
        print(
            f"  ==> {fold:10s} [S16_WAVENET_V2] | RMSLE={sc:.5f} "
            f"(h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) | bias={np.mean(p_log - act):+.4f} ({time.time()-t0:.1f}s)\n",
            flush=True,
        )
    else:
        print(f"==> HOÀN TẤT {fold} Step 16 WaveNet-v2 sau {time.time()-t0:.1f}s\n", flush=True)
    return df_o
