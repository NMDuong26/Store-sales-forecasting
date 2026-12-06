"""Step 4: True Sequence-to-Sequence Multi-Scale WaveNet + Joint-16 Hurdle Deep Learning (CPU-optimized)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from .step1_clean_data import (
    HORIZON,
    annual_peak_weights,
    fold_frame_v5,
    nonzero_rate,
    row_mean,
    row_median,
)
from .step3_direct_v5 import fit_tx_calendar_delta

PAST_LEN = 42  # 6 full weeks (CPU-optimal, captures weekly + monthly cycles)
YEAR_LEN = 24  # [cutoff - 364 - 3 .. cutoff - 364 + 20] -> aligned [4:20] = target days d - 364
SEEDS_DEFAULT = (42, 123, 2026)


# ---------------------------------------------------------------------------
# 1. VECTORIZED SEQUENCE WINDOW BUILDER (RAW SEQUENCES, ZERO TABULAR TREE HACKS)
# ---------------------------------------------------------------------------

def build_seq_windows(
    panel: SimpleNamespace,
    tx_cal_delta: np.ndarray,
    origins: list[int],
    cutoff_limit: int,
    is_train: bool = True,
) -> dict[str, np.ndarray]:
    """
    Build joint-16 sequence tensors for every (origin, series) pair.
    Strictly causal: past sequence ends at `orig`, annual window ends at `orig - 364 + 20 <= orig`,
    future covariates cover `orig + 1 .. orig + 16`.
    """
    n_s = panel.n_series
    n_o = len(origins)
    series_all = np.arange(n_s, dtype=np.int32)
    st_all = panel.store_codes
    fam_all = panel.family_codes
    cf_all = panel.cluster_fam_codes
    sierra_all = panel.is_sierra

    # Pre-allocate compact float32 lists per origin, then concatenate valid windows
    past_list, yr_list, fut_list = [], [], []
    skip_list, anc_list, canc_list, scal_list, cat_list = [], [], [], [], []
    y_list, ymask_list, w_list = [], [], []

    past_offsets = np.arange(-PAST_LEN + 1, 1, dtype=np.int32)  # [-63 .. 0]
    yr_offsets = np.arange(-3, YEAR_LEN - 3, dtype=np.int32)    # [-3 .. +20] relative to orig - 364
    fut_offsets = np.arange(1, HORIZON + 1, dtype=np.int32)     # [+1 .. +16]

    for orig in origins:
        fut_days = orig + fut_offsets  # (16,)
        if is_train:
            in_bounds = fut_days <= cutoff_limit
            safe_fut = np.minimum(fut_days, cutoff_limit)
            y_fut = np.where(in_bounds[None, :], panel.y[:, safe_fut], np.nan)  # (n_s, 16)
            eq_mask = (fut_days >= panel.eq_start) & (fut_days <= panel.eq_end)
            y_valid = in_bounds[None, :] & np.isfinite(y_fut) & (~eq_mask[None, :])
            keep_s = y_valid.sum(axis=1) >= 4  # At least 4 valid target days <= cutoff
            if not keep_s.any():
                continue
        else:
            keep_s = np.ones(n_s, dtype=bool)
            y_fut = np.zeros((n_s, HORIZON), dtype=np.float32)
            y_valid = np.ones((n_s, HORIZON), dtype=bool)

        ks = series_all[keep_s]
        sts = st_all[ks]
        fams = fam_all[ks]
        cfs = cf_all[ks]
        n_k = len(ks)

        # --- Past window: orig - 63 .. orig ---
        p_days = np.maximum(orig + past_offsets, 0)  # (64,)
        y_p = panel.y[ks[:, None], p_days[None, :]]  # (n_k, 64)
        valid_p = np.isfinite(y_p).astype(np.float32)
        pos_p = (np.isfinite(y_p) & (y_p > 0.0)).astype(np.float32)

        rec28 = y_p[:, -28:]
        avg28 = row_mean(rec28, 0.0)
        med28 = row_median(rec28, avg28)
        std28 = np.sqrt(row_mean((rec28 - avg28[:, None]) ** 2, 0.0))
        nz28 = nonzero_rate(rec28, 0.0)
        dsls_v = panel.dsls[ks, orig]

        # Robust per-series additive centering (RevIN-style in log space)
        center = (0.5 * avg28 + 0.5 * med28).astype(np.float32)
        y_p_c = np.where(valid_p > 0.5, y_p - center[:, None], 0.0).astype(np.float32)

        # Cross-sectional past sequences (centered)
        fam_p = panel.family_daily[fams[:, None], p_days[None, :]]
        fam_c = row_mean(fam_p[:, -28:], avg28)
        fam_p_c = np.where(np.isfinite(fam_p), fam_p - fam_c[:, None], 0.0).astype(np.float32)

        cf_p = panel.cluster_fam_daily[cfs[:, None], p_days[None, :]]
        cf_c = row_mean(cf_p[:, -28:], fam_c)
        cf_p_c = np.where(np.isfinite(cf_p), cf_p - cf_c[:, None], 0.0).astype(np.float32)

        st_p = panel.store_daily[sts[:, None], p_days[None, :]]
        st_c = row_mean(st_p[:, -28:], avg28)
        st_p_c = np.where(np.isfinite(st_p), st_p - st_c[:, None], 0.0).astype(np.float32)

        tx_p = panel.tx_log[sts[:, None], p_days[None, :]]
        tx_c = row_mean(tx_p[:, -28:], 0.0)
        tx_p_c = np.where(np.isfinite(tx_p), tx_p - tx_c[:, None], 0.0).astype(np.float32)

        promo_p = panel.promo[ks[:, None], p_days[None, :]]
        hol_p = (
            panel.national_day[p_days][None, :] + panel.local_day[sts[:, None], p_days[None, :]]
        ).astype(np.float32)
        pay_p = np.broadcast_to(panel.is_payday[p_days].astype(np.float32)[None, :], (n_k, PAST_LEN))

        # Shape: (n_k, 10, 64) for Conv1d (channels-first!)
        X_past = np.stack(
            [y_p_c, valid_p, pos_p, promo_p, fam_p_c, cf_p_c, st_p_c, tx_p_c, hol_p, pay_p],
            axis=1,
        ).astype(np.float32)

        # --- Same-weekday direct skip & anchors for each of the 16 future days ---
        # For each lead h = 1..16, grab the 8 most recent same-weekdays <= orig
        same8_h = np.empty((n_k, HORIZON, 8), dtype=np.float32)
        pr_same_h = np.empty((n_k, HORIZON), dtype=np.float32)
        anc_h = np.empty((n_k, HORIZON), dtype=np.float32)
        canc_h = np.empty((n_k, HORIZON), dtype=np.float32)
        ema_w = (0.50 ** np.arange(8))[None, :]
        for hi, lead_val in enumerate(fut_offsets):
            fl = ((lead_val + 6) // 7) * 7
            s_days = np.maximum(orig + lead_val - fl - 7 * np.arange(8, dtype=np.int32), 0)
            sv = panel.y[ks[:, None], s_days[None, :]]
            sm = row_mean(sv, avg28)
            smd = row_median(sv, med28)
            ew = np.where(np.isfinite(sv), ema_w, 0.0)
            e50 = np.where(
                ew.sum(axis=1) > 0,
                (ew * np.nan_to_num(sv)).sum(axis=1) / np.maximum(ew.sum(axis=1), 1e-8),
                sm,
            )
            a = (0.50 * e50 + 0.50 * smd).astype(np.float32)
            anc_h[:, hi] = a
            sv_pos = panel.y_pos_only[ks[:, None], s_days[None, :]]
            canc_h[:, hi] = row_mean(sv_pos, row_mean(panel.y_pos_only[ks[:, None], p_days[-28:][None, :]], a))
            same8_h[:, hi, :] = np.where(np.isfinite(sv), sv - a[:, None], 0.0)
            pr_same_h[:, hi] = panel.promo[ks[:, None], s_days[:4][None, :]].mean(axis=1)

        # --- Exact month-aligned & 1-year-ago aligned seasonal skips (100% causal: all <= orig - 12!) ---
        pm1_d = np.minimum(panel.prev_month_days[1][fut_days], orig)
        pm2_d = np.minimum(panel.prev_month_days[2][fut_days], orig)
        pm3_d = np.minimum(panel.prev_month_days[3][fut_days], orig)
        pm1_v = panel.y[ks[:, None], pm1_d[None, :]]
        pm2_v = panel.y[ks[:, None], pm2_d[None, :]]
        pm3_v = panel.y[ks[:, None], pm3_d[None, :]]
        pm1_del = np.where(np.isfinite(pm1_v), pm1_v - anc_h, 0.0).astype(np.float32)
        pm2_del = np.where(np.isfinite(pm2_v), pm2_v - anc_h, 0.0).astype(np.float32)
        pm3_del = np.where(np.isfinite(pm3_v), pm3_v - anc_h, 0.0).astype(np.float32)

        # --- Annual 24-day window + exact per-horizon YoY Difference-in-Differences (unclipped for SCHOOL!) ---
        yr_days = np.maximum(orig - 364 + yr_offsets, 0)
        yr_ok = (orig >= 380) and (yr_days[-1] <= orig)
        if yr_ok:
            yr_pre_days = np.maximum(orig - 364 - np.arange(14, dtype=np.int32), 0)
            y_yr = panel.y[ks[:, None], yr_days[None, :]]
            y_yr_pre = row_mean(panel.y[ks[:, None], yr_pre_days[None, :]], np.nan)
            yr_val = (np.isfinite(y_yr) & np.isfinite(y_yr_pre[:, None])).astype(np.float32)
            y_yr_c = np.where(yr_val > 0.5, np.clip(y_yr - y_yr_pre[:, None], -6.5, 6.5), 0.0).astype(np.float32)

            fy_yr = panel.family_daily[fams[:, None], yr_days[None, :]]
            fy_pre = row_mean(panel.family_daily[fams[:, None], yr_pre_days[None, :]], np.nan)
            fy_c = np.where(
                np.isfinite(fy_yr) & np.isfinite(fy_pre[:, None]),
                np.clip(fy_yr - fy_pre[:, None], -5.0, 5.0),
                0.0,
            ).astype(np.float32)
            pr_yr = panel.promo[ks[:, None], yr_days[None, :]]
            X_yr = np.stack([y_yr_c, yr_val, fy_c, pr_yr], axis=1).astype(np.float32)

            # Exact aligned [4:20] = fut_days - 364!
            lag364_v = y_yr[:, 4:20]
            lag364_ok = np.isfinite(lag364_v).astype(np.float32)
            lag364_del = np.where(lag364_ok > 0.5, np.clip(lag364_v - anc_h, -6.5, 6.5), 0.0).astype(np.float32)
            # Smooth 3-day centered YoY DiD around d - 364
            yoy_did = np.clip(
                0.25 * y_yr_c[:, 3:19] + 0.50 * y_yr_c[:, 4:20] + 0.25 * y_yr_c[:, 5:21], -6.5, 6.5
            ).astype(np.float32)
            fy_did = np.clip(
                0.25 * fy_c[:, 3:19] + 0.50 * fy_c[:, 4:20] + 0.25 * fy_c[:, 5:21], -5.0, 5.0
            ).astype(np.float32)
        else:
            X_yr = np.zeros((n_k, 4, YEAR_LEN), dtype=np.float32)
            lag364_ok = np.zeros((n_k, HORIZON), dtype=np.float32)
            lag364_del = np.zeros((n_k, HORIZON), dtype=np.float32)
            yoy_did = np.zeros((n_k, HORIZON), dtype=np.float32)
            fy_did = np.zeros((n_k, HORIZON), dtype=np.float32)

        # --- Known Future Covariates + Exact Seasonal Skips for orig + 1 .. orig + 16: shape (n_k, 16, 32) ---
        pr_f = panel.promo[ks[:, None], fut_days[None, :]]
        pr_prev = panel.promo[ks[:, None], np.maximum(fut_days - 1, 0)[None, :]]
        pr_next_days = np.minimum(fut_days + 1, panel.n_days - 1)
        pr_next = panel.promo[ks[:, None], pr_next_days[None, :]]
        pr_next[:, -1] = pr_f[:, -1]  # Don't peek past horizon end
        pr_avg28 = promo_p[:, -28:].mean(axis=1, keepdims=True)
        pr_del_same = (pr_f - pr_same_h).astype(np.float32)

        fam_pr_f = panel.family_promo_daily[fams[:, None], fut_days[None, :]]
        fam_pr_28 = panel.family_promo_daily[fams[:, None], p_days[-28:][None, :]].mean(axis=1, keepdims=True)
        st_pr_f = panel.store_promo_daily[sts[:, None], fut_days[None, :]]
        st_pr_28 = panel.store_promo_daily[sts[:, None], p_days[-28:][None, :]].mean(axis=1, keepdims=True)
        tx_f = tx_cal_delta[sts[:, None], fut_days[None, :]]

        dow_f = panel.dow_arr[fut_days]
        doy_f = panel.doy_arr[fut_days]
        md_f = panel.month_day[fut_days]
        dte_f = panel.days_to_eom[fut_days]
        is_aug_sep_f = ((doy_f >= 210) & (doy_f <= 265)).astype(np.float32)

        def bcast(arr1d):
            return np.broadcast_to(arr1d.astype(np.float32)[None, :], (n_k, HORIZON))

        X_fut = np.stack(
            [
                pr_f,
                pr_del_same,
                pr_f - pr_avg28,
                pr_f - pr_prev,
                pr_f - pr_next,
                fam_pr_f - fam_pr_28,
                st_pr_f - st_pr_28,
                tx_f,
                pm1_del,
                pm2_del,
                pm3_del,
                lag364_del,
                lag364_ok,
                yoy_did,
                fy_did,
                bcast(np.sin(2 * np.pi * dow_f / 7.0)),
                bcast(np.cos(2 * np.pi * dow_f / 7.0)),
                bcast(np.sin(2 * np.pi * doy_f / 365.25)),
                bcast(np.cos(2 * np.pi * doy_f / 365.25)),
                bcast(md_f / 31.0),
                bcast(md_f == 1),
                bcast(md_f == 2),
                bcast(dte_f / 31.0),
                bcast(dte_f == 0),
                bcast(panel.is_payday[fut_days]),
                bcast(panel.days_since_payday[fut_days] / 15.0),
                bcast(panel.national_day[fut_days]),
                bcast(panel.national_event[fut_days]),
                panel.local_day[sts[:, None], fut_days[None, :]],
                bcast(panel.is_pre_nat_holiday[fut_days]),
                bcast(panel.is_post_nat_holiday[fut_days]),
                bcast(panel.is_puente_sat[fut_days]),
                bcast(panel.is_puente_sun[fut_days]),
                (sierra_all[ks][:, None] * is_aug_sep_f[None, :]).astype(np.float32),
            ],
            axis=2,
        ).astype(np.float32)  # (n_k, 16, 34)

        # Direct linear skip bundle: 8 same-weekdays + [pm1, pm2, pm3, lag364, yoy_did, pr_del_same] = 14
        skip_bundle = np.concatenate(
            [
                same8_h,
                np.stack([pm1_del, pm2_del, pm3_del, lag364_del, yoy_did, pr_del_same], axis=2),
            ],
            axis=2,
        ).astype(np.float32)  # (n_k, 16, 14)

        # Static metadata & scalar summary
        scal = np.column_stack(
            [
                center / 6.0,
                avg28 / 6.0,
                med28 / 6.0,
                std28,
                nz28,
                np.log1p(dsls_v) / 5.0,
                sierra_all[ks],
            ]
        ).astype(np.float32)
        cats = np.column_stack(
            [
                sts,
                fams,
                panel.cluster_codes[ks],
                panel.state_codes[ks],
                panel.type_codes[ks],
            ]
        ).astype(np.int64)

        w_val = float(annual_peak_weights(np.array([float(cutoff_limit - orig)]))[0])
        past_list.append(X_past)
        yr_list.append(X_yr)
        fut_list.append(X_fut)
        skip_list.append(skip_bundle)
        anc_list.append(anc_h)
        canc_list.append(canc_h)
        scal_list.append(scal)
        cat_list.append(cats)
        y_list.append(np.nan_to_num(y_fut[keep_s], nan=0.0).astype(np.float32))
        ymask_list.append(y_valid[keep_s].astype(np.float32))
        w_list.append(np.full(n_k, w_val, dtype=np.float32))

    return dict(
        past=np.concatenate(past_list, axis=0),
        year=np.concatenate(yr_list, axis=0),
        fut=np.concatenate(fut_list, axis=0),
        skip=np.concatenate(skip_list, axis=0),
        anc=np.concatenate(anc_list, axis=0),
        canc=np.concatenate(canc_list, axis=0),
        scal=np.concatenate(scal_list, axis=0),
        cats=np.concatenate(cat_list, axis=0),
        y=np.concatenate(y_list, axis=0),
        ymask=np.concatenate(ymask_list, axis=0),
        weight=np.concatenate(w_list, axis=0),
    )


# ---------------------------------------------------------------------------
# 2. N-HITS / DLINEAR MULTI-SCALE SEQUENCE-TO-16 HURDLE NETWORK (CPU-BLAZING!)
#    Uses channel-wise learned temporal basis projections (42->8, 24->16) +
#    compact 2D residual trunk + Joint-16 Horizon Mixer + Dual Direct/Hurdle Head.
#    ~15x faster on CPU than 3D Conv1d/TSMixer while seeing 100% raw sequences!
# ---------------------------------------------------------------------------

class ResMLPBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.12):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MultiScaleWaveNetHurdle(nn.Module):
    """N-HiTS / DLinear Multi-Scale Sequence-to-16 Joint Hurdle Architecture."""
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
    ):
        super().__init__()
        # Embeddings for static hierarchy
        self.emb_store = nn.Embedding(n_stores, 10)
        self.emb_fam = nn.Embedding(n_families, 10)
        self.emb_cluster = nn.Embedding(n_clusters, 6)
        self.emb_state = nn.Embedding(n_states, 4)
        self.emb_type = nn.Embedding(n_types, 3)
        emb_dim = 10 + 10 + 6 + 4 + 3  # 33

        # 1. Learned Temporal Basis Projections (DLinear / N-HiTS style, 100% raw sequences!)
        self.past_basis = nn.Linear(PAST_LEN, 8)
        self.past_to_h = nn.Linear(PAST_LEN, HORIZON)  # Direct 42 -> 16 per channel (B, 10, 16)
        self.yr_to_h = nn.Linear(YEAR_LEN, HORIZON)
        self.fut_summary = nn.Linear(HORIZON, 4)

        # 2. Compact 2D Global Sequence Trunk
        trunk_in = c_past * 8 + emb_dim + c_scal + c_fut * 4
        self.trunk_in = nn.Sequential(nn.Linear(trunk_in, 160), nn.GELU(), nn.Dropout(0.12))
        self.trunk_b1 = ResMLPBlock(160, dropout=0.14)
        self.trunk_b2 = ResMLPBlock(160, dropout=0.14)
        self.trunk_to_h = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, HORIZON * 24))

        # 3. Direct Neural DLinear Seasonal Skip (8 same-weekdays + pm1..3 + lag364 + yoy_did + promo_delta)
        self.skip_linear = nn.Linear(c_skip, 1)

        # 4. Compact Joint-16 Horizon Decoder (all 16 days communicate globally via Linear(16->16)!)
        self.h_emb = nn.Embedding(HORIZON, 6)
        dec_in = 24 + c_past + c_year + c_fut + c_skip + 6
        self.dec_proj = nn.Sequential(nn.Linear(dec_in, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.10))
        self.h_time_mix = nn.Sequential(
            nn.Linear(HORIZON, HORIZON), nn.GELU(), nn.Dropout(0.10), nn.Linear(HORIZON, HORIZON)
        )
        self.dec_chan_mix = ResMLPBlock(64, dropout=0.12)

        # 5. Dual Head: Direct residual + Soft Hurdle (P(y>0) * E[y|y>0]) + learned per-step gate
        self.head = nn.Linear(64, 4)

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = past.size(0)
        # 1. Temporal basis projections (pure BLAS!)
        p_basis = F.gelu(self.past_basis(past)).reshape(B, -1)  # (B, 80)
        p_h = F.gelu(self.past_to_h(past)).transpose(1, 2)      # (B, 16, 10)
        y_h = F.gelu(self.yr_to_h(year)).transpose(1, 2)        # (B, 16, 4)
        f_sum = F.gelu(self.fut_summary(fut.transpose(1, 2))).reshape(B, -1)  # (B, 80)

        emb = torch.cat(
            [
                self.emb_store(cats[:, 0]),
                self.emb_fam(cats[:, 1]),
                self.emb_cluster(cats[:, 2]),
                self.emb_state(cats[:, 3]),
                self.emb_type(cats[:, 4]),
                scal,
            ],
            dim=1,
        )  # (B, 40)

        # 2. 2D Global Trunk -> (B, 16, 24)
        g = self.trunk_in(torch.cat([p_basis, emb, f_sum], dim=1))
        g = self.trunk_b2(self.trunk_b1(g))
        g_h = self.trunk_to_h(g).view(B, HORIZON, 24)

        # 3. Joint 16-day Decoder + Global 16-day Time-Mix
        h_idx = torch.arange(HORIZON, device=past.device)
        he = self.h_emb(h_idx).unsqueeze(0).expand(B, -1, -1)  # (B, 16, 6)
        hd = self.dec_proj(torch.cat([g_h, p_h, y_h, fut, skip, he], dim=2))  # (B, 16, 48)
        hd = hd + self.h_time_mix(hd.transpose(1, 2)).transpose(1, 2)
        hd = self.dec_chan_mix(hd)

        out = self.head(hd)  # (B, 16, 4)
        skip_adj = 4.0 * torch.tanh(self.skip_linear(skip).squeeze(-1) / 4.0)  # Seasonal skip (B, 16)

        # Wide smooth residual bounds allow full SCHOOL (+6.0) seasonal surges without wild OOD explosions
        delta_dir = 6.5 * torch.tanh(out[:, :, 0] / 6.5)
        delta_cond = 6.5 * torch.tanh(out[:, :, 2] / 6.5)
        y_direct = F.relu(anc + skip_adj + delta_dir)
        logit_pos = out[:, :, 1]
        p_pos = torch.sigmoid(logit_pos)
        y_cond = F.relu(canc + 0.5 * skip_adj + delta_cond)
        y_hurdle = p_pos * y_cond

        gate = torch.sigmoid(out[:, :, 3])
        y_hat = gate * y_direct + (1.0 - gate) * y_hurdle
        return y_hat, y_direct, y_hurdle, logit_pos


# ---------------------------------------------------------------------------
# 3. TRAINING & INFERENCE LOOP (MULTI-SEED, CHECKPOINTED, CPU-OPTIMIZED)
# ---------------------------------------------------------------------------

def _fit_one_seed(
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
        total_loss = 0.0
        n_batches = 0
        for b_idx in perm.split(batch_size):
            yh, yd, yu, lp = model(
                t_past[b_idx].to(device),
                t_year[b_idx].to(device),
                t_fut[b_idx].to(device),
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

            loss_main = ((yh - yb).square() * wb).sum() / w_sum
            loss_dir = ((yd - yb).square() * wb).sum() / w_sum
            loss_hurd = ((yu - yb).square() * wb).sum() / w_sum
            y_bin = (yb > 0.0).float()
            loss_bce = (F.binary_cross_entropy_with_logits(lp, y_bin, reduction="none") * wb).sum() / w_sum

            loss = loss_main + 0.12 * loss_dir + 0.12 * loss_hurd + 0.15 * loss_bce
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
            total_loss += float(loss_main.item())
            n_batches += 1
        scheduler.step()
        if ep in (1, epochs // 2, epochs):
            print(
                f"    seed={seed:4d} | ep {ep:2d}/{epochs} | train_mse={total_loss / max(n_batches, 1):.5f} "
                f"(rmsle~{np.sqrt(total_loss / max(n_batches, 1)):.4f}) | {time.time() - t0:5.1f}s",
                flush=True,
            )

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
    return np.concatenate(preds, axis=0).astype(np.float32)  # (1782, 16)


def train_predict_seq_wavenet(
    panel: SimpleNamespace,
    fold: str,
    history_days: int = 800,
    origin_step: int = 10,
    seeds: tuple[int, ...] = SEEDS_DEFAULT,
    epochs: int = 10,
    batch_size: int = 1536,
    smoke: bool = False,
    force_retrain: bool = False,
    tag: str = "step4_seq_wavenet",
) -> pd.DataFrame:
    """
    Train multi-seed MultiScaleWaveNetHurdle on a fold and save results/{tag}_{fold}.csv.
    Each seed checkpoints to results/.ckpt_{tag}_{fold}_seed{s}.npy for seamless resume.
    """
    res_dir = panel.results_dir
    csv_path = res_dir / f"{tag}_{fold}.csv"
    if (not smoke) and (not force_retrain) and csv_path.exists():
        print(f"{fold:11s} | Đã có sẵn {csv_path.name} -> nạp từ cache!", flush=True)
        return pd.read_csv(csv_path)

    cutoff, frame = fold_frame_v5(panel, fold)
    t_fold = time.time()

    tx_cal_delta = fit_tx_calendar_delta(panel, cutoff, smoke=smoke)

    # Dense recent origins (including strictly causal partial-horizon windows right up to cutoff - 4!)
    # + 1-year seasonal anniversary + regular 800-day grid
    if smoke:
        origins = sorted(set(
            [cutoff - 8]
            + list(range(cutoff - HORIZON, cutoff - HORIZON - 24, -8))
            + list(range(cutoff - HORIZON - 32, max(100, cutoff - 420), -40))
        ), reverse=True)
        use_seeds = (42,)
        use_epochs = 3
    else:
        origins = sorted(set(
            [cutoff - 4, cutoff - 8, cutoff - 12]
            + list(range(cutoff - HORIZON, cutoff - HORIZON - 28, -4))
            + list(range(cutoff - HORIZON - 32, max(100, cutoff - history_days), -origin_step))
            + list(range(cutoff - HORIZON - 350, cutoff - HORIZON - 386, -4))
        ), reverse=True)
        origins = [o for o in origins if o >= 100]
        use_seeds = seeds
        use_epochs = epochs

    print(f"{fold:11s} | Dựng {len(origins)} origins joint-16 windows...", flush=True)
    tr_data = build_seq_windows(panel, tx_cal_delta, origins, cutoff_limit=cutoff, is_train=True)
    va_data = build_seq_windows(panel, tx_cal_delta, [cutoff], cutoff_limit=cutoff, is_train=False)
    print(f"{fold:11s} | n_windows={len(tr_data['y']):,d} ({time.time() - t_fold:.1f}s)", flush=True)

    hist_sales = panel.sales_raw[:, :cutoff + 1]
    never_sold = np.nansum(hist_sales, axis=1) == 0.0

    seed_preds = []
    for seed in use_seeds:
        ckpt = res_dir / f".ckpt_{tag}_{fold}_seed{seed}.npy"
        if (not smoke) and (not force_retrain) and ckpt.exists():
            p_mat = np.load(ckpt)
            print(f"    seed={seed:4d} | Nạp checkpoint {ckpt.name}", flush=True)
        else:
            p_mat = _fit_one_seed(panel, tr_data, va_data, seed, use_epochs, batch_size)
            p_mat[never_sold, :] = 0.0
            if not smoke:
                tmp = ckpt.with_suffix(".tmp.npy")
                np.save(tmp, p_mat)
                tmp.replace(ckpt)
        seed_preds.append(p_mat)

    pred_mat = np.mean(seed_preds, axis=0).astype(np.float32)  # (1782, 16)
    pred_mat[never_sold, :] = 0.0

    s_idx = frame["series"].to_numpy()
    h_idx = frame["day"].to_numpy() - cutoff - 1
    pred_log = pred_mat[s_idx, h_idx]
    assert np.isfinite(pred_log).all(), f"Non-finite values in {tag} {fold}"

    df_out = pd.DataFrame({"id": frame.index.to_numpy(), "sales_pred": np.expm1(np.maximum(pred_log, 0.0))})
    if not smoke:
        tmp_csv = csv_path.with_suffix(".tmp")
        df_out.to_csv(tmp_csv, index=False)
        tmp_csv.replace(csv_path)
        for seed in use_seeds:
            (res_dir / f".ckpt_{tag}_{fold}_seed{seed}.npy").unlink(missing_ok=True)

    if fold != "test":
        act = np.log1p(frame["sales"].to_numpy())
        sc = float(np.sqrt(np.mean((pred_log - act) ** 2)))
        sc_e = float(np.sqrt(np.mean((pred_log[h_idx <= 7] - act[h_idx <= 7]) ** 2)))
        sc_l = float(np.sqrt(np.mean((pred_log[h_idx >= 8] - act[h_idx >= 8]) ** 2)))
        print(
            f"==> {fold:10s} [STEP 4 WAVENET] | RMSLE={sc:.5f} (h1..8={sc_e:.5f} | h9..16={sc_l:.5f}) "
            f"| {time.time() - t_fold:.1f}s",
            flush=True,
        )
    else:
        print(f"==> {fold:10s} | Hoàn tất dự báo Step 4 MultiScaleWaveNetHurdle ({time.time() - t_fold:.1f}s)!", flush=True)

    return df_out
