"""Step 31 (Pillar 1): Surgical Causal ETL-Outage & Legal-Regime Cleaner (`apply_etl_clean_v2`).

Fixes the 129,353 corrupted family-wide zero-outage cells & 185 repealed Sunday liquor-ban days
discovered in Step 31 Forensics (strictly <= cutoff, 0% leakage):
  1. Family-wide ETL outage masking: whenever an already-launched family's total sales across
     all open stores (>= 30 open stores) collapses to < 5% of its trailing 60-day positive median
     (catching 2014-02, 2014-04..06, 2014-08, 2015-01..05, Dec 25 across PRODUCE, SCHOOL, MAGAZINES,
     HOME & KITCHEN I/II, CELEBRATION, LADIESWEAR, HOME CARE, PET SUPPLIES, PLAYERS, BABY CARE),
     mask `y[mf, d] = np.nan`.
  2. Repealed Ecuador Sunday alcohol ban on LIQUOR,WINE,BEER prior to 2016-06-19: mask Sunday
     zeros so multi-year models learn true 2016-H2/2017 Sunday demand (~4,700 units/Sunday).
  3. Preserves genuine single-series sparse zeros (does NOT mask single-series pre-launch zeros).
  4. Recomputes `y_pos_only`, `family_daily`, `store_daily`, `cluster_fam_daily` cleanly from `y_clean`.
"""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pandas as pd

from .step1_clean_data import _column_mean


def apply_etl_clean_v2(panel: SimpleNamespace, cutoff: int) -> SimpleNamespace:
    """Return a lightweight shallow copy of `panel` with ETL-cleaned `y` & aggregates strictly <= cutoff."""
    yc = panel.y.copy()
    open_st = (~panel.store_outage_day[:, : cutoff + 1]).sum(axis=0)

    # 1) Mask family-wide ETL database outages strictly <= cutoff
    for f_i in range(panel.n_families):
        mf = panel.family_codes == f_i
        fam_tot = np.nansum(panel.sales_raw[mf, : cutoff + 1], axis=0)
        pos = np.where(fam_tot > 0)[0]
        if not len(pos):
            continue
        s_pos = pd.Series(np.where(fam_tot > 0, fam_tot, np.nan))
        med60 = s_pos.rolling(60, min_periods=10).median().shift(1).bfill().to_numpy()
        bad = (np.arange(cutoff + 1) >= pos[0]) & (open_st >= 30) & (fam_tot < 0.05 * med60)
        if bad.any():
            yc[np.ix_(mf, np.where(bad)[0])] = np.nan

    # 2) Mask repealed Ecuador Sunday alcohol ban on LIQUOR,WINE,BEER prior to 2016-06-19
    f_liq = list(panel.families).index("LIQUOR,WINE,BEER")
    mf_liq = panel.family_codes == f_liq
    ban_end = min(cutoff + 1, (pd.Timestamp("2016-06-19") - panel.origin).days)
    if ban_end > 0:
        sun_ban = np.where(panel.dow_arr[:ban_end] == 6)[0]
        for d_idx in sun_ban:
            # Mask Sunday zeros during the ban period
            yc[mf_liq & (yc[:, d_idx] == 0.0), d_idx] = np.nan

    # 3) Recompute cross-sectional aggregates cleanly from yc
    n_days = panel.n_days
    y_pos_only = np.where(yc > 0, yc, np.nan).astype(np.float32)

    family_daily = np.full((panel.n_families, n_days), np.nan, dtype=np.float32)
    for f_i in range(panel.n_families):
        with np.errstate(all="ignore"):
            family_daily[f_i] = _column_mean(yc[panel.family_codes == f_i])

    n_stores = len(panel.store_index)
    store_daily = np.full((n_stores, n_days), np.nan, dtype=np.float32)
    for s_i in range(n_stores):
        with np.errstate(all="ignore"):
            store_daily[s_i] = _column_mean(yc[panel.store_codes == s_i])

    n_cf = int(panel.cluster_fam_codes.max()) + 1
    cluster_fam_daily = np.full((n_cf, n_days), np.nan, dtype=np.float32)
    for cf_i in range(n_cf):
        cfm = panel.cluster_fam_codes == cf_i
        if cfm.any():
            with np.errstate(all="ignore"):
                cluster_fam_daily[cf_i] = _column_mean(yc[cfm])

    out = SimpleNamespace(**vars(panel))
    out.y = yc
    out.y_pos_only = y_pos_only
    out.family_daily = family_daily
    out.store_daily = store_daily
    out.cluster_fam_daily = cluster_fam_daily
    return out
