"""Step 1 shared utilities: 5-fold CV, clean 2017-08-16 onpromotion, and store outage masking."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HORIZON = 16

# 5-fold CV (including late August 2016 for Sierra back-to-school!) + test
FOLDS_V5 = {
    "aug2016_h2": "2016-08-15",
    "may2017_h2": "2017-05-15",
    "june_mid": "2017-06-14",
    "extra": "2017-07-14",
    "main": "2017-07-30",
    "test": "2017-08-15",
}

CV3_FOLDS = ("june_mid", "extra", "main")
CV5_FOLDS = ("aug2016_h2", "may2017_h2", "june_mid", "extra", "main")

SIERRA_STATES = {
    "Pichincha",
    "Tungurahua",
    "Azuay",
    "Imbabura",
    "Chimborazo",
    "Cotopaxi",
    "Bolivar",
    "Loja",
    "Pastaza",
}


def _column_mean(values: np.ndarray) -> np.ndarray:
    count = np.isfinite(values).sum(axis=0)
    return np.divide(
        np.nansum(values, axis=0),
        count,
        out=np.full(count.shape, np.nan, dtype=np.float32),
        where=count > 0,
    )


def row_mean(values: np.ndarray, fallback: float | np.ndarray = 0.0) -> np.ndarray:
    count = np.isfinite(values).sum(axis=1)
    total = np.nansum(values, axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), fallback)


def row_median(values: np.ndarray, fallback: float | np.ndarray = 0.0) -> np.ndarray:
    """Fast C-vectorized row nanmedian (np.sort pushes NaNs to the end of each row)."""
    s = np.sort(values, axis=1)
    cnt = np.isfinite(s).sum(axis=1)
    rows = np.arange(s.shape[0])
    lo = np.maximum((cnt - 1) // 2, 0)
    hi = np.maximum(cnt // 2, 0)
    med = 0.5 * (s[rows, lo] + s[rows, hi])
    return np.where(cnt > 0, med, fallback).astype(np.float32)


def row_iqr(values: np.ndarray) -> np.ndarray:
    """Fast C-vectorized row nan-IQR using np.sort."""
    s = np.sort(values, axis=1)
    cnt = np.isfinite(s).sum(axis=1)
    rows = np.arange(s.shape[0])
    i25 = np.clip(((cnt - 1) * 0.25).astype(np.int32), 0, s.shape[1] - 1)
    i75 = np.clip(((cnt - 1) * 0.75).astype(np.int32), 0, s.shape[1] - 1)
    iqr = np.maximum(s[rows, i75] - s[rows, i25], 0.0)
    return np.where(cnt >= 3, iqr, 0.0).astype(np.float32)


def nonzero_rate(values: np.ndarray, fallback: float | np.ndarray = 0.0) -> np.ndarray:
    valid = np.isfinite(values)
    cnt = valid.sum(axis=1)
    pos = (valid & (values > 0)).sum(axis=1)
    return np.where(cnt > 0, pos / np.maximum(cnt, 1), fallback)


def load_clean_panel(root: str | Path, clean_aug16: bool = True, outage_ratio: float = 0.20) -> SimpleNamespace:
    """
    Load the Store Sales panel with:
    1. Proper local-Wednesday cleaning for 2017-08-16 onpromotion (NOT leaky 180-day max).
       Leaves 2017-08-30/31 real end-of-month promos untouched.
    2. Full + partial store outage masking (stores with total sales == 0 or < outage_ratio * 28d median)
       so lag_364 / year_avg are cleanly guarded for Store 18, 25, 52, etc.
    3. Asymmetric holiday & puente (3-day holiday weekend) flags + Sierra back-to-school region flag.
    """
    root = Path(root)
    raw = root / "data" / "raw"
    results_dir = root / "results"

    df_train = pd.read_csv(
        raw / "train.csv",
        usecols=["id", "date", "store_nbr", "family", "sales", "onpromotion"],
        parse_dates=["date"],
    )
    df_test = pd.read_csv(
        raw / "test.csv",
        usecols=["id", "date", "store_nbr", "family", "onpromotion"],
        parse_dates=["date"],
    )

    cutoff_str = "2017-08-15"
    assert df_train["date"].max() == pd.Timestamp(cutoff_str)
    assert len(df_test) == 28_512 and df_test["id"].is_unique

    df = pd.concat([df_train, df_test], ignore_index=True)
    df["series"], series_labels = pd.factorize(
        pd.MultiIndex.from_frame(df[["store_nbr", "family"]]), sort=True
    )
    origin = pd.Timestamp("2013-01-01")
    df["day"] = (df["date"] - origin).dt.days
    cut = (pd.Timestamp(cutoff_str) - origin).days
    n_series = len(series_labels)
    n_days = int(df["day"].max()) + 2
    assert n_series == 1782

    store_meta = pd.read_csv(raw / "stores.csv").sort_values("store_nbr").reset_index(drop=True)
    store_index = pd.Index(store_meta["store_nbr"])
    series_store = series_labels.get_level_values(0).to_numpy()
    store_codes = store_index.get_indexer(series_store).astype(np.int32)
    assert (store_codes >= 0).all()

    family_codes, families = pd.factorize(series_labels.get_level_values(1), sort=True)
    family_codes = family_codes.astype(np.int32)
    n_families = len(families)
    state_codes = pd.factorize(store_meta["state"], sort=True)[0][store_codes].astype(np.int32)
    cluster_codes = pd.factorize(store_meta["cluster"], sort=True)[0][store_codes].astype(np.int32)
    type_codes = pd.factorize(store_meta["type"], sort=True)[0][store_codes].astype(np.int32)
    is_sierra_store = store_meta["state"].isin(SIERRA_STATES).to_numpy(dtype=np.float32)
    is_sierra = is_sierra_store[store_codes]
    n_clusters = int(cluster_codes.max()) + 1
    cluster_fam_codes = cluster_codes * n_families + family_codes

    row = df["series"].to_numpy()
    day = df["day"].to_numpy()

    y_raw = np.full((n_series, n_days), np.nan, dtype=np.float32)
    sales_raw = np.full((n_series, n_days), np.nan, dtype=np.float32)
    promo_count_raw = np.zeros((n_series, n_days), dtype=np.float32)

    sales_vals = df["sales"].to_numpy(dtype=np.float32)
    sales_raw[row, day] = sales_vals
    y_raw[row, day] = np.log1p(sales_vals)
    promo_count_raw[row, day] = df["onpromotion"].to_numpy(dtype=np.float32)

    # --- STEP 1A: Clean 2017-08-16 anomalous onpromotion (30,539 vs normal Wed ~16,300) ---
    promo_count = promo_count_raw.copy()
    aug16_day = (pd.Timestamp("2017-08-16") - origin).days
    aug09_day = (pd.Timestamp("2017-08-09") - origin).days
    aug02_day = (pd.Timestamp("2017-08-02") - origin).days
    aug23_day = (pd.Timestamp("2017-08-23") - origin).days

    # Reference Wednesday cap from adjacent clean Wednesdays (Aug 02, Aug 09, Aug 23)
    wed_cap = np.maximum(
        np.maximum(promo_count_raw[:, aug09_day], promo_count_raw[:, aug23_day]),
        promo_count_raw[:, aug02_day],
    )
    aug16_anomalous_series = promo_count_raw[:, aug16_day] > wed_cap + 1e-6
    if clean_aug16:
        promo_count[:, aug16_day] = np.minimum(promo_count_raw[:, aug16_day], wed_cap)

    promo = np.log1p(promo_count).astype(np.float32)
    promo_raw_log = np.log1p(promo_count_raw).astype(np.float32)

    # --- STEP 1B: Mask full store closures AND partial store outages (< outage_ratio * 28d median) ---
    y = y_raw.copy()
    store_zero_day = np.zeros((len(store_index), n_days), dtype=bool)
    store_outage_day = np.zeros((len(store_index), n_days), dtype=bool)
    for sc in range(len(store_index)):
        sm = store_codes == sc
        s_sales = sales_raw[sm]
        obs_all = np.isfinite(s_sales).all(axis=0)
        tot = np.where(obs_all, np.nansum(s_sales, axis=0), np.nan)
        z_mask = obs_all & (tot == 0.0)
        store_zero_day[sc] = z_mask

        # Strictly causal median of recent positive operating days (28-day trailing window)
        pos_tot = pd.Series(np.where(tot > 0, tot, np.nan))
        med28 = pos_tot.rolling(28, min_periods=7, center=False).median().shift(1).to_numpy()
        partial_mask = obs_all & (tot > 0) & np.isfinite(med28) & (tot < outage_ratio * med28)
        store_outage_day[sc] = z_mask | partial_mask

    y[store_outage_day[store_codes]] = np.nan

    # Auxiliary sparse-series state (100% causal)
    y_pos_only = np.where(y > 0, y, np.nan).astype(np.float32)
    dsls = np.full((n_series, n_days), 180.0, dtype=np.float32)
    cur = np.full(n_series, 180.0, dtype=np.float32)
    for t in range(n_days):
        yt = y[:, t]
        is_fin = np.isfinite(yt)
        cur = np.where(
            is_fin & (yt > 0),
            0.0,
            np.where(is_fin & (yt == 0), np.minimum(cur + 1.0, 180.0), cur),
        )
        dsls[:, t] = cur

    # Cross-sectional daily panels
    family_daily = np.full((n_families, n_days), np.nan, dtype=np.float32)
    family_promo_daily = np.zeros((n_families, n_days), dtype=np.float32)
    for f in range(n_families):
        fm = family_codes == f
        with np.errstate(all="ignore"):
            family_daily[f] = _column_mean(y[fm])
        family_promo_daily[f] = promo[fm].mean(axis=0)

    store_daily = np.full((len(store_index), n_days), np.nan, dtype=np.float32)
    store_promo_daily = np.zeros((len(store_index), n_days), dtype=np.float32)
    for s in range(len(store_index)):
        sm = store_codes == s
        with np.errstate(all="ignore"):
            store_daily[s] = _column_mean(y[sm])
        store_promo_daily[s] = promo[sm].mean(axis=0)

    n_cf = n_clusters * n_families
    cluster_fam_daily = np.full((n_cf, n_days), np.nan, dtype=np.float32)
    for cf in range(n_cf):
        cfm = cluster_fam_codes == cf
        if cfm.any():
            with np.errstate(all="ignore"):
                cluster_fam_daily[cf] = _column_mean(y[cfm])

    # Calendar, payday, and month-aligned lag lookup tables (same DOM / days-to-end 1, 2, 3 months ago)
    calendar = pd.date_range(origin, periods=n_days)
    month_day = calendar.day.to_numpy(dtype=np.int32)
    days_in_month = calendar.days_in_month.to_numpy(dtype=np.int32)
    days_to_eom = days_in_month - month_day
    dow_arr = calendar.dayofweek.to_numpy(dtype=np.int32)
    doy_arr = calendar.dayofyear.to_numpy(dtype=np.float32)
    woy_arr = calendar.isocalendar().week.to_numpy(dtype=np.float32)
    is_eom = month_day == days_in_month
    is_payday = (month_day == 15) | is_eom

    days_since_payday = np.zeros(n_days, dtype=np.float32)
    dsp = 0.0
    for t in range(n_days):
        dsp = 0.0 if is_payday[t] else min(dsp + 1.0, 16.0)
        days_since_payday[t] = dsp

    # Precompute month-aligned source day index (offset = 1, 2, 3 months ago)
    months_p = calendar.to_period("M")
    prev_month_days = {}
    for offset in (1, 2, 3):
        pm = months_p - offset
        pm_end = pm.to_timestamp("M")
        pm_start = pm.to_timestamp()
        same_dom = pm_start + pd.to_timedelta(
            np.minimum(month_day, pm_end.day.to_numpy()) - 1, unit="D"
        )
        same_eom_gap = pm_end - pd.to_timedelta(days_to_eom, unit="D")
        src_dates = pd.DatetimeIndex(
            np.where(days_to_eom <= 6, same_eom_gap.to_numpy(), same_dom.to_numpy())
        )
        prev_month_days[offset] = np.clip((src_dates - origin).days.to_numpy(dtype=np.int32), 0, n_days - 1)

    # Transactions & Oil
    tx = pd.read_csv(raw / "transactions.csv", parse_dates=["date"])
    tx = tx.loc[tx["date"].between(origin, calendar[cut])]
    tx_log = np.full((len(store_index), n_days), np.nan, dtype=np.float32)
    tx_log[
        store_index.get_indexer(tx["store_nbr"]),
        (tx["date"] - origin).dt.days.to_numpy(),
    ] = np.log1p(tx["transactions"].to_numpy(dtype=np.float32))

    oil = pd.read_csv(raw / "oil.csv", parse_dates=["date"]).set_index("date")["dcoilwtico"]
    oil = oil.reindex(calendar).ffill().bfill().fillna(0.0)
    oil_ma7 = oil.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    oil_ma28 = oil.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)

    # Asymmetric Holidays & Puente (3-day holiday weekend) flags
    national_day = np.zeros(n_days, dtype=np.float32)
    national_event = np.zeros(n_days, dtype=np.float32)
    local_day = np.zeros((len(store_index), n_days), dtype=np.float32)
    holidays = pd.read_csv(raw / "holidays_events.csv", parse_dates=["date"])
    holidays = holidays.loc[
        holidays["date"].between(calendar[0], calendar[-1])
        & holidays["transferred"].astype(str).str.lower().eq("false")
    ]
    for h in holidays.itertuples(index=False):
        hd = (h.date - origin).days
        if h.type == "Event" and h.locale == "National":
            national_event[hd] = 1.0
        if h.type in {"Holiday", "Additional", "Transfer", "Bridge"}:
            flag = 1.0
        elif h.type == "Work Day":
            flag = -1.0
        else:
            continue
        if h.locale == "National":
            national_day[hd] = flag
        elif h.locale in {"Local", "Regional"}:
            col = "city" if h.locale == "Local" else "state"
            local_day[store_meta[col].eq(h.locale_name).to_numpy(), hd] = flag

    # Separate pre-holiday (surge!) vs post-holiday / puente weekend Sat/Sun (drop!)
    nat_pos = (national_day > 0).astype(np.float32)
    is_pre_nat_holiday = np.zeros(n_days, dtype=np.float32)
    is_post_nat_holiday = np.zeros(n_days, dtype=np.float32)
    is_puente_sat = np.zeros(n_days, dtype=np.float32)
    is_puente_sun = np.zeros(n_days, dtype=np.float32)
    is_pre_nat_holiday[:-1] = nat_pos[1:]
    is_post_nat_holiday[1:] = nat_pos[:-1]
    for t in range(2, n_days):
        if dow_arr[t] == 5 and nat_pos[t - 1] > 0:  # Saturday after Friday national holiday
            is_puente_sat[t] = 1.0
        if dow_arr[t] == 6 and nat_pos[t - 2] > 0:  # Sunday after Friday national holiday
            is_puente_sun[t] = 1.0

    eq_start = (pd.Timestamp("2016-04-16") - origin).days
    eq_end = (pd.Timestamp("2016-05-15") - origin).days

    return SimpleNamespace(
        root=root,
        raw=raw,
        results_dir=results_dir,
        df_train=df_train,
        df_test=df_test,
        df=df,
        store_meta=store_meta,
        n_series=n_series,
        n_days=n_days,
        n_families=n_families,
        origin=origin,
        cut=cut,
        calendar=calendar,
        series_labels=series_labels,
        store_index=store_index,
        store_codes=store_codes,
        family_codes=family_codes,
        families=families,
        state_codes=state_codes,
        cluster_codes=cluster_codes,
        type_codes=type_codes,
        cluster_fam_codes=cluster_fam_codes,
        is_sierra=is_sierra,
        row=row,
        day=day,
        y=y,
        y_raw=y_raw,
        sales_raw=sales_raw,
        promo=promo,
        promo_raw_log=promo_raw_log,
        promo_count=promo_count,
        promo_count_raw=promo_count_raw,
        aug16_day=aug16_day,
        aug09_day=aug09_day,
        aug23_day=aug23_day,
        aug16_anomalous_series=aug16_anomalous_series,
        store_zero_day=store_zero_day,
        store_outage_day=store_outage_day,
        y_pos_only=y_pos_only,
        dsls=dsls,
        family_daily=family_daily,
        family_promo_daily=family_promo_daily,
        store_daily=store_daily,
        store_promo_daily=store_promo_daily,
        cluster_fam_daily=cluster_fam_daily,
        month_day=month_day,
        days_to_eom=days_to_eom,
        dow_arr=dow_arr,
        doy_arr=doy_arr,
        woy_arr=woy_arr,
        is_payday=is_payday,
        days_since_payday=days_since_payday,
        prev_month_days=prev_month_days,
        tx_log=tx_log,
        oil=oil,
        oil_ma7=oil_ma7,
        oil_ma28=oil_ma28,
        national_day=national_day,
        national_event=national_event,
        local_day=local_day,
        is_pre_nat_holiday=is_pre_nat_holiday,
        is_post_nat_holiday=is_post_nat_holiday,
        is_puente_sat=is_puente_sat,
        is_puente_sun=is_puente_sun,
        eq_start=eq_start,
        eq_end=eq_end,
    )


def fold_frame_v5(panel: SimpleNamespace, fold: str) -> tuple[int, pd.DataFrame]:
    cutoff = (pd.Timestamp(FOLDS_V5[fold]) - panel.origin).days
    frame = (
        panel.df.loc[panel.df["day"].between(cutoff + 1, cutoff + HORIZON)]
        .sort_values("id")
        .set_index("id")
    )
    assert len(frame) == panel.n_series * HORIZON and frame.index.is_unique
    if fold == "test":
        assert frame["sales"].isna().all()
    else:
        assert frame["sales"].notna().all()
    return cutoff, frame


def annual_peak_weights(age_days: np.ndarray) -> np.ndarray:
    """Recent exponential decay PLUS Gaussian peaks at 1-year and 2-year seasonal anniversaries."""
    age = np.asarray(age_days, dtype=np.float64)
    w = (
        np.exp(-age / 180.0)
        + 0.60 * np.exp(-0.5 * ((age - 364.0) / 25.0) ** 2)
        + 0.30 * np.exp(-0.5 * ((age - 728.0) / 25.0) ** 2)
    )
    return w.astype(np.float32)


def make_lead1_features(panel: SimpleNamespace, k: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Rich, strictly causal feature matrix specialized for lead == 1 (predicting day d from history <= d-1).
    Includes:
      - Exact recent lags t-1..t-7, t-14, t-21, t-28
      - Robust stats (median_28, iqr_28, median_same_dow) to resist 1-week outlier spikes (GROCERY II)
      - Month-aligned lags (prev 1/2/3 months same DOM / days-to-EOM) for payday cycles
      - Clean local promo window (t-14..t-1, t, t+1) + promo-matched same-weekday average
      - Outage-guarded annual lags (lag_364, year_avg) + Sierra back-to-school interactions
      - Asymmetric holiday / puente flags + cross-sectional family/cluster/store/transactions
    """
    k = np.asarray(k, dtype=np.int32)
    d = np.asarray(d, dtype=np.int32)
    last = d - 1  # Strictly causal cutoff for lead == 1

    y = panel.y
    promo = panel.promo
    st = panel.store_codes[k]
    fam = panel.family_codes[k]
    cf = panel.cluster_fam_codes[k]

    # Recent 84-day window ending at t-1
    rec84_days = last[:, None] - np.arange(84, dtype=np.int32)
    rec84 = y[k[:, None], rec84_days]
    rec56 = rec84[:, :56]
    rec28 = rec84[:, :28]
    rec14 = rec84[:, :14]
    rec7 = rec84[:, :7]

    avg28 = row_mean(rec28)
    avg7 = row_mean(rec7, avg28)
    avg14 = row_mean(rec14, avg28)
    avg56 = row_mean(rec56, avg28)
    avg84 = row_mean(rec84, avg28)
    med28 = row_median(rec28, avg28)
    med14 = row_median(rec14, med28)
    iqr28 = row_iqr(rec28)
    std28 = np.sqrt(row_mean((rec28 - avg28[:, None]) ** 2))

    # Same weekday over last 8 weeks (d-7, d-14, ..., d-56)
    same_days = d[:, None] - 7 * np.arange(1, 9, dtype=np.int32)
    assert np.all(same_days[:, 0] <= last)
    same_sales = y[k[:, None], same_days]
    same_mean = row_mean(same_sales, avg28)
    same_med = row_median(same_sales, med28)
    same_std = np.sqrt(row_mean((same_sales - same_mean[:, None]) ** 2))

    ema_w75 = np.where(np.isfinite(same_sales), (0.75 ** np.arange(8))[None, :], 0.0)
    ema75 = np.where(
        ema_w75.sum(axis=1) > 0,
        (ema_w75 * np.nan_to_num(same_sales)).sum(axis=1) / np.maximum(ema_w75.sum(axis=1), 1e-8),
        same_mean,
    )
    ema_w50 = np.where(np.isfinite(same_sales), (0.50 ** np.arange(8))[None, :], 0.0)
    ema50 = np.where(
        ema_w50.sum(axis=1) > 0,
        (ema_w50 * np.nan_to_num(same_sales)).sum(axis=1) / np.maximum(ema_w50.sum(axis=1), 1e-8),
        same_mean,
    )

    # Fast, spike-resistant anchor for lead == 1
    base = (0.50 * ema50 + 0.50 * same_med).astype(np.float32)

    # Exact recent lags relative to base
    lag1 = np.where(np.isfinite(rec7[:, 0]), rec7[:, 0], avg7)
    lag2 = np.where(np.isfinite(rec7[:, 1]), rec7[:, 1], avg7)
    lag3 = np.where(np.isfinite(rec7[:, 2]), rec7[:, 2], avg7)
    lag6 = np.where(np.isfinite(rec7[:, 5]), rec7[:, 5], avg7)
    lag7 = np.where(np.isfinite(same_sales[:, 0]), same_sales[:, 0], base)
    lag14 = np.where(np.isfinite(same_sales[:, 1]), same_sales[:, 1], base)
    lag21 = np.where(np.isfinite(same_sales[:, 2]), same_sales[:, 2], base)
    lag28 = np.where(np.isfinite(same_sales[:, 3]), same_sales[:, 3], base)

    # Month-aligned lags (1, 2, 3 months ago same DOM / days-to-EOM)
    pm1_d = panel.prev_month_days[1][d]
    pm2_d = panel.prev_month_days[2][d]
    pm3_d = panel.prev_month_days[3][d]
    assert np.all(pm1_d <= last)
    pm1 = np.where(np.isfinite(y[k, pm1_d]), y[k, pm1_d], avg28)
    pm2 = np.where(np.isfinite(y[k, pm2_d]), y[k, pm2_d], avg28)
    pm3 = np.where(np.isfinite(y[k, pm3_d]), y[k, pm3_d], avg28)
    pm_avg = (pm1 + pm2 + pm3) / 3.0

    # Annual lags (outage-masked y already removes Store 18 & 25 closures!)
    year_days = np.maximum(d[:, None] - 364 + np.array([-7, 0, 7], dtype=np.int32), 0)
    year_hist = np.where(d[:, None] >= 371, y[k[:, None], year_days], np.nan)
    year_avg = row_mean(year_hist, base)
    lag364 = np.where(np.isfinite(year_hist[:, 1]), year_hist[:, 1], year_avg)

    # Sparse / zero-sales regime features
    dsls_val = panel.dsls[k, last]
    nz7 = nonzero_rate(rec7)
    nz14 = nonzero_rate(rec14, nz7)
    nz28 = nonzero_rate(rec28, nz14)
    nz84 = nonzero_rate(rec84, nz28)
    nz_same = nonzero_rate(same_sales, nz28)
    cond_mean_28 = row_mean(panel.y_pos_only[k[:, None], rec84_days[:, :28]], base)

    # Cross-sectional Family / Cluster-Family / Store signals
    fam_rec28 = panel.family_daily[fam[:, None], rec84_days[:, :28]]
    fam_avg28 = row_mean(fam_rec28, avg28)
    fam_avg7 = row_mean(fam_rec28[:, :7], fam_avg28)
    fam_lag1 = np.where(np.isfinite(fam_rec28[:, 0]), fam_rec28[:, 0], fam_avg7)
    fam_same = row_mean(panel.family_daily[fam[:, None], same_days[:, :4]], fam_avg28)

    cf_rec28 = panel.cluster_fam_daily[cf[:, None], rec84_days[:, :28]]
    cf_avg28 = row_mean(cf_rec28, fam_avg28)
    cf_avg7 = row_mean(cf_rec28[:, :7], cf_avg28)
    cf_same = row_mean(panel.cluster_fam_daily[cf[:, None], same_days[:, :4]], cf_avg28)

    st_rec28 = panel.store_daily[st[:, None], rec84_days[:, :28]]
    st_avg28 = row_mean(st_rec28, avg28)
    st_avg7 = row_mean(st_rec28[:, :7], st_avg28)
    st_lag1 = np.where(np.isfinite(st_rec28[:, 0]), st_rec28[:, 0], st_avg7)

    # Promotion dynamics (using clean promo!)
    target_promo = promo[k, d]
    prev_d = np.maximum(d - 1, 0)
    next_d = np.minimum(d + 1, panel.n_days - 1)
    promo_prev = promo[k, prev_d]
    promo_next = promo[k, next_d]
    promo_lag7 = promo[k, same_days[:, 0]]
    same_promo = promo[k[:, None], same_days]
    same_promo_mean = same_promo.mean(axis=1)
    promo_rec14_mean = promo[k[:, None], rec84_days[:, :14]].mean(axis=1)

    # Promo-matched same-weekday sales average (12 weeks)
    weeks12 = np.arange(12, dtype=np.int32)
    h12_days = np.maximum(d[:, None] - 7 * (weeks12 + 1), 0)
    h12_sales = y[k[:, None], h12_days]
    h12_promo = promo[k[:, None], h12_days]
    pm_w = (0.94 ** weeks12)[None, :] * np.exp(-1.8 * np.abs(h12_promo - target_promo[:, None]))
    pm_w = np.where(np.isfinite(h12_sales), pm_w, 0.0)
    pm_tot = pm_w.sum(axis=1)
    pm_ws = (pm_w * np.nan_to_num(h12_sales)).sum(axis=1)
    pm_adj = (pm_ws + 2.0 * base) / (pm_tot + 2.0) - base

    fam_promo_d = panel.family_promo_daily[fam, d]
    st_promo_d = panel.store_promo_daily[st, d]

    # Transactions & Oil
    tx_rec = panel.tx_log[st[:, None], rec84_days[:, :28]]
    tx_avg28 = row_mean(tx_rec)
    tx_avg7 = row_mean(tx_rec[:, :7], tx_avg28)
    tx_lag1 = np.where(np.isfinite(tx_rec[:, 0]), tx_rec[:, 0], tx_avg7)
    tx_same = row_mean(panel.tx_log[st[:, None], same_days[:, :4]], tx_avg28)
    o7 = panel.oil_ma7[last]
    o28 = panel.oil_ma28[last]

    # Calendar, Payday, Asymmetric Holidays, Sierra Back-to-School
    dom = panel.month_day[d]
    dte = panel.days_to_eom[d]
    dow = panel.dow_arr[d]
    doy = panel.doy_arr[d]
    woy = panel.woy_arr[d]
    sierra = panel.is_sierra[k]
    is_aug_sep = ((doy >= 210) & (doy <= 265)).astype(np.float32)

    x = np.column_stack([
        # Anchor, level & robust trend
        base,
        same_mean - base,
        same_med - base,
        ema75 - base,
        ema50 - base,
        avg28,
        med28,
        avg7 - avg28,
        avg7 - med28,
        avg14 - avg56,
        avg28 - avg84,
        med14 - med28,
        std28,
        iqr28,
        same_std,
        # Exact recent lags
        lag1 - avg7,
        lag2 - avg7,
        lag3 - avg7,
        lag6 - avg7,
        lag7 - base,
        lag14 - base,
        lag21 - base,
        lag28 - base,
        lag1 - lag7,
        # Month-aligned payday lags
        pm1 - base,
        pm2 - base,
        pm3 - base,
        pm_avg - base,
        # Annual & Sierra back-to-school
        lag364 - base,
        year_avg - base,
        sierra,
        sierra * is_aug_sep,
        sierra * is_aug_sep * (year_avg - base),
        # Sparse / zero regime
        dsls_val / 30.0,
        np.log1p(dsls_val),
        nz7,
        nz14,
        nz28,
        nz84,
        nz_same,
        cond_mean_28 - base,
        # Cross-sectional
        fam_avg28,
        fam_avg7 - fam_avg28,
        fam_lag1 - fam_avg7,
        fam_same - fam_avg28,
        avg28 - fam_avg28,
        cf_avg28,
        cf_avg7 - cf_avg28,
        cf_same - cf_avg28,
        avg28 - cf_avg28,
        st_avg28,
        st_avg7 - st_avg28,
        st_lag1 - st_avg7,
        avg28 - st_avg28,
        # Promo
        target_promo,
        promo_prev,
        promo_next,
        promo_lag7,
        target_promo - promo_prev,
        target_promo - promo_next,
        target_promo - promo_lag7,
        target_promo - same_promo_mean,
        target_promo - promo_rec14_mean,
        fam_promo_d,
        target_promo - fam_promo_d,
        st_promo_d,
        pm_adj,
        np.minimum(pm_tot / 4.0, 1.5),
        # Transactions & Oil
        tx_avg28,
        tx_avg7 - tx_avg28,
        tx_lag1 - tx_avg7,
        tx_same - tx_avg28,
        o7 / 50.0,
        (o7 - o28) / 10.0,
        # Calendar, Payday, Asymmetric Holidays
        dow.astype(np.float32),
        np.sin(2 * np.pi * d / 7.0),
        np.cos(2 * np.pi * d / 7.0),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.sin(2 * np.pi * woy / 52.0),
        np.cos(2 * np.pi * woy / 52.0),
        dom / 31.0,
        dte / 31.0,
        panel.is_payday[d].astype(np.float32),
        panel.days_since_payday[d] / 15.0,
        (dte == 0).astype(np.float32),
        panel.national_day[d],
        panel.local_day[st, d],
        panel.national_event[d],
        panel.is_pre_nat_holiday[d],
        panel.is_post_nat_holiday[d],
        panel.is_puente_sat[d],
        panel.is_puente_sun[d],
        # Categorical codes (last 5 columns)
        st.astype(np.float32),
        fam.astype(np.float32),
        panel.state_codes[k].astype(np.float32),
        panel.cluster_codes[k].astype(np.float32),
        panel.type_codes[k].astype(np.float32),
    ]).astype(np.float32)

    return x, base
