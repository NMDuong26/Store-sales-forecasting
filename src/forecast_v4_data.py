"""Shared data and causal features for forecast v4."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

HORIZON = 16
FOLDS = {"june_mid": "2017-06-14", "extra": "2017-07-14", "main": "2017-07-30", "test": "2017-08-15"}

def column_mean(values):
    count = np.isfinite(values).sum(axis=0)
    return np.divide(
        np.nansum(values, axis=0), count,
        out=np.full(count.shape, np.nan, dtype=np.float32), where=count > 0,
    )

def load_panel(root):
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

    CUTOFF = "2017-08-15"
    assert df_train["date"].max() == pd.Timestamp(CUTOFF)
    assert len(df_test) == 28_512 and df_test["id"].is_unique

    df = pd.concat([df_train, df_test], ignore_index=True)
    df["series"], series_labels = pd.factorize(
        pd.MultiIndex.from_frame(df[["store_nbr", "family"]]), sort=True
    )
    origin = pd.Timestamp("2013-01-01")
    df["day"] = (df["date"] - origin).dt.days
    cut = (pd.Timestamp(CUTOFF) - origin).days
    n_series = len(series_labels)
    n_days = int(df["day"].max()) + 2
    assert n_series == 1782

    store_meta = pd.read_csv(raw / "stores.csv").sort_values("store_nbr")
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
    n_clusters = int(cluster_codes.max()) + 1
    cluster_fam_codes = cluster_codes * n_families + family_codes

    # Ma trận y (log1p sales) và promo (log1p onpromotion)
    y = np.full((n_series, n_days), np.nan, dtype=np.float32)
    promo = np.zeros((n_series, n_days), dtype=np.float32)
    row = df["series"].to_numpy()
    day = df["day"].to_numpy()
    y[row, day] = np.log1p(df["sales"].to_numpy(dtype=np.float32))
    promo[row, day] = np.log1p(df["onpromotion"].to_numpy(dtype=np.float32))

    # Kẹp onpromotion bất thường ngày 2017-08-16 theo max 180 ngày cuối của từng chuỗi
    promo_max_180 = np.nanmax(promo[:, cut - 179:cut + 1], axis=1)
    aug16_day = (pd.Timestamp("2017-08-16") - origin).days
    promo[:, aug16_day] = np.minimum(promo[:, aug16_day], promo_max_180)

    # Mask toàn bộ ngày cửa hàng đóng cửa (33/33 family = 0) thành NaN
    store_zero_day = np.zeros((len(store_index), n_days), dtype=bool)
    for sc in range(len(store_index)):
        s_sales = y[store_codes == sc]
        store_zero_day[sc] = np.isfinite(s_sales).all(axis=0) & (s_sales == 0).all(axis=0)
    y[store_zero_day[store_codes]] = np.nan

    # Ma trận phụ: ngày dương & days_since_last_sale (100% nhân quả)
    y_pos_only = np.where(y > 0, y, np.nan).astype(np.float32)
    dsls = np.full((n_series, n_days), 180.0, dtype=np.float32)
    cur = np.full(n_series, 180.0, dtype=np.float32)
    for t in range(n_days):
        yt = y[:, t]
        is_fin = np.isfinite(yt)
        cur = np.where(is_fin & (yt > 0), 0.0, np.where(is_fin & (yt == 0), np.minimum(cur + 1.0, 180.0), cur))
        dsls[:, t] = cur

    # Trung bình chéo: toàn Family, toàn Store, và Cụm (Cluster x Family)
    family_daily = np.full((n_families, n_days), np.nan, dtype=np.float32)
    family_promo_daily = np.zeros((n_families, n_days), dtype=np.float32)
    for f in range(n_families):
        fm = family_codes == f
        with np.errstate(all="ignore"):
            family_daily[f] = column_mean(y[fm])
        family_promo_daily[f] = promo[fm].mean(axis=0)

    store_daily = np.full((len(store_index), n_days), np.nan, dtype=np.float32)
    store_promo_daily = np.zeros((len(store_index), n_days), dtype=np.float32)
    for s in range(len(store_index)):
        sm = store_codes == s
        with np.errstate(all="ignore"):
            store_daily[s] = column_mean(y[sm])
        store_promo_daily[s] = promo[sm].mean(axis=0)

    n_cf = n_clusters * n_families
    cluster_fam_daily = np.full((n_cf, n_days), np.nan, dtype=np.float32)
    for cf in range(n_cf):
        cfm = cluster_fam_codes == cf
        if cfm.any():
            with np.errstate(all="ignore"):
                cluster_fam_daily[cf] = column_mean(y[cfm])

    calendar = pd.date_range(origin, periods=n_days)
    month_day = calendar.day.to_numpy(dtype=np.int32)
    woy_arr = calendar.isocalendar().week.to_numpy(dtype=np.float32)
    days_in_month = calendar.days_in_month.to_numpy(dtype=np.int32)
    # Khoảng cách từ ngày trả lương gần nhất (ngày 15 hoặc ngày cuối tháng)
    is_eom = (month_day == days_in_month)
    is_payday = (month_day == 15) | is_eom
    days_since_payday = np.zeros(n_days, dtype=np.float32)
    dsp = 0.0
    for t in range(n_days):
        dsp = 0.0 if is_payday[t] else min(dsp + 1.0, 16.0)
        days_since_payday[t] = dsp

    # Transactions & Oil
    tx = pd.read_csv(raw / "transactions.csv", parse_dates=["date"])
    tx = tx.loc[tx["date"].between(origin, calendar[cut])]
    tx_log = np.full((len(store_index), n_days), np.nan, dtype=np.float32)
    tx_log[store_index.get_indexer(tx["store_nbr"]), (tx["date"] - origin).dt.days.to_numpy()] = np.log1p(
        tx["transactions"].to_numpy(dtype=np.float32)
    )

    oil = pd.read_csv(raw / "oil.csv", parse_dates=["date"]).set_index("date")["dcoilwtico"]
    oil = oil.reindex(calendar).ffill().fillna(0.0)
    oil_ma7 = oil.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    oil_ma28 = oil.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)

    # Holidays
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

    eq_start = (pd.Timestamp("2016-04-16") - origin).days
    eq_end = (pd.Timestamp("2016-05-15") - origin).days
    return SimpleNamespace(
        raw=raw,
        results_dir=results_dir,
        df_train=df_train,
        df_test=df_test,
        df=df,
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
        row=row,
        day=day,
        y=y,
        promo=promo,
        store_zero_day=store_zero_day,
        y_pos_only=y_pos_only,
        dsls=dsls,
        family_daily=family_daily,
        family_promo_daily=family_promo_daily,
        store_daily=store_daily,
        store_promo_daily=store_promo_daily,
        cluster_fam_daily=cluster_fam_daily,
        month_day=month_day,
        woy_arr=woy_arr,
        is_payday=is_payday,
        days_since_payday=days_since_payday,
        tx_log=tx_log,
        oil=oil,
        oil_ma7=oil_ma7,
        oil_ma28=oil_ma28,
        national_day=national_day,
        national_event=national_event,
        local_day=local_day,
        eq_start=eq_start,
        eq_end=eq_end,
    )

def row_mean(values, fallback=0.0):
    count = np.isfinite(values).sum(axis=1)
    total = np.nansum(values, axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), fallback)

def nonzero_rate(values, fallback=0.0):
    valid = np.isfinite(values)
    cnt = valid.sum(axis=1)
    pos = (valid & (values > 0)).sum(axis=1)
    return np.where(cnt > 0, pos / np.maximum(cnt, 1), fallback)

def promo_match(panel, k, d, lead, decay=0.94, strength=1.6):
    y, promo = panel.y, panel.promo
    weeks = np.arange(12)
    first_lag = 7 * ((lead + 6) // 7)
    hist_days = d[:, None] - first_lag[:, None] - 7 * weeks
    hist_sales = y[k[:, None], hist_days]
    hist_promo = promo[k[:, None], hist_days]
    target_promo = promo[k, d][:, None]
    weights = (decay ** weeks) * np.exp(-strength * np.abs(hist_promo - target_promo))
    weights = np.where(np.isfinite(hist_sales), weights, 0.0)
    total = weights.sum(axis=1)
    ws = (weights * np.nan_to_num(hist_sales)).sum(axis=1)
    return ws, total

# Trọng số cho độ dốc tuyến tính nhân quả 28 ngày gần nhất (từ t=-27..0)
_SLOPE_T = np.arange(28, dtype=np.float32)  # 0 là ngày gần nhất (last), 27 là xa nhất
_SLOPE_X = (13.5 - _SLOPE_T) / 28.0        # Dương khi tăng dần về hiện tại

def clean_features(panel, k, d, lead):
    y = panel.y
    dsls = panel.dsls
    y_pos_only = panel.y_pos_only
    family_codes = panel.family_codes
    store_codes = panel.store_codes
    cluster_fam_codes = panel.cluster_fam_codes
    family_daily = panel.family_daily
    cluster_fam_daily = panel.cluster_fam_daily
    store_daily = panel.store_daily
    promo = panel.promo
    n_days = panel.n_days
    family_promo_daily = panel.family_promo_daily
    store_promo_daily = panel.store_promo_daily
    tx_log = panel.tx_log
    oil_ma7 = panel.oil_ma7
    oil_ma28 = panel.oil_ma28
    month_day = panel.month_day
    woy_arr = panel.woy_arr
    is_payday = panel.is_payday
    days_since_payday = panel.days_since_payday
    national_day = panel.national_day
    local_day = panel.local_day
    national_event = panel.national_event
    state_codes = panel.state_codes
    cluster_codes = panel.cluster_codes
    type_codes = panel.type_codes
    k = np.asarray(k, dtype=int)
    d = np.asarray(d, dtype=int)
    lead = np.asarray(lead, dtype=int)
    last = d - lead

    rec84_days = last[:, None] - np.arange(84)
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

    # Độ dốc tuyến tính nhân quả 28 ngày (thay thế in-sample Ridge, 0% leak!)
    valid28 = np.isfinite(rec28)
    diff28 = np.where(valid28, rec28 - avg28[:, None], 0.0)
    causal_slope_28 = (diff28 * _SLOPE_X[None, :]).sum(axis=1) / np.maximum((valid28 * (_SLOPE_X[None, :] ** 2)).sum(axis=1), 1e-4)
    causal_slope_28 = np.clip(causal_slope_28, -2.0, 2.0)

    first_lag = ((lead + 6) // 7) * 7
    same_days = d[:, None] - first_lag[:, None] - 7 * np.arange(8)
    assert np.all(same_days[:, 0] <= last)
    same_sales = y[k[:, None], same_days]
    base = row_mean(same_sales, avg28)

    # 2 tốc độ EMA trên 8 tuần cùng thứ (0.75 mượt và 0.50 phản ứng nhanh cho SCHOOL/GROCERY II)
    ema_w75 = np.where(np.isfinite(same_sales), (0.75 ** np.arange(8))[None, :], 0.0)
    ema75 = np.where(ema_w75.sum(axis=1) > 0, (ema_w75 * np.nan_to_num(same_sales)).sum(axis=1) / np.maximum(ema_w75.sum(axis=1), 1e-8), base)
    ema_w50 = np.where(np.isfinite(same_sales), (0.50 ** np.arange(8))[None, :], 0.0)
    ema50 = np.where(ema_w50.sum(axis=1) > 0, (ema_w50 * np.nan_to_num(same_sales)).sum(axis=1) / np.maximum(ema_w50.sum(axis=1), 1e-8), base)

    std_28 = np.sqrt(row_mean((rec28 - avg28[:, None]) ** 2))
    same_std = np.sqrt(row_mean((same_sales - base[:, None]) ** 2))

    # Tín hiệu chuỗi thưa
    dsls_val = dsls[k, last]
    nz14 = nonzero_rate(rec14)
    nz28 = nonzero_rate(rec28, nz14)
    nz84 = nonzero_rate(rec84, nz28)
    nz_same = nonzero_rate(same_sales, nz28)
    cond_mean_28 = row_mean(y_pos_only[k[:, None], rec84_days[:, :28]], base)

    # Tín hiệu chéo: Family, Store, và Cluster x Family
    fam = family_codes[k]
    st = store_codes[k]
    cf = cluster_fam_codes[k]

    fam_rec28 = family_daily[fam[:, None], rec84_days[:, :28]]
    fam_avg28 = row_mean(fam_rec28, avg28)
    fam_avg7 = row_mean(fam_rec28[:, :7], fam_avg28)
    fam_same = row_mean(family_daily[fam[:, None], same_days[:, :4]], fam_avg28)

    cf_rec28 = cluster_fam_daily[cf[:, None], rec84_days[:, :28]]
    cf_avg28 = row_mean(cf_rec28, fam_avg28)
    cf_avg7 = row_mean(cf_rec28[:, :7], cf_avg28)
    cf_same = row_mean(cluster_fam_daily[cf[:, None], same_days[:, :4]], cf_avg28)

    st_rec28 = store_daily[st[:, None], rec84_days[:, :28]]
    st_avg28 = row_mean(st_rec28, avg28)
    st_avg7 = row_mean(st_rec28[:, :7], st_avg28)

    # Mùa vụ năm (đã sạch store_zero_day)
    year_days = d[:, None] - 364 + np.array([-7, 0, 7])
    year_avg = row_mean(y[k[:, None], year_days], base)
    lag364_raw = np.where(d >= 364, y[k, np.maximum(d - 364, 0)], np.nan)
    lag364 = np.where(np.isfinite(lag364_raw), lag364_raw, year_avg)

    # Promo (cá nhân + toàn family + toàn store)
    same_promo = promo[k[:, None], same_days]
    target_promo = promo[k, d]
    prev_d = np.maximum(d - 1, 0)
    next_d = np.minimum(d + 1, n_days - 1)
    promo_prev = promo[k, prev_d]
    promo_next = np.where(lead < HORIZON, promo[k, next_d], 0)
    ws, tot = promo_match(panel, k, d, lead)
    pm_adj = (ws + 2.0 * base) / (tot + 2.0) - base
    fam_promo_d = family_promo_daily[fam, d]
    st_promo_d = store_promo_daily[st, d]

    # Transactions & Oil
    tx_rec = tx_log[st[:, None], rec84_days[:, :28]]
    tx_avg28 = row_mean(tx_rec)
    tx_avg7 = row_mean(tx_rec[:, :7], tx_avg28)
    tx_same = row_mean(tx_log[st[:, None], same_days[:, :4]], tx_avg28)
    o7 = oil_ma7[last]
    o28 = oil_ma28[last]

    dom = month_day[d]
    woy = woy_arr[d]

    x = np.column_stack([
        # Mức & Xu hướng nhân quả
        base, ema75 - base, ema50 - base, ema50 - ema75,
        avg28, avg7 - avg28, avg14 - avg56, avg28 - avg84,
        causal_slope_28, std_28, same_std,
        np.nan_to_num(same_sales[:, :6] - base[:, None]),
        np.nan_to_num(rec28[:, :4] - avg28[:, None]),
        # Chuỗi thưa
        dsls_val / 30.0, np.log1p(dsls_val), nz14, nz28, nz84, nz_same, cond_mean_28 - base,
        # Tín hiệu chéo Family / Cluster-Family / Store
        fam_avg28, fam_avg7 - fam_avg28, fam_same - fam_avg28, avg28 - fam_avg28,
        cf_avg28, cf_avg7 - cf_avg28, cf_same - cf_avg28, avg28 - cf_avg28,
        st_avg28, st_avg7 - st_avg28, avg28 - st_avg28,
        # Mùa vụ năm
        lag364 - base, year_avg - base,
        # Promo
        target_promo, promo_prev, promo_next,
        target_promo - promo_prev, target_promo - promo_next,
        target_promo - same_promo.mean(axis=1),
        fam_promo_d, target_promo - fam_promo_d, st_promo_d,
        pm_adj, np.minimum(tot / 4.0, 1.5),
        # Transactions & Oil
        tx_avg28, tx_avg7 - tx_avg28, tx_same - tx_avg28,
        o7 / 50.0, (o7 - o28) / 10.0,
        # Lịch, Payday & Lễ
        lead / 16.0,
        np.sin(2 * np.pi * d / 7.0), np.cos(2 * np.pi * d / 7.0),
        np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25),
        np.sin(2 * np.pi * woy / 52.0), np.cos(2 * np.pi * woy / 52.0),
        dom / 31.0, is_payday[d].astype(np.float32), days_since_payday[d] / 15.0,
        (month_day[next_d] == 1).astype(np.float32),
        national_day[d], local_day[st, d], national_event[d],
        0.5 * (national_day[prev_d] + national_day[next_d]),
        0.5 * (local_day[st, prev_d] + local_day[st, next_d]),
        # 4 cột categorical (store, state, cluster, type)
        st, state_codes[k], cluster_codes[k], type_codes[k],
    ]).astype(np.float32)

    return x, base.astype(np.float32)


def fold_frame(panel, fold):
    cutoff = (pd.Timestamp(FOLDS[fold]) - panel.origin).days
    frame = panel.df.loc[
        panel.df["day"].between(cutoff + 1, cutoff + HORIZON)
    ].sort_values("id").set_index("id")
    assert len(frame) == panel.n_series * HORIZON and frame.index.is_unique
    if fold == "test":
        assert frame["sales"].isna().all()
    else:
        assert frame["sales"].notna().all()
    return cutoff, frame

def aligned(path, column, ids):
    raw = pd.read_csv(path, usecols=["id", column]).set_index("id")
    if not raw.index.is_unique or len(raw) != len(ids) or set(raw.index) != set(ids):
        raise ValueError(f"ID mismatch in {path}")
    values = raw[column].reindex(ids).to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid predictions in {path}")
    return values


def save_predictions(path, frame, pred_log):
    sales = np.expm1(np.maximum(pred_log, 0))
    if len(sales) != len(frame) or not np.isfinite(sales).all():
        raise ValueError("Invalid forecast")
    temporary = path.with_suffix(".tmp")
    pd.DataFrame({"id": frame.index, "sales_pred": sales}).to_csv(temporary, index=False)
    temporary.replace(path)
