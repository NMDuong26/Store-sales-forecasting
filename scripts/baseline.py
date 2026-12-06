"""Evaluate a weekly seasonal-naive forecast using sales through each cutoff."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFFS = ("2017-06-14", "2017-07-14", "2017-07-30")
HORIZON = 16
SERIES_KEYS = ["store_nbr", "family"]


def evaluate_window(sales: pd.DataFrame, cutoff: pd.Timestamp) -> float:
    history = sales.loc[
        sales["date"].between(cutoff - pd.Timedelta(days=6), cutoff),
        [*SERIES_KEYS, "date", "sales"],
    ].rename(columns={"date": "reference_date", "sales": "prediction"})
    future = sales.loc[
        sales["date"].between(cutoff + pd.Timedelta(days=1), cutoff + pd.Timedelta(days=HORIZON)),
        ["id", *SERIES_KEYS, "date", "sales"],
    ].copy()

    counts = future.groupby(SERIES_KEYS, observed=True).size()
    if len(counts) != 54 * 33 or not counts.eq(HORIZON).all() or future["id"].duplicated().any():
        raise ValueError(f"Incomplete or duplicate validation rows after {cutoff.date()}.")

    # Forecast each future weekday with its value in the last observed week.
    offset = (future["date"] - cutoff).dt.days
    future["reference_date"] = future["date"] - pd.to_timedelta(7 * ((offset + 6) // 7), unit="D")
    matched = future.merge(history, on=[*SERIES_KEYS, "reference_date"], how="left", validate="many_to_one")
    actual = matched["sales"].to_numpy()
    prediction = matched["prediction"].to_numpy()
    if not np.isfinite(np.column_stack((actual, prediction))).all():
        raise ValueError(f"Missing or non-finite actuals or reference values after {cutoff.date()}.")
    if (actual < 0).any() or (prediction < 0).any():
        raise ValueError("RMSLE requires non-negative sales and forecasts.")
    return float(np.sqrt(np.mean((np.log1p(prediction) - np.log1p(actual)) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"{args.data} not found. See the data setup in README.md.")

    sales = pd.read_csv(
        args.data,
        usecols=["id", "date", *SERIES_KEYS, "sales"],
        parse_dates=["date"],
        dtype={"family": "category"},
    )
    scores = []
    print("Cutoff      Forecast window            RMSLE")
    for cutoff_str in CUTOFFS:
        cutoff = pd.Timestamp(cutoff_str)
        start = cutoff + pd.Timedelta(days=1)
        end = cutoff + pd.Timedelta(days=HORIZON)
        score = evaluate_window(sales, cutoff)
        scores.append(score)
        print(f"{cutoff.date()}  {start.date()} to {end.date()}  {score:.5f}")
    print(f"Mean validation RMSLE: {np.mean(scores):.5f}")


if __name__ == "__main__":
    main()
