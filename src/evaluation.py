from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

# Mốc thời gian kiểm định
main_val_start = "2017-07-31"
main_val_end = "2017-08-15"

extra_val_start = "2017-07-15"
extra_val_end = "2017-07-30"

def date_split(df: pd.DataFrame, val_start: str = main_val_start, val_end: str = main_val_end) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chia tập dữ liệu thành tập huấn luyện và tập kiểm định dựa trên mốc thời gian.

    Args:
        df (pd.DataFrame): Input data.
        val_start (str): Ngày bắt đầu của tập kiểm định.
        val_end (str): Ngày kết thúc của tập kiểm định.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Tập huấn luyện và tập kiểm định.
    """
    if "date" not in df.columns:
        raise ValueError("DataFrame phải có cột 'date'.")

    dates = pd.to_datetime(df["date"])
    start_date = pd.to_datetime(val_start)
    end_date = pd.to_datetime(val_end)

    if start_date > end_date:
        raise ValueError("Start date phải nhỏ hơn hoặc bằng end date.")

    train_split = df.loc[dates < start_date].copy()
    val_split = df.loc[(dates >= start_date) & (dates <= end_date)].copy()
    return train_split, val_split

def rmsle(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """
    Tính Root Mean Squared Logarithmic Error (RMSLE) giữa giá trị thực và giá trị dự đoán.

    Args:
        y_true (np.ndarray | pd.Series): Giá trị thực.
        y_pred (np.ndarray | pd.Series): Giá trị dự đoán.

    Returns:
        float: RMSLE.
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"y_true, y_pred phải cùng size ({true_arr.shape} vs {pred_arr.shape})")
    if np.isnan(true_arr).any() or np.isinf(true_arr).any():
        raise ValueError("y_true có giá trị Not a Number hoặc Infinite")
    if np.isnan(pred_arr).any() or np.isinf(pred_arr).any():
        raise ValueError("y_pred có giá trị Not a Number hoặc Infinite")
    if (true_arr < 0).any():
        raise ValueError("y_true chứa giá trị âm")
    pred_clipped = np.clip(pred_arr, 0.0, None)
    return float(np.sqrt(np.mean(np.square(np.log1p(pred_clipped) - np.log1p(true_arr)))))

def align_evaluate(val_df: pd.DataFrame, pred_df: pd.DataFrame, pred_col: str = "sales_pred", target_col: str = "sales") -> tuple[float, pd.DataFrame]:
    for col in ("id", target_col):
        if col not in val_df.columns:
            raise ValueError(f"val_df thiếu cột '{col}'.")
    for col in ("id", pred_col):
        if col not in pred_df.columns:
            raise ValueError(f"pred_df thiếu cột '{col}'.")

    if len(val_df) != len(pred_df):
        raise ValueError(f"val_df với pred_df có số dòng không khớp ({len(val_df)} vs {len(pred_df)})")
    if pred_df["id"].duplicated().any():
        raise ValueError("pred_df có giá trị 'id' bị trùng")

    merged = val_df[["id", target_col]].merge(pred_df[["id", pred_col]], on="id", how="inner", validate="one_to_one")
    if len(merged) != len(val_df):
        raise ValueError("Tập 'id' của pred_df không khớp hoàn toàn với val_df")
    score = rmsle(merged[target_col].values, merged[pred_col].values)
    return score, merged

def val_predictions(val_df: pd.DataFrame, preds: np.ndarray | pd.Series, output_path: str | Path) -> pd.DataFrame:
    """Kiểm tra, lưu file dự báo kiểm định theo 'id, sales_pred'."""
    pred_arr = np.asarray(preds, dtype=np.float64)
    if len(val_df) != len(pred_arr):
        raise ValueError(f"val_df và preds không khớp số dòng ({len(val_df)} vs {len(pred_arr)})")
    if np.isnan(pred_arr).any() or np.isinf(pred_arr).any():
        raise ValueError("Dự báo chứa Not a Number hoặc Infinite")
    out_df = pd.DataFrame({"id": val_df["id"].values, "sales_pred": np.clip(pred_arr, 0.0, None)})
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df
