"""Data loading and preprocessing utilities."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def load_csv(path: str, **read_csv_kwargs) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    return pd.read_csv(path, **read_csv_kwargs)


def train_test_split_df(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    **split_kwargs,
):
    """Split a DataFrame into train/test sets."""

    if target_column not in df.columns:
        preview_columns = ", ".join(map(str, df.columns[:10]))
        raise KeyError(
            f"Target column '{target_column}' not found in CSV. Available columns include: {preview_columns}. "
            "If you are using data/IoT_Failure_Prediction_Dataset.csv, try --target Failure_Type, "
            "or if you are using data/IoT_Failure_Prediction_Mapped.csv, try --target will_fail_24h."
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, **split_kwargs)


def chronological_train_test_split_df(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    time_column: str | None = None,
):
    """Split a DataFrame into chronological train/test partitions."""

    if target_column not in df.columns:
        preview_columns = ", ".join(map(str, df.columns[:10]))
        raise KeyError(
            f"Target column '{target_column}' not found in CSV. Available columns include: {preview_columns}. "
            "If you are using data/IoT_Failure_Prediction_Dataset.csv, try --target Failure_Type, "
            "or if you are using data/IoT_Failure_Prediction_Mapped.csv, try --target will_fail_24h."
        )

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    if time_column:
        if time_column not in df.columns:
            raise KeyError(f"time_column '{time_column}' not found in CSV")
        ordered_df = df.sort_values(time_column).reset_index(drop=True)
    else:
        ordered_df = df.reset_index(drop=True)

    split_idx = int(len(ordered_df) * (1 - test_size))
    if split_idx <= 0 or split_idx >= len(ordered_df):
        raise ValueError("test_size produces an empty train or test partition")

    train_df = ordered_df.iloc[:split_idx]
    test_df = ordered_df.iloc[split_idx:]

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]
    return X_train, X_test, y_train, y_test


def tail_validation_split(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    val_size: float = 0.1,
):
    """Create a chronological train/validation split from the training partition."""

    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1")

    split_idx = int(len(X_train) * (1 - val_size))
    if split_idx <= 0 or split_idx >= len(X_train):
        raise ValueError("val_size produces an empty train or validation partition")

    X_fit = X_train.iloc[:split_idx]
    y_fit = y_train.iloc[:split_idx]
    X_val = X_train.iloc[split_idx:]
    y_val = y_train.iloc[split_idx:]
    return X_fit, X_val, y_fit, y_val


def create_time_series_windows(
    data: pd.DataFrame,
    window_size: int,
    step: int = 1,
):
    """Create overlapping sliding windows for sequence modeling.

    Returns
    -------
    X : np.ndarray
        Shape (num_windows, window_size, num_features)
    """
    import numpy as np

    arr = data.to_numpy()
    n_samples = (len(arr) - window_size) // step + 1
    if n_samples <= 0:
        raise ValueError("window_size is too large for the provided data")

    windows = np.stack(
        [arr[i * step : i * step + window_size] for i in range(n_samples)],
        axis=0,
    )
    return windows
