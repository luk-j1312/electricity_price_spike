from __future__ import annotations
import numpy as np
import pandas as pd
from data_retrieval import load_data
# Feature engineering of Fourier-encoded cyclical time features and AR lag features. Both pieces assume df is already sorted into chronological order in data_retrieval.load_data()

def add_fourier_features(
    df: pd.DataFrame,
    n_harmonics: dict[str, int] | None = None,
) -> pd.DataFrame:
    """
    Adds sin/cos (Fourier) encodings for cyclical time variables "period" and "day"
    period: half-hour slot within the day, already normalized to [0, 1] over a 48-step .cycle, usable directly as the cycle fraction
    day: day of week, categorical 1-7, rescaled to [0, 1) over 7-step cycle before encoding
    Then there's "n_harmonics", the optional override for the number of harmonics per variable (e.g., {"period": 2, "day": 1}). Defaults to 1 harmonic (a single sin/cos
    pair) for each.
    """
    df = df.copy()
    if n_harmonics is None:
        n_harmonics = {"period": 1, "day": 1}
    # period is already a [0, 1] fraction of the daily cycle
    period_frac = df["period"].astype(float)
    for k in range(1, n_harmonics.get("period", 1) + 1):
        df[f"period_sin_{k}"] = np.sin(2*np.pi*k*period_frac)
        df[f"period_cos_{k}"] = np.cos(2*np.pi*k*period_frac)
    # day is categorical 1-7, turns int into [0, 1) fraction of week
    day_int = df["day"].astype(int)
    day_frac = (day_int - 1) / 7.0
    for k in range(1, n_harmonics.get("day", 1) + 1):
        df[f"day_sin_{k}"] = np.sin(2*np.pi*k*day_frac)
        df[f"day_cos_{k}"] = np.cos(2*np.pi*k*day_frac)
    return df

def add_lag_features(
    df: pd.DataFrame,
    columns: tuple[str, ...] = ("nswprice", "nswdemand"),
    lags: tuple[int, ...] = (1, 48, 336),
) -> pd.DataFrame:
    """
    Adds lagged versions of given columns. Assumes df is already sorted chronologically so that shift(k) pulls the value from k rows in the past (i.e., no look-ahead
    leakage).
    lag  =   1   ->  previous half-hour          (short-term persistence/momentum)
    lag  =  48   ->  same half-hour, 1 day ago   (daily seasonality)
    lag  = 336   ->  same half-hour, 1 week ago  (weekly seasonality)
    """
    df = df.copy()
    for col in columns:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df

def build_feature_matrix(
    df: pd.DataFrame,
    fourier_harmonics: dict[str, int] | None = None,
    lag_columns: tuple[str, ...] = ("nswprice", "nswdemand"),
    lags: tuple[int, ...] = (1,48, 336),
    dropna: bool = True,
) -> pd.DataFrame:
    """
    Full feature engineering pipeline with Fourier time encodings and lag features. Discards rows with NaN lag values (so first max(lags) rows) by default.
    """
    out = add_fourier_features(df, n_harmonics=fourier_harmonics)
    out = add_lag_features(out, columns=lag_columns, lags=lags)
    if dropna:
        n_before = len(out)
        out = out.dropna().reset_index(drop=True)
        n_dropped = n_before - len(out)
        print(f"Dropped {n_dropped} rows ({n_dropped/n_before:.2%}) with NaN lag values.")
    return out


if __name__ == "__main__":
    df = load_data()
    features = build_feature_matrix(df)
    print(features.shape)
    print(features.head())
    print(features.columns.tolist())
    print(features[["period_sin_1"]])


# consider k=2 harmonics to model accurately duck curve