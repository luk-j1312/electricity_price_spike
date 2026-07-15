"""
Walk-forward ("expanding-window") CV for time series.
Standard k-fold CV randomly shuffles rows into folds, leaking future information into the training set for time-series data. Walk-forward CV prevents this by enforcing a
strict temporal boundary, the training set always the past, the test set the immediately-following future window.
At each fold, the training window expands to include the previous test block; the test window then advances to the next unseen block.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def walk_forward_splits(
    n: int,
    n_splits: int = 5,
):
    """
    Generator yielding training and testing indices for an expanding-window walk-forward CV over n chronologically ordered observations. The data is divided into
    n_splits+1 equal blocks. Block 0 is the initial training seed; each subsequent block is the test window for that fold, with all preceding blocks used for 
    training.
    ___Parameters___
    n        : total number of observations after dropping NaN rows
    n_splits : number of folds (default's 5)
    _____Yields_____
    train_index : array of integer indices for the training set
    test_index  : array of integer indices for the test set
    """
    block_size = n // (n_splits + 1)
    for fold in range(1, n_splits + 1):
        train_end = fold * block_size
        # last fold's test window extends to end of data to avoid discarding any trailing rows when n%(n_splits+1) doesn't equal 0.
        test_end = (fold + 1) * block_size if fold < n_splits else n
        train_index = np.arange(0, train_end)
        test_index   = np.arange(train_end, test_end)
        yield train_index, test_index

def summarise_splits(n: int, n_splits: int=5) -> pd.DataFrame:
    """
    Returns a DataFrame summarising each fold's number of rows and approximate months (assuming 48 half-hourly observations per day, 30 days per month)
    """
    rows = []
    for fold, (train_index, test_index) in enumerate(walk_forward_splits(n, n_splits), start=1):
        rows.append({
            "fold"            : fold,
            "train_rows"      : len(train_index),
            "test_rows"       : len(test_index),
            "train_months"    : round(len(train_index) / 48 / 30, 1),
            "test_months"     : round(len(test_index)   / 48 / 30, 1),
            "train_end_index" : train_index[-1],
            "test_end_index"  : test_index[-1],
        })
    return pd.DataFrame(rows).set_index("fold")


if __name__ == "__main__":
    from feature_engineering import build_feature_matrix
    import pandas as pd
    df = pd.read_csv("elec_data.csv")
    features = build_feature_matrix(df)
    n = len(features)
    print(f"Total rows available for CV: {n}\n")
    summary = summarise_splits(n, n_splits=5)
    print(summary.to_string())
    # check that no fold's test indices overlap with its train indices
    print("\Check for overlap (all should be True):")
    for fold, (tr, ts) in enumerate(walk_forward_splits(n, n_splits=5), start=1):
        no_overlap = len(np.intersect1d(tr, ts)) == 0
        is_strictly_before = tr[-1] < ts[0]
        print(f"   fold {fold}:  no overlap = {no_overlap},  trains strictly before testing = {is_strictly_before}")