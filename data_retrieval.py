from sklearn.datasets import fetch_openml
import pandas as pd

def load_data(as_frame: bool = True) -> pd.DataFrame:
    """
    Retrieves OpenML's "electricity" (ELEC2) dataset and return it sorted into proper chronological order. Raw dataset is not sorted by default; 'date' has only 933
    distinct values (each date covers 48 half-hourly periods), so a compound sort on (date, period) is required to get true time order, necessary to perform any lag
    features or walk-forward CV
    """
    elec = fetch_openml(name = "electricity", version =1, as_frame=as_frame)
    df = elec.frame 
    df = df.sort_values(["date", "period"]).reset_index(drop=True)
    assert df["date"].is_monotonic_increasing, "Data is not properly time-ordered after sort."
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df.head())
    print(df.dtypes)
    print(df["class"].value_counts())

df = load_data()
df.to_csv("elec_data.csv", index=False)