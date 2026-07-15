from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

RESULTS_DIR = "results"

def descriptive_stats(df: pd.DataFrame) -> None:
    continuous = ["nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
    stats = df[continuous].describe(percentiles=[0.25, 0.50, 0.75, 0.95])  # 95th percentile shows right tail of price distr
    stats = stats.loc[["count", "mean", "std", "min", "25%", "50%", "75%", "95%", "max"]]
    print("\n ===  Descriptive Statistics  === ")
    print(stats.to_string(float_format=lambda x: f"{x:.4f}"))
    counts = df["class"].value_counts()
    total = len(df)
    print("\n ===  Class Balance  === ")
    for label, count in counts.items():
        print(f"  {label}: {count:,}  ({count/total*100:.1f}%)")
    print(f"  Total: {total:,}")

def plot_overview(df: pd.DataFrame) -> None:  # Gemini helped for part of this
    # left histogram of nswprice
    # right histogram of horizontal bar chart of UP/DOWN class balance
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.hist(df["nswprice"], bins=80, color="grey", edgecolor="white", linewidth=0.3, density=True)  # check with alt
    p95 = df["nswprice"].quantile(0.95)
    ax.axvline(p95, color="red", ls= "--", lw=1.2, label=f"95th pct = {p95:.3f}")
    ax.axvline(df["nswprice"].median(), color="blue", ls="--", lw=1.2, label=f"Median = {df['nswprice'].median():.3f}")
    ax.set_xlabel("NSW price (normalized)")
    ax.set_ylabel("density")
    ax.set_title("Distribution of NSW Electricity Price")
    ax.legend(fontsize=8, framealpha=0.9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax = axes[1]
    counts = df["class"].value_counts()
    labels = ["DOWN", "UP"]
    values = [counts.get("DOWN", 0), counts.get("UP", 0)]
    colors = ["red", "green"]
    total  = sum(values)
    bars = ax.barh(labels, values, color=colors, edgecolor="white", height=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 200, bar.get_y() + bar.get_height() / 2, f"{val:,}  ({val/total*100:.1f}%)", va="center", fontsize=9)
    ax.set_xlabel("obs count")
    ax.set_title("UP / DOWN Class Balance")
    ax.set_xlim(0, max(values)*1.25)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "plots_overview.png"), dpi=150)
    plt.close(fig)
    print("... Saved: results/plots_overview.png")

def plot_price_series(df: pd.DataFrame) -> None:
    # volatility evolves across entire sample period, so plot daily mean and max price to show this
    daily = df.groupby("date")["nswprice"].agg(["mean", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(daily["date"], daily["mean"], color="blue", lw = 0.9, label="daily mean price")
    ax.plot(daily["date"], daily["max"],  color="red", lw=0.7, alpha=0.7, label="daily max price (spike envelope)")
    ax.fill_between(daily["date"], daily["mean"], daily["max"], color="red", alpha=0.08)
    ax.set_xlabel("normalized date (0 = MAY 1996, 1 = DEC 1998)")
    ax.set_ylabel("NSW price (normalized)")
    ax.set_title("NSW Electricity Price Over Sample Period")
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "price_series.png"), dpi=150)
    plt.close(fig)
    print("... Saved: results/price_series.png")

if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv("elec_data.csv")
    print(f"Dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    descriptive_stats(df)
    print("\nGenerating figures...")
    plot_overview(df)
    plot_price_series(df)
    print("\nAll finished.")