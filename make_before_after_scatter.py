import re

import matplotlib.pyplot as plt
import pandas as pd


def _parse_price_to_float(x) -> float:
    if pd.isna(x):
        return 0.0
    s = str(x).strip()
    if not s:
        return 0.0
    if s.lower() == "free":
        return 0.0
    # extract number like 1,499.00 from strings like "₹1,499.00"
    m = re.search(r"(\d[\d,]*\.?\d*)", s)
    if not m:
        return 0.0
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return 0.0


def main() -> None:
    df = pd.read_csv("steam_final_analysis.csv")

    required = {"overall_review_count", "Estimated_Revenue", "discounted_price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["overall_review_count"] = pd.to_numeric(df["overall_review_count"], errors="coerce")
    df["Estimated_Revenue"] = pd.to_numeric(df["Estimated_Revenue"], errors="coerce")
    df["Price"] = df["discounted_price"].map(_parse_price_to_float)

    df_all = df.dropna(subset=["overall_review_count", "Estimated_Revenue"]).copy()
    df_paid = df_all[df_all["Price"] > 0].copy()

    # "free blockbusters": many reviews but revenue == 0 and price == 0
    free_candidates = df_all[(df_all["Price"] <= 0) & (df_all["Estimated_Revenue"] <= 0)]
    if len(free_candidates) > 0:
        threshold = free_candidates["overall_review_count"].quantile(0.95)
        df_free_blockbusters = free_candidates[
            free_candidates["overall_review_count"] >= max(threshold, 10000)
        ].copy()
    else:
        df_free_blockbusters = free_candidates.copy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

    # Left: before filtering
    ax = axes[0]
    ax.scatter(
        df_all["overall_review_count"],
        df_all["Estimated_Revenue"],
        s=10,
        alpha=0.25,
        color="#4C78A8",
        linewidths=0,
    )
    if len(df_free_blockbusters) > 0:
        ax.scatter(
            df_free_blockbusters["overall_review_count"],
            df_free_blockbusters["Estimated_Revenue"],
            s=180,
            facecolors="none",
            edgecolors="red",
            linewidths=2.0,
        )
    ax.set_title("Before: All Data (Including Free-to-Play)", fontweight="bold")
    ax.set_xlabel("overall_review_count")
    ax.set_ylabel("Estimated_Revenue")
    ax.set_xscale("log")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.3)

    # Right: after filtering
    ax = axes[1]
    ax.scatter(
        df_paid["overall_review_count"],
        df_paid["Estimated_Revenue"],
        s=10,
        alpha=0.25,
        color="#59A14F",
        linewidths=0,
    )
    ax.set_title("After: Paid Indie Games Only", fontweight="bold")
    ax.set_xlabel("overall_review_count")
    ax.set_xscale("log")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.3)

    # Keep y-axis starting at 0 to emphasize "revenue=0 floor"
    y_min = 0
    y_max = df_all["Estimated_Revenue"].max(skipna=True)
    if pd.notna(y_max):
        axes[0].set_ylim(y_min, y_max * 1.05)

    fig.suptitle("Data Cleaning Impact: Free-to-Play Outliers vs Paid Games", y=1.02)
    fig.tight_layout()
    fig.savefig("data_cleaning_before_after.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()

