"""Exploratory data analysis: summary stats + figures saved to reports/figures/.

Run:  python src/eda.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parent))
from features import FIG_DIR, MODEL_DIR, add_features, load_data  # noqa: E402

sns.set_theme(style="whitegrid", palette=["#2563eb", "#dc2626"])
BLUE, RED = "#2563eb", "#dc2626"


def churn_rate_bar(df, col, ax, order=None, title=None):
    rates = df.groupby(col)["Exited"].mean().mul(100)
    if order is not None:
        rates = rates.reindex(order)
    bars = ax.bar(rates.index.astype(str), rates.values, color=BLUE)
    ax.axhline(df["Exited"].mean() * 100, color=RED, ls="--", lw=1, label="Overall")
    for b, v in zip(bars, rates.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_title(title or f"Churn rate by {col}")
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel("")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = add_features(load_data())
    df["AgeBand"] = pd.cut(df["Age"], [17, 30, 40, 50, 60, 100],
                           labels=["18-30", "31-40", "41-50", "51-60", "60+"])
    df["BalanceBand"] = pd.cut(df["Balance"], [-1, 0, 50_000, 100_000, 150_000, 1e9],
                               labels=["0", "0-50k", "50-100k", "100-150k", "150k+"])
    df["Active"] = df["IsActiveMember"].map({1: "Active", 0: "Inactive"})

    # 1. Target balance
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["Exited"].value_counts().sort_index()
    ax.bar(["Retained (0)", "Churned (1)"], counts.values, color=[BLUE, RED])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 80, f"{v:,} ({v / len(df):.1%})", ha="center")
    ax.set_title("Target distribution")
    fig.tight_layout(); fig.savefig(FIG_DIR / "01_target_distribution.png", dpi=150); plt.close(fig)

    # 2. Churn rate by categorical segments
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    churn_rate_bar(df, "Geography", axes[0, 0])
    churn_rate_bar(df, "Gender", axes[0, 1])
    churn_rate_bar(df, "Active", axes[0, 2], title="Churn rate by activity")
    churn_rate_bar(df, "NumOfProducts", axes[1, 0], title="Churn rate by number of products")
    churn_rate_bar(df, "AgeBand", axes[1, 1], title="Churn rate by age band")
    churn_rate_bar(df, "BalanceBand", axes[1, 2], title="Churn rate by balance band")
    axes[0, 0].legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_churn_by_segment.png", dpi=150); plt.close(fig)

    # 3. Numeric distributions by churn
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, ["Age", "CreditScore", "Balance", "EstimatedSalary"]):
        sns.kdeplot(data=df, x=col, hue="Exited", common_norm=False, fill=True,
                    alpha=.35, ax=ax, palette=[BLUE, RED])
        ax.set_title(f"{col} by churn")
    fig.tight_layout(); fig.savefig(FIG_DIR / "03_numeric_distributions.png", dpi=150); plt.close(fig)

    # 4. Correlation heatmap
    num = df.select_dtypes("number").drop(columns=["Year", "CustomerId"])
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(num.corr(), cmap="RdBu_r", center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation matrix")
    fig.tight_layout(); fig.savefig(FIG_DIR / "04_correlation_heatmap.png", dpi=150); plt.close(fig)

    # 5. Geography x activity
    fig, ax = plt.subplots(figsize=(7, 4))
    pivot = df.pivot_table(index="Geography", columns="Active", values="Exited", aggfunc="mean") * 100
    pivot.plot(kind="bar", ax=ax, color=[BLUE, RED], rot=0)
    ax.set_ylabel("Churn rate (%)"); ax.set_title("Churn rate: geography x activity")
    fig.tight_layout(); fig.savefig(FIG_DIR / "05_geo_activity.png", dpi=150); plt.close(fig)

    # Summary stats for the report
    def rates(col):
        return {str(k): round(v * 100, 1) for k, v in df.groupby(col, observed=True)["Exited"].mean().items()}

    summary = {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "missing_values": int(load_data().isna().sum().sum()),
        "churn_rate": round(df["Exited"].mean() * 100, 2),
        "churned": int(df["Exited"].sum()),
        "by_geography": rates("Geography"), "by_gender": rates("Gender"),
        "by_active": rates("Active"), "by_products": rates("NumOfProducts"),
        "by_age_band": rates("AgeBand"), "by_balance_band": rates("BalanceBand"),
        "by_has_card": rates("HasCrCard"),
        "count_by_products": {str(k): int(v) for k, v in df["NumOfProducts"].value_counts().sort_index().items()},
        "mean_age_churned": round(df.loc[df.Exited == 1, "Age"].mean(), 1),
        "mean_age_retained": round(df.loc[df.Exited == 0, "Age"].mean(), 1),
        "zero_balance_share": round(df["ZeroBalance"].mean() * 100, 1),
        "germany_zero_balance_share": round(df.loc[df.Geography == "Germany", "ZeroBalance"].mean() * 100, 1),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
