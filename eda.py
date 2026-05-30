"""
eda.py
------
Exploratory Data Analysis for the NBA Injury Risk dataset.

Saves all plots to outputs/eda_*.png

Usage:
    python eda.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

from src.data_collector import load_or_collect
from src.features       import engineer_features, get_X_y, FEATURE_COLS

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120
OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)


def main():
    print("Loading data …")
    raw = load_or_collect()
    df  = engineer_features(raw)
    X, y = get_X_y(df)

    print(f"Dataset: {len(df):,} game-rows | {df['PLAYER_ID'].nunique()} players")
    print(f"Injury rate: {y.mean():.2%}")
    print(f"Features:    {X.shape[1]}")

    # ── 1. Target distribution ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    counts = y.value_counts()
    axes[0].bar(["No Injury", "Injury"], counts.values,
                color=["steelblue", "tomato"], edgecolor="white")
    axes[0].set_title("Injury Label Distribution")
    axes[0].set_ylabel("Games")
    for bar, val in zip(axes[0].patches, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 50, f"{val:,}",
                     ha="center", fontsize=10)

    axes[1].pie(counts.values, labels=["No Injury", "Injury"],
                colors=["steelblue", "tomato"],
                autopct="%1.1f%%", startangle=90)
    axes[1].set_title("Class Balance")

    plt.suptitle("Target: Injury in Next 7 Days", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT / "eda_target_distribution.png", bbox_inches="tight")
    plt.close()
    print("✓ Target distribution saved")

    # ── 2. Minutes distribution by injury label ────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    for label, color, name in [(0, "steelblue", "No Injury"), (1, "tomato", "Injury")]:
        mask = y == label
        axes[0].hist(X.loc[mask, "minutes"], bins=30,
                     alpha=0.6, color=color, label=name, edgecolor="white")

    axes[0].set_title("Minutes Played — by Injury Label")
    axes[0].set_xlabel("Minutes")
    axes[0].legend()

    # Box comparison
    plot_data = pd.DataFrame({"Minutes": X["minutes"], "Outcome": y.map({0: "No Injury", 1: "Injury"})})
    sns.boxplot(data=plot_data, x="Outcome", y="Minutes",
                palette={"No Injury": "steelblue", "Injury": "tomato"}, ax=axes[1])
    axes[1].set_title("Minutes Distribution by Outcome")

    plt.suptitle("Playing Time vs Injury Risk", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT / "eda_minutes_vs_injury.png", bbox_inches="tight")
    plt.close()
    print("✓ Minutes analysis saved")

    # ── 3. ACWR distribution ───────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].hist(X["acwr"].clip(0, 3), bins=40,
                 color="darkorange", edgecolor="white")
    axes[0].axvline(1.5, color="red", linestyle="--", linewidth=2,
                    label="ACWR=1.5 (danger zone)")
    axes[0].set_title("ACWR Distribution (all games)")
    axes[0].set_xlabel("ACWR")
    axes[0].legend()

    acwr_injury = X.loc[y == 1, "acwr"].clip(0, 3)
    acwr_noinj  = X.loc[y == 0, "acwr"].clip(0, 3)
    axes[1].hist(acwr_noinj, bins=40, alpha=0.6, color="steelblue",
                 label="No Injury", edgecolor="white")
    axes[1].hist(acwr_injury, bins=40, alpha=0.6, color="tomato",
                 label="Injury", edgecolor="white")
    axes[1].axvline(1.5, color="red", linestyle="--", linewidth=2)
    axes[1].set_title("ACWR — Injury vs No Injury")
    axes[1].set_xlabel("ACWR")
    axes[1].legend()

    t_stat, p_val = stats.ttest_ind(acwr_injury, acwr_noinj)
    plt.suptitle(f"Acute:Chronic Workload Ratio  (t-test p={p_val:.4f})", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT / "eda_acwr.png", bbox_inches="tight")
    plt.close()
    print(f"✓ ACWR analysis saved  (injury mean={acwr_injury.mean():.3f} vs "
          f"no-injury mean={acwr_noinj.mean():.3f})")

    # ── 4. Back-to-back analysis ───────────────────────────────────────────────
    if "back2back" in X.columns:
        b2b_rate = df.groupby("back2back")["injury_next_7d"].mean().reset_index()
        b2b_rate.columns = ["Back-to-Back", "Injury Rate"]

        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(["Rested", "Back-to-Back"], b2b_rate["Injury Rate"],
                      color=["steelblue", "tomato"], edgecolor="white")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.002,
                    f"{bar.get_height():.1%}", ha="center", fontsize=11)
        ax.set_ylabel("Injury Rate")
        ax.set_title("Injury Rate: Rested vs Back-to-Back Games")
        plt.tight_layout()
        plt.savefig(OUTPUT / "eda_back2back.png", bbox_inches="tight")
        plt.close()
        print("✓ Back-to-back analysis saved")

    # ── 5. Correlation heatmap ─────────────────────────────────────────────────
    available = [c for c in FEATURE_COLS if c in df.columns]
    corr_df   = df[available + ["injury_next_7d"]].corr()
    mask      = np.triu(np.ones_like(corr_df, dtype=bool))

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr_df, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT / "eda_correlation_heatmap.png", bbox_inches="tight")
    plt.close()
    print("✓ Correlation heatmap saved")

    # ── 6. Rolling workload trends ─────────────────────────────────────────────
    roll_cols = ["min_roll3d", "min_roll7d", "min_roll14d", "min_roll30d"]
    roll_cols = [c for c in roll_cols if c in df.columns]

    if roll_cols:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        for i, col in enumerate(roll_cols):
            for label, color, name in [(0, "steelblue", "No Injury"),
                                        (1, "tomato", "Injury")]:
                mask = y == label
                axes[i].hist(X.loc[mask, col], bins=30, alpha=0.6,
                             color=color, label=name, edgecolor="white")
            axes[i].set_title(col.replace("_", " ").title())
            axes[i].set_xlabel("Rolling Minutes")
            axes[i].legend(fontsize=8)
        plt.suptitle("Rolling Workload Windows vs Injury", fontsize=13)
        plt.tight_layout()
        plt.savefig(OUTPUT / "eda_rolling_workload.png", bbox_inches="tight")
        plt.close()
        print("✓ Rolling workload plots saved")

    # ── 7. Feature vs injury rate (point-biserial correlations) ───────────────
    available = [c for c in FEATURE_COLS if c in df.columns]
    corr_with_target = (
        df[available + ["injury_next_7d"]]
        .corr()["injury_next_7d"]
        .drop("injury_next_7d")
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["tomato" if v > 0 else "steelblue" for v in corr_with_target]
    ax.barh(corr_with_target.index, corr_with_target.values, color=colors, alpha=0.8)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Feature Correlation with Injury Label", fontsize=13)
    ax.set_xlabel("Pearson r")
    plt.tight_layout()
    plt.savefig(OUTPUT / "eda_feature_target_correlation.png", bbox_inches="tight")
    plt.close()
    print("✓ Feature-target correlation saved")

    print(f"\nAll EDA plots saved to {OUTPUT}/")


if __name__ == "__main__":
    main()
