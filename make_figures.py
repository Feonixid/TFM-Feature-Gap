"""
Regenerates the two figures used in tfm_feature_gap.tex from
tfm_vs_gbm_results.csv and the leaderboard CSVs in this repo.

Usage:
    python make_figures.py

Requires: matplotlib, numpy, pandas
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import glob
import os

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

RESULTS_CSV = "tfm_vs_gbm_results.csv"

DATASET_DIRS = {
    "house_prices": "house-prices-advanced-regression-techniques-publicleaderboard-2026-09-08T01_26_41",
    "give_me_credit": "GiveMeSomeCredit-privateleaderboard-2026-09-08T01_26_56",
    "santander_transaction": "santander-customer-transaction-prediction-privateleaderboard-2026-09-08T01_27_22",
    "porto_seguro": "porto-seguro-safe-driver-prediction-privateleaderboard-2026-09-08T01_27_36",
}

# House Prices' leaderboard contains ~29 near-zero-RMSE entries from a known
# leak (the true Ames housing values are public outside the competition).
# These are excluded before computing percentiles for this dataset only.
HOUSE_PRICES_LEAK_CUTOFF = 0.10


def find_leaderboard_csv(dirname):
    """Each leaderboard folder in this repo contains exactly one CSV,
    named by Kaggle's export tool. Find it without hardcoding the exact
    filename, in case you re-export and the name changes slightly."""
    matches = glob.glob(os.path.join(dirname, "*.csv"))
    if not matches:
        raise FileNotFoundError(f"No CSV found in {dirname}")
    return matches[0]


def leaderboard_percentile(dataset, model_score, direction):
    """Returns the percentage of the real leaderboard this score would
    outperform. direction is 'low' (lower score is better, e.g. RMSE) or
    'high' (higher score is better, e.g. AUC/Gini)."""
    path = find_leaderboard_csv(DATASET_DIRS[dataset])
    df = pd.read_csv(path)
    if dataset == "house_prices":
        df = df[df["Score"] >= HOUSE_PRICES_LEAK_CUTOFF]
    if direction == "low":
        return (df["Score"] >= model_score).mean() * 100
    else:
        return (df["Score"] <= model_score).mean() * 100


def make_leaderboard_percentile_figure(results):
    datasets = ["house_prices", "give_me_credit", "santander_transaction", "porto_seguro"]
    dataset_labels = ["House Prices", "GiveMeSomeCredit", "Santander", "Porto Seguro"]
    direction = {"house_prices": "low", "give_me_credit": "high",
                 "santander_transaction": "high", "porto_seguro": "high"}
    models = ["lgbm", "tabpfn", "tabicl"]
    model_labels = ["LightGBM", "TabPFN-3", "TabICL v2"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    pct = {}
    for ds in datasets:
        pct[ds] = []
        for m in models:
            row = results[(results.dataset == ds) & (results.model == m) & (results.variant == "raw")]
            if row.empty:
                pct[ds].append(None)
            else:
                score = row["score_mean"].iloc[0]
                pct[ds].append(leaderboard_percentile(ds, score, direction[ds]))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.25
    x = np.arange(len(datasets))
    for i, (model, label) in enumerate(zip(models, model_labels)):
        positions = x + (i - 1) * width
        for j, ds in enumerate(datasets):
            v = pct[ds][i]
            if v is None:
                ax.text(positions[j], 2, "N/A", ha="center", va="bottom",
                        fontsize=8, color="#888888", rotation=90)
            else:
                ax.bar(positions[j], v, width, color=colors[i],
                       label=label if j == 0 else None, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(dataset_labels)
    ax.set_ylabel("% of leaderboard beaten (raw condition)")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="#999999", linestyle="--", linewidth=0.8, zorder=0)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Zero-feature-engineering models vs. real Kaggle leaderboards", fontsize=12)
    plt.tight_layout()
    plt.savefig("fig_leaderboard_percentile.png", dpi=300)
    plt.close()
    print("Wrote fig_leaderboard_percentile.png")


def make_fe_delta_figure(results):
    datasets = ["house_prices", "give_me_credit", "santander_transaction", "porto_seguro"]
    titles = ["House Prices\n(rmse, lower better)", "GiveMeSomeCredit\n(auc, higher better)",
              "Santander\n(auc, higher better)", "Porto Seguro\n(gini, higher better)"]
    models = ["lgbm", "tabpfn", "tabicl"]
    model_labels = ["LightGBM", "TabPFN-3", "TabICL v2"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=False)
    for idx, (ax, ds) in enumerate(zip(axes, datasets)):
        for i, m in enumerate(models):
            raw = results[(results.dataset == ds) & (results.model == m) & (results.variant == "raw")]
            eng = results[(results.dataset == ds) & (results.model == m) & (results.variant == "engineered")]
            if raw.empty or eng.empty:
                ax.text(i, 0, "N/A", ha="center", va="center", fontsize=8, color="#888888")
                continue
            delta = eng["score_mean"].iloc[0] - raw["score_mean"].iloc[0]
            ax.bar(i, delta, color=colors[i], width=0.6, edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(model_labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(titles[idx], fontsize=9)
        ax.set_ylim(-0.003, 0.003)
        if idx == 0:
            ax.set_ylabel("engineered $-$ raw")

    fig.suptitle("Generic feature-engineering budget barely moves any model, on any dataset",
                  fontsize=12, y=1.03)
    plt.tight_layout()
    plt.savefig("fig_fe_delta.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Wrote fig_fe_delta.png")


if __name__ == "__main__":
    results = pd.read_csv(RESULTS_CSV)
    make_fe_delta_figure(results)
    make_leaderboard_percentile_figure(results)
