"""
assessment.py

Plots for the MovieLens zero-shot tag analysis.
Takes a MovieLensData object (from data_loader.py) and draws 4 charts:

  1. avg rating per category, one line per genre
  2. % of tags in each category within a genre
  3. raw tag count per category
  4. mean rating per category with 1/2/3 sigma error bars
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from data_loader import MovieLensData


def _base_line_chart(data, y_col, ylabel, title, figsize=(14, 6)):
    # charts 1-3 share the same layout, only the y column changes
    fig, ax = plt.subplots(figsize=figsize)

    for g in data.genres:
        sub = data.get_genre_sub(g)
        x = sub["category"].astype(str).tolist()
        y = sub[y_col].tolist()
        ax.plot(x, y, marker="o", linewidth=2, label=g, color=data.color_map[g])

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("keyword classification (category)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(range(len(data.category_order)))
    ax.set_xticklabels(data.category_order, rotation=45, ha="right")
    ax.grid(True, linewidth=0.5, alpha=0.7)
    ax.legend(title="genre", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_avg_rating(data):
    # chart 1
    return _base_line_chart(
        data,
        y_col="avg_rating",
        ylabel="average rating",
        title="Genre × Category  —  Average Rating",
    )


def plot_pct_in_genre(data):
    # chart 2
    return _base_line_chart(
        data,
        y_col="pct_in_genre",
        ylabel="ratio within genre (%)",
        title="Genre × Category  —  Tag Distribution (% within genre)",
    )


def plot_count(data):
    # chart 3
    fig = _base_line_chart(
        data,
        y_col="count",
        ylabel="count (within genre)",
        title="Genre × Category  —  Absolute Tag Count",
    )
    # numbers get big, so use 1,000 style labels
    fig.axes[0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}")
    )
    return fig


def plot_rating_errorbar(data):
    # chart 4: mean +- 1/2/3 sigma per category, genre points in the background
    stats = data.category_stats()
    overall_mu = stats["mu"].mean()

    # jitter the genre points a bit so they don't overlap
    cat_to_x = {c: i for i, c in enumerate(stats["category"].tolist())}
    rng = np.random.default_rng(0)
    x_pts = data.df["category"].map(cat_to_x).astype(float).to_numpy()
    x_pts = x_pts + rng.normal(0, 0.08, size=len(x_pts))
    y_pts = data.df["avg_rating"].to_numpy()

    x = np.arange(len(stats))
    mu = stats["mu"].to_numpy()
    sig = stats["sigma"].to_numpy()

    fig, ax = plt.subplots(figsize=(16, 7))

    ax.scatter(x_pts, y_pts, s=18, alpha=0.45, color="steelblue", label="genre points")
    ax.scatter(x, mu, s=90, zorder=5, color="crimson", label="mean (μ)")

    for n_sig, lw, cap, alpha in [(1, 2.5, 8, 0.9), (2, 1.8, 7, 0.65), (3, 1.2, 6, 0.45)]:
        ax.errorbar(
            x, mu,
            yerr=n_sig * sig,
            fmt="none",
            elinewidth=lw,
            capsize=cap,
            alpha=alpha,
            label=f"±{n_sig}σ",
        )

    # average of all category means
    ax.axhline(
        y=overall_mu,
        linestyle="--",
        linewidth=2,
        color="darkorange",
        label=f"overall mean of μ  (μ̄ = {overall_mu:.3f})",
    )

    ax.set_title("Category  —  Rating Distribution (μ ± σ)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("keyword classification (category)", fontsize=11)
    ax.set_ylabel("rating", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(stats["category"], rotation=45, ha="right")
    ax.grid(True, linewidth=0.5, alpha=0.7)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_all(data):
    for fn in (plot_avg_rating, plot_pct_in_genre, plot_count, plot_rating_errorbar):
        fig = fn(data)
        plt.show()
        plt.close(fig)


if __name__ == "__main__":
    data = MovieLensData.build_from_rows()
    plot_all(data)
