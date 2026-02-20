"""
assessment.py
─────────────
MovieLens zero-shot 분석 결과 시각화 모듈.
data_loader.MovieLensData 객체를 받아 4개의 차트를 독립적으로 그립니다.

Functions
---------
plot_avg_rating(data)       : 그래프1 – x=category, y=avg_rating  (line by genres)
plot_pct_in_genre(data)     : 그래프2 – x=category, y=pct_in_genre (line by genres)
plot_count(data)            : 그래프3 – x=category, y=count        (line by genres)
plot_rating_errorbar(data)  : 그래프4 – category별 μ ± 1/2/3σ + 전체 μ̄ 점선
plot_all(data)              : run all data according to the orders 
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from data_loader import MovieLensData


# 
# 내부 헬퍼
# 

def _base_line_chart(
    data: MovieLensData,
    y_col: str,
    ylabel: str,
    title: str,
    figsize: tuple = (14, 6),
) -> plt.Figure:
    """장르별 라인 차트의 공통 뼈대."""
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


# 
# 공개 함수
# 

def plot_avg_rating(data: MovieLensData) -> plt.Figure:
    """
    그래프 1
    x=category, y=avg_rating, 장르별 다른 색 라인 차트.
    """
    return _base_line_chart(
        data,
        y_col="avg_rating",
        ylabel="average rating",
        title="Genre × Category  —  Average Rating",
    )


def plot_pct_in_genre(data: MovieLensData) -> plt.Figure:
    """
    그래프 2
    x=category, y=pct_in_genre (%), Line chart with different colors for each genre
    """
    return _base_line_chart(
        data,
        y_col="pct_in_genre",
        ylabel="ratio within genre (%)",
        title="Genre × Category  —  Tag Distribution (% within genre)",
    )


def plot_count(data: MovieLensData) -> plt.Figure:
    """
    graph 3
    x=category, y=count (absolute values) Line chart with different colors for each genre
    """
    fig = _base_line_chart(
        data,
        y_col="count",
        ylabel="count (within genre)",
        title="Genre × Category  —  Absolute Tag Count",
    )
    # Apply thousands separator formatting (e.g., 1,000) since the values are large
    fig.axes[0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}")
    )
    return fig


def plot_rating_errorbar(data: MovieLensData) -> plt.Figure:
    """
    graoh 4
    Error bars for each category showing μ ± 1σ / ±2σ / ±3σ
    Background scatter plot of avg_rating by genre (with jitter applied)
    """
    stats = data.category_stats()
    overall_mu = stats["mu"].mean()

    # Calculate x positions for the genre scatter plot (jitter)
    cat_to_x = {c: i for i, c in enumerate(stats["category"].tolist())}
    rng = np.random.default_rng(0)
    x_pts = data.df["category"].map(cat_to_x).astype(float).to_numpy()
    x_pts = x_pts + rng.normal(0, 0.08, size=len(x_pts))
    y_pts = data.df["avg_rating"].to_numpy()

    x = np.arange(len(stats))
    mu  = stats["mu"].to_numpy()
    sig = stats["sigma"].to_numpy()

    fig, ax = plt.subplots(figsize=(16, 7))

    # Genre observations (background scatter plot)
    ax.scatter(x_pts, y_pts, s=18, alpha=0.45, color="steelblue", label="genre points")

    # μ dot
    ax.scatter(x, mu, s=90, zorder=5, color="crimson", label="mean (μ)")

    # Error bar : ±1σ, ±2σ, ±3σ
    for n_sig, lw, cap_lw, alpha, label in [
        (1, 2.5, 8, 0.90, "±1σ"),
        (2, 1.8, 7, 0.65, "±2σ"),
        (3, 1.2, 6, 0.45, "±3σ"),
    ]:
        ax.errorbar(
            x, mu,
            yerr=n_sig * sig,
            fmt="none",
            elinewidth=lw,
            capsize=cap_lw,
            alpha=alpha,
            label=label,
        )

    # Dashed line representing the overall keyword average (μ̄)
    ax.axhline(
        y=overall_mu,
        linestyle="--",
        linewidth=2,
        color="darkorange",
        label=f"overall mean of μ  (μ̄ = {overall_mu:.3f})",
    )

    ax.set_title(
        "Category  —  Rating Distribution (μ ± σ)",
        fontsize=13, fontweight="bold", pad=12
    )
    ax.set_xlabel("keyword classification (category)", fontsize=11)
    ax.set_ylabel("rating", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(stats["category"], rotation=45, ha="right")
    ax.grid(True, linewidth=0.5, alpha=0.7)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_all(data: MovieLensData) -> None:
    """
    It draws all four charts in sequence.
    Each figure is displayed using plt.show().
    """
    for fn in (plot_avg_rating, plot_pct_in_genre, plot_count, plot_rating_errorbar):
        fig = fn(data)
        plt.show()
        plt.close(fig)


# 
# Run this directly as a script. (python assessment.py)
# 
if __name__ == "__main__":
    data = MovieLensData.build_from_rows()
    plot_all(data)
