"""Consistent, report-quality matplotlib figures. Every function saves a PNG and returns the Figure."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import config as C

# Fixed class -> colour mapping (validated categorical order; colour follows the class, never its rank)
CLASS_COLORS = dict(zip(C.TARGETS, [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SINGLE = "#257de0"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0f4a96", "#519ced", "#efefef", "#f07a7a", "#b52a2b"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
})


def save(fig: plt.Figure, name: str) -> plt.Figure:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.png", facecolor="white")
    return fig


def class_distribution(dist: pd.DataFrame, name: str = "01_class_distribution") -> plt.Figure:
    d = dist.sort_values("count")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.barh(d.index, d["count"], color=[CLASS_COLORS[c] for c in d.index], height=0.6)
    for b, (cnt, pct) in zip(bars, d[["count", "percent"]].values):
        ax.text(b.get_width() + 8, b.get_y() + b.get_height() / 2, f"{int(cnt)}  ({pct:.1f}%)",
                va="center", color=INK, fontsize=8.5)
    ax.set_xlabel("Number of plates")
    ax.set_title("Fault class distribution")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d["count"].max() * 1.22)
    return save(fig, name)


def histograms(X: pd.DataFrame, name: str, ncols: int = 5, log_cols=()) -> plt.Figure:
    cols = list(X.columns)
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.1 * nrows))
    for ax, col in zip(axes.flat, cols):
        s = X[col]
        if col in log_cols:
            s = np.log10(s.clip(lower=1))
            ax.set_title(f"log10({col})", fontsize=8.5)
        else:
            ax.set_title(col, fontsize=8.5)
        ax.hist(s, bins=40, color=SINGLE, edgecolor="white", linewidth=0.3)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)
    fig.suptitle("Feature distributions (training set)", y=1.0, fontsize=11, color=INK)
    fig.tight_layout()
    return save(fig, name)


def boxplots(X: pd.DataFrame, name: str, ncols: int = 5) -> plt.Figure:
    """Per-feature boxplots on each feature's own scale (standardising would hide units)."""
    cols = list(X.columns)
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 1.5 * nrows))
    for ax, col in zip(axes.flat, cols):
        ax.boxplot(X[col], vert=False, widths=0.55, patch_artist=True,
                   boxprops=dict(facecolor="#cce3fd", edgecolor=SINGLE),
                   medianprops=dict(color=INK), whiskerprops=dict(color=INK2),
                   capprops=dict(color=INK2),
                   flierprops=dict(marker="o", markersize=2, markerfacecolor="#ec4647",
                                   markeredgewidth=0, alpha=0.5))
        ax.set_title(col, fontsize=8.5)
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)
    fig.suptitle("Boxplots with 1.5×IQR whiskers (red = points beyond fences)", y=1.0,
                 fontsize=11, color=INK)
    fig.tight_layout()
    return save(fig, name)


def corr_heatmap(corr: pd.DataFrame, name: str, title: str) -> plt.Figure:
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.42 * n + 2, 0.42 * n + 1))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    im = ax.imshow(np.ma.masked_where(mask, corr.values), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=7.5)
    ax.set_yticks(range(n), corr.index, fontsize=7.5)
    ax.grid(False)
    for i in range(n):
        for j in range(i + 1):
            v = corr.values[i, j]
            if i != j and abs(v) >= 0.7:
                ax.text(j, i, f"{v:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=5.5, color="white" if abs(v) > 0.85 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    ax.set_title(title + "  (|ρ| ≥ 0.70 annotated)")
    for s in ax.spines.values():
        s.set_visible(False)
    return save(fig, name)


def vif_bar(vif: pd.DataFrame, name: str, title: str) -> plt.Figure:
    v = vif.copy()
    finite_max = v.loc[np.isfinite(v["VIF"]), "VIF"].max()
    v["plot"] = v["VIF"].replace(np.inf, finite_max * 1.5)
    v = v.sort_values("plot")
    colors = np.where(v["plot"] > 10, "#ec4647", np.where(v["plot"] > 5, "#f2a600", SINGLE))
    fig, ax = plt.subplots(figsize=(7, 0.26 * len(v) + 1))
    ax.barh(v["feature"], v["plot"], color=colors, height=0.65)
    ax.set_xscale("log")
    for x, lab in ((5, "5"), (10, "10")):
        ax.axvline(x, color=INK2, lw=0.8, ls="--")
    for y, (val, raw) in enumerate(zip(v["plot"], v["VIF"])):
        ax.text(val * 1.08, y, "inf" if not np.isfinite(raw) else f"{raw:,.1f}",
                va="center", fontsize=7, color=INK)
    ax.set_xlabel("VIF (log scale; dashed lines at 5 and 10)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=7.5)
    return save(fig, name)


def features_by_class(df: pd.DataFrame, features: list[str], name: str, log_cols=(),
                      ncols: int = 3) -> plt.Figure:
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 2.8 * nrows))
    for ax, col in zip(np.atleast_1d(axes).flat, features):
        data = []
        for c in C.TARGETS:
            s = df.loc[df[C.TARGET] == c, col]
            data.append(np.log10(s.clip(lower=1)) if col in log_cols else s)
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK),
                        flierprops=dict(marker="o", markersize=1.8, alpha=0.4,
                                        markeredgewidth=0, markerfacecolor=INK2))
        for patch, c in zip(bp["boxes"], C.TARGETS):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, 8), [t.replace("_", " ") for t in C.TARGETS], rotation=35,
                      ha="right", fontsize=7.5)
        ax.set_title(f"log10({col})" if col in log_cols else col, fontsize=9)
        ax.grid(axis="x", visible=False)
    for ax in list(np.atleast_1d(axes).flat)[len(features):]:
        ax.set_visible(False)
    fig.suptitle("Feature distributions by fault class (training set)", y=1.0,
                 fontsize=11, color=INK)
    fig.tight_layout()
    return save(fig, name)


def effect_size_bar(sep: pd.DataFrame, name: str) -> plt.Figure:
    s = sep.sort_values("epsilon_sq")
    fig, ax = plt.subplots(figsize=(7, 0.26 * len(s) + 1))
    ax.barh(s["feature"], s["epsilon_sq"], color=SINGLE, height=0.65)
    ax.set_xlabel("Kruskal–Wallis ε² (share of rank variance explained by fault class)")
    ax.set_title("How strongly each feature differs between fault classes")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=7.5)
    return save(fig, name)


def scatter_by_class(df: pd.DataFrame, x: str, y: str, name: str, logx=False, logy=False) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for c in C.TARGETS:
        sub = df[df[C.TARGET] == c]
        ax.scatter(sub[x], sub[y], s=10, alpha=0.65, color=CLASS_COLORS[c],
                   edgecolor="white", linewidth=0.3, label=c.replace("_", " "))
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(x + (" (log)" if logx else ""))
    ax.set_ylabel(y + (" (log)" if logy else ""))
    ax.set_title(f"{y} vs {x} by fault class")
    ax.legend(fontsize=7.5, markerscale=1.6, loc="best")
    return save(fig, name)


def pca_scatter(Z: np.ndarray, y: pd.Series, evr: np.ndarray, name: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for c in C.TARGETS:
        m = (y == c).values
        ax.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.65, color=CLASS_COLORS[c],
                   edgecolor="white", linewidth=0.3, label=c.replace("_", " "))
    ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({100 * evr[1]:.1f}% variance)")
    ax.set_title("PCA of standardised features (training set)")
    ax.legend(fontsize=7.5, markerscale=1.6)
    return save(fig, name)
