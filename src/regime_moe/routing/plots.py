"""All study figures: router paths and expert weights, regime timelines, what follows each
state, scorecards and per-state correlations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap

from regime_moe.routing.backtest import expert_returns
from regime_moe.routing.context import Context
from regime_moe.routing.scoring import state_correlations

STATE_COLORS = ["#66bb6a", "#ffa726", "#e53935", "#8e24aa", "#3949ab"]
STATE_NAMES = {3: ["calm", "middle", "stress"]}
SPLIT_COLORS = ["#bdbdbd", "#1565c0", "#ef6c00"]
SCORE_PANELS = [
    ("eta2_fwd_vol", "future volatility explained (η²)\nhigher = better"),
    ("eta2_fwd_corr", "future correlations explained (η²)\nhigher = better"),
    ("transfer_error", "correlation error vs fit period\nlower = better"),
    ("switches_per_year", "switches per year\nlower = more stable"),
    ("min_state_share", "smallest state in fit period\nhigher = more data per expert"),
]


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _state_legend(ax, n: int) -> None:
    names = STATE_NAMES.get(n, [f"state {k}" for k in range(n)])
    handles = [plt.Line2D([], [], color=STATE_COLORS[k], lw=3) for k in range(n)]
    ax.legend(handles, [f"s{k} {names[k]}" for k in range(n)], loc="upper left", fontsize=8, ncol=n)


def _shade_states(ax, dates, states: np.ndarray, alpha: float = 0.12) -> None:
    for k in np.unique(states):
        ax.fill_between(dates, 0, 1, where=states == k, transform=ax.get_xaxis_transform(),
                        color=STATE_COLORS[k], alpha=alpha, lw=0, step="post")


def _style(name: str) -> dict:
    return {"ls": ":" if name == "hindsight" else "-", "lw": 1.1 if name in ("equal", "best_single") else 1.7,
            "color": "k" if name == "hindsight" else None}


def plot_regime_timeline(dates: pd.DatetimeIndex, index_returns: np.ndarray, states: dict[str, np.ndarray], n: int,
                         title: str, path: Path, markers: list[pd.Timestamp] = ()) -> None:
    """One panel per detector: the index (log scale) coloured by the detector's state."""
    x = matplotlib.dates.date2num(dates)
    y = np.log(np.cumprod(1 + index_returns))
    segments = np.stack([np.column_stack([x, y])[:-1], np.column_stack([x, y])[1:]], axis=1)
    fig, axes = plt.subplots(len(states), 1, figsize=(14, 1.9 * len(states) + 0.8), sharex=True, squeeze=False)
    for ax, (name, s) in zip(axes[:, 0], states.items()):
        _shade_states(ax, dates, s)
        line = LineCollection(segments, cmap=ListedColormap(STATE_COLORS[:n]), norm=plt.Normalize(-0.5, n - 0.5), lw=1.6)
        line.set_array(s[:-1])
        ax.add_collection(line)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y.min() - 0.05, y.max() + 0.05)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
        for m in markers:
            ax.axvline(m, color="k", lw=0.6)
        ax.xaxis_date()
    _state_legend(axes[0, 0], n)
    axes[0, 0].set_title(title)
    fig.tight_layout()
    _save(fig, path)


def plot_forward(fwd: pd.DataFrame, states: dict[str, np.ndarray], groups: list[tuple[np.ndarray, float]], n: int,
                 days: int, title: str, path: Path) -> None:
    """Rows: next-``days`` volatility and correlation of each asset with the index; columns: detectors;
    boxes: states, one per (rows, alpha) group (e.g. train light, validation dark)."""
    cols = ["fwd_vol"] + [c for c in fwd.columns if c.startswith("fwd_corr_")]
    fig, axes = plt.subplots(len(cols), len(states), figsize=(2 * len(states) + 1, 2.4 * len(cols)),
                             sharey="row", squeeze=False)
    width = len(groups) + 1
    for j, (name, s) in enumerate(states.items()):
        for i, col in enumerate(cols):
            ax = axes[i, j]
            v = fwd[col].to_numpy()
            for g, (rows, alpha) in enumerate(groups):
                data = [v[rows][(s[rows] == k) & ~np.isnan(v[rows])] for k in range(n)]
                bp = ax.boxplot([d if len(d) else [np.nan] for d in data], positions=np.arange(n) * width + g,
                                widths=0.8, showfliers=False, patch_artist=True)
                for patch, c in zip(bp["boxes"], STATE_COLORS):
                    patch.set(facecolor=c, alpha=alpha)
            ax.set_xticks(np.arange(n) * width + (len(groups) - 1) / 2, [f"s{k}" for k in range(n)], fontsize=8)
            if col != "fwd_vol":
                ax.axhline(0, color="k", lw=0.5)
            if i == 0:
                ax.set_title(name, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"next {days}d " + ("volatility" if col == "fwd_vol" else
                              f"corr {col.removeprefix('fwd_corr_')}/index"), fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def plot_scorecard(scores: dict[str, pd.DataFrame], title: str, path: Path) -> None:
    """scores: label -> DataFrame [detector, metric]; one bar per label, the best mean highlighted."""
    order = list(next(iter(scores.values())).index)
    fig, axes = plt.subplots(1, len(SCORE_PANELS), figsize=(4 * len(SCORE_PANELS), 0.45 * len(order) + 2), sharey=True)
    height = 0.8 / len(scores)
    for ax, (col, panel_title) in zip(axes, SCORE_PANELS):
        for g, (label, df) in enumerate(scores.items()):
            ax.barh(np.arange(len(order)) + g * height, df.loc[order, col].astype(float), height=height,
                    color=SPLIT_COLORS[g % len(SPLIT_COLORS)], label=label)
        ax.set_yticks(np.arange(len(order)) + 0.4 - height / 2, order)
        ax.set_title(panel_title, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    _save(fig, path)


SEPARATION_YEAR_PANELS = [("eta2_fwd_vol", "future volatility explained (η²)", "Greens", 0.0, 0.7),
                          ("eta2_fwd_corr", "future correlations explained (η²)", "Blues", 0.0, 0.4),
                          ("transfer_error", "correlation error vs fit period (lower = better)", "Reds", 0.0, 0.4)]


def plot_year_heatmaps(per_year: pd.DataFrame, path: Path, key: str = "detector",
                       panels: list[tuple] = SEPARATION_YEAR_PANELS) -> None:
    """One heatmap per (column, title, colormap, low, high) panel: rows ``key``, columns years."""
    order = per_year[key].unique()
    fig, axes = plt.subplots(1, len(panels), figsize=(6.3 * len(panels), 0.5 * len(order) + 2), sharey=True,
                             squeeze=False)
    for ax, (col, title, cmap, lo, hi) in zip(axes[0], panels):
        piv = per_year.pivot(index=key, columns="year", values=col).loc[order].to_numpy(dtype=float)
        ax.imshow(piv, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        for (i, j), v in np.ndenumerate(piv):
            ax.text(j, i, "" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(piv.shape[1]), sorted(per_year.year.unique()))
        ax.set_yticks(range(len(order)), order)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Walk-forward: each column is one year, judged by models fit on the years before it")
    fig.tight_layout()
    _save(fig, path)


def plot_state_correlations(ctx: Context, states: dict[str, np.ndarray], groups: list[tuple[np.ndarray, str]],
                            n: int, path: Path) -> None:
    """Per detector, next-day correlation of each asset with the index per state, one row per group."""
    fig, axes = plt.subplots(len(groups), len(states), figsize=(2.1 * len(states) + 1, 3.2 * len(groups)),
                             sharey=True, squeeze=False)
    for j, (name, s) in enumerate(states.items()):
        for i, (rows, label) in enumerate(groups):
            c = state_correlations(ctx, rows, s, n).to_numpy(dtype=float)
            ax = axes[i, j]
            im = ax.imshow(c, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
            for (a, k), v in np.ndenumerate(c):
                ax.text(k, a, "" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(n), [f"s{k}" for k in range(n)])
            ax.set_yticks(range(len(ctx.tradables) - 1), ctx.tradables[:-1])
            ax.set_title(f"{name}\n{label}" if i == 0 else label, fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.7, label="next-day correlation with the index")
    fig.suptitle("Per-state correlations: experts are fit on the top row; good = rows look alike", fontsize=10)
    _save(fig, path)


def plot_paths(ctx: Context, nets: dict[str, np.ndarray], rows: np.ndarray, title: str, path: Path,
               split_line: bool = True) -> None:
    """Wealth after costs (log scale, rebased) and drawdown of each router over ``rows``."""
    dates = ctx.dates[rows]
    stress = ctx.regime_probs[rows].argmax(axis=1)
    index_wealth = np.cumprod(1 + ctx.index_returns[rows])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for ax in (ax1, ax2):
        _shade_states(ax, dates, stress, alpha=0.1)
    ax1.plot(dates, index_wealth, color="#9e9e9e", lw=1, label="index (signal only)")
    ax2.fill_between(dates, index_wealth / np.maximum.accumulate(index_wealth) - 1, 0, color="#e0e0e0")
    for name, net in nets.items():
        wealth = np.cumprod(1 + net[rows])
        ax1.plot(dates, wealth, label=name, **_style(name))
        ax2.plot(dates, wealth / np.maximum.accumulate(wealth) - 1, **_style(name))
    if split_line and "val" in ctx.splits and dates[0] < ctx.dates[ctx.splits["val"][0]]:
        for ax in (ax1, ax2):
            ax.axvline(ctx.dates[ctx.splits["val"][0]], color="k", lw=1)
    ax1.set_yscale("log")
    ax1.set_ylabel("wealth after costs (log)")
    ax1.legend(ncol=4, fontsize=8, loc="upper left")
    ax1.set_title(f"{title} (background: shared HMM state)")
    ax2.set_ylabel("drawdown")
    fig.tight_layout()
    _save(fig, path)


def plot_routing(ctx: Context, routes: dict[str, np.ndarray], title: str, path: Path,
                 labels: list[str] | None = None) -> None:
    """Weights over time (experts by default, or e.g. assets with ``labels``), one stacked-area panel per router."""
    labels = ctx.expert_names if labels is None else labels
    fig, axes = plt.subplots(len(routes), 1, figsize=(14, 1.5 * len(routes) + 1), sharex=True, squeeze=False)
    colors = plt.cm.tab10(np.arange(len(labels)))
    for ax, (name, route) in zip(axes[:, 0], routes.items()):
        ax.stackplot(ctx.dates, route.T, colors=colors, labels=labels, lw=0)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
        if "val" in ctx.splits:
            ax.axvline(ctx.dates[ctx.splits["val"][0]], color="k", lw=1)
    axes[0, 0].legend(ncol=len(labels), fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, path)


def plot_expert_paths(ctx: Context, rows: np.ndarray, title: str, path: Path) -> None:
    """Wealth of each expert alone (no routing, no costs)."""
    e = expert_returns(ctx.allocations[rows], ctx.next_returns[rows])
    fig, ax = plt.subplots(figsize=(14, 4))
    _shade_states(ax, ctx.dates[rows], ctx.regime_probs[rows].argmax(axis=1), alpha=0.1)
    for k, name in enumerate(ctx.expert_names):
        ax.plot(ctx.dates[rows], np.cumprod(1 + e[:, k]), label=name)
    ax.set_yscale("log")
    ax.set_ylabel("wealth (log)")
    ax.set_title(title)
    ax.legend(ncol=ctx.n_experts, fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, path)


def plot_expert_portfolios(mixes: dict[str, pd.DataFrame], title: str, path: Path) -> None:
    """Average portfolio of every expert, one panel per router: do the experts specialise?"""
    fig, axes = plt.subplots(1, len(mixes), figsize=(3.2 * len(mixes), 3.6), sharey=True, squeeze=False)
    for ax, (name, mix) in zip(axes[0], mixes.items()):
        left = np.zeros(len(mix))
        for j, asset in enumerate(mix.columns):
            ax.barh(mix.index, mix[asset], left=left, color=plt.cm.tab10(j), label=asset)
            left += mix[asset].to_numpy()
        ax.set_xlim(0, 1)
        ax.set_title(name, fontsize=10)
        ax.invert_yaxis()
    axes[0, 0].legend(ncol=len(mixes[next(iter(mixes))].columns), fontsize=8, loc="lower left",
                      bbox_to_anchor=(0, 1.08), frameon=False)
    fig.suptitle(title, y=1.08)
    fig.tight_layout()
    _save(fig, path)
