"""Figures of the intermediate presentation, drawn from the saved walk-forward returns (no retraining).

    uv run python src/run_experiment.py src/configs/experiments/bigmoe_walkforward_2007.toml
    uv run python presentations/intermediate/figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "bigmoe_walkforward_2007"
OUT = Path(__file__).parent / "figures"

# KIT colours (KIT corporate design; green and blue as in layout.typ)
LINES = {  # column: (label, colour, width)
    "learned": ("Learned gate", "#4664AA", 0.9),     # KIT blue
    "hmm": ("HMM, soft", "#009682", 0.9),            # KIT green
    "hmm_hard": ("HMM, hard", "#8CB63C", 0.9),       # KIT May green
    "single": ("One network", "#DF9B1B", 0.9),       # KIT orange
    "uniform": ("Uniform", "#A3107C", 0.9),          # KIT lilac
    "equal_weight": ("1/N", "black", 1.3),
    "index": ("S&P 500", "#A0A0A0", 0.9),
}


def sharpe(returns: pd.DataFrame, col: str) -> float:
    """Annualised Sharpe ratio of the excess over cash, as in walkforward_pooled.csv."""
    excess = returns[col] - returns["cash"]
    return excess.mean() / excess.std() * 252**0.5


def wealth_figure(returns: pd.DataFrame, path: Path) -> None:
    """Growth of 1 after costs for every router, 1/N and the market, out of sample, with a key of Sharpe ratios."""
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "svg.fonttype": "none"})
    fig, (ax, key) = plt.subplots(1, 2, figsize=(6.4, 1.8), gridspec_kw={"width_ratios": [4.2, 1.5], "wspace": 0.04})
    order = sorted(LINES, key=lambda c: -sharpe(returns, c))
    for col in order:
        label, color, lw = LINES[col]
        ax.plot(returns.index, (1 + returns[col]).cumprod(), color=color, lw=lw)
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0)

    # key: line sample, name left-aligned, Sharpe ratio right-aligned
    key.set_axis_off()
    key.set(xlim=(0, 1), ylim=(len(order) - 0.3, -1.5))
    key.text(1, -1.0, "Sharpe", ha="right", va="center", fontsize=7.5, weight="bold")
    for row, col in enumerate(order):
        label, color, lw = LINES[col]
        key.plot([0.02, 0.12], [row, row], color=color, lw=lw + 0.6, solid_capstyle="butt")
        key.text(0.16, row, label, va="center", fontsize=7.5)
        key.text(1, row, f"{sharpe(returns, col):.2f}", ha="right", va="center", fontsize=7.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    run = max(p for p in RUNS.iterdir() if (p / "walkforward_returns.csv").exists())
    returns = pd.read_csv(run / "walkforward_returns.csv", index_col="date", parse_dates=True).dropna()
    OUT.mkdir(exist_ok=True)
    wealth_figure(returns, OUT / "wealth.svg")
    print(f"figures from {run.relative_to(ROOT)} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
