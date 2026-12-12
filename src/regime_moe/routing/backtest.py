"""Portfolio returns after costs, metrics, and a block bootstrap for Sharpe differences."""

import numpy as np
import pandas as pd

PERIODS = 252


def portfolio_weights(route: np.ndarray, allocations: np.ndarray) -> np.ndarray:
    """route [T, K], allocations [T, K, N] -> weights [T, N]."""
    return np.einsum("tk,tkn->tn", route, allocations)


def expert_returns(allocations: np.ndarray, next_returns: np.ndarray) -> np.ndarray:
    """[T, K] next-day return of each expert alone (before costs)."""
    return np.einsum("tkn,tn->tk", allocations, next_returns)


def backtest(route: np.ndarray, allocations: np.ndarray, next_returns: np.ndarray, cost: float) -> pd.DataFrame:
    """Weights set at the close of t earn next_returns[t]. Cost is charged on |w_t - w_{t-1}|
    (no drift of the holdings between rebalances; the first day has no turnover)."""
    w = portfolio_weights(route, allocations)
    turnover = np.r_[0.0, np.abs(np.diff(w, axis=0)).sum(axis=1)]
    gross = (w * next_returns).sum(axis=1)
    return pd.DataFrame({"gross": gross, "turnover": turnover, "cost": cost * turnover, "net": gross - cost * turnover})


def metrics(bt: pd.DataFrame, cash_next: np.ndarray, risk_aversion: float) -> dict[str, float]:
    net = bt["net"].to_numpy()
    excess = net - cash_next
    equity = np.cumprod(1 + net)
    return {
        "sharpe": sharpe(excess),
        "ann_return": net.mean() * PERIODS,
        "ann_vol": net.std() * np.sqrt(PERIODS),
        "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1).min()),
        "utility": (net.mean() - risk_aversion * net.var()) * PERIODS,
        "turnover_per_year": bt["turnover"].mean() * PERIODS,
        "cost_per_year": bt["cost"].mean() * PERIODS,
    }


def sharpe(excess: np.ndarray) -> float:
    return excess.mean() / (excess.std() + 1e-12) * np.sqrt(PERIODS)


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, block: int, reps: int, seed: int) -> dict[str, float]:
    """Sharpe(a) - Sharpe(b) on paired daily excess returns; moving blocks keep autocorrelation."""
    rng = np.random.default_rng(seed)
    n = len(a)
    n_blocks = int(np.ceil(n / block))
    diffs = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        diffs[i] = sharpe(a[idx]) - sharpe(b[idx])
    return {
        "sharpe_diff": sharpe(a) - sharpe(b),
        "ci_05": float(np.quantile(diffs, 0.05)),
        "ci_95": float(np.quantile(diffs, 0.95)),
        "p_diff_gt_0": float((diffs > 0).mean()),
    }
