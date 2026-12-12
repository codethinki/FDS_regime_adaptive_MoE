"""Signals for routers and detectors. Row t uses prices up to and including day t only."""

import numpy as np
import pandas as pd


def ewm_downside(r: pd.Series, halflife: float) -> pd.Series:
    return np.sqrt((r.clip(upper=0) ** 2).ewm(halflife=halflife).mean())


def ewm_sortino(r: pd.Series, halflife: float) -> pd.Series:
    return r.ewm(halflife=halflife).mean() / ewm_downside(r, halflife)


JUMP_FEATURES = ["dd_10", "sortino_20", "sortino_60"]  # statistical jump model (Shu, Yu & Mulvey 2024)


def jump_features(excess: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "dd_10": ewm_downside(excess, 10),
        "sortino_20": ewm_sortino(excess, 20),
        "sortino_60": ewm_sortino(excess, 60),
    })


def turbulence(r: pd.DataFrame, window: int = 252, smooth: int = 21) -> pd.Series:
    """Financial turbulence (Kritzman & Li 2010): Mahalanobis distance of day t's cross-asset
    returns from the mean and covariance of the previous ``window`` days, averaged over ``smooth`` days."""
    x = r.to_numpy()
    d = np.full(len(x), np.nan)
    for t in range(window, len(x)):
        hist = x[t - window : t]
        if np.isnan(hist).any() or np.isnan(x[t]).any():
            continue
        diff = x[t] - hist.mean(axis=0)
        d[t] = diff @ np.linalg.pinv(np.cov(hist.T)) @ diff / x.shape[1]
    return pd.Series(np.log(d), index=r.index).rolling(smooth).mean()


def average_correlation(r: pd.DataFrame, window: int) -> pd.Series:
    """Mean pairwise rolling correlation across the columns."""
    cols = list(r.columns)
    pairs = [r[a].rolling(window).corr(r[b]) for i, a in enumerate(cols) for b in cols[i + 1 :]]
    return pd.concat(pairs, axis=1).mean(axis=1)


def build_signals(px: pd.DataFrame, index: str, cash: str, assets: list[str], signal_tickers: list[str]) -> pd.DataFrame:
    """Volatility, momentum, drawdown and jump features of the index; per asset its rolling
    correlation with the index, its time-series momentum (Moskowitz, Ooi & Pedersen 2012) and its
    downside deviation / Sortino ratio (jump-model features per asset); cross-asset turbulence and
    average correlation; and the level of each extra signal series (e.g. VIX)."""
    r = px.pct_change()
    idx = r[index]
    log_idx = np.log1p(idx)
    s = {}
    for w in (5, 21, 63):
        s[f"log_vol_{w}"] = np.log(idx.rolling(w).std())
    for w in (21, 63, 126, 252):
        s[f"mom_{w}"] = log_idx.rolling(w).sum()
    s["drawdown_252"] = px[index] / px[index].rolling(252).max() - 1
    out = pd.DataFrame(s).join(jump_features(idx - r[cash]))
    for a in assets:
        excess = r[a] - r[cash]
        out[f"corr_63_{a}"] = idx.rolling(63).corr(r[a])
        out[f"mom_63_{a}"] = np.log1p(r[a]).rolling(63).sum()
        out[f"dd_10_{a}"] = ewm_downside(excess, 10)
        out[f"sortino_20_{a}"] = ewm_sortino(excess, 20)
    out["turbulence"] = turbulence(r[[index, *assets]])
    out["avg_corr_63"] = average_correlation(r[[index, *assets]], 63)
    for t in signal_tickers:
        out[f"log_{t}"] = np.log(px[t])
    return out


def history_features(px: pd.DataFrame, index: str, rates: str, vol_index: str, duration: float = 8.0) -> pd.DataFrame:
    """Index-level features with decades of history: index volatility, stock-bond correlation (bond
    return approximated as -duration * change of the 10y yield, quoted in percent), and the VIX level."""
    idx = px[index].pct_change()
    bond = -px[rates].diff() / 100 * duration
    return pd.DataFrame({
        "log_vol_63": np.log(idx.rolling(63).std()),
        "stock_bond_corr_63": idx.rolling(63).corr(bond),
        "log_vix": np.log(px[vol_index]),
    })
