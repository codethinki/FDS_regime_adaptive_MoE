"""Regime-specialised experts from archive/experts_training, fit on the training period only.

A rule splits the days into bull, bear and high volatility: high volatility when the index's
vol_window-day volatility exceeds the vol_quantile of its previous quantile_window days, otherwise
bull or bear by the sign of the index's momentum_window-day return. Each regime gets one tree
ensemble that maps the market state of day t to the long-only mean-variance portfolio of the
trailing lookback days (capped at max_weight per tradable), fit on the training days of its regime.

Every expert predicts every day, so a router can mix them; sending each day to the expert of its
own rule regime is the hard routing the experts were designed for (the "native" router).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.multioutput import MultiOutputRegressor

from regime_moe.config import TrainedExpertsConfig
from regime_moe.routing.experts import mean_variance_weights

REGIMES = ("bull", "bear", "high_volatility")

MODELS = {
    "random_forest": lambda seed: RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=5, max_features=1.0, random_state=seed, n_jobs=-1),
    "extra_trees": lambda seed: ExtraTreesRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=5, max_features=1.0, random_state=seed, n_jobs=-1),
    "gradient_boosting": lambda seed: MultiOutputRegressor(GradientBoostingRegressor(
        n_estimators=120, learning_rate=0.04, max_depth=2, min_samples_leaf=5, random_state=seed)),
    "hist_gradient_boosting": lambda seed: MultiOutputRegressor(HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed)),
}


def rule_regimes(index_r: pd.Series, cfg: TrainedExpertsConfig) -> pd.Series:
    """Index into REGIMES per day, NaN until the rule has enough history."""
    vol = index_r.rolling(cfg.vol_window).std() * np.sqrt(252)
    threshold = vol.rolling(cfg.quantile_window, min_periods=252).quantile(cfg.vol_quantile).shift(1)
    momentum = np.exp(np.log1p(index_r).rolling(cfg.momentum_window).sum()) - 1
    labels = pd.Series(np.where(momentum > 0, 0.0, 1.0), index=index_r.index)
    labels[vol > threshold] = 2.0
    return labels.where(threshold.notna() & momentum.notna())


def market_state(px: pd.DataFrame, index: str, tradables: list[str], lookback: int) -> pd.DataFrame:
    """Index momentum, volatility and drawdown; per tradable rolling beta, correlation, volatility
    and mean return against the index."""
    r = px.pct_change()
    x = r[index]
    log_x = np.log1p(x)
    out = {
        "index_return_1d": x,
        "index_momentum_21": np.exp(log_x.rolling(21).sum()) - 1,
        "index_momentum_63": np.exp(log_x.rolling(63).sum()) - 1,
        "index_vol_21": x.rolling(21).std() * np.sqrt(252),
        "index_drawdown_126": px[index] / px[index].rolling(126, min_periods=1).max() - 1,
    }
    var = x.rolling(lookback).var()
    for t in tradables:
        a = r[t]
        out[f"{t}_beta"] = a.rolling(lookback).cov(x) / var
        out[f"{t}_corr"] = a.rolling(lookback).corr(x)
        out[f"{t}_vol"] = a.rolling(lookback).std() * np.sqrt(252)
        out[f"{t}_mean"] = a.rolling(lookback).mean() * 252
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)


def trailing_targets(returns: pd.DataFrame, dates: pd.DatetimeIndex, cfg: TrainedExpertsConfig) -> np.ndarray:
    """[len(dates), N] mean-variance portfolio of the lookback days up to and including each date."""
    end = returns.index.get_indexer(dates)
    if (end < cfg.lookback).any():
        raise ValueError("not enough history before the first target date")
    r = returns.to_numpy()
    return np.array([
        mean_variance_weights(w.mean(axis=0), np.cov(w.T), cfg.risk_aversion, cfg.max_weight)
        for w in (r[e - cfg.lookback + 1:e + 1] for e in end)
    ])


def cap_weights(raw: np.ndarray, cap: float) -> np.ndarray:
    """Rows clipped at 0, normalised to 1, with the excess over ``cap`` spread over the rest."""
    w = np.clip(np.nan_to_num(raw), 0, None)
    w = np.where(w.sum(axis=1, keepdims=True) > 1e-12, w, 1.0)
    w = w / w.sum(axis=1, keepdims=True)
    for _ in range(w.shape[1]):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = np.where(over, w - cap, 0).sum(axis=1, keepdims=True)
        room = np.where(over, 0, w)
        w = np.where(over, cap, w + excess * room / np.maximum(room.sum(axis=1, keepdims=True), 1e-12))
    return w


def build_trained_experts(px: pd.DataFrame, index: str, tradables: list[str], dates: pd.DatetimeIndex,
                          train: np.ndarray, cfg: TrainedExpertsConfig) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Allocations [T, K, N] of every expert on ``dates``, their names, and the rule regime per date.
    Targets and fits use the training positions only."""
    if cfg.model not in MODELS:
        raise ValueError(f"unknown trained_experts.model '{cfg.model}', choose from {sorted(MODELS)}")
    state = market_state(px, index, tradables, cfg.lookback).reindex(dates)
    regimes = rule_regimes(px[index].pct_change(), cfg).reindex(dates)
    if state.isna().any().any() or regimes.isna().any():
        raise ValueError("expert features need more history: move data.warmup_start earlier")
    regimes = regimes.to_numpy().astype(int)

    x = state.to_numpy()
    targets = trailing_targets(px[tradables].pct_change(), dates[train], cfg)
    allocations = np.empty((len(dates), len(REGIMES), len(tradables)))
    for k, name in enumerate(REGIMES):
        rows = regimes[train] == k
        if rows.sum() < cfg.min_rows:
            raise ValueError(f"only {rows.sum()} training days in regime '{name}'")
        model = MODELS[cfg.model](cfg.seed).fit(x[train][rows], targets[rows])
        allocations[:, k] = cap_weights(model.predict(x), cfg.max_weight)
    return allocations, list(REGIMES), regimes
