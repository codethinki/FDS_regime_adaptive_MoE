"""Everything routers and detectors see, aligned on one date index.

Row t: signals and regime probabilities use data up to day t; the portfolio chosen at the
close of t earns next_returns[t] (the returns of day t + 1).
"""

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from regime_moe.config import Config
from regime_moe.data import split_positions
from regime_moe.data.real import load_prices
from regime_moe.routing.experts import regime_portfolios
from regime_moe.routing.regimes import RegimeHMM
from regime_moe.routing.signals import build_signals, history_features
from regime_moe.routing.trained_experts import build_trained_experts


@dataclass
class Context:
    dates: pd.DatetimeIndex
    tradables: list[str]  # assets + cash (cash last)
    signals: pd.DataFrame  # raw signals
    signals_z: np.ndarray  # clipped and standardised with training statistics
    history: pd.DataFrame | None  # index-level features from routing.history.start (own dates)
    history_index_returns: pd.Series | None
    index_returns: np.ndarray  # index return of day t
    returns: np.ndarray  # [T, N] tradable returns of day t
    next_returns: np.ndarray  # [T, N] tradable returns of day t + 1
    allocations: np.ndarray  # [T, K, N] expert portfolios decided at t
    expert_names: list[str]
    expert_regimes: np.ndarray | None  # trained experts: index of each day's rule regime / expert
    regime: RegimeHMM  # shared HMM on daily index returns, fit on the training rows
    regime_probs: np.ndarray  # [T, S] its causal filtered probabilities
    train_labels: np.ndarray  # its hindsight labels of the training rows
    splits: dict[str, np.ndarray]
    risk_aversion: float
    cost: float  # per unit of turnover

    @property
    def n_experts(self) -> int:
        return self.allocations.shape[1]

    @property
    def index_series(self) -> pd.Series:
        return pd.Series(self.index_returns, index=self.dates)


def load_study_prices(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prices for build_context, both cut at data.val_end (the test period stays locked)."""
    rc, d = cfg.routing, cfg.data
    px = load_prices(list(dict.fromkeys([rc.index, *d.assets, d.cash, *rc.signal_tickers])), d).dropna()
    long = dataclasses.replace(d, warmup_start=rc.history.start)
    px_history = load_prices([rc.index, rc.history.rates, rc.history.vol_index], long).dropna()
    return px, px_history


def load_context(cfg: Config) -> Context:
    px, px_history = load_study_prices(cfg)
    return build_context(px, cfg, px_history)


def build_context(px: pd.DataFrame, cfg: Config, px_history: pd.DataFrame | None = None) -> Context:
    rc, d = cfg.routing, cfg.data
    for prices in (px, px_history):
        if prices is not None and (prices.index >= pd.Timestamp(d.test_start)).any():
            raise ValueError("prices reach into the test period; load them with the default lockbox")
    tradables = [*d.assets, d.cash]
    signals = build_signals(px, rc.index, d.cash, d.assets, rc.signal_tickers)
    r = px.pct_change()
    next_r = r[tradables].shift(-1)

    valid = signals.notna().all(axis=1) & next_r.notna().all(axis=1) & (r.index >= pd.Timestamp(d.train_start))
    dates = r.index[valid]
    signals, next_r, r = signals.loc[dates], next_r.loc[dates], r.loc[dates]
    splits = split_positions(dates, cfg)
    tr = splits["train"]

    history = history_r = None
    if px_history is not None:
        history = history_features(px_history, rc.index, rc.history.rates, rc.history.vol_index).dropna()
        history_r = px_history[rc.index].pct_change().loc[history.index]

    mean, std = signals.iloc[tr].mean(), signals.iloc[tr].std()
    index_r = r[rc.index].to_numpy()
    regime = RegimeHMM(rc.n_regimes, rc.hmm).fit(index_r[tr])
    train_labels = regime.viterbi(index_r[tr])
    expert_regimes = None
    if rc.experts == "trained":
        allocations, names, expert_regimes = build_trained_experts(px, rc.index, tradables, dates, tr,
                                                                   rc.trained_experts)
    else:
        experts, names = _stand_in_experts(cfg, r, index_r, tr, train_labels)
        allocations = np.broadcast_to(experts, (len(dates), *experts.shape)).copy()
    return Context(
        dates=dates,
        tradables=tradables,
        signals=signals,
        signals_z=((signals - mean) / std).clip(-5, 5).to_numpy(np.float32),
        history=history,
        history_index_returns=history_r,
        index_returns=index_r,
        returns=r[tradables].to_numpy(),
        next_returns=next_r.to_numpy(),
        allocations=allocations,
        expert_names=names,
        expert_regimes=expert_regimes,
        regime=regime,
        regime_probs=regime.filtered(index_r),
        train_labels=train_labels,
        splits=splits,
        risk_aversion=rc.risk_aversion,
        cost=rc.cost_bps / 1e4,
    )


def _stand_in_experts(cfg: Config, r: pd.DataFrame, index_r: np.ndarray, tr: np.ndarray,
                      labels: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Fixed portfolios standing in for the trained experts: [K, N] weights and names."""
    rc, d = cfg.routing, cfg.data
    if rc.experts == "regime":
        w = regime_portfolios(r[d.assets].to_numpy()[tr], r[d.cash].to_numpy()[tr], index_r[tr], labels,
                              rc.n_regimes, rc.risk_aversion)
        return w, [f"regime_{k}" for k in range(rc.n_regimes)]
    if rc.experts == "sleeves":
        tradables = [*d.assets, d.cash]
        return np.eye(len(tradables)), [f"100% {t}" for t in tradables]
    raise ValueError(f"unknown routing.experts '{rc.experts}', choose 'trained', 'regime' or 'sleeves'")
