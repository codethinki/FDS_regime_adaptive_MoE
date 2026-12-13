"""Big MoE (Willi et al. 2024, Fig. 1e) on real data: K policy networks, each mapping the market
signals of day t (bigmoe.inputs) to long-only portfolio weights, mixed by a router and trained
jointly through it after transaction costs (bigmoe.objective: mean - risk_aversion * variance, or
Sharpe). Weights are set every bigmoe.rebalance_days and held in between.

The routers differ only in where the mixing weights come from:
  single      one network, no MoE (the architecture's baseline)
  uniform     1/K for every expert
  learned     softmax gate on the same signals, trained with the experts (implicit regimes)
  <detector>  a regime detector's online state probabilities, state k -> expert k (explicit regimes).
              Hard detectors (hmm_hard, jump_features, ...) send each day to one expert, so expert k
              only learns from the days of state k.
"""

from dataclasses import dataclass
from fnmatch import fnmatch

import numpy as np
import torch
from torch import nn

from regime_moe.config import BigMoEConfig, RoutingConfig
from regime_moe.models.experts import MLPExpert
from regime_moe.models.moe import BigMoE
from regime_moe.routing.backtest import portfolio_weights
from regime_moe.routing.context import Context
from regime_moe.routing.detectors import build_detector
from regime_moe.routing.routers import net_returns, sharpe_loss, utility_loss, weight_norm


@dataclass
class MoERun:
    allocations: np.ndarray  # [T, K, N] every expert's portfolio
    route: np.ndarray  # [T, K] router weights

    @property
    def weights(self) -> np.ndarray:
        return portfolio_weights(self.route, self.allocations)


def fixed_route(name: str, ctx: Context, train: np.ndarray, cfg: RoutingConfig) -> np.ndarray | None:
    """[T, K] routing weights of a non-trainable router; None for the learned gate."""
    t, k = len(ctx.dates), cfg.n_regimes
    if name == "learned":
        return None
    if name == "single":
        return np.ones((t, 1))
    if name == "uniform":
        return np.full((t, k), 1 / k)
    detector = build_detector(name, cfg)
    detector.fit(ctx, train)
    return detector.probs(ctx)


def input_columns(ctx: Context, patterns: list[str]) -> np.ndarray:
    """Positions of the signals matching any glob pattern (all signals if there are none)."""
    cols = [j for j, c in enumerate(ctx.signals.columns) if not patterns or any(fnmatch(c, p) for p in patterns)]
    if not cols:
        raise ValueError(f"no signal matches {patterns}")
    return np.array(cols)


def held(rows: np.ndarray, every: int) -> np.ndarray:
    """The rebalancing day each row trades on: weights are set every ``every`` rows and then held."""
    return rows // every * every


def train_moe(ctx: Context, train: np.ndarray, route: np.ndarray | None, n_experts: int, cfg: BigMoEConfig,
              seed: int) -> MoERun:
    """Experts (and the gate if route is None) fit on the contiguous training rows only."""
    if np.any(np.diff(train) != 1):
        raise ValueError("the Big MoE needs a contiguous training period (turnover is sequential)")
    if cfg.objective not in OBJECTIVES:
        raise ValueError(f"unknown bigmoe.objective '{cfg.objective}', choose from {sorted(OBJECTIVES)}")
    torch.manual_seed(seed)
    x = torch.from_numpy(np.ascontiguousarray(ctx.signals_z[:, input_columns(ctx, cfg.inputs)]))
    n_features, n_assets = x.shape[1], len(ctx.tradables)
    k = n_experts if route is None else route.shape[1]
    experts = [MLPExpert(n_features, n_assets, cfg.hidden) for _ in range(k)]
    if cfg.anchor_equal:  # start at 1/N; the penalty on the output layer pulls back towards it
        for expert in experts:
            nn.init.zeros_(expert.network[-1].weight)
            nn.init.zeros_(expert.network[-1].bias)
    moe = BigMoE(experts)
    gate = MLPExpert(n_features, k, cfg.gate_hidden) if route is None else None
    fixed = None if route is None else torch.from_numpy(route.astype(np.float32))

    def routing(rows):
        return gate(x[rows]) if gate is not None else fixed[rows]

    modules = [moe] + ([gate] if gate is not None else [])
    opt = torch.optim.Adam([p for m in modules for p in m.parameters()], lr=cfg.learning_rate)

    def penalty():
        # experts averaged: each gets about 1/K of the gradient, so every router carries the penalty of one network
        experts_mean = sum(weight_norm(e, biases=cfg.anchor_equal) for e in moe.experts) / k
        return experts_mean + (weight_norm(gate) if gate is not None else 0.0)

    nxt = torch.from_numpy(ctx.next_returns[train].astype(np.float32))
    trade = held(train, cfg.rebalance_days)
    objective = OBJECTIVES[cfg.objective]
    for _ in range(cfg.epochs):
        net = net_returns(moe(x[trade], routing(trade)), nxt, ctx.cost)
        loss = objective(net, nxt[:, -1], ctx.risk_aversion)
        loss = loss + cfg.l2 * penalty()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        trade = held(np.arange(len(ctx.dates)), cfg.rebalance_days)
        return MoERun(moe.expert_outputs(x[trade]).numpy().astype(np.float64),
                      routing(trade).numpy().astype(np.float64))


OBJECTIVES = {
    "utility": lambda net, cash, risk_aversion: utility_loss(net, risk_aversion),
    "sharpe": lambda net, cash, risk_aversion: sharpe_loss(net - cash),
}
