"""Routers over frozen experts. Contract: fit(ctx, train positions), then route(ctx) -> [T, K]
weights over experts (rows sum to 1); row t may only use information up to day t.

Every detector also is a router of the same name: its state probabilities [T, S] times a mapping
M [S, K] learned on the training period, where row s is the mean-variance optimal mix of the
experts on the training days of state s.
"""

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn

from regime_moe.config import RoutingConfig
from regime_moe.routing.backtest import backtest, expert_returns
from regime_moe.routing.context import Context
from regime_moe.routing.detectors import DETECTORS, Detector, build_detector
from regime_moe.routing.experts import mean_variance_weights


class Router(ABC):
    tradable = True  # False: uses hindsight, reported only as a reference

    def fit(self, ctx: Context, train: np.ndarray) -> None:
        """Training rows only."""

    @abstractmethod
    def route(self, ctx: Context) -> np.ndarray: ...


def train_utility(route: np.ndarray, ctx: Context, rows: np.ndarray) -> float:
    net = backtest(route[rows], ctx.allocations[rows], ctx.next_returns[rows], ctx.cost)["net"].to_numpy()
    return net.mean() - ctx.risk_aversion * net.var()


def regime_mapping(ctx: Context, train: np.ndarray, labels: np.ndarray, n_states: int) -> np.ndarray:
    """M [S, K]: per state, the mean-variance optimal mix of the experts on that state's training days."""
    e = expert_returns(ctx.allocations, ctx.next_returns)[train]
    return np.array([
        mean_variance_weights(e[labels == s].mean(axis=0), np.cov(e[labels == s].T), ctx.risk_aversion)
        for s in range(n_states)
    ])


class Equal(Router):
    def route(self, ctx):
        return np.full((len(ctx.dates), ctx.n_experts), 1 / ctx.n_experts)


class BestSingle(Router):
    """Always the one expert with the best training utility."""

    def fit(self, ctx, train):
        k = ctx.n_experts
        self.k = max(range(k), key=lambda j: train_utility(np.tile(np.eye(k)[j], (len(ctx.dates), 1)), ctx, train))

    def route(self, ctx):
        return np.tile(np.eye(ctx.n_experts)[self.k], (len(ctx.dates), 1))


class RegimeRouter(Router):
    """A regime detector followed by the learned mapping M from states to experts."""

    def __init__(self, detector: Detector):
        self.detector = detector
        self.tradable = detector.tradable

    def fit(self, ctx, train):
        self.detector.fit(ctx, train)
        labels = self.detector.train_labels(ctx, train)
        self.m = regime_mapping(ctx, train, labels, self.detector.n_states)

    def route(self, ctx):
        return self.detector.probs(ctx) @ self.m


class Policy(Router):
    """Learned gate softmax(f(x_t)) over the frozen experts, trained on the training period to
    maximise mean - risk_aversion * variance of the portfolio return after transaction costs,
    optionally minus drawdown_penalty * Ulcer index (RMS drawdown of the wealth path).

    inputs: "none" (constant mix, no timing), "signals" (market signals), or "signals_hmm"
    (signals plus the HMM's filtered regime probabilities)."""

    INPUTS = ("none", "signals", "signals_hmm")

    def __init__(self, inputs: str, cfg: RoutingConfig, drawdown_penalty: float = 0.0):
        if inputs not in self.INPUTS:
            raise ValueError(f"inputs must be one of {self.INPUTS}")
        self.inputs, self.cfg, self.drawdown_penalty = inputs, cfg.policy, drawdown_penalty

    def _inputs(self, ctx) -> torch.Tensor:
        x = ctx.signals_z
        if self.inputs == "none":
            x = np.zeros((len(ctx.dates), 1), dtype=np.float32)
        elif self.inputs == "signals_hmm":
            x = np.hstack([x, ctx.regime_probs[:, 1:].astype(np.float32)])
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))

    def _gate(self, n_in: int, k: int) -> nn.Module:
        h = self.cfg.hidden
        return nn.Linear(n_in, k) if h == 0 else nn.Sequential(nn.Linear(n_in, h), nn.Tanh(), nn.Linear(h, k))

    def fit(self, ctx, train):
        if np.any(np.diff(train) != 1):
            raise ValueError("policy router needs a contiguous training period (turnover is sequential)")
        x = self._inputs(ctx)[train]
        alloc = torch.from_numpy(ctx.allocations[train].astype(np.float32))
        nxt = torch.from_numpy(ctx.next_returns[train].astype(np.float32))
        self.gates = []
        for seed in self.cfg.seeds:
            torch.manual_seed(seed)
            gate = self._gate(x.shape[1], ctx.n_experts)
            opt = torch.optim.Adam(gate.parameters(), lr=self.cfg.learning_rate)
            for _ in range(self.cfg.epochs):
                w = (torch.softmax(gate(x), dim=1).unsqueeze(-1) * alloc).sum(dim=1)
                turnover = torch.cat([w.new_zeros(1), (w[1:] - w[:-1]).abs().sum(dim=1)])
                net = (w * nxt).sum(dim=1) - ctx.cost * turnover
                loss = -(net.mean() - ctx.risk_aversion * net.var(unbiased=False)) * 252
                if self.drawdown_penalty > 0:
                    log_wealth = torch.cumsum(torch.log1p(net), dim=0)
                    drawdown = log_wealth - torch.cummax(log_wealth, dim=0).values
                    loss = loss + self.drawdown_penalty * torch.sqrt((drawdown**2).mean())
                l2 = sum((p**2).sum() for n, p in gate.named_parameters() if "weight" in n)
                loss = loss + self.cfg.l2 * l2
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.gates.append(gate)

    @torch.no_grad()
    def route(self, ctx):
        x = self._inputs(ctx)
        return torch.stack([torch.softmax(g(x), dim=1) for g in self.gates]).mean(dim=0).numpy().astype(np.float64)


ROUTERS = {
    "equal": lambda cfg: Equal(),
    "best_single": lambda cfg: BestSingle(),
    "static_mix": lambda cfg: Policy(inputs="none", cfg=cfg),
    **{name: (lambda cfg, name=name: RegimeRouter(build_detector(name, cfg))) for name in DETECTORS},
    "policy": lambda cfg: Policy(inputs="signals", cfg=cfg),
    "policy_hmm": lambda cfg: Policy(inputs="signals_hmm", cfg=cfg),
    "policy_dd": lambda cfg: Policy(inputs="signals", cfg=cfg, drawdown_penalty=cfg.policy.drawdown_penalty),
}


def build_router(name: str, cfg: RoutingConfig) -> Router:
    if name not in ROUTERS:
        raise ValueError(f"unknown router '{name}', choose from {sorted(ROUTERS)}")
    return ROUTERS[name](cfg)
