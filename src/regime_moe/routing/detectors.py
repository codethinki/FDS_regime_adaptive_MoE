"""Regime detectors: fit(ctx, train positions), then probs(ctx) -> [T, S] state probabilities,
row t using information up to day t only. States are ordered by the index's volatility on their
training days (state 0 = calmest), so state k means the same for every detector.

Name suffixes: "_sticky" adds hysteresis; "@<penalty>" overrides the jump penalty.
"""

import dataclasses
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from jumpmodels.jump import JumpModel
from jumpmodels.preprocess import DataClipperStd, StandardScalerPD
from sklearn.linear_model import LogisticRegression

from regime_moe.config import RoutingConfig
from regime_moe.routing.context import Context
from regime_moe.routing.signals import JUMP_FEATURES


def one_hot(labels: np.ndarray, k: int) -> np.ndarray:
    return np.eye(k)[labels]


def sticky_states(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Keep the current state until another state's probability exceeds ``threshold``."""
    states = np.empty(len(probs), dtype=int)
    current = int(probs[0].argmax())
    for t, p in enumerate(probs):
        best = int(p.argmax())
        if best != current and p[best] > threshold:
            current = best
        states[t] = current
    return states


class Detector(ABC):
    tradable = True  # False: uses hindsight, reference only

    def __init__(self, n_states: int):
        self.n_states = n_states

    def fit(self, ctx: Context, train: np.ndarray) -> None:
        """Training rows only."""

    @abstractmethod
    def probs(self, ctx: Context) -> np.ndarray: ...

    def train_labels(self, ctx: Context, train: np.ndarray) -> np.ndarray:
        """Labels of the training rows in this detector's state order (default: the shared HMM's)."""
        return ctx.train_labels


class SharedHMM(Detector):
    """The context's HMM on daily index returns: causal filter, or its Viterbi path in hindsight."""

    def __init__(self, n_states: int, mode: str):
        super().__init__(n_states)
        self.mode = mode
        self.tradable = mode != "hindsight"

    def probs(self, ctx):
        if self.mode == "hindsight":
            return one_hot(ctx.regime.viterbi(ctx.index_returns), self.n_states)
        p = ctx.regime_probs
        return one_hot(p.argmax(axis=1), self.n_states) if self.mode == "hard" else p


class JumpRegime(Detector):
    """Statistical jump model (Shu, Yu & Mulvey 2024) on clipped, standardised features.

    inputs: "index" = DD_10 / Sortino_20 / Sortino_60 of the index; "features" = those plus
    feature_regime.features; "all" = "features" plus DD_10 / Sortino_20 of every asset, turbulence
    and average correlation; "history" = index-level features since routing.history.start.
    Discrete models give online labels, continuous ones online probabilities.
    """

    INPUTS = ("index", "features", "all", "history")

    def __init__(self, n_states: int, cfg: RoutingConfig, inputs: str, continuous: bool = False):
        if inputs not in self.INPUTS:
            raise ValueError(f"inputs must be one of {self.INPUTS}")
        super().__init__(n_states)
        self.cfg, self.inputs, self.continuous = cfg, inputs, continuous

    def _features(self, ctx) -> tuple[pd.DataFrame, pd.Series]:
        """Model inputs and the index returns on the same dates."""
        if self.inputs == "history":
            if ctx.history is None:
                raise ValueError("jump_history needs long-history prices")
            return ctx.history, ctx.history_index_returns
        cols = list(JUMP_FEATURES)
        if self.inputs == "all":
            cols += [c for c in ctx.signals.columns if c.startswith(("dd_10_", "sortino_20_"))]
            cols += ["turbulence", "avg_corr_63"]
        if self.inputs != "index":
            cols += [f for f in self.cfg.feature_regime.features if f not in cols]
        return ctx.signals[cols], ctx.index_series

    def fit(self, ctx, train):
        x, index_r = self._features(ctx)
        rows = x.index <= ctx.dates[train[-1]]
        self.clipper, self.scaler = DataClipperStd(mul=3.0), StandardScalerPD()
        x_fit = self.scaler.fit_transform(self.clipper.fit_transform(x.loc[rows]))
        self.model = JumpModel(n_components=self.n_states, jump_penalty=self.cfg.jump.penalty,
                               cont=self.continuous, random_state=0)
        self.model.fit(x_fit, ret_ser=index_r.loc[rows], sort_by="cumret")
        raw = np.asarray(self.model.labels_).astype(int)
        vol = [index_r.loc[rows].to_numpy()[raw == s].std() if np.sum(raw == s) > 1 else np.inf
               for s in range(self.n_states)]
        self.order = np.argsort(vol)  # order[j] = raw state shown as state j
        self.labels = pd.Series(np.argsort(self.order)[raw], index=x_fit.index)

    def probs(self, ctx):
        x, _ = self._features(ctx)
        x = self.scaler.transform(self.clipper.transform(x))
        if self.continuous:
            p = np.asarray(self.model.predict_proba_online(x))
        else:
            p = one_hot(np.asarray(self.model.predict_online(x)).astype(int), self.n_states)
        return pd.DataFrame(p[:, self.order], index=x.index).reindex(ctx.dates, method="ffill").to_numpy()

    def train_labels(self, ctx, train):
        return self.labels.reindex(ctx.dates[train], method="ffill").bfill().to_numpy().astype(int)


class Nowcast(Detector):
    """Logistic regression from all causal signals to the shared HMM's hindsight label of the same day."""

    def __init__(self, n_states: int, c: float):
        super().__init__(n_states)
        self.c = c

    def fit(self, ctx, train):
        self.clf = LogisticRegression(C=self.c, max_iter=3000).fit(ctx.signals_z[train], ctx.train_labels)

    def probs(self, ctx):
        p = np.zeros((len(ctx.dates), self.n_states))
        p[:, self.clf.classes_] = self.clf.predict_proba(ctx.signals_z)
        return p


class Sticky(Detector):
    def __init__(self, inner: Detector, threshold: float):
        super().__init__(inner.n_states)
        self.inner, self.threshold, self.tradable = inner, threshold, inner.tradable

    def fit(self, ctx, train):
        self.inner.fit(ctx, train)

    def probs(self, ctx):
        return one_hot(sticky_states(self.inner.probs(ctx), self.threshold), self.n_states)

    def train_labels(self, ctx, train):
        return self.inner.train_labels(ctx, train)


BASE_DETECTORS = {
    "hmm": lambda cfg: SharedHMM(cfg.n_regimes, "soft"),
    "hmm_hard": lambda cfg: SharedHMM(cfg.n_regimes, "hard"),
    "hindsight": lambda cfg: SharedHMM(cfg.n_regimes, "hindsight"),
    "jump": lambda cfg: JumpRegime(cfg.n_regimes, cfg, "index"),
    "jump_soft": lambda cfg: JumpRegime(cfg.n_regimes, cfg, "index", continuous=True),
    "jump_features": lambda cfg: JumpRegime(cfg.n_regimes, cfg, "features"),
    "jump_all": lambda cfg: JumpRegime(cfg.n_regimes, cfg, "all"),
    "jump_history": lambda cfg: JumpRegime(cfg.n_regimes, cfg, "history"),
    "nowcast": lambda cfg: Nowcast(cfg.n_regimes, cfg.nowcast.c),
}
DETECTORS = [*BASE_DETECTORS, *(f"{n}_sticky" for n in BASE_DETECTORS if n not in ("hmm_hard", "hindsight"))]


def build_detector(name: str, cfg: RoutingConfig) -> Detector:
    if "@" in name:
        name, penalty = name.split("@")
        cfg = dataclasses.replace(cfg, jump=dataclasses.replace(cfg.jump, penalty=float(penalty)))
    if name not in DETECTORS:
        raise ValueError(f"unknown detector '{name}', choose from {DETECTORS}")
    if name.endswith("_sticky"):
        return Sticky(BASE_DETECTORS[name.removesuffix("_sticky")](cfg), cfg.sticky_threshold)
    return BASE_DETECTORS[name](cfg)
