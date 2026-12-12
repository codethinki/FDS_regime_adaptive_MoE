"""Gaussian HMM on daily index returns, fit with random restarts; states sorted by volatility
(state 0 = calmest)."""

import logging

import numpy as np
from hmmlearn.hmm import GaussianHMM

from regime_moe.config import RegimeHMMConfig
from regime_moe.routers.hmm import filtered_probabilities

SCALE = 100.0  # returns in percent; hmmlearn's default variance prior is too large for raw daily returns


class RegimeHMM:
    def __init__(self, n_states: int, cfg: RegimeHMMConfig):
        self.n_states, self.cfg = n_states, cfg
        self.hmm: GaussianHMM | None = None
        self.order: np.ndarray | None = None  # order[j] = raw HMM state shown as state j

    def fit(self, r_train: np.ndarray) -> "RegimeHMM":
        logging.getLogger("hmmlearn").setLevel(logging.ERROR)
        x = r_train[:, None] * SCALE
        fits = [
            GaussianHMM(self.n_states, covariance_type="full", n_iter=self.cfg.n_iter, random_state=self.cfg.seed + i).fit(x)
            for i in range(self.cfg.n_init)
        ]
        self.hmm = max(fits, key=lambda h: h.score(x))
        self.order = np.argsort(self.hmm.covars_[:, 0, 0])
        return self

    def filtered(self, r: np.ndarray) -> np.ndarray:
        """Causal P(state_t | r_1..r_t), [T, n_states]."""
        return filtered_probabilities(self.hmm, r[:, None] * SCALE)[:, self.order]

    def viterbi(self, r: np.ndarray) -> np.ndarray:
        """Most likely state path given the whole sequence (hindsight; labels and analysis only)."""
        rank = np.argsort(self.order)
        return rank[self.hmm.predict(r[:, None] * SCALE)]
