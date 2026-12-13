"""Mean-variance weights, and the stand-in experts: one fixed portfolio per regime.

Regime k's portfolio is the long-only mean-variance optimum under single-index parameters
estimated on the training days of regime k: betas to the index, index mean and variance,
residual covariance. Expected returns come from beta only (no alpha, which is mostly noise).
"""

import numpy as np
from scipy.optimize import minimize


def mean_variance_weights(mu: np.ndarray, cov: np.ndarray, risk_aversion: float, max_weight: float = 1.0) -> np.ndarray:
    """argmax_w mu.w - risk_aversion * w'Cw, 0 <= w <= max_weight, sum(w) = 1."""
    n = len(mu)

    def loss(w):
        return 1e4 * (risk_aversion * w @ cov @ w - w @ mu)

    def grad(w):
        return 1e4 * (2 * risk_aversion * cov @ w - mu)

    best = None
    for w0 in [np.full(n, 1 / n), *np.eye(n)]:
        res = minimize(loss, w0, jac=grad, method="SLSQP", bounds=[(0, max_weight)] * n,
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, options={"maxiter": 500, "ftol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    w = np.clip(best.x, 0, max_weight)
    return w / w.sum()


def regime_portfolios(
    risky: np.ndarray, cash: np.ndarray, index: np.ndarray, labels: np.ndarray, n_regimes: int, risk_aversion: float
) -> np.ndarray:
    """Training data only. risky [T, N], cash [T], index [T], labels [T] -> weights [n_regimes, N + 1] (cash last)."""
    rf = cash.mean()
    out = []
    for k in range(n_regimes):
        m = labels == k
        r, x = risky[m], index[m]
        beta = np.array([np.cov(r[:, i], x)[0, 1] for i in range(r.shape[1])]) / x.var(ddof=1)
        resid = r - np.outer(x, beta)
        mu = np.append(rf + beta * (x.mean() - rf), rf)
        cov = np.zeros((len(mu), len(mu)))
        cov[:-1, :-1] = x.var(ddof=1) * np.outer(beta, beta) + np.atleast_2d(np.cov(resid.T))
        out.append(mean_variance_weights(mu, cov, risk_aversion))
    return np.array(out)
