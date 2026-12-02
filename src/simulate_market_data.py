"""
Synthetic market-data generator for the regime-adaptive MoE project.

Place this file in: src/experts/simulate_market_data.py

Model
-----
For each asset i:

    r_i,t = alpha_i + beta_i * r_SPX,t + epsilon_i,t

We assume beta_i = 1 for every asset. Different target correlations with
SPX are obtained by changing the volatility of the idiosyncratic residual.

The SPX process has three Markov regimes:
    0 = bull
    1 = bear
    2 = high_volatility

This is a first, transparent simulation baseline. It is not intended to
claim that real asset returns are Gaussian or that correlations are truly
constant. Replace the illustrative target correlations and regime
parameters with estimates from your five selected assets.

Dependencies: numpy, pandas
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration: replace these five placeholder names and correlations
# with the five assets selected by your team / estimated from data.
# Correlations must be between 0 and 1 (exclusive).
# ---------------------------------------------------------------------

ASSET_TARGET_CORRELATIONS: dict[str, float] = {
    "Asset_1": 0.90,
    "Asset_2": 0.75,
    "Asset_3": 0.60,
    "Asset_4": 0.40,
    "Asset_5": 0.25,
}

SPX_BETA = 1.0

REGIME_NAMES = {
    0: "bull",
    1: "bear",
    2: "high_volatility",
}

# Rows are the current regime; columns are the next regime.
TRANSITION_MATRIX = np.array(
    [
        [0.96, 0.02, 0.02],
        [0.03, 0.94, 0.03],
        [0.05, 0.05, 0.90],
    ],
    dtype=float,
)

# Illustrative annualized-style daily parameters, expressed as daily returns.
# Means and volatilities are decimals, not percentages.
SPX_REGIME_PARAMETERS = {
    0: {"mean": 0.0006, "volatility": 0.008},  # bull
    1: {"mean": -0.0007, "volatility": 0.012}, # bear
    2: {"mean": 0.0000, "volatility": 0.020},  # high volatility
}


@dataclass
class SimulationConfig:
    n_periods: int = 5_000
    start_date: str = "2010-01-01"
    frequency: str = "B"  # business days
    seed: int = 42
    beta: float = SPX_BETA
    asset_correlations: Mapping[str, float] | None = None


def _validate_configuration(
    correlations: Mapping[str, float],
    transition_matrix: np.ndarray,
) -> None:
    if len(correlations) != 5:
        raise ValueError(
            f"Expected exactly five assets, received {len(correlations)}."
        )

    for asset, rho in correlations.items():
        if not 0.0 < rho < 1.0:
            raise ValueError(
                f"Target correlation for {asset} must be between 0 and 1 "
                f"(exclusive); received {rho}."
            )

    if transition_matrix.shape != (3, 3):
        raise ValueError("The regime transition matrix must have shape (3, 3).")

    if not np.allclose(transition_matrix.sum(axis=1), 1.0):
        raise ValueError("Every transition-matrix row must sum to 1.")

    if np.any(transition_matrix < 0):
        raise ValueError("Transition probabilities cannot be negative.")


def simulate_regimes(
    n_periods: int,
    rng: np.random.Generator,
    transition_matrix: np.ndarray = TRANSITION_MATRIX,
    initial_regime: int = 0,
) -> np.ndarray:
    """Simulate a three-state Markov chain of market regimes."""
    regimes = np.empty(n_periods, dtype=int)
    regimes[0] = initial_regime

    for t in range(1, n_periods):
        regimes[t] = rng.choice(
            len(transition_matrix),
            p=transition_matrix[regimes[t - 1]],
        )

    return regimes


def simulate_market_data(
    config: SimulationConfig | None = None,
) -> pd.DataFrame:
    """
    Generate SPX and five asset returns.

    Returns
    -------
    pandas.DataFrame
        Columns:
        - SPX
        - one return column for each configured asset
        - regime (integer state)
        - regime_name (descriptive state)
    """
    config = config or SimulationConfig()
    correlations = config.asset_correlations or ASSET_TARGET_CORRELATIONS

    _validate_configuration(correlations, TRANSITION_MATRIX)

    if config.n_periods < 2:
        raise ValueError("n_periods must be at least 2.")

    rng = np.random.default_rng(config.seed)

    regimes = simulate_regimes(config.n_periods, rng)

    # Generate the market proxy conditional on the hidden regime.
    spx_returns = np.empty(config.n_periods, dtype=float)

    for state, parameters in SPX_REGIME_PARAMETERS.items():
        mask = regimes == state
        count = int(mask.sum())
        spx_returns[mask] = rng.normal(
            loc=parameters["mean"],
            scale=parameters["volatility"],
            size=count,
        )

    data: dict[str, np.ndarray] = {"SPX": spx_returns}

    # For beta=1 and independent Gaussian residuals:
    # Corr(asset, SPX) = sigma_SPX / sqrt(sigma_SPX^2 + sigma_epsilon^2).
    #
    # We calculate the residual standard deviation separately for each
    # regime so the target correlation is approximately maintained
    # conditional on the regime.
    for asset, target_rho in correlations.items():
        residuals = np.empty(config.n_periods, dtype=float)

        for state, parameters in SPX_REGIME_PARAMETERS.items():
            mask = regimes == state
            spx_vol = parameters["volatility"]

            residual_vol = (
                abs(config.beta)
                * spx_vol
                * np.sqrt((1.0 / target_rho**2) - 1.0)
            )

            residuals[mask] = rng.normal(
                loc=0.0,
                scale=residual_vol,
                size=int(mask.sum()),
            )

        data[asset] = config.beta * spx_returns + residuals

    dates = pd.date_range(
        start=config.start_date,
        periods=config.n_periods,
        freq=config.frequency,
    )

    result = pd.DataFrame(data, index=dates)
    result.index.name = "date"
    result["regime"] = regimes
    result["regime_name"] = [REGIME_NAMES[state] for state in regimes]

    return result


def correlation_report(
    data: pd.DataFrame,
    asset_names: list[str] | None = None,
) -> pd.DataFrame:
    """Compare configured/realized asset-to-SPX correlations."""
    if asset_names is None:
        asset_names = [c for c in data.columns if c not in
                       {"SPX", "regime", "regime_name"}]

    rows = []
    for asset in asset_names:
        rows.append(
            {
                "asset": asset,
                "realized_correlation_with_SPX": data[asset].corr(data["SPX"]),
            }
        )

    return pd.DataFrame(rows).set_index("asset")


def main() -> None:
    config = SimulationConfig(
        n_periods=5_000,
        seed=42,
        beta=1.0,
        asset_correlations=ASSET_TARGET_CORRELATIONS,
    )

    simulated_data = simulate_market_data(config)

    output_dir = Path("data") / "simulated"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "market_returns.csv"
    simulated_data.to_csv(output_file)

    print(f"Saved simulated data to: {output_file}")
    print("\nRealized correlations with SPX:")
    print(correlation_report(simulated_data).round(3))
    print("\nRegime distribution:")
    print(simulated_data["regime_name"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
