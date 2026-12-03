# Diagnosis: regime simulator

> **Disclaimer:** AI-generated comparison of `src/simulate_market_data.py` (commit `4ae6e5f`) with Lukas's quick ideas. It is not an actual review, and making these changes does not necessarily create a good regime simulator.

## Goal

A setup that shows **which experts are best in which market regime**:

1. Pick 5 ETFs (one per market) + cash
2. Find SPX regimes with an HMM
3. Per regime: correlations with SPX and betas
4. Train experts on the parameters of their regime
5. Compare every expert in every regime

The router comes later.

## Diagnosis

**Main problem: the best portfolio is the same in every regime**, so the simulator can't show which expert suits which regime. All assets have the same expected return, and their correlations never change.

- **Works:** runs, reproducible, return formula fits (`alpha + beta * SPX + noise`)
- **Assets:** placeholders, no cash
- **Regimes:** typed in, no HMM
- **Betas:** 1.0 for every asset in every regime
- **Correlations:** typed in, same in every regime
- **Experts and comparison:** don't exist yet
- **Minor:** Asset_5 reaches 127 % volatility per year; overlaps with `regime_moe/data/synthetic.py`; no tests

## What should be different

- **Use real ETFs + cash:** SPY, TLT, GLD, DBC, VNQ, BIL
  - *Why:* they react differently to stress, so experts have real alternatives.
- **Find regimes with an HMM on SPY:** 2013-2021 only
  - *Why:* typed-in regimes only test our own assumptions.
  - *Number of states:* 3 seems doable, but maybe start with 2. Possible issue with 3: the third state had only 58 days of data in a quick test, so its estimates could be noisy.
- **Estimate everything per regime, not only betas:** also SPX mean, SPX volatility and noise covariance
  - *Why:* most betas barely change between regimes. With betas alone, the best portfolio is the same in both (60 % SPY, 40 % cash).
- **Score every expert in every regime:** include simple baselines, new simulated data and several seeds
  - *Why:* a score means little without the others next to it, and one run can be luck.
- **Move it into `src/regime_moe/` and `src/configs/`**
  - *Why:* features, networks and training already exist there.

## Evidence

Estimated from real data, 2013-2021, with 2 states:

| | Calm | Stress |
|---|---|---|
| Share of days | 76 % | 24 % |
| SPX mean / volatility per year | +31 % / 9 % | -29 % / 30 % |
| TLT beta / correlation | -0.33 / -0.25 | -0.30 / -0.47 |
| GLD beta / correlation | -0.04 / -0.02 | 0.02 / 0.03 |
| DBC beta / correlation | 0.42 / 0.26 | 0.40 / 0.56 |
| VNQ beta / correlation | 0.69 / 0.48 | 0.92 / 0.83 |

With these parameters, the ranking of simple portfolios flips between regimes (1 = best). In the current simulator, the five portfolios tested rank the same in all three.

| | Calm | Stress |
|---|---|---|
| SPY only | 1 | 5 |
| 60/40 SPY/TLT | 2 | 4 |
| Equal weight (5 ETFs) | 3 | 3 |
| Cash only | 4 | 2 |
| 25 % TLT, 75 % cash | 5 | 1 |

## Limits

- The HMM labels days in hindsight, so nobody could have earned these SPX means.
- Rankings use mean - 5 x variance, no alpha and no costs. Another risk aversion can change the order.
- These are fixed portfolios. No trained experts have been compared yet.
- Simulated days are independent and normally distributed, unlike real markets.
