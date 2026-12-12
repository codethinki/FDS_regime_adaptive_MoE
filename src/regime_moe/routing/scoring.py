"""How well do a detector's states separate regimes? Judged without experts, on what follows:

- eta2_fwd_vol / eta2_fwd_corr: share of the variance of the next ``days`` log volatility of the
  index / correlation of each asset with the index explained by the state (0 = nothing, 1 = all)
- transfer_error: |per-state correlations on the fit rows - on the scored rows|, weighted by
  how often each state occurs (experts are fit on the former; lower = better)
- switches_per_year, min_state_share (data per expert)
"""

import numpy as np
import pandas as pd

from regime_moe.routing.context import Context


def forward_stats(ctx: Context, days: int) -> pd.DataFrame:
    """Row t: statistics of days t+1 .. t+days (uses the future; analysis only)."""
    r = pd.Series(ctx.index_returns, index=ctx.dates)
    vol = r.rolling(days).std() * np.sqrt(252)
    out = {"fwd_vol": vol.shift(-days), "fwd_log_vol": np.log(vol).shift(-days)}
    for i, a in enumerate(ctx.tradables[:-1]):
        out[f"fwd_corr_{a}"] = pd.Series(ctx.returns[:, i], index=ctx.dates).rolling(days).corr(r).shift(-days)
    return pd.DataFrame(out)


def corr_columns(fwd: pd.DataFrame) -> list[str]:
    return [c for c in fwd.columns if c.startswith("fwd_corr_")]


def eta_squared(values: np.ndarray, states: np.ndarray) -> float:
    ok = ~np.isnan(values)
    v, s = values[ok], states[ok]
    total = ((v - v.mean()) ** 2).sum()
    between = sum((s == k).sum() * (v[s == k].mean() - v.mean()) ** 2 for k in np.unique(s))
    return float(between / total) if total > 0 else np.nan


def switches_per_year(states: np.ndarray) -> float:
    return float((np.diff(states) != 0).sum() / (len(states) / 252))


def state_correlations(ctx: Context, rows: np.ndarray, states: np.ndarray, n: int) -> pd.DataFrame:
    """Next-day correlation of each risky asset with the index per state, [assets, states]."""
    idx_next = np.r_[ctx.index_returns[1:], np.nan]
    out = pd.DataFrame(np.nan, index=ctx.tradables[:-1], columns=range(n))
    for k in range(n):
        m = rows[(states[rows] == k) & ~np.isnan(idx_next[rows])]
        if len(m) > 20:
            for i, a in enumerate(out.index):
                out.loc[a, k] = np.corrcoef(ctx.next_returns[m, i], idx_next[m])[0, 1]
    return out


def transfer_error(fit_corr: pd.DataFrame, corr: pd.DataFrame, states: np.ndarray) -> float:
    diff = (fit_corr - corr).abs().mean(axis=0)
    w = pd.Series(np.bincount(states, minlength=len(diff)), index=diff.index, dtype=float)
    ok = diff.notna() & (w > 0)
    return float((diff[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan


def score(ctx: Context, fwd: pd.DataFrame, states: np.ndarray, rows: np.ndarray, n: int,
          fit_rows: np.ndarray | None = None) -> dict[str, float]:
    """Separation of ``states`` on ``rows``; transfer error and data per state relative to ``fit_rows``."""
    s = states[rows]
    per_asset = {f"eta2_{c}": eta_squared(fwd[c].to_numpy()[rows], s) for c in corr_columns(fwd)}
    out = {
        "eta2_fwd_vol": eta_squared(fwd.fwd_log_vol.to_numpy()[rows], s),
        "eta2_fwd_corr": float(np.mean(list(per_asset.values()))),
        **per_asset,
        "switches_per_year": switches_per_year(s),
        "min_state_share": float(np.bincount(states[rows if fit_rows is None else fit_rows], minlength=n).min()
                                 / len(rows if fit_rows is None else fit_rows)),
        "transfer_error": np.nan,
    }
    if fit_rows is not None:
        out["transfer_error"] = transfer_error(state_correlations(ctx, fit_rows, states, n),
                                               state_correlations(ctx, rows, states, n), s)
    return out
