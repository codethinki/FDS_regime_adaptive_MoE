"""The three real-data studies (run.mode): each writes CSVs and figures to ``out``.

routing      routers over the frozen stand-in experts: paths after costs, weights, Sharpe bootstrap
separation   detectors fit on the training period, judged on training and validation
walkforward  detectors refit every year on all years before it, judged on that year
"""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from regime_moe.config import Config
from regime_moe.routing import plots
from regime_moe.routing.backtest import backtest, block_bootstrap_diff, metrics
from regime_moe.routing.context import Context, build_context, load_context, load_study_prices
from regime_moe.routing.detectors import build_detector
from regime_moe.routing.routers import build_router
from regime_moe.routing.scoring import forward_stats, score

BASELINES = ("equal", "best_single", "static_mix")


def run_routing(cfg: Config, out: Path) -> None:
    rc, split = cfg.routing, cfg.eval.split
    ctx = load_context(cfg)
    train, ev = ctx.splits["train"], ctx.splits[split]
    print(pd.DataFrame(ctx.allocations[0], columns=ctx.tradables, index=ctx.expert_names).round(2).to_string())

    routes, nets, rows = {}, {}, []
    for name in rc.routers:
        router = build_router(name, rc)
        router.fit(ctx, train)
        routes[name] = _checked(router.route(ctx), ctx.n_experts, name)
        bt = backtest(routes[name], ctx.allocations, ctx.next_returns, ctx.cost)
        nets[name] = bt["net"].to_numpy()
        for s, pos in (("train", train), (split, ev)):
            rows.append({"router": name, "split": s, "tradable": router.tradable,
                         **metrics(bt.iloc[pos], ctx.next_returns[pos, -1], ctx.risk_aversion)})
    results = pd.DataFrame(rows)
    results.to_csv(out / "metrics.csv", index=False)
    print(results[results.split == split].set_index("router").drop(columns=["split", "tradable"]).round(3).to_string())

    excess = {n: v[ev] - ctx.next_returns[ev, -1] for n, v in nets.items()}
    b = rc.bootstrap
    boot = pd.DataFrame([
        {"router": n, "vs": base, **block_bootstrap_diff(excess[n], excess[base], b.block, b.reps, b.seed)}
        for base in BASELINES if base in routes
        for n in results.loc[results.tradable, "router"].unique() if n != base
    ])
    boot.to_csv(out / "bootstrap.csv", index=False)

    shown = [n for n in rc.plot_routers if n in routes]
    label = f"{rc.experts} experts, {rc.cost_bps:g} bps costs"
    plots.plot_paths(ctx, {n: nets[n] for n in shown}, np.r_[train, ev], f"Router paths, {label}", out / "paths_full.png")
    plots.plot_paths(ctx, {n: nets[n] for n in shown}, ev, f"Router paths, {split} only, {label}", out / f"paths_{split}.png")
    plots.plot_routing(ctx, {n: routes[n] for n in shown}, f"Expert weights over time, {label}", out / "routing.png")
    plots.plot_expert_paths(ctx, np.r_[train, ev], f"Experts alone ({rc.experts}, no costs)", out / "experts.png")


def run_separation(cfg: Config, out: Path) -> None:
    rc, split = cfg.routing, cfg.eval.split
    ctx = load_context(cfg)
    train, ev = ctx.splits["train"], ctx.splits[split]
    n = rc.n_regimes
    states = fit_states(ctx, rc.detectors, cfg, train)
    fwd = forward_stats(ctx, rc.forward_days)
    scores = {s: pd.DataFrame({d: score(ctx, fwd, st, pos, n, fit_rows=None if s == "train" else train)
                               for d, st in states.items()}).T
              for s, pos in (("train", train), (split, ev))}
    pd.concat(scores, names=["split", "detector"]).to_csv(out / "separation.csv")
    pd.DataFrame(states, index=ctx.dates).to_csv(out / "states.csv")
    print(scores[split].round(3).to_string())

    plots.plot_regime_timeline(ctx.dates, ctx.index_returns, states, n, "Index coloured by each detector's online state "
                               "(right of the line = validation)", out / "timeline.png", [ctx.dates[ev[0]]])
    plots.plot_forward(fwd, states, [(train, 0.35), (ev, 0.9)], n, rc.forward_days,
                       "What follows each state (light = train, dark = validation)", out / "forward.png")
    plots.plot_scorecard(scores, "Separation on the training period and on validation", out / "scorecard.png")
    plots.plot_state_correlations(ctx, states, [(train, "train"), (ev, split)], n, out / "correlations.png")


def run_walkforward(cfg: Config, out: Path) -> None:
    rc = cfg.routing
    n = rc.n_regimes
    px, px_history = load_study_prices(cfg)
    oos, per_year = {}, []
    for year in rc.walk_forward_years:
        ctx = build_context(px, fold_config(cfg, year), px_history)
        fit, test = ctx.splits["train"], ctx.splits["val"]
        fwd = forward_stats(ctx, rc.forward_days)
        print(f"fold {year}: fit until {ctx.dates[fit[-1]].date()}, test {ctx.dates[test[0]].date()} .. "
              f"{ctx.dates[test[-1]].date()}")
        for name, s in fit_states(ctx, rc.detectors, cfg, fit).items():
            oos.setdefault(name, []).append(pd.Series(s[test], index=ctx.dates[test]))
            per_year.append({"detector": name, "year": year, **score(ctx, fwd, s, test, n, fit_rows=fit)})
    per_year = pd.DataFrame(per_year)
    per_year.to_csv(out / "walkforward_years.csv", index=False)
    states = pd.DataFrame({k: pd.concat(v) for k, v in oos.items()})
    states.to_csv(out / "oos_states.csv")

    # every out-of-sample day at once; transfer error and data per state are fold averages
    ctx = build_context(px, fold_config(cfg, rc.walk_forward_years[-1]), px_history)
    rows = ctx.dates.get_indexer(states.index)
    fwd = forward_stats(ctx, rc.forward_days)
    full = {name: _on_dates(ctx, states[name]) for name in states}
    pooled = pd.DataFrame({name: score(ctx, fwd, s, rows, n) for name, s in full.items()}).T
    fold_means = per_year.groupby("detector")[["transfer_error", "min_state_share"]].mean()
    pooled[fold_means.columns] = fold_means.loc[pooled.index]
    pooled.to_csv(out / "walkforward_pooled.csv")
    print(pooled.round(3).to_string())

    plots.plot_scorecard({"out of sample": pooled}, "Walk-forward, all out-of-sample days", out / "scorecard.png")
    plots.plot_year_heatmaps(per_year, out / "years.png")
    starts = [pd.Timestamp(f"{y}-01-01") for y in rc.walk_forward_years[1:]]
    plots.plot_regime_timeline(states.index, ctx.index_returns[rows], {k: v.to_numpy() for k, v in states.items()}, n,
                               "Out-of-sample states: each year from a model fit before it", out / "timeline.png", starts)
    plots.plot_forward(fwd, full, [(rows, 0.9)], n, rc.forward_days, "What follows each out-of-sample state",
                       out / "forward.png")


def fold_config(cfg: Config, year: int) -> Config:
    """Fit on everything before ``year``, score ``year`` (never past data.val_end)."""
    d = cfg.data
    val_end = min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(d.val_end)).strftime("%Y-%m-%d")
    data = dataclasses.replace(d, train_end=f"{year - 1}-12-31", val_start=f"{year}-01-01", val_end=val_end)
    return dataclasses.replace(cfg, data=data)


def fit_states(ctx: Context, names: list[str], cfg: Config, train: np.ndarray) -> dict[str, np.ndarray]:
    """Most likely state per row for each detector, fit on ``train``."""
    out = {}
    for name in names:
        det = build_detector(name, cfg.routing)
        det.fit(ctx, train)
        out[name] = _checked(det.probs(ctx), cfg.routing.n_regimes, name).argmax(axis=1)
    return out


def _checked(weights: np.ndarray, k: int, name: str) -> np.ndarray:
    if weights.shape[1] != k or not np.allclose(weights.sum(axis=1), 1, atol=1e-5) or np.any(weights < -1e-9):
        raise ValueError(f"'{name}' returned rows that are not distributions over {k} states/experts")
    return weights


def _on_dates(ctx: Context, s: pd.Series) -> np.ndarray:
    """States on all context dates (-1 where the walk-forward has none)."""
    return s.reindex(ctx.dates).fillna(-1).to_numpy().astype(int)


STUDIES = {"routing": run_routing, "separation": run_separation, "walkforward": run_walkforward}
