"""The three real-data studies (run.mode): each writes CSVs and figures to ``out``.

routing      routers over frozen experts (routing.experts): paths after costs, weights, Sharpe bootstrap
bigmoe       Big MoE policy networks trained jointly through each router (routing.bigmoe)
bigmoe_walkforward  the same, retrained every year on all years before it; out-of-sample years chained
separation   detectors fit on the training period, judged on training and validation
walkforward  detectors refit every year on all years before it, judged on that year
"""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from regime_moe.config import Config
from regime_moe.routing import plots
from regime_moe.routing.backtest import backtest, block_bootstrap_diff, metrics
from regime_moe.routing.bigmoe import MoERun, fixed_route, train_moe
from regime_moe.routing.context import Context, build_context, load_context, load_study_prices
from regime_moe.routing.detectors import build_detector
from regime_moe.routing.routers import build_router
from regime_moe.routing.scoring import forward_stats, score

BASELINES = ("equal", "best_single", "static_mix", "native")


def run_routing(cfg: Config, out: Path) -> None:
    rc, split = cfg.routing, cfg.eval.split
    ctx = load_context(cfg)
    train, ev = ctx.splits["train"], ctx.splits[split]
    mean_alloc = pd.DataFrame(ctx.allocations[ev].mean(axis=0), columns=ctx.tradables, index=ctx.expert_names)
    print(f"average expert portfolios on {split}:\n{mean_alloc.round(2).to_string()}")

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

    tradable = results.loc[results.tradable, "router"].unique()
    bootstrap(ctx, {n: nets[n] for n in tradable}, ev, BASELINES, cfg).to_csv(out / "bootstrap.csv", index=False)

    shown = {n: nets[n] for n in rc.plot_routers if n in routes}
    label = f"{rc.experts} experts, {rc.cost_bps:g} bps costs"
    plots.plot_paths(ctx, shown, np.r_[train, ev], f"Router paths, {label}", out / "paths_full.png")
    plots.plot_paths(ctx, shown, ev, f"Router paths, {split} only, {label}", out / f"paths_{split}.png")
    plots.plot_routing(ctx, {n: routes[n] for n in shown}, f"Expert weights over time, {label}", out / "routing.png")
    plots.plot_expert_paths(ctx, np.r_[train, ev], f"Experts alone ({rc.experts}, no costs)", out / "experts.png")


def run_bigmoe(cfg: Config, out: Path) -> None:
    rc, mc, split = cfg.routing, cfg.routing.bigmoe, cfg.eval.split
    ctx = load_context(cfg)
    train, ev = ctx.splits["train"], ctx.splits[split]
    runs = train_routers(ctx, train, cfg)
    per_seed = pd.DataFrame([
        {"router": name, "seed": seed, "split": s, **_metrics(ctx, run.weights, pos)}
        for name, rs in runs.items() for seed, run in zip(mc.seeds, rs) for s, pos in (("train", train), (split, ev))
    ])
    per_seed.to_csv(out / "metrics_per_seed.csv", index=False)

    weights = {"equal_weight": equal_weights(ctx), **seed_average(runs)}
    average = pd.DataFrame([{"router": name, "split": s, **_metrics(ctx, w, pos)}
                            for name, w in weights.items() for s, pos in (("train", train), (split, ev))])
    average.to_csv(out / "metrics_seed_average.csv", index=False)
    spread = per_seed[per_seed.split == split].groupby("router", sort=False)[["sharpe", "utility"]].agg(["mean", "std"])
    spread.columns = [f"{m}_{a}_over_seeds" for m, a in spread.columns]
    summary = average[average.split == split].set_index("router").drop(columns="split").join(spread)
    print(summary.round(3).to_string())
    nets = {name: _backtest_weights(ctx, w)["net"].to_numpy() for name, w in weights.items()}
    bootstrap(ctx, nets, ev, ("equal_weight", "single", "uniform"), cfg).to_csv(out / "bootstrap.csv", index=False)

    mixed = {n: rs for n, rs in runs.items() if rs[0].route.shape[1] > 1}
    routes = {n: np.mean([r.route for r in rs], axis=0) for n, rs in mixed.items()}
    mixes = {n: pd.DataFrame(np.mean([r.allocations[ev].mean(axis=0) for r in rs], axis=0),
                             index=[f"expert {j}" for j in range(rc.n_regimes)], columns=ctx.tradables)
             for n, rs in mixed.items()}
    label = f"Big MoE, {rc.cost_bps:g} bps costs, average of {len(mc.seeds)} seeds"
    plots.plot_paths(ctx, nets, np.r_[train, ev], f"Router paths, {label}", out / "paths_full.png")
    plots.plot_paths(ctx, nets, ev, f"Router paths, {split} only, {label}", out / f"paths_{split}.png")
    experts = [f"expert {j}" for j in range(rc.n_regimes)]
    plots.plot_routing(ctx, routes, f"Router weights over time, {label}", out / "routing.png", experts)
    plots.plot_routing(ctx, weights, f"Portfolio weights over time, {label}", out / "weights.png", ctx.tradables)
    plots.plot_expert_portfolios(mixes, f"Average portfolio of each expert on {split}", out / "experts.png")


def run_bigmoe_walkforward(cfg: Config, out: Path) -> None:
    """Every router retrained each year on all years before it with the frozen settings; the years
    out of sample are chained into one path."""
    rc = cfg.routing
    px, px_history = load_study_prices(cfg)
    ctx = build_context(px, fold_config(cfg, rc.walk_forward_years[-1]), px_history)  # all dates up to val_end
    weights, per_year = {}, []
    for year in rc.walk_forward_years:
        fold = build_context(px, fold_config(cfg, year), px_history)
        fit, test = fold.splits["train"], fold.splits["val"]
        print(f"fold {year}: fit until {fold.dates[fit[-1]].date()}, test {fold.dates[test[0]].date()} .. "
              f"{fold.dates[test[-1]].date()}")
        rows = ctx.dates.get_indexer(fold.dates[test])
        year_weights = {"equal_weight": equal_weights(fold), **seed_average(train_routers(fold, fit, cfg))}
        for name, w in year_weights.items():
            weights.setdefault(name, np.full((len(ctx.dates), len(ctx.tradables)), np.nan))[rows] = w[test]
            fit_metrics = _metrics(fold, w, fit)  # in sample: the period the models were trained on
            per_year.append({"router": name, "year": year, **_metrics(fold, w, test),
                             "train_sharpe": fit_metrics["sharpe"], "train_vol": fit_metrics["ann_vol"]})
    per_year = pd.DataFrame(per_year)
    per_year.to_csv(out / "walkforward_years.csv", index=False)

    oos = np.flatnonzero(~np.isnan(weights["equal_weight"][:, 0]))
    if np.any(np.diff(oos) != 1):
        raise ValueError("walk-forward years must be consecutive")
    periods = {f"{y0}-{y1}": oos[(ctx.dates[oos].year >= y0) & (ctx.dates[oos].year <= y1)]
               for y0, y1 in rc.bigmoe.walkforward_periods}
    periods["all"] = oos
    nets = {}
    for name, w in weights.items():
        nets[name] = np.zeros(len(ctx.dates))
        nets[name][oos] = _backtest_weights(ctx, w[oos], oos)["net"].to_numpy()
    daily = pd.DataFrame({name: net[oos] for name, net in nets.items()}, index=ctx.dates[oos].rename("date"))
    daily["index"] = np.append(ctx.index_returns[1:], np.nan)[oos]  # next day, like the nets
    daily["cash"] = ctx.next_returns[oos, -1]
    daily.to_csv(out / "walkforward_returns.csv")  # daily returns after costs, for plots without retraining
    pooled = pd.DataFrame([{"router": name, "period": p, **_metrics(ctx, w[oos], rows - oos[0], oos)}
                           for name, w in weights.items() for p, rows in periods.items()])
    pooled.to_csv(out / "walkforward_pooled.csv", index=False)
    print(pooled.pivot(index="router", columns="period", values="sharpe").loc[list(weights)].round(3).to_string())
    bootstrap(ctx, nets, oos, ("equal_weight", "single"), cfg).to_csv(out / "bootstrap.csv", index=False)

    label = f"Big MoE walk-forward, {rc.cost_bps:g} bps costs, average of {len(rc.bigmoe.seeds)} seeds"
    plots.plot_paths(ctx, nets, oos, f"Out-of-sample paths, each year from models fit before it ({label})",
                     out / "paths.png", split_line=False)
    plots.plot_year_heatmaps(per_year, out / "years.png", key="router", panels=[
        ("sharpe", "Sharpe ratio (excess over cash)", "RdYlGn", -1.5, 1.5),
        ("max_drawdown", "maximum drawdown", "RdYlGn", -0.3, 0.0),
    ])


def train_routers(ctx: Context, train: np.ndarray, cfg: Config) -> dict[str, list[MoERun]]:
    """Every Big MoE router trained once per seed on ``train``."""
    rc = cfg.routing
    routes = {name: fixed_route(name, ctx, train, rc) for name in rc.bigmoe.routers}
    jobs = [(name, seed) for name in routes for seed in rc.bigmoe.seeds]
    fitted = Parallel(n_jobs=rc.bigmoe.jobs)(
        delayed(_train_one)(ctx, train, routes[name], rc.n_regimes, rc.bigmoe, seed) for name, seed in jobs)
    runs = {name: [] for name in routes}
    for (name, _), run in zip(jobs, fitted):
        runs[name].append(run)
    return runs


def _train_one(ctx: Context, train: np.ndarray, route, n_experts: int, mc, seed: int) -> MoERun:
    if mc.jobs > 1:
        torch.set_num_threads(1)  # one core per process
    return train_moe(ctx, train, route, n_experts, mc, seed)


def seed_average(runs: dict[str, list[MoERun]]) -> dict[str, np.ndarray]:
    """Portfolio weights of every router, averaged over its seeds."""
    return {name: np.mean([r.weights for r in rs], axis=0) for name, rs in runs.items()}


def equal_weights(ctx: Context) -> np.ndarray:
    return np.full((len(ctx.dates), len(ctx.tradables)), 1 / len(ctx.tradables))


def _metrics(ctx: Context, w: np.ndarray, pos: np.ndarray, rows: np.ndarray | None = None) -> dict[str, float]:
    """Metrics of weights ``w`` (on ``rows`` of the context, default all) over positions ``pos`` of w."""
    rows = np.arange(len(ctx.dates)) if rows is None else rows
    bt = _backtest_weights(ctx, w, rows).iloc[pos]
    return metrics(bt, ctx.next_returns[rows[pos], -1], ctx.risk_aversion)


def _backtest_weights(ctx: Context, w: np.ndarray, rows: np.ndarray | None = None) -> pd.DataFrame:
    """Backtest of portfolio weights ``w`` held on the consecutive context ``rows`` (default all)."""
    nxt = ctx.next_returns if rows is None else ctx.next_returns[rows]
    return backtest(np.ones((len(w), 1)), w[:, None, :], nxt, ctx.cost)


def bootstrap(ctx: Context, nets: dict[str, np.ndarray], rows: np.ndarray, bases, cfg: Config) -> pd.DataFrame:
    """Sharpe difference of every strategy against each base on ``rows`` (excess over cash)."""
    b = cfg.routing.bootstrap
    excess = {n: v[rows] - ctx.next_returns[rows, -1] for n, v in nets.items()}
    return pd.DataFrame([
        {"router": n, "vs": base, **block_bootstrap_diff(excess[n], excess[base], b.block, b.reps, b.seed)}
        for base in bases if base in nets for n in nets if n != base
    ])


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


STUDIES = {"routing": run_routing, "bigmoe": run_bigmoe, "bigmoe_walkforward": run_bigmoe_walkforward,
           "separation": run_separation, "walkforward": run_walkforward}
