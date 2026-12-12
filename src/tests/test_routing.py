import dataclasses

import numpy as np
import pandas as pd
import pytest

from regime_moe.config import load_config
from regime_moe.routing import ROUTERS, build_context, build_router
from regime_moe.routing.backtest import backtest, block_bootstrap_diff, expert_returns
from regime_moe.routing.detectors import sticky_states
from regime_moe.routing.experts import mean_variance_weights
from regime_moe.routing.routers import Router
from regime_moe.routing.studies import fold_config


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    exp = tmp_path_factory.mktemp("cfg") / "exp.toml"
    exp.write_text(
        '[data]\nassets = ["A", "B"]\ncash = "C"\nwarmup_start = "2012-01-02"\ntrain_start = "2013-01-01"\n'
        'train_end = "2014-12-31"\nval_start = "2015-01-01"\nval_end = "2015-12-31"\ntest_start = "2016-01-01"\n'
        '[routing]\nindex = "IDX"\nsignal_tickers = ["VOL"]\n'
        '[routing.hmm]\nn_init = 2\nn_iter = 50\n[routing.policy]\nepochs = 30\nseeds = [0]\n'
        '[routing.feature_regime]\nfeatures = ["log_vol_21", "corr_63_B", "turbulence", "log_VOL"]\n'
        '[routing.history]\nrates = "RATE"\nvol_index = "VOL"\n'
    )
    return load_config(exp)


def fake_prices(seed: int = 0) -> pd.DataFrame:
    """Calm and stressed stretches so both regimes exist in training."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", "2015-12-31")
    vol = np.where((np.arange(len(dates)) // 120) % 3 == 2, 0.025, 0.007)
    idx = rng.normal(0.0003, vol)
    r = pd.DataFrame({
        "IDX": idx,
        "A": 0.8 * idx + rng.normal(0, 0.006, len(dates)),
        "B": -0.3 * idx + rng.normal(0.0001, 0.005, len(dates)),
        "C": np.full(len(dates), 0.00005),
    }, index=dates)
    px = (1 + r).cumprod() * 100
    px["VOL"] = 15 + 1000 * pd.Series(vol, index=dates).rolling(5, min_periods=1).mean()
    px["RATE"] = 3 + np.cumsum(rng.normal(0, 0.03, len(dates))) - 2 * idx.cumsum()
    return px


def test_backtest_charges_turnover():
    alloc = np.array([[[1.0, 0.0], [0.0, 1.0]]] * 3)
    route = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    nxt = np.array([[0.01, 0.0], [0.02, 0.001], [0.0, 0.002]])
    bt = backtest(route, alloc, nxt, cost=0.001)
    assert np.allclose(bt.turnover, [0, 2, 0])
    assert np.allclose(bt.net, [0.01, 0.001 - 0.002, 0.002])


def test_mean_variance_weights_long_only():
    w = mean_variance_weights(np.array([0.001, 0.0005, 0.0001]), np.diag([1e-4, 4e-5, 0.0]), 5.0)
    assert np.all(w >= 0) and np.isclose(w.sum(), 1)


def test_bootstrap_identical_series_has_zero_difference():
    a = np.random.default_rng(0).normal(0.0005, 0.01, 500)
    out = block_bootstrap_diff(a, a, block=20, reps=50, seed=0)
    assert out["sharpe_diff"] == 0 and out["ci_05"] == 0 and out["ci_95"] == 0


def test_context_rejects_test_period(cfg):
    px = fake_prices()
    px.loc[pd.Timestamp("2016-01-04")] = px.iloc[-1]
    with pytest.raises(ValueError):
        build_context(px, cfg)
    with pytest.raises(ValueError):
        build_context(fake_prices(), cfg, px)


@pytest.mark.parametrize("name", [n for n in ROUTERS if n != "hindsight"])
def test_tradable_routers_are_causal_distributions(cfg, name):
    """Routes up to a day in validation must not change when later prices change."""
    routes, upto = routes_before_and_after_crash(cfg, name)
    for r in routes:
        assert np.allclose(r.sum(axis=1), 1, atol=1e-5) and np.all(r >= -1e-9)
    assert np.allclose(routes[0][:upto], routes[1][:upto], atol=1e-6)
    assert not np.allclose(routes[0][upto:], routes[1][upto:], atol=1e-3) or name in ("equal", "best_single", "static_mix")


class PeekingRouter(Router):
    """Deliberately leaks: picks the expert with the better return tomorrow."""

    def route(self, ctx):
        return np.eye(ctx.n_experts)[expert_returns(ctx.allocations, ctx.next_returns).argmax(axis=1)]


def test_causality_check_catches_a_leak(cfg):
    routes, upto = routes_before_and_after_crash(cfg, PeekingRouter())
    assert not np.allclose(routes[0][:upto], routes[1][:upto])


def routes_before_and_after_crash(cfg, router_or_name):
    """Routes on the same prices, and with a crash right after a validation day."""
    px = fake_prices()
    cut = pd.Timestamp("2015-06-01")
    r = px.pct_change()
    crash = (r.index > cut) & (r.index <= cut + pd.Timedelta(days=21))
    r.loc[crash, "IDX"] = -0.04
    r.loc[crash, "A"] = -0.03
    changed = (1 + r.fillna(0)).cumprod() * px.iloc[0]
    changed.loc[changed.index > cut, "VOL"] = 60.0

    routes = []
    for prices in (px, changed):
        ctx = build_context(prices, cfg, prices)
        router = build_router(router_or_name, cfg.routing) if isinstance(router_or_name, str) else router_or_name
        router.fit(ctx, ctx.splits["train"])
        routes.append(router.route(ctx))
    return routes, int(np.searchsorted(ctx.dates, cut, side="right"))


def test_sticky_states_need_threshold_to_switch():
    p = np.array([[0.9, 0.1], [0.3, 0.7], [0.05, 0.95], [0.6, 0.4], [0.95, 0.05]])
    assert list(sticky_states(p, 0.9)) == [0, 0, 1, 1, 0]


def test_sleeve_experts_are_one_asset_each(cfg):
    sleeves = dataclasses.replace(cfg, routing=dataclasses.replace(cfg.routing, experts="sleeves"))
    ctx = build_context(fake_prices(), sleeves, fake_prices())
    assert ctx.n_experts == len(ctx.tradables)
    assert np.allclose(ctx.allocations[0], np.eye(ctx.n_experts))
    router = build_router("hmm_sticky", sleeves.routing)
    router.fit(ctx, ctx.splits["train"])
    assert np.allclose(router.route(ctx).sum(axis=1), 1)


def test_walkforward_folds_stay_before_the_test_period(cfg):
    for year in (2014, 2015):
        f = fold_config(cfg, year).data
        assert f.train_end < f.val_start <= f.val_end <= cfg.data.val_end < cfg.data.test_start
    ctx = build_context(fake_prices(), fold_config(cfg, 2014), fake_prices())
    assert ctx.dates[ctx.splits["train"]].max() < pd.Timestamp("2014-01-01") <= ctx.dates[ctx.splits["val"]].min()
