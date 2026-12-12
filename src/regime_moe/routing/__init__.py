"""Routers over frozen experts and the regime detectors behind them, on real data.

prices -> Context (signals, shared S&P HMM, expert allocations, next-day returns)
-> detectors.py (regimes) / routers.py (expert weights) -> studies.py (routing, separation,
walk-forward) -> scoring.py and plots.py.
"""

from regime_moe.routing.context import Context, build_context
from regime_moe.routing.detectors import DETECTORS, build_detector
from regime_moe.routing.routers import ROUTERS, build_router

__all__ = ["DETECTORS", "ROUTERS", "Context", "build_context", "build_detector", "build_router"]
