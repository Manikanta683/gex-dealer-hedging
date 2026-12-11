"""Net dealer gamma exposure (GEX) from an options chain.

Data: SPY options. Live-chain status (2026-12-11): Yahoo Finance's v7
options endpoint returns HTTP 401 from this VM (query1 and query2, with
a browser User-Agent); the crumb endpoint 404s. The chart API (spot
price) works, so the demo chain is SYNTHETIC, built around the real SPY
close fetched from the chart API. Nothing here is presented as a real
chain — see README and ``src/gex/chain.py``.

Method (standard GEX literature / SpotGamma convention): dealers are
assumed net SHORT calls and net LONG puts, so call gamma enters with a
minus sign and put gamma with a plus sign. Per-strike GEX is the dollar
amount dealers must hedge for a 1% move in the underlying:

    GEX = gamma * open_interest * spot^2

(equivalently gamma * OI * 100 shares * spot^2 * 1%; the 100 and the
1% cancel). Positive total GEX = dealers long gamma: they sell rallies
and buy dips, which pins price. Negative total GEX = dealers short
gamma: they buy rallies and sell dips, which amplifies moves.

This is a positioning snapshot, not a signal. See README for limits.
"""

from .black_scholes import bs_delta, bs_gamma, bs_price
from .chain import fetch_chain_yahoo, fetch_spot, synthetic_chain
from .gex import (
    add_greeks,
    aggregate,
    flip_point,
    next_day_read,
    per_strike_gex,
    pin_zones,
)

__all__ = [
    "bs_delta",
    "bs_gamma",
    "bs_price",
    "fetch_chain_yahoo",
    "fetch_spot",
    "synthetic_chain",
    "add_greeks",
    "aggregate",
    "flip_point",
    "next_day_read",
    "per_strike_gex",
    "pin_zones",
]
