"""Tests for GEX aggregation, flip point, pin zones, and the read."""

import numpy as np
import pandas as pd
import pytest

from gex.chain import synthetic_chain
from gex.gex import (
    add_greeks,
    aggregate,
    flip_point,
    next_day_read,
    per_strike_gex,
    pin_zones,
)


def _hand_chain():
    """One strike, one expiry, known gamma/OI for formula checks."""
    return pd.DataFrame(
        {
            "expiry": ["2026-12-18", "2026-12-18"],
            "T": [0.02, 0.02],
            "strike": [700.0, 700.0],
            "kind": ["call", "put"],
            "iv": [0.2, 0.2],
            "open_interest": [10_000, 10_000],
            "spot": [700.0, 700.0],
            "as_of": ["2026-12-11", "2026-12-11"],
            "source": ["synthetic", "synthetic"],
            "gamma": [0.02, 0.02],
        }
    )


def test_gex_formula_and_sign_convention():
    # gamma=0.02, OI=10k, spot=700 -> GEX = 0.02*10k*700^2 = $98m per 1% move
    table = per_strike_gex(_hand_chain())
    assert len(table) == 1
    row = table.iloc[0]
    assert row["gex_call"] == pytest.approx(-98_000_000.0)
    assert row["gex_put"] == pytest.approx(98_000_000.0)
    assert row["net_gex"] == pytest.approx(0.0)
    # shares per $1 move: gamma * OI * 100 = 20,000, signed
    assert row["shares_call"] == pytest.approx(-20_000.0)
    assert row["shares_put"] == pytest.approx(20_000.0)


def test_gex_aggregates_across_expiries():
    chain = add_greeks(synthetic_chain(spot=709.67))
    table = per_strike_gex(chain)
    agg = aggregate(table)
    assert agg["total_net_gex"] == pytest.approx(table["net_gex"].sum())
    assert agg["total_positive_gex"] + agg["total_negative_gex"] == pytest.approx(
        agg["total_net_gex"]
    )
    assert agg["gross_gex"] == pytest.approx(table["net_gex"].abs().sum())
    assert agg["n_strikes"] == 45


def test_gex_magnitudes_sane_on_demo_chain():
    # Real SPY total GEX is order $1bn; synthetic chain must be in range.
    chain = add_greeks(synthetic_chain(spot=709.67))
    agg = aggregate(per_strike_gex(chain))
    assert 0.5e9 < agg["gross_gex"] < 20e9


def test_add_greeks_gamma_positive():
    chain = add_greeks(synthetic_chain(spot=709.67))
    assert (chain["gamma"] > 0).all()
    assert (chain["price"] > 0).all()
    # ATM gamma is the largest on the front expiry
    front = chain[chain["expiry"] == "2026-12-18"]
    atm_gamma = front.loc[front["strike"] == 710.0, "gamma"].max()
    assert atm_gamma == front["gamma"].max()


def _per_strike(strikes, net_gex):
    return pd.DataFrame({"strike": strikes, "net_gex": net_gex})


def test_flip_point_interpolation():
    # cum = [10, 15, -5]: crosses between 101 and 102 at 101 + 15/20 = 101.75
    assert flip_point(_per_strike([100, 101, 102], [10, 5, -20])) == pytest.approx(
        101.75
    )


def test_flip_point_ignores_wing_dust():
    # Tiny sign noise at the wings must not define the flip; the real
    # crossing is after the cumulative peak: cum = [-.001, 0, 10, 15, -5]
    # -> crossing between 103 and 104 at 103.75
    table = _per_strike([100, 101, 102, 103, 104], [-0.001, 0.001, 10, 5, -20])
    assert flip_point(table) == pytest.approx(103.75)


def test_flip_point_none_when_no_crossing():
    assert flip_point(_per_strike([100, 101, 102], [10, 5, 3])) is None
    assert flip_point(_per_strike([100, 101, 102], [-10, -5, -3])) is None


def test_pin_zones_identify_extremes():
    table = _per_strike([700, 705, 710, 715], [100, -50, 300, -200])
    table["oi_call"] = 0
    table["oi_put"] = 0
    table["gex_call"] = 0.0
    table["gex_put"] = 0.0
    table["shares_call"] = 0.0
    table["shares_put"] = 0.0
    table["net_shares"] = 0.0
    pins = pin_zones(table, spot=707.0)
    assert pins["max_positive_strike"] == 710.0
    assert pins["max_positive_gex"] == 300.0
    assert pins["max_negative_strike"] == 715.0
    assert pins["max_negative_gex"] == -200.0
    assert pins["top_positive"][0]["strike"] == 710.0
    assert pins["top_negative"][0]["strike"] == 715.0


def test_pin_zones_on_demo_chain():
    chain = add_greeks(synthetic_chain(spot=709.67))
    table = per_strike_gex(chain)
    pins = pin_zones(table, spot=709.67)
    assert pins["max_positive_gex"] > 0
    assert pins["max_negative_gex"] < 0
    assert pins["nearest_pin_strike"] is not None
    assert abs(pins["nearest_pin_strike"] - 709.67) <= 10.0


def test_next_day_read_regimes():
    base = {"total_net_gex": 1.0, "gross_gex": 2.0, "total_positive_gex": 1.5,
            "total_negative_gex": -0.5, "net_shares_per_dollar": 0.0,
            "n_strikes": 10}
    pins = {"max_positive_strike": 700.0, "max_positive_gex": 1.0,
            "max_negative_strike": 710.0, "max_negative_gex": -1.0,
            "nearest_pin_strike": 700.0, "top_positive": [], "top_negative": []}
    assert next_day_read(base, 705.0, pins, 700.0)["regime"] == "PINNING"
    neg = dict(base, total_net_gex=-1.0)
    assert next_day_read(neg, 705.0, pins, 700.0)["regime"] == "AMPLIFICATION"
    mixed = dict(base, total_net_gex=0.1)
    assert next_day_read(mixed, 705.0, pins, 700.0)["regime"] == "MIXED"
    read = next_day_read(mixed, 705.0, pins, 700.0)
    assert "not a forecast" in read["disclaimer"]
