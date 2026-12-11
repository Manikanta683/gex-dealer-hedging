"""Tests for chain data: synthetic generation and live-fetch failure mode."""

import numpy as np
import pytest

from gex.chain import fetch_chain_yahoo, synthetic_chain


def test_synthetic_chain_shape():
    chain = synthetic_chain(spot=709.67)
    # 2 expiries x 45 strikes x 2 kinds
    assert len(chain) == 180
    assert set(chain["expiry"]) == {"2026-12-18", "2027-01-15"}
    assert set(chain["kind"]) == {"call", "put"}
    assert (chain["source"] == "synthetic").all()


def test_synthetic_chain_strikes_and_oi():
    chain = synthetic_chain(spot=709.67)
    for (expiry, kind), group in chain.groupby(["expiry", "kind"]):
        strikes = group["strike"].to_numpy()
        assert np.all(np.diff(strikes) == 5.0)
        assert strikes[0] == 600.0 and strikes[-1] == 820.0
        assert (group["open_interest"] > 0).all()


def test_synthetic_iv_smile():
    chain = synthetic_chain(spot=709.67)
    front = chain[chain["expiry"] == "2026-12-18"]
    calls = front[front["kind"] == "call"].set_index("strike")["iv"]
    atm_iv = calls.loc[710.0]
    assert calls.loc[600.0] > atm_iv  # wings richer than ATM
    assert calls.loc[820.0] > atm_iv
    assert 0.10 < atm_iv < 0.30


def test_synthetic_chain_reproducible_with_seed():
    a = synthetic_chain(spot=709.67, seed=42)
    b = synthetic_chain(spot=709.67, seed=42)
    assert a.equals(b)
    c = synthetic_chain(spot=709.67, seed=7)
    assert not a["open_interest"].equals(c["open_interest"])


def test_synthetic_front_expiry_carries_more_oi():
    chain = synthetic_chain(spot=709.67)
    front = chain[chain["expiry"] == "2026-12-18"]["open_interest"].sum()
    second = chain[chain["expiry"] == "2027-01-15"]["open_interest"].sum()
    assert front > second


def test_live_fetch_raises_on_unreachable_endpoint():
    # Closed localhost port: fast, deterministic failure.
    with pytest.raises(RuntimeError, match="unreachable/blocked"):
        fetch_chain_yahoo(url="http://127.0.0.1:1/v7/finance/options/SPY")
