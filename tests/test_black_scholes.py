"""Tests for Black-Scholes pricing and Greeks."""

import math

import numpy as np
import pytest

from gex.black_scholes import bs_delta, bs_gamma, bs_price


def test_gamma_known_value():
    # S=K=100, T=1, r=5%, q=0, sigma=20%: d1 = 0.35, gamma = N'(0.35)/(100*0.2)
    # N'(0.35) = exp(-0.35^2/2)/sqrt(2*pi) = 0.375240...
    expected = math.exp(-0.5 * 0.35**2) / math.sqrt(2 * math.pi) / (100 * 0.2 * 1.0)
    assert abs(expected - 0.0187620) < 1e-6  # guards the hand computation itself
    assert bs_gamma(100, 100, 1.0, 0.05, 0.0, 0.2) == pytest.approx(expected, abs=1e-9)


def test_gamma_peaks_at_the_money():
    atm = bs_gamma(100, 100, 0.25, 0.05, 0.0, 0.2)
    assert atm > bs_gamma(100, 80, 0.25, 0.05, 0.0, 0.2)
    assert atm > bs_gamma(100, 120, 0.25, 0.05, 0.0, 0.2)


def test_gamma_falls_with_time_to_expiry():
    # ATM gamma scales ~ 1/sqrt(T)
    g_short = bs_gamma(100, 100, 0.05, 0.05, 0.0, 0.2)
    g_long = bs_gamma(100, 100, 1.0, 0.05, 0.0, 0.2)
    assert g_short > g_long
    # ~1/sqrt(T) scaling, with a small drift because N'(d1) also moves with T
    assert g_short / g_long == pytest.approx(math.sqrt(1.0 / 0.05), rel=0.10)


def test_gamma_vanishes_far_from_the_money_and_at_expiry():
    assert bs_gamma(100, 50, 0.05, 0.05, 0.0, 0.2) < 1e-6
    assert bs_gamma(100, 200, 0.05, 0.05, 0.0, 0.2) < 1e-6
    assert bs_gamma(100, 100, 0.0, 0.05, 0.0, 0.2) == 0.0


def test_put_call_parity():
    S, K, T, r, q, sigma = 100, 100, 0.5, 0.05, 0.02, 0.25
    call = bs_price(S, K, T, r, q, sigma, "call")
    put = bs_price(S, K, T, r, q, sigma, "put")
    assert call - put == pytest.approx(
        S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-9
    )


def test_delta_call_minus_put():
    # delta_call - delta_put = exp(-qT)
    assert bs_delta(100, 100, 0.5, 0.05, 0.02, 0.25, "call") - bs_delta(
        100, 100, 0.5, 0.05, 0.02, 0.25, "put"
    ) == pytest.approx(math.exp(-0.02 * 0.5), abs=1e-9)


def test_price_at_expiry_is_intrinsic():
    assert bs_price(105, 100, 0.0, 0.05, 0.0, 0.2, "call") == 5.0
    assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, "put") == 5.0
    assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, "call") == 0.0


def test_invalid_kind_raises():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "straddle")


def test_vectorised_gamma():
    strikes = np.array([90.0, 100.0, 110.0])
    g = bs_gamma(100, strikes, 0.25, 0.05, 0.0, 0.2)
    assert g.shape == (3,)
    assert np.all(g > 0)
    assert g[1] == max(g)
