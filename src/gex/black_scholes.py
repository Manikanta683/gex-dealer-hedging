"""Black-Scholes pricing and Greeks.

Gamma is identical for calls and puts in Black-Scholes and is always
positive for a long option. All functions accept scalars or numpy
arrays. At expiry (T <= 0) or zero volatility, prices fall back to
intrinsic value and gamma/delta are 0 (gamma at expiry is a Dirac
delta in theory; 0 is the usable convention here and is documented).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1(S, K, T, r, q, sigma):
    """Black-Scholes d1, guarded against T/sigma <= 0."""
    T_safe = np.maximum(np.asarray(T, dtype=float), 1e-12)
    sig_safe = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.log(S / K) + (r - q + 0.5 * sig_safe**2) * T_safe) / (
            sig_safe * np.sqrt(T_safe)
        )


def _d2(S, K, T, r, q, sigma):
    return _d1(S, K, T, r, q, sigma) - np.maximum(
        np.asarray(sigma, dtype=float), 1e-12
    ) * np.sqrt(np.maximum(np.asarray(T, dtype=float), 1e-12))


def _live(T, sigma):
    return (np.asarray(T, dtype=float) > 0) & (np.asarray(sigma, dtype=float) > 0)


def bs_price(S, K, T, r, q, sigma, kind="call"):
    """Black-Scholes price. kind: 'call' or 'put'."""
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    live = _live(T, sigma)
    d1 = _d1(S, K, T, r, q, sigma)
    d2 = _d2(S, K, T, r, q, sigma)
    disc = np.exp(-np.asarray(r, dtype=float) * np.asarray(T, dtype=float))
    fwd = np.exp(-np.asarray(q, dtype=float) * np.asarray(T, dtype=float))
    if kind == "call":
        value = S * fwd * norm.cdf(d1) - K * disc * norm.cdf(d2)
        intrinsic = np.maximum(S - K, 0.0)
    elif kind == "put":
        value = K * disc * norm.cdf(-d2) - S * fwd * norm.cdf(-d1)
        intrinsic = np.maximum(K - S, 0.0)
    else:
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return np.where(live, value, intrinsic)


def bs_delta(S, K, T, r, q, sigma, kind="call"):
    """Black-Scholes delta (per share, per $1 move in the underlying)."""
    S = np.asarray(S, dtype=float)
    live = _live(T, sigma)
    d1 = _d1(S, K, T, r, q, sigma)
    fwd = np.exp(-np.asarray(q, dtype=float) * np.asarray(T, dtype=float))
    if kind == "call":
        value = fwd * norm.cdf(d1)
        intrinsic = np.where(np.asarray(S, dtype=float) > np.asarray(K, dtype=float), 1.0, 0.0)
    elif kind == "put":
        value = fwd * (norm.cdf(d1) - 1.0)
        intrinsic = np.where(np.asarray(S, dtype=float) < np.asarray(K, dtype=float), -1.0, 0.0)
    else:
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return np.where(live, value, intrinsic)


def bs_gamma(S, K, T, r, q, sigma):
    """Black-Scholes gamma (per share, per $1 move). Same for calls/puts.

    gamma = exp(-qT) * N'(d1) / (S * sigma * sqrt(T))
    """
    S = np.asarray(S, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    live = _live(T, sigma)
    d1 = _d1(S, K, T, r, q, sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.exp(-np.asarray(q, dtype=float) * T) * norm.pdf(d1) / (
            S * np.maximum(sigma, 1e-12) * np.sqrt(np.maximum(T, 1e-12))
        )
    return np.where(live, value, 0.0)
