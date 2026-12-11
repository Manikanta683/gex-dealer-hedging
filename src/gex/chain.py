"""SPY options-chain data: live fetch (Yahoo Finance) + synthetic fallback.

LIVE FETCH STATUS — checked 2026-12-11 from this VM:
  * Yahoo v7 options endpoint (query1/query2, browser User-Agent):
    HTTP 401 Unauthorized, both hosts, no crumb.
  * Yahoo crumb endpoint (query1/v1/test/getcrumb): HTTP 404.
  * Yahoo chart API (v8, spot price): WORKS — SPY close $709.67.

So no live options chain is obtainable from this VM right now, and the
demo chain is SYNTHETIC. It is built around the REAL SPY close fetched
from the chart API, with a realistic IV smile and an OI profile peaked
near the money with bumps at round strikes. Every output file and the
README say so. The live-fetch code is kept (and tested for its failure
mode) so the analysis can run on a real chain the moment the endpoint
is reachable again.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date

import numpy as np
import pandas as pd

SPOT_FALLBACK = 709.67  # SPY close, fetched 2026-12-11 via Yahoo chart API
AS_OF = date(2026, 12, 11)
EXPIRIES = [("2026-12-18", 7), ("2027-01-15", 35)]  # (expiry, calendar days out)

_UA = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def fetch_spot(ticker="SPY"):
    """Spot close via Yahoo chart API (works from this VM)."""
    url = (
        f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
        "?range=1d&interval=1d"
    )
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.load(resp)
    return float(data["chart"]["result"][0]["meta"]["regularMarketPrice"])


def fetch_chain_yahoo(ticker="SPY", url=None):
    """Live options chain via Yahoo v7 options endpoint.

    Returns a DataFrame with columns: expiry, T, strike, kind, iv,
    open_interest, spot, as_of, source='yahoo'. Raises RuntimeError if
    the endpoint is unreachable/blocked (HTTP 401 observed 2026-12-11).
    """
    urls = [url] if url else [
        f"https://query1.finance.yahoo.com/v7/finance/options/{ticker}",
        f"https://query2.finance.yahoo.com/v7/finance/options/{ticker}",
    ]
    last_error = None
    for u in urls:
        try:
            req = urllib.request.Request(u, headers=_UA)
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.load(resp)
            result = data["optionChain"]["result"][0]
            spot = float(result["quote"]["regularMarketPrice"])
            rows = []
            for opt in result["options"]:
                expiry = opt["expirationDate"]
                # Yahoo gives expiration as epoch seconds; T in years.
                import datetime as _dt

                exp_date = _dt.datetime.fromtimestamp(expiry, _dt.timezone.utc).date()
                t = max((exp_date - AS_OF).days, 0) / 365.0
                for kind in ("calls", "puts"):
                    for c in opt.get(kind, []):
                        rows.append(
                            {
                                "expiry": str(exp_date),
                                "T": t,
                                "strike": float(c["strike"]),
                                "kind": "call" if kind == "calls" else "put",
                                "iv": float(c.get("impliedVolatility") or 0.0),
                                "open_interest": int(c.get("openInterest") or 0),
                                "spot": spot,
                                "as_of": str(AS_OF),
                                "source": "yahoo",
                            }
                        )
            return pd.DataFrame(rows)
        except Exception as exc:  # noqa: BLE001 - re-raised below as RuntimeError
            last_error = exc
    raise RuntimeError(
        "Yahoo options endpoint unreachable/blocked "
        f"(last error: {type(last_error).__name__}: {last_error}). "
        "Use synthetic_chain() instead."
    )


def synthetic_chain(spot=SPOT_FALLBACK, as_of=AS_OF, expiries=EXPIRIES, seed=42):
    """Realistic synthetic SPY chain around a real spot price.

    IV smile: iv = 0.17 + 2.0 * ln(K/S)^2 + 0.03 * max(-ln(K/S), 0)
    (put-side skew). OI: Gaussian hump centred on spot (sigma $45),
    x1.6 at $10 strikes, x2.2 at $25 strikes, mild tilt (calls heavier
    above spot, puts heavier below), lognormal noise (sigma 0.25),
    seeded for reproducibility. Front expiry carries full OI; the
    second expiry carries 55%.
    """
    rng = np.random.default_rng(seed)
    strikes = np.arange(600, 821, 5, dtype=float)
    rows = []
    for expiry, days in expiries:
        t = days / 365.0
        expiry_scale = 1.0 if days == min(d for _, d in expiries) else 0.55
        m = np.log(strikes / spot)
        iv = 0.17 + 2.0 * m**2 + 0.03 * np.maximum(-m, 0.0)
        base_oi = 30_000 * np.exp(-0.5 * ((strikes - spot) / 45.0) ** 2)
        round_mult = np.where(
            strikes % 25 == 0, 2.2, np.where(strikes % 10 == 0, 1.6, 1.0)
        )
        for kind, tilt in (("call", np.exp(0.6 * m)), ("put", np.exp(-0.6 * m))):
            noise = np.exp(rng.normal(0.0, 0.25, size=len(strikes)))
            oi = np.maximum(np.round(base_oi * round_mult * tilt * noise * expiry_scale), 50)
            for k, v, o in zip(strikes, iv, oi):
                rows.append(
                    {
                        "expiry": expiry,
                        "T": t,
                        "strike": float(k),
                        "kind": kind,
                        "iv": float(v),
                        "open_interest": int(o),
                        "spot": float(spot),
                        "as_of": str(as_of),
                        "source": "synthetic",
                    }
                )
    return pd.DataFrame(rows)
