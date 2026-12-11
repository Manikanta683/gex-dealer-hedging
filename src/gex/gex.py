"""Net dealer gamma exposure (GEX).

Sign convention (standard GEX literature, SpotGamma): dealers are
assumed net SHORT calls and net LONG puts (end users net long calls,
net short puts). Hence:

    gex_call(K) = -gamma(K) * OI_call(K) * spot^2     (negative)
    gex_put(K)  = +gamma(K) * OI_put(K)  * spot^2     (positive)

GEX is the dollar amount dealers must hedge for a 1% move in the
underlying: gamma * OI * 100 shares * spot^2 * 1% = gamma * OI * spot^2
(the 100 and the 1% cancel). Also reported: shares dealers must trade
per $1 move = gamma * OI * 100, with the same sign convention.

Positive total GEX  -> dealers long gamma: they sell rallies, buy dips
                       -> dampening / pinning.
Negative total GEX  -> dealers short gamma: they buy rallies, sell dips
                       -> amplification / trend days.

The true dealer position is not observable; this is a positioning
snapshot under the stated convention, not a prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .black_scholes import bs_gamma, bs_price


def add_greeks(chain, r=0.041, q=0.013):
    """Add Black-Scholes gamma and mid price to a chain DataFrame."""
    chain = chain.copy()
    chain["gamma"] = bs_gamma(
        chain["spot"].to_numpy(),
        chain["strike"].to_numpy(),
        chain["T"].to_numpy(),
        r,
        q,
        chain["iv"].to_numpy(),
    )
    chain["price"] = bs_price(
        chain["spot"].to_numpy(),
        chain["strike"].to_numpy(),
        chain["T"].to_numpy(),
        r,
        q,
        chain["iv"].to_numpy(),
        kind="call",
    )
    # puts need their own price; recompute per kind
    put_mask = chain["kind"].to_numpy() == "put"
    if put_mask.any():
        chain.loc[put_mask, "price"] = bs_price(
            chain.loc[put_mask, "spot"].to_numpy(),
            chain.loc[put_mask, "strike"].to_numpy(),
            chain.loc[put_mask, "T"].to_numpy(),
            r,
            q,
            chain.loc[put_mask, "iv"].to_numpy(),
            kind="put",
        )
    return chain


def per_strike_gex(chain):
    """Aggregate GEX by strike across expiries.

    Returns a DataFrame sorted by strike with: strike, oi_call, oi_put,
    gex_call, gex_put, net_gex (all $ per 1% move), shares_call,
    shares_put, net_shares (shares per $1 move).
    """
    chain = chain.copy()
    spot = float(chain["spot"].iloc[0])
    chain["gex_signed"] = np.where(
        chain["kind"] == "call",
        -chain["gamma"] * chain["open_interest"] * spot**2,
        chain["gamma"] * chain["open_interest"] * spot**2,
    )
    chain["shares_signed"] = np.where(
        chain["kind"] == "call",
        -chain["gamma"] * chain["open_interest"] * 100.0,
        chain["gamma"] * chain["open_interest"] * 100.0,
    )
    grouped = (
        chain.groupby(["strike", "kind"])[["gex_signed", "shares_signed", "open_interest"]]
        .sum()
        .reset_index()
    )
    piv = grouped.pivot(index="strike", columns="kind")
    out = pd.DataFrame(index=piv.index)
    out["oi_call"] = piv[("open_interest", "call")].fillna(0).astype(int)
    out["oi_put"] = piv[("open_interest", "put")].fillna(0).astype(int)
    out["gex_call"] = piv[("gex_signed", "call")].fillna(0.0)
    out["gex_put"] = piv[("gex_signed", "put")].fillna(0.0)
    out["shares_call"] = piv[("shares_signed", "call")].fillna(0.0)
    out["shares_put"] = piv[("shares_signed", "put")].fillna(0.0)
    out["net_gex"] = out["gex_call"] + out["gex_put"]
    out["net_shares"] = out["shares_call"] + out["shares_put"]
    out = out.reset_index().sort_values("strike").reset_index(drop=True)
    return out


def aggregate(per_strike):
    """Totals over the whole chain."""
    net = per_strike["net_gex"].to_numpy()
    return {
        "total_net_gex": float(net.sum()),
        "total_positive_gex": float(net[net > 0].sum()),
        "total_negative_gex": float(net[net < 0].sum()),
        "gross_gex": float(np.abs(net).sum()),
        "net_shares_per_dollar": float(per_strike["net_shares"].sum()),
        "n_strikes": int(len(per_strike)),
    }


def flip_point(per_strike):
    """Zero-GEX flip point: strike where cumulative net GEX crosses zero.

    Cumulative net GEX is summed from the lowest strike upward. Far
    out-of-the-money strikes carry near-zero gamma, so the first few
    cumulative values are sign noise ("dust") and must not define the
    flip. The flip is therefore the POSITIVE-to-NEGATIVE crossing at or
    after the cumulative peak — the point where dealer flow changes
    from long-gamma (pinning) to short-gamma (amplification). Returns
    None if cumulative GEX never goes positive then negative.
    """
    strikes = per_strike["strike"].to_numpy(dtype=float)
    cum = np.cumsum(per_strike["net_gex"].to_numpy(dtype=float))
    if len(cum) < 2:
        return None
    peak_idx = int(np.argmax(cum))
    if cum[peak_idx] <= 0:
        return None
    for i in range(max(1, peak_idx), len(cum)):
        if cum[i - 1] > 0 and cum[i] < 0:
            frac = cum[i - 1] / (cum[i - 1] - cum[i])
            return float(strikes[i - 1] + frac * (strikes[i] - strikes[i - 1]))
    return None


def pin_zones(per_strike, spot, top_n=3):
    """Pinning (large positive GEX) and amplification (large negative GEX) strikes."""
    table = per_strike.copy()
    pos = table[table["net_gex"] > 0].sort_values("net_gex", ascending=False)
    neg = table[table["net_gex"] < 0].sort_values("net_gex", ascending=True)
    near_spot = table.iloc[(table["strike"] - spot).abs().argsort()[:5]]
    nearest_pin = near_spot[near_spot["net_gex"] > 0]
    return {
        "max_positive_strike": float(pos["strike"].iloc[0]) if len(pos) else None,
        "max_positive_gex": float(pos["net_gex"].iloc[0]) if len(pos) else 0.0,
        "max_negative_strike": float(neg["strike"].iloc[0]) if len(neg) else None,
        "max_negative_gex": float(neg["net_gex"].iloc[0]) if len(neg) else 0.0,
        "nearest_pin_strike": (
            float(nearest_pin["strike"].iloc[0]) if len(nearest_pin) else None
        ),
        "top_positive": [
            {"strike": float(r.strike), "net_gex": float(r.net_gex)}
            for r in pos.head(top_n).itertuples()
        ],
        "top_negative": [
            {"strike": float(r.strike), "net_gex": float(r.net_gex)}
            for r in neg.head(top_n).itertuples()
        ],
    }


def next_day_read(agg, flip, pins, spot):
    """Positioning read for the next session — a read, not a prediction.

    Regime logic:
      * total net GEX strongly positive (>25% of gross) -> PINNING:
        dealers long gamma, fade moves, expect a contained day.
      * total net GEX strongly negative (<-25% of gross) -> AMPLIFICATION:
        dealers short gamma, chase moves, expect an expansive day.
      * otherwise -> MIXED: no dominant dealer flow.
    """
    gross = agg["gross_gex"] or 1.0
    ratio = agg["total_net_gex"] / gross
    if ratio > 0.25:
        regime = "PINNING"
        logic = (
            "Dealers are net long gamma: a rally forces dealer selling "
            "and a dip forces dealer buying, so moves get faded and price "
            "is drawn toward the high-positive-GEX strikes."
        )
    elif ratio < -0.25:
        regime = "AMPLIFICATION"
        logic = (
            "Dealers are net short gamma: a rally forces dealer buying "
            "and a dip forces dealer selling, so moves get chased and "
            "price can run away from the high-negative-GEX strikes."
        )
    else:
        regime = "MIXED"
        logic = (
            "Positive and negative dealer gamma roughly balance; no "
            "dominant dealer flow, so positioning gives no strong read."
        )
    if flip is not None:
        side = "above" if spot > flip else "below"
        logic += (
            f" Spot ${spot:,.2f} sits {side} the zero-GEX flip point "
            f"(${flip:,.2f}): a move through the flip would change the "
            "sign of dealer flow."
        )
    return {
        "regime": regime,
        "net_gex_ratio": float(ratio),
        "logic": logic,
        "disclaimer": (
            "Positioning snapshot under the standard dealer-position "
            "assumption, not a forecast. GEX says where hedging flow "
            "pushes, not where price will go."
        ),
    }
