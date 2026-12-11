"""End-to-end GEX analysis: chain -> per-strike GEX -> levels -> outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .gex import aggregate, flip_point, next_day_read, per_strike_gex, pin_zones


def run_analysis(chain, out_dir):
    """Compute GEX levels and write CSV / plot / summary JSON.

    ``chain`` must already carry gamma (see ``add_greeks``).
    Returns the summary dict.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spot = float(chain["spot"].iloc[0])
    as_of = str(chain["as_of"].iloc[0])
    source = str(chain["source"].iloc[0])
    expiries = sorted(chain["expiry"].unique().tolist())

    table = per_strike_gex(chain)
    table["cum_net_gex"] = np.cumsum(table["net_gex"].to_numpy())
    agg = aggregate(table)
    flip = flip_point(table)
    pins = pin_zones(table, spot)
    read = next_day_read(agg, flip, pins, spot)

    table.to_csv(out_dir / "gex_profile.csv", index=False)
    _plot(table, spot, flip, out_dir / "gex_profile.png")

    summary = {
        "as_of": as_of,
        "spot": spot,
        "source": source,
        "expiries": expiries,
        "total_net_gex_usd_per_pct": agg["total_net_gex"],
        "total_positive_gex": agg["total_positive_gex"],
        "total_negative_gex": agg["total_negative_gex"],
        "gross_gex": agg["gross_gex"],
        "net_shares_per_dollar": agg["net_shares_per_dollar"],
        "n_strikes": agg["n_strikes"],
        "flip_point": flip,
        "max_positive_strike": pins["max_positive_strike"],
        "max_positive_gex": pins["max_positive_gex"],
        "max_negative_strike": pins["max_negative_strike"],
        "max_negative_gex": pins["max_negative_gex"],
        "nearest_pin_strike": pins["nearest_pin_strike"],
        "top_positive": pins["top_positive"],
        "top_negative": pins["top_negative"],
        "regime": read["regime"],
        "net_gex_ratio": read["net_gex_ratio"],
        "read_logic": read["logic"],
        "disclaimer": read["disclaimer"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _plot(table, spot, flip, path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    colors = np.where(table["net_gex"] >= 0, "#2ca02c", "#d62728")
    ax1.bar(table["strike"], table["net_gex"] / 1e9, color=colors, width=4.0)
    ax1.axvline(spot, color="black", linestyle="--", label=f"Spot ${spot:,.2f}")
    if flip is not None:
        ax1.axvline(flip, color="purple", linestyle=":", label=f"Flip ${flip:,.2f}")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_ylabel("Net GEX ($bn per 1% move)")
    ax1.set_title("Net dealer GEX by strike (green = pinning, red = amplification)")
    ax1.legend()
    ax2.plot(table["strike"], table["cum_net_gex"] / 1e9, color="steelblue")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.axvline(spot, color="black", linestyle="--")
    if flip is not None:
        ax2.axvline(flip, color="purple", linestyle=":")
    ax2.set_xlabel("Strike")
    ax2.set_ylabel("Cumulative net GEX ($bn)")
    ax2.set_title("Cumulative net GEX (flip point = zero crossing)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def format_summary(summary):
    """Human-readable one-page summary."""
    bn = lambda x: f"${x / 1e9:+,.2f}bn"
    lines = [
        f"GEX — SPY, as of {summary['as_of']} (chain: {summary['source']}, "
        f"spot ${summary['spot']:,.2f}, expiries {', '.join(summary['expiries'])})",
        f"Total net GEX: {bn(summary['total_net_gex_usd_per_pct'])} per 1% move "
        f"({bn(summary['total_positive_gex'])} / {bn(summary['total_negative_gex'])})",
        f"Regime: {summary['regime']} (net/gross {summary['net_gex_ratio']:+.2f})",
        f"Zero-GEX flip point: "
        f"${summary['flip_point']:,.2f}" if summary["flip_point"] is not None else "Zero-GEX flip point: none in range",
        f"Strongest pin strike: ${summary['max_positive_strike']:,.0f} "
        f"({bn(summary['max_positive_gex'])})",
        f"Strongest amplification strike: ${summary['max_negative_strike']:,.0f} "
        f"({bn(summary['max_negative_gex'])})",
        f"Nearest pin strike to spot: "
        f"${summary['nearest_pin_strike']:,.0f}" if summary["nearest_pin_strike"] is not None else "Nearest pin strike to spot: none",
        f"Dealer flow per $1 move: {summary['net_shares_per_dollar']:+,.0f} shares",
        f"Read: {summary['read_logic']}",
        f"Note: {summary['disclaimer']}",
    ]
    return "\n".join(lines)
