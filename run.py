"""CLI: build the SPY GEX profile.

Tries the live Yahoo chain first; if the endpoint is blocked (HTTP 401
observed 2026-12-11), falls back to the clearly-labelled synthetic
chain built around the real SPY close from the chart API.

Usage:
    python run.py [--synthetic] [--outdir output] [--no-plot]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gex.analysis import format_summary, run_analysis  # noqa: E402
from gex.chain import AS_OF, fetch_chain_yahoo, fetch_spot, synthetic_chain  # noqa: E402
from gex.gex import add_greeks  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="SPY dealer GEX profile")
    parser.add_argument("--synthetic", action="store_true", help="force synthetic chain")
    parser.add_argument("--outdir", default="output", help="output directory")
    parser.add_argument("--no-plot", action="store_true", help="skip the PNG chart")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)

    chain = None
    if not args.synthetic:
        try:
            chain = fetch_chain_yahoo("SPY")
            print("Live Yahoo chain fetched.")
        except RuntimeError as exc:
            print(f"WARNING: live chain unavailable — {exc}")
    if chain is None:
        try:
            spot = fetch_spot("SPY")
            print(f"Real SPY close from Yahoo chart API: ${spot:,.2f}")
        except Exception as exc:  # noqa: BLE001
            spot = 709.67
            print(f"WARNING: spot fetch failed ({exc}); using fallback ${spot:,.2f}")
        chain = synthetic_chain(spot=spot, as_of=AS_OF)
        print("Using SYNTHETIC chain (labelled as such in all outputs).")

    chain = add_greeks(chain)
    chain_file = data_dir / f"spy_chain_{AS_OF}_({chain['source'].iloc[0]}).csv"
    chain.to_csv(chain_file, index=False)
    print(f"Chain saved: {chain_file} ({len(chain)} rows)")

    summary = run_analysis(chain, root / args.outdir)
    if args.no_plot:
        (root / args.outdir / "gex_profile.png").unlink(missing_ok=True)
    print()
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
