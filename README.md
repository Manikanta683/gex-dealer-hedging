# gex-dealer-hedging

Net dealer gamma exposure (GEX) from an SPY options chain: where dealers
must buy or sell to stay hedged, why indices pin some days and run on
others. Model #1 from the quant-models carousel (David Arias, CFA).

## Layout

```
src/gex/
  black_scholes.py   BS price / delta / gamma (gamma identical for calls/puts)
  chain.py           live Yahoo chain fetch + synthetic chain generator
  gex.py             per-strike GEX, aggregation, flip point, pin zones, read
  analysis.py        end-to-end run: CSV + chart + summary JSON
tests/               25 pytest tests
run.py               CLI entry point
data/                the chain actually used (labelled by source)
output/              gex_profile.csv, gex_profile.png, summary.json
```

## Quickstart

```bash
pip install -r requirements.txt
pytest -q            # 25 tests
python run.py        # tries the live chain, falls back to synthetic
python run.py --synthetic --no-plot
```

## Method

Per-strike dealer GEX (standard convention, SpotGamma):

```
GEX = gamma * open_interest * spot^2        ($ per 1% move in the underlying)
```

i.e. gamma * OI * 100 shares * spot^2 * 1% — the 100 and the 1% cancel.
Also reported: shares dealers must trade per $1 move = gamma * OI * 100.

**Sign convention.** Dealers are assumed net SHORT calls and net LONG
puts (end users net long calls, net short puts), so call gamma enters
with a minus sign and put gamma with a plus sign:

- **Positive total GEX** — dealers long gamma: a rally forces dealer
  selling, a dip forces dealer buying. Moves get faded; price pins
  near high-positive-GEX strikes.
- **Negative total GEX** — dealers short gamma: a rally forces dealer
  buying, a dip forces dealer selling. Moves get chased; price can run
  away from high-negative-GEX strikes.

**Zero-GEX flip point.** Strike where cumulative net GEX (summed from
the lowest strike upward) crosses from positive to negative, after its
peak. Far out-of-the-money strikes carry near-zero gamma, so early
cumulative values are sign noise and are ignored. Above the flip,
dealer flow is net short-gamma (amplifying); below it, net long-gamma
(pinning). A move through the flip changes the sign of dealer flow.

**Rates used:** r = 4.1% (Fed funds ~4.00–4.25%), q = 1.3% (SPY yield).

## Data — read this first

**The chain is SYNTHETIC.** Checked 2026-12-11 from this VM: Yahoo's
v7 options endpoint returns HTTP 401 on query1 and query2 (browser
User-Agent, no crumb); the crumb endpoint 404s. The live-fetch code is
kept and tested for its failure mode, so a real chain can be used the
moment the endpoint is reachable again.

What is real: the SPY spot price, fetched live from Yahoo's chart API
at run time ($708.98 on the run below). What is synthetic: every strike's
IV and open interest — a realistic IV smile
(iv = 0.17 + 2.0·ln(K/S)² + 0.03·max(−ln(K/S), 0), put-side skew) and an
OI profile peaked near the money with bumps at $10/$25 round strikes,
seeded (seed 42) for reproducibility. Two expiries: 2026-12-18 (7 days)
and 2027-01-15 (35 days), strikes $600–$820 in $5 steps, 180 contracts.
Every output file is labelled `synthetic`.

## Results — SPY, 2026-12-11 (synthetic chain, real spot $708.98)

| Item | Value |
|---|---|
| Total net GEX | **−$0.13bn per 1% move** (+$0.55bn / −$0.68bn) |
| Regime | **MIXED** (net/gross −0.10) |
| Zero-GEX flip point | **$729.30** (spot sits below it) |
| Strongest pin strike | **$700 (+$0.27bn)** |
| Strongest amplification strike | **$710 (−$0.21bn)** |
| Nearest pin strike to spot | **$705** |
| Dealer flow per $1 move | −25,577 shares |

Top positive-GEX strikes: $700 (+$0.27bn), $715 (+$0.11bn), $695 (+$0.08bn).
Top negative-GEX strikes: $710 (−$0.21bn), $730 (−$0.14bn), $725 (−$0.12bn).

**Honest headline:** on this (synthetic) chain, positive and negative
dealer gamma roughly balance — no dominant dealer flow, so positioning
gives no strong read for the next session. The pin at $700 and the
amplification zone at $710 sit right around spot, which is exactly
where a MIXED read is expected: dealers fade small moves near $700 but
a push through the $729.30 flip point would flip the sign of their flow.
None of this is a prediction — see Limits.

![GEX profile](output/gex_profile.png)

## Limits — what GEX is not

- **A positioning snapshot, not a signal.** GEX says where hedging
  flow pushes, not where price will go. It says nothing about direction
  on its own; a MIXED read like this one says even less.
- **The dealer-position assumption is unverifiable here.** True dealer
  inventory is not public. The short-calls / long-puts convention is
  the industry standard, but if actual positioning differs, so does the
  sign of the read.
- **Synthetic chain.** IV and OI here are modelled, not observed. The
  flip point and pin zones move when real OI lands. Re-run on a live
  chain before quoting any level.
- **Single snapshot.** GEX changes as OI, spot, and time to expiry
  change; a level computed today can be stale by tomorrow's open.
- **Gamma is a Black-Scholes quantity.** It assumes constant vol and
  continuous hedging; real hedging is discrete, vol moves, and 0DTE
  gamma explodes near expiry in ways this smooths over.
