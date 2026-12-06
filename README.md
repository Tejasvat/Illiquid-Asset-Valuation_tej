# Illiquid Asset Valuation & Uncertainty Calibration

Deterministic pricing engine for non-actively traded fixed-income instruments. Each
valuation is a point estimate **and** a conformal prediction interval with a
finite-sample coverage guarantee.

The engine is data-agnostic. It knows nothing about the shipped sample: no price,
yield, spread or error value appears anywhere in `src/`, and there is no table keyed
by instrument id, CUSIP or rating. Every level — the discount curve, seven credit
spread curves, sector and size premia, the residual-scale surface, the conformal
quantiles — is estimated from the quotes supplied at run time.

## Run it

```bash
make run                          # or: uv run python -m illiquid.cli run --in data --out out
```

Builds the environment from the committed `uv.lock`, prices 1,200 illiquid bonds,
prints an accuracy/coverage table and writes `out/report.json`. Under three minutes
end to end (typical: ~25 s including dependency sync).

```bash
make test                         # full suite: unit, invariant, generalization, edge, perf
make bench                        # 5-market accuracy benchmark + 5,000-bond latency
docker build -t illiquid-valuation . && docker run --rm illiquid-valuation
make ui                           # local valuation desk at http://127.0.0.1:8000
```

### Local UI

`make ui` fits the market once at start-up and serves a four-page desk over the same
engine (`python -m illiquid.ui`). It is stdlib HTTP only — no web framework, no extra
dependency, and it never recomputes a fit per request.

| page | what it reads |
|---|---|
| `index.html` | book-level accuracy, per-rating coverage, interval calibration |
| `valuate.html` | `POST /api/valuate` — one instrument, three prediction intervals |
| `performance.html` | out-of-sample error distribution and coverage vs. nominal |
| `audit.html` | fitted model configuration, `docs/ai-audit.md`, run log |

Endpoints: `GET /api/summary`, `GET /api/book`, `GET /api/audit`, `GET /api/health`,
`POST /api/valuate` (`{instrument_id, coupon, maturity, rating, sector, size,
frequency, day_count}`). Interface pages use the Tailwind Play CDN, so the browser
needs network access for styling; the numbers always come from the local engine.

## Input contract

`--in` points at a directory containing:

| file | contents |
|---|---|
| `govt_quotes.csv` | liquid government quotes used to fit the risk-free curve |
| `corp_quotes.csv` | liquid corporate quotes used to fit the credit surface |
| `book.csv` | the illiquid instruments to value |
| `truth.csv` | optional reference clean prices, read **only** by `evaluate.py` |

Columns: `instrument_id, as_of, issue_date, maturity, coupon, frequency, day_count,
currency, rating, sector, size, dirty_price` (quotes) plus `last_trade_date,
last_trade_price` (book). Vendor spellings are resolved by a structural alias map
(`cusip` → `instrument_id`, `Price` → `dirty_price`, …); an unknown column, a missing
rating, a duplicate id, a non-finite price or an unsupported term structure is a hard
`SchemaError`, never a silent default. Files can also be passed explicitly with
`--govt/--corp/--book/--truth`.

## Pipeline

1. **Risk-free curve.** Nelson-Siegel-Svensson fitted to government dirty prices by
   least squares with a positive-forward penalty; falls back to a monotone bootstrap
   through the quotes' own yields if the fit is not arbitrage-free.
2. **Credit surface.** One NSS spread curve per rating bucket, fitted to **price**
   residuals (not implied spreads — those are duration-weighted averages and bias
   long-dated valuations). Sector and issue-size premia are then estimated by least
   squares on the residual spread and the buckets refitted with them in place. A thin
   bucket falls back to interpolation across the rating ladder.
3. **Pricing.** `PV = Σ c_i · exp(−(z(t_i) + s(t_i) + δ) · t_i)` on the instrument's
   own day count and schedule; `clean = dirty − accrued`. Conventions: 30/360 US,
   ACT/365F, ACT/ACT ISDA, semi-annual with month-end rolling.
4. **Uncertainty.** Liquid quotes are split three ways on a stable hash: surface fit
   (65%), residual-scale fit (14%), conformal quantile (21%). The scale model is a
   pinball-loss linear program over `[1, log tenor, rating, log size, log quote depth,
   fallback]` with the sign prior a desk would defend; quantiles are per rating with
   partial pooling toward the global one.

## Measured results

1,200 book bonds, 1,200 corporate quotes, 20 government quotes, median of 4 unseen
seeds (i5-12500H, Python 3.12.2, `OMP_NUM_THREADS=1`):

| metric | value |
|---|---|
| MAE | **0.106** price points per 100 notional |
| bias | +0.02 |
| coverage @ 80 / 90 / 95% | **0.788 / 0.895 / 0.948** |
| 90% coverage per rating bucket | 0.850 – 0.948 |
| 5,000-bond pricing latency | p50 0.76 s · p95 1.30 s · p99 1.31 s |

## Layout

```
src/illiquid/
  schema.py        input contract, alias resolution, strict validation
  conventions.py   day counts, coupon schedules, accrued interest
  curve.py         NSS fit, discount curve, bootstrap fallback
  credit.py        spread surface, rating-ladder fallback
  engine.py        vectorised pricing, brackets, YTM round trip
  calibration.py   pinball-loss LP for the residual scale
  uncertainty.py   split / normalised / Mondrian conformal
  report.py        accuracy, coverage, width diagnostics
  evaluate.py      scoring against reference prices (only truth reader)
  pipeline.py      orchestration + price_portfolio() for a future UI
  cli.py           run / bench
  ui.py            local desk: static pages + JSON API (stdlib only)
ui/                      four-page desk (Overview, Valuate, Performance, Audit)
scripts/make_sample.py   seeded market simulator (independent implementation)
tests/                   invariant, generalization, edge-case and perf suites
```

`price_portfolio({"govt_quotes": …, "corp_quotes": …, "book": …, "seed": 0})` returns the
same JSON payload the CLI writes, so a UI can be layered on without touching the engine.
