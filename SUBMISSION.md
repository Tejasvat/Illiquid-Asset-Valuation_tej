# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Tejasvat R
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BPS1148
**GitHub Repository Link:** https://github.com/Tejasvat/Illiquid-Asset-Valuation_tej
**Target Commit Hash:** f75c34f21ab708045afb425b9fcb4f6e335ad309

## 1. Problem Definition

Bonds that do not trade have no price, only an inference, and a single number is
unfalsifiable. The deliverable is therefore a point value *plus* an interval whose
coverage can be measured, produced from liquid observables and the instrument's own
conventions, without encoding any answer.

## 2. Solution Approach with usecase

A desk submits a book and receives, per bond, a clean price, a YTM and 80/90/95%
intervals in seconds.

1. Fit a risk-free zero curve to government quotes.
2. Estimate credit spread curves per rating from liquid corporates.
3. Discount each bond's own cash flows at `z(t) + s(t) + δ`.
4. Calibrate intervals on held-out liquid quotes.
5. Report prices, intervals and diagnostics.

**Trade-off:** a structural curve model instead of a learned price model — six
parameters per curve, monotone extrapolation, nothing to overfit — at the cost of
shape flexibility.

## 3. User Interface Design

None by design: `price_portfolio(request) -> payload` returns the same JSON the CLI
writes, so a front end can be added without touching the engine.

## 4. System Architecture & Technical Approach

**Mathematical formulation.** Spot curve
`z(t)=β0+β1(1−e^{−t/τ1})/(t/τ1)+β2[(1−e^{−t/τ1})/(t/τ1)−e^{−t/τ1}]+β3[(…τ2…)]`,
fitted by least squares on dirty prices with a positive-forward penalty and a
monotone-bootstrap fallback. Credit curves take the same form in spread space, fitted
to **price** residuals: an implied parallel spread is a duration-weighted average, so
fitting to it flattens the curve and biases long tenors by up to 0.73 points.
Intervals are split conformal: `q = ⌈(n+1)(1−α)⌉/n` quantile of normalised residuals,
so coverage ≥ 1−α holds in finite samples with no distributional assumption.

**Implementation.** Python 3.12, pinned `uv.lock`, numpy/scipy only. Cash flows form a
rectangular matrix discounted in one vectorised pass. The residual scale is a
pinball-loss linear program, hence convex and deterministic.

## 5. Invariants, Concurrency & Edge Conditions

Tested invariants: `D(0)=1`; positive, strictly decreasing discount factors; positive
forwards; a par bond prices to exactly 100; a zero-coupon to `100·D(T)`; YTM round trip
within `1e-9`; price monotone in spread and inside its yield bracket; coverage ≥
nominal on fresh draws; intervals contain their estimate; bit-identical output on
re-run. The engine is stateless, so it has no concurrency hazard by construction.

Edge cases tested: 3-day maturity, no remaining coupons, negative rates, empty and
single-quote buckets, leap-day coupons, 100-year tenors, NaN prices, duplicate ids,
missing ratings, unsupported term structures (rejected, never guessed).

**Anti-hardcoding.** No price, spread or error value exists in `src/`, and nothing is
keyed by instrument id. Tests build markets at run time, rename every identifier to a
UUID (prices must stay identical), perturb terms metamorphically, drop a whole rating
bucket and run inverted/low-rate/crisis regimes.

## 6. Empirical Benchmarks & Performance Metrics

1,200 bonds, 1,200 corporate and 20 government quotes, median of 4 unseen seeds.
Environment: Intel i5-12500H, 15.7 GB, Python 3.12.2, `OMP_NUM_THREADS=1`, container
equivalent (python:3.12-slim). Baseline assumption: fair value is a smooth function of
curve, rating, sector and size, with size- and tenor-dependent mark dispersion.

| Metric | Result |
|---|---|
| MAE / max error | **0.106** / 0.55 price points per 100 |
| Bias | +0.02 |
| Coverage @ 80/90/95% | **0.788 / 0.895 / 0.948** |
| 90% coverage per rating bucket | 0.850 – 0.948 |
| Latency, 5,000 bonds | p50 0.76 s, p95 1.30 s, p99 1.31 s |

## 7. Trade-Off Analysis & Scalability Limits

Fitting on prices weights long bonds more heavily — correct for valuation, noisier for
shape. Splitting liquid quotes three ways costs surface accuracy but buys honest
calibration. Per-bucket quantiles are pooled toward the global one; unpooled they
overfit at ~30 points per bucket.

At 10× (50,000 bonds) the bottlenecks are Python schedule construction and per-bucket
`least_squares`, both linear in book size. Remediation: a vectorised schedule kernel on
a numpy datetime grid, curve fits memoised per market snapshot, batched pricing across
dates — the discounting core is already O(N·K) with no per-bond Python work.

## 8. AI Assistance Audit Log

Claude via the Freebuff agent. Four defects it produced were caught by measurement;
full log in `docs/ai-audit.md`.

- Government quotes written as clean prices into a `dirty_price` column distorted the
  curve by 200 bp at the short end.
- A credit surface fitted to implied parallel spreads biased 18–30Y by +0.73 points.
- `days_since_trade` was proposed as a scale covariate though it is unidentified on the
  calibration set.
- Per-rating quantiles at 15 points per bucket gave 0.365 coverage at a nominal 90%;
  sign constraints plus partial pooling restored 0.895.
