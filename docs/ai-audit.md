# AI Assistance Audit Log

Engines used during construction: **Claude (via Freebuff / Buffy coding agent)** for
scaffolding, review and debugging. All numerical results in `SUBMISSION.md` were
produced by running the committed code; every bug below was found by a measurement
that contradicted the code, not by inspection alone.

## 1. Government quotes written as clean prices into a `dirty_price` column

The simulator initially wrote `fair_clean()` straight into `dirty_price`. The curve
fit therefore absorbed up to two points of accrued interest as curve shape.

**Diagnosis:** fitted zero rates read 5.96% at 6M against a latent 3.98%, while the
long end matched to 1 bp — a shape error, not a level error. Comparing the residual
against accrued interest per bond made the correlation obvious.

**Fix:** `dirty = clean + accrued(bond)` in `scripts/make_sample.py`. The fit then
reproduced the latent curve to within 1 bp across 0.5–30Y.

## 2. Credit curves fitted to implied parallel spreads

The first implementation bootstrapped a per-bond implied parallel spread and fitted
NSS through those points. Implied spreads are duration-weighted averages of a sloped
curve, so the fit systematically understated long-dated spreads.

**Diagnosis:** a tenor-bucketed error table showed bias growing from −0.02 at 0–3Y to
**+0.73 price points at 18–30Y** — the signature of a flattened curve, not of noise.

**Fix:** fit each bucket's NSS curve directly to price residuals, then estimate
sector/size premia from the DV01-converted residuals and refit. Corporate bias fell
from +0.16 to −0.00007 and MAE from 0.29 to 0.054.

## 3. `days_since_trade` in the residual-scale feature vector

The AI-generated plan put `days_since_trade` among the scale covariates. It is
unidentified: every calibration quote has zero staleness, so the LP is free to assign
that coefficient any weight, and any stale book bond then gets a scale of
`exp(arbitrary × 60)`.

**Fix:** removed it. Replaced with two covariates that are identified and actually
predict error — the bucket's liquid quote count and a fallback flag. Recorded here
rather than shipped because the defect is invisible on the sample data and only
appears on instruments with a stale mark.

## 4. Per-rating conformal quantiles at 15 calibration points per bucket

Enabling Mondrian quantiles with a free-sign scale model gave **0.365 coverage at a
nominal 90% for the AA bucket**, while AAA over-covered at 0.925.

**Diagnosis:** the scale model had learned a positive coefficient on `log(size)` from
noise, so small AA book bonds received *smaller* scales than their calibration peers.
Two independent defects: an unconstrained sign and a quantile estimated from too few
points.

**Fix:** bound the scale coefficients to the signs a desk would defend (rising in
tenor and rating, falling in size and quote depth), require 30 calibration points
before a group quantile is used at all, and pool each group quantile toward the global
one by `n/(n+30)`. Marginal coverage moved from 0.777 to 0.895 and the per-bucket
range from 0.37–0.93 to 0.85–0.95.

## 5. Coupon schedules rebuilt twice per bond

`price_book` called `padded_cashflows` (one schedule walk) and then
`accrued_interest` per bond (a second walk). For 5,000 bonds this dominated runtime.

**Diagnosis:** `tests/test_perf.py` failed at 2.50 s against a 2 s budget; profiling
showed the time in `coupon_schedule`, called twice per instrument.

**Fix:** a single `bond_flows()` pass returning `(times, amounts, accrued)`; latency
fell to p50 0.76 s / p95 1.30 s for 5,000 bonds.
