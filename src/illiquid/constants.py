"""Structural constants only.

Every number in this module is an identity (0, 1, 100 par), an arithmetic base of
a market convention (360 for 30/360, 365 for ACT/365F), a solver tolerance or an
iteration cap.  No price, yield, spread, residual or market level is stored here
and none is stored anywhere else in ``src/``.  Every fitted quantity is estimated
from the input file on each run.
"""

# --- arithmetic identities -------------------------------------------------
PAR = 100.0

# --- day-count arithmetic bases -------------------------------------------
BASIS_30_360 = 360.0
BASIS_ACT = 365.0

# --- calendar --------------------------------------------------------------
MONTHS_IN_YEAR = 12
MAX_COUPON_PERIODS = 2000  # guard against pathological schedules

# --- solver tolerances and caps (engineering, not calibration) -------------
FIT_TOL = 1e-12
FIT_MAX_NFEV = 400
BRENT_TOL = 1e-12
FORWARD_GRID_POINTS = 40
CURVE_GRID_MAX_TENOR = 40.0
FORWARD_PENALTY_WEIGHT = 100.0

# --- design hyper-parameters (declared, not fitted) ------------------------
# Fraction of liquid corporate quotes held out to calibrate the conformal
# intervals.  Purely a sample-split choice.
CALIBRATION_FRACTION = 0.35
MIN_QUOTES_PER_BUCKET = 3
CONFIDENCE_LEVELS = (0.80, 0.90, 0.95)
SCALE_EXPONENT_CLIP = 12.0
