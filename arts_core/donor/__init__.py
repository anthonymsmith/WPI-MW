"""
arts_core.donor — donor-prospect classification primitives.

Pure math + logic for scoring donor prospects into tranches. The
weights and thresholds that drive tranche assignment are client-
specific and belong on the client config (seeds available in
priors.mw.DONOR_* constants).
"""

from .classifier import (
    FALL_MONTHS,
    _best_match,
    _compute_donor_due,
    _last_gift_season_endpoint,
    _norm_name,
    _propensity_score,
)

__all__ = [
    "FALL_MONTHS",
    "_best_match",
    "_compute_donor_due",
    "_last_gift_season_endpoint",
    "_norm_name",
    "_propensity_score",
]
