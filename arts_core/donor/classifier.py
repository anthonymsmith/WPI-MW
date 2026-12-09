"""
arts_core.donor.classifier — pure donor-prospect classification helpers.

Generic math/logic extracted from the MW client's DonorClassifier.py
script in Phase 1 step 10. These functions carry no MW-specific values
and no I/O; they operate on DataFrames and rows and return the same.

The tranche weights (T1-T6_WEIGHTS) and thresholds (MAJOR_DONOR_LIFETIME,
PRIME_RECENCY_MONTHS, etc.) are MW-tuned calibrations and stay on the
client side. See priors.mw for importable seeds new clients can
reference when calibrating their own donor model.

Public API:
    _norm_name(s)                               — name normalization
    _best_match(name, candidates, cutoff=0.60)  — fuzzy name match
    _last_gift_season_endpoint(last_date, giving_season)
    _compute_donor_due(row, today)              — seasonal due score
    _propensity_score(frame, components, logger=None)
                                                — weighted multi-factor score

The leading underscore is kept for compatibility with existing MW
call sites. Phase 2 cleanup may rename to public forms.
"""

import difflib
import re

import numpy as np
import pandas as pd


# Giving-season month definitions — Fall = Aug-Jan, Spring = Feb-Jul
FALL_MONTHS = {8, 9, 10, 11, 12, 1}
_FALL_MONTHS = FALL_MONTHS  # legacy alias


def _norm_name(s):
    """Lowercase, collapse internal whitespace, strip — for cross-source name matching.

    Patron rosters (from Salesforce or other sources) and donor lists both
    carry raw AccountName strings whose casing and whitespace can differ.
    Normalizing both sides before any set/merge closes silent-drop gaps.
    """
    if pd.isna(s):
        return ''
    return re.sub(r'\s+', ' ', str(s)).strip().lower()


def _best_match(name, candidates, cutoff=0.60):
    """Return (best_match, score) for `name` against `candidates`, or ('', 0.0)."""
    hits = difflib.get_close_matches(name, candidates, n=1, cutoff=cutoff)
    if not hits:
        return '', 0.0
    score = difflib.SequenceMatcher(None, name.lower(), hits[0].lower()).ratio()
    return hits[0], round(score, 2)


def _last_gift_season_endpoint(last_date, giving_season):
    """Return the endpoint of the season that contains the last gift date.

    Staggered season endpoints: Fall = Jan 31, Spring = Jul 31. The
    returned Timestamp is the end of the season that covered the gift.
    """
    y, m = last_date.year, last_date.month
    if giving_season == 'Fall':
        return pd.Timestamp(y + 1, 1, 31) if m >= 8 else pd.Timestamp(y, 1, 31)
    else:  # Spring
        if 2 <= m <= 7:
            return pd.Timestamp(y, 7, 31)
        elif m >= 8:
            return pd.Timestamp(y, 7, 31)
        else:
            return pd.Timestamp(y - 1, 7, 31)   # Jan is off-season for Spring


def _compute_donor_due(row, today):
    """Compute (SeasonsMissed, _DonorDueScore) for one patron row.

    Looks at GivingSeason (Fall / Spring / Both / Mixed), LastDonationDate,
    and MonthsSinceLastDonation. Returns a 2-field Series.

    Scoring:
      - Mixed/Both: annual cadence, score = max(0, 1 - months_since / 18)
      - Fall/Spring: count completed season endpoints after last gift;
        0 missed → 0.1 or 0.7 (in-season) ; 1 missed → 0.9 ; 2+ → 1.0
    """
    giving_season = row.get('GivingSeason', 'Mixed')
    last_date = row.get('LastDonationDate')
    months_since = row.get('MonthsSinceLastDonation', 9999)

    if pd.isna(last_date) or giving_season in ('Mixed', 'Both'):
        # No single season — use annual cadence
        years_missed = int(months_since // 12) if months_since < 9999 else np.nan
        return pd.Series({'SeasonsMissed': years_missed,
                          '_DonorDueScore': max(0.0, 1.0 - months_since / 18.0)})

    ep_month = 1 if giving_season == 'Fall' else 7
    last_ep = _last_gift_season_endpoint(last_date, giving_season)

    # Count completed season endpoints after the donor's last gift season
    missed = sum(
        1 for yr in range(last_ep.year, today.year + 2)
        if last_ep < pd.Timestamp(yr, ep_month, 31) <= today
    )

    if missed == 0:
        # Are we currently inside their giving season?
        in_season = (giving_season == 'Fall' and (today.month >= 8 or today.month == 1)) or \
                    (giving_season == 'Spring' and 2 <= today.month <= 7)
        score = 0.7 if in_season else 0.1
    elif missed == 1:
        score = 0.9
    else:
        score = 1.0

    return pd.Series({'SeasonsMissed': float(missed), '_DonorDueScore': score})


def _propensity_score(frame, components, logger=None):
    """Return a 0-100 score: weighted sum of min-max normalized inputs.

    `components` is a list of (column_name, weight) tuples, weights
    summing to 1.0 (or close). NaN values are replaced with the tranche
    median before normalization. When all values in a component are
    equal, that component contributes 0.5 × weight. Missing columns
    are skipped with a warning (via `logger`, if supplied) — their
    weight is redistributed proportionally across present components.
    """
    if frame.empty:
        return pd.Series(dtype=float)

    present = [(col, w) for col, w in components if col in frame.columns]
    missing = [(col, w) for col, w in components if col not in frame.columns]
    if logger is not None:
        for col, _ in missing:
            logger.warning(
                '_propensity_score: column %r not in data — skipped.',
                col,
            )

    # Redistribute weight of missing columns proportionally
    total_w = sum(w for _, w in present) or 1.0
    score = pd.Series(0.0, index=frame.index)
    for col, weight in present:
        s = frame[col].copy()
        s = s.fillna(s.median() if s.notna().any() else 0.0)
        lo, hi = s.min(), s.max()
        if hi > lo:
            s = (s - lo) / (hi - lo)
        else:
            s = pd.Series(0.5, index=frame.index)
        score += (weight / total_w) * s
    return (score * 100).round(1)
