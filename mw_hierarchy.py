"""
Music Worcester's forecast fallback hierarchy.

Phase 0 step 6: MW's hierarchy — previously a list of 3-tuples
embedded in predict_model_a — now lives here as a typed list of
HierarchyBucket objects. The list is wired into MW_CONFIG.hierarchy
and consumed by forecast_2526_comparison.predict_model_a.

Design notes:
  - Order is priority — the first WA_* column with a non-null value
    wins when combine_first is applied.
  - Primary_SF (WA_psf) and Repeat (WA_rep) are special-cased before
    this list (always tried first).
  - F5 (EventClass) is appended dynamically by the builder when the
    coarsest fallback has enough observations.
  - sf_eligible=True means the bucket participates in the "× SF ratio"
    variant when Primary/F1 are missing. Only F1-F3 qualify; F3a/F3b/F4
    are already venue-type-level averages where a ratio adjustment
    isn't appropriate.
"""

from arts_core.forecast.hierarchy import HierarchyBucket


MW_HIERARCHY = [
    HierarchyBucket('WA_p',   'Primary (Class+Venue+LoB+SubGenre)', False),
    HierarchyBucket('WA_f1',  'F1 (Class+Venue+SubGenre)',          True),
    HierarchyBucket('WA_f2',  'F2 (Class+Venue+Genre)',             True),
    HierarchyBucket('WA_f3',  'F3 (Class+Venue)',                   True),
    HierarchyBucket('WA_f3a', 'F3a (Class+VenueType+SubGenre)',     False),
    HierarchyBucket('WA_f3b', 'F3b (Class+VenueType)',              False),
    HierarchyBucket('WA_f4',  'F4 (SubGenre)',                      False),
]
