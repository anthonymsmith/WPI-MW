"""
HierarchyBucket — one level of the forecast's fallback hierarchy.

Phase 0 step 6 of the arts-core extraction. The forecast's hierarchy
list was previously a list of 3-tuples inside predict_model_a; this
dataclass gives the tuples named fields and a stable shape so each
client's hierarchy can be defined declaratively in its own module
(see mw_hierarchy.py for MW's instance).

In Phase 1 this dataclass moves to arts-core and the hierarchy-builder
functions (build_hierarchy_models, predict_model_a) iterate client-
supplied buckets instead of hardcoding WA_p/WA_f1/WA_f2/… bucket keys.
For Phase 0 the fields capture only what the current hierarchy tuple
carries; additional fields (keys, min_n, shrink_prior) come in Phase 1
when buckets become fully config-driven.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HierarchyBucket:
    """One bucket in the forecast's fallback hierarchy.

    Fields:
      wa_col        Column name in the forecast DataFrame holding the
                    weighted average for this bucket (e.g. 'WA_p', 'WA_f1').
      label         Human-readable FallbackLevel label attached to the
                    prediction when this bucket is the first with a
                    non-null value (e.g. 'F2 (Class+Venue+Genre)').
      sf_eligible   Whether this bucket participates in the "× SF ratio"
                    variant when more-specific WA_* buckets are missing.
                    Only False for layers that are already SubGenre-
                    specific (Primary) or venue-wide proxies (F3a/F3b/F4).
    """
    wa_col: str
    label: str
    sf_eligible: bool
