"""
Template forecast hierarchy for a new Nolichucky arts client.

To adapt:
  1. Rename this file to <client>_hierarchy.py
  2. Rename TEMPLATE_HIERARCHY to <CLIENT>_HIERARCHY
  3. Adjust bucket keys / topology if the client's taxonomy differs
     materially from MW's (e.g. no EventLoB variation, no EventRepeat
     series key)

The shape below is lifted from arts_core.priors.mw.DEFAULT_HIERARCHY_SHAPE
and is a safe starting point for most classical/choral presenters. The
Bayesian shrinkage in arts_core.forecast.models handles thin buckets
gracefully, so small-schedule clients inherit the same topology without
modification.

See arts_core.forecast.hierarchy for the HierarchyBucket dataclass and
arts_core.forecast.models.predict_model_a for how these buckets flow
through the prediction chain.
"""

from arts_core.forecast.hierarchy import HierarchyBucket
from arts_core.priors.mw import DEFAULT_HIERARCHY_SHAPE


# Convert the shape tuples to HierarchyBucket instances. The
# DEFAULT_HIERARCHY_SHAPE entries are (name, wa_col, label, sf_eligible).
TEMPLATE_HIERARCHY = [
    HierarchyBucket(wa_col=wa_col, label=label, sf_eligible=sf_eligible)
    for _name, wa_col, label, sf_eligible in DEFAULT_HIERARCHY_SHAPE
]


# ─── Chamber/classical client — simpler topology example ──────────────
# If this client's EventLoB is effectively a single value (e.g. all
# "Concert") and EventRepeat isn't a strong series key yet, the
# (Class, Venue, SubGenre) dimension carries more weight than the
# default (Class, Venue, LoB, SubGenre) primary bucket. A chamber
# client's hierarchy might look like:
#
# TEMPLATE_HIERARCHY = [
#     HierarchyBucket(wa_col='WA_p',   label='Primary (Class+Venue+SubGenre)',  sf_eligible=False),
#     HierarchyBucket(wa_col='WA_f1',  label='F1 (Class+Venue+Genre)',          sf_eligible=True),
#     HierarchyBucket(wa_col='WA_f2',  label='F2 (Class+Venue)',                sf_eligible=True),
#     HierarchyBucket(wa_col='WA_f3',  label='F3 (SubGenre)',                   sf_eligible=False),
# ]
#
# But changing the topology also requires edits to
# arts_core.forecast.models.build_hierarchy_models — which groups by
# specific column tuples to produce WA_p / WA_f1 / WA_f2 etc. For most
# new clients, inherit MW's shape and let the data populate it; retune
# only when the forecast proves itself consistently off-pattern.
