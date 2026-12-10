"""
MW's ClientConfig instance.

Phase 0 of the arts-core extraction: Music Worcester's configuration
values live here as a ClientConfig instance. Imports from the existing
forecast_config.py / sources/salesforce_mw.py so we have a single
source of truth during migration (no copy-and-drift).

Later phases will invert the dependency — forecast_config.py's
constants will be derived from MW_CONFIG, not the other way around.
For now this is additive scaffolding: nothing in the existing pipeline
imports from here yet.
"""

from pathlib import Path

from arts_core.config import ClientConfig
from forecast_config import (
    ALL_SEASONS_ORDERED,
    EVAL_SEASONS,
    FORECAST_SEASON,
    INCLUDE_COMPS,
    LIFT_SHRINKAGE_K,
    WEIGHTS,
    WORKING_DIR,
)
from mw_hierarchy import MW_HIERARCHY
from mw_site_hooks import MWSiteHooks
from arts_core.priors.mw import (
    MW_JOURNEY_RULES,
    MW_VALUE_TIERS,
    MW_JOURNEY_MODEL,
)


# Instance-level EventId remapping — MW-specific adapter overrides.
# Certain older-era InstanceIds share an EventId with a Live performance but
# are actually different events (virtual streaming). Remapping them to a
# synthetic EventId lets them be classified separately in
# event_classification.csv. The synthetic EventId must have a matching row
# in event_classification.csv. See [[project-wpi-instance-overrides]].
MW_INSTANCE_EVENT_REMAP = {
    # WC Handel Messiah '21 virtual instances — share EventId a0S3o00001JujEy
    # with the Live 12/4/2021 performance in SF. Remapped to synthetic EventId
    # so they join the recurring "Virtual Messiah" series in classification.
    'a0F3o00000nij6O': 'a0S3o00001JujEy_V',  # Live Stream: 12/4/2021 at 8:00 PM
    'a0F3o00000nima0': 'a0S3o00001JujEy_V',  # On Demand: Dec 6-31, 2021

    # Messiah Livestream / On Demand pairs — treat as a single Virtual event
    # per year (Live Stream and On Demand are the same product, two delivery
    # modes). 2022-2024 Messiah Virtuals were already single-entry; this
    # restores that convention for 2025 and 2026.
    'a0FVU0000042hUn': 'a0SVU000001eJzR',    # 2025 On Demand → Livestream 2025
    'a0FVU000005VxqX': 'a0SVU000003Vu0z',    # 2026 On Demand → Livestream 2026
}


MW_CONFIG = ClientConfig(
    # Identity
    client_name="Music Worcester",
    working_dir=Path(WORKING_DIR),

    # Source — the vendor-generic SF Patron Manager adapter
    source="salesforce_pm",
    sales_file="SalesforceLatest.csv",
    years_of_data=15,

    # Seasons
    forecast_season=FORECAST_SEASON,
    all_seasons_ordered=tuple(ALL_SEASONS_ORDERED),
    eval_seasons=tuple(EVAL_SEASONS),
    season_weights=dict(WEIGHTS),
    include_comps=INCLUDE_COMPS,

    # Forecast tuning
    lift_shrinkage_k=LIFT_SHRINKAGE_K,

    # Adapter-level remap (virtual-of-shared-EventId cases)
    instance_event_remap=MW_INSTANCE_EVENT_REMAP,

    # ─── Fields below populated incrementally in later Phase 0 steps ───

    # Patron-scoring column lists (currently hardcoded in MW_functions.py)
    patron_score_venues=(
        "Mechanics Hall",
        "The Hanover Theatre",
        "Tuckerman Hall",
        "JMAC",
    ),
    patron_score_classes=(
        "Headliner",
        "Standard",
        "Mission",
        "Prestige",
    ),
    patron_score_genres=(
        "Classical",
        "Choral",
        "Contemporary",
        "Dance",
        "Bach",
    ),

    # Excluded discount-code patterns (MW: chorus comp codes etc.)
    excluded_discount_patterns=(
        "chorus",
        "opportunity",
        "card to culture",
        "joy of music",
        "ebt",
    ),

    # Client roster files feeding patron flags
    roster_files={
        "ChorusMember": "Worcester Chorus current members.xlsx",
        "BoardCorporator": "BoardCorporators.csv",
    },

    # Geo
    regions_file="regions_computed.csv",
    # geo_anchor = Worcester coords; add exact lat/lon when geo code moves out

    # Site hooks — client-specific pre-processing
    hooks=MWSiteHooks(),

    # Forecast fallback hierarchy — typed buckets, previously inline 3-tuples
    hierarchy=tuple(MW_HIERARCHY),

    # 2D segmentation — Journey × Value orthogonal axes.
    # Journey rules are season-anchored (New / Returning / Re-engaged /
    # At-Risk / Lapsed / Deep Lapsed). Value tiers are RFM-based
    # (Best / High / Standard / Low). Seeded from arts_core.priors.mw —
    # override per MW-specific tuning if those priors drift.
    journey_rules=tuple(MW_JOURNEY_RULES),
    value_tiers=tuple(MW_VALUE_TIERS),
    journey_model=MW_JOURNEY_MODEL,

    # Donor tranches stay empty for now
    # (populated in Phase 1 when those modules are extracted)
)


if __name__ == "__main__":
    # Smoke test: print MW's config so you can eyeball it.
    from pprint import pprint
    print("Music Worcester ClientConfig:")
    pprint({k: v for k, v in MW_CONFIG.__dict__.items()
            if v and not callable(v)})
