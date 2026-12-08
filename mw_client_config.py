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
from sources.salesforce_mw import _INSTANCE_EVENT_REMAP


MW_CONFIG = ClientConfig(
    # Identity
    client_name="Music Worcester",
    working_dir=Path(WORKING_DIR),

    # Source
    source="salesforce_mw",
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
    instance_event_remap=dict(_INSTANCE_EVENT_REMAP),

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

    # Donor tranches stay empty for now
    # (populated in Phase 1 when those modules are extracted)
)


if __name__ == "__main__":
    # Smoke test: print MW's config so you can eyeball it.
    from pprint import pprint
    print("Music Worcester ClientConfig:")
    pprint({k: v for k, v in MW_CONFIG.__dict__.items()
            if v and not callable(v)})
