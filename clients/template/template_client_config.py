"""
Template ClientConfig for a new Nolichucky arts client.

To adapt this template:
  1. Rename this file to <client>_client_config.py (e.g. wcms_client_config.py)
  2. Rename the TEMPLATE_CONFIG symbol to match (e.g. WCMS_CONFIG)
  3. Fill in each field below — most defaults are sensible starting points,
     but the asterisked (★) fields definitely need client-specific values.

Nothing in this file is runnable in isolation — you'll import it from your
client's run script (<client>_run.py) and pass the config into
`arts_core.pipelines.stage1.run_stage1(config, …)`.
"""

from pathlib import Path

from arts_core.config import ClientConfig
# ★ When you rename the hook / hierarchy files, update these imports:
from template_client_hooks import TemplateClientHooks
from template_hierarchy import TEMPLATE_HIERARCHY
# Priors from MW — seed values. Override any that don't fit this client.
from arts_core.priors.mw import (
    SEASON_WEIGHTS,
    LIFT_SHRINKAGE_K,
    EVENT_TYPES_COUNTED,
)


# ─── Instance-level EventId remap ─────────────────────────────────────────
# Only populate if this client has cases where the SF export puts a
# "Virtual" or "On Demand" performance under the same EventId as its Live
# parent. See MW's MW_INSTANCE_EVENT_REMAP in mw_client_config.py for the
# shape. For most clients this stays empty.
TEMPLATE_INSTANCE_EVENT_REMAP = {
    # 'a0F3o0000xxxxxxxxx': 'a0S3o00001yyyyy_V',  # Example virtual pair
}


TEMPLATE_CONFIG = ClientConfig(
    # ── Identity ────────────────────────────────────────────────── (★ required)
    client_name="Template Client",                              # ★ human name
    working_dir=Path("/absolute/path/to/this/client/repo"),     # ★ this repo's path

    # ── Source adapter ──────────────────────────────────────────── (★ required)
    source="salesforce_pm",                                     # Patron Manager by default
    sales_file="SalesforceLatest.csv",                          # vendor export filename
    years_of_data=15,                                           # transaction lookback

    # ── Season configuration ──────────────────────────────────── (★ required for forecast)
    forecast_season="",                                         # ★ e.g. "26-27"
    all_seasons_ordered=(),                                     # ★ e.g. ("18-19", "19-20", …)
    eval_seasons=(),                                            # ★ last 3 complete seasons
    season_weights=SEASON_WEIGHTS,                              # start with MW's; retune after a season
    include_comps=True,

    # ── Forecast tuning ─────────────────────────────────────────
    lift_shrinkage_k=LIFT_SHRINKAGE_K,                          # Beta-style shrinkage K

    # ── Instance remap (SF-PM shared-EventId virtual cases) ────
    instance_event_remap=TEMPLATE_INSTANCE_EVENT_REMAP,

    # ── Taxonomy — venues/classes/genres that get per-patron count columns ─ (★ required)
    patron_score_venues=(                                       # ★ this client's top venues
        # "Mechanics Hall",
        # "Tuckerman Hall",
    ),
    patron_score_classes=(                                      # ★ this client's EventClass values
        # "Headliner",
        # "Standard",
        # "Mission",
    ),
    patron_score_genres=(                                       # ★ this client's EventGenre values
        # "Classical",
        # "Chamber",
    ),
    event_types_counted=EVENT_TYPES_COUNTED,                    # usually unchanged

    # ── Discount codes to exclude from full-price-rate ────────
    excluded_discount_patterns=(                                # ★ client-specific codes
        # "subscriber",
        # "comp",
    ),

    # ── Client-specific roster files ──────────────────────────
    roster_files={                                              # empty if no rosters
        # "ChorusMember": "ChorusRoster.xlsx",
        # "Board":        "BoardMembers.csv",
    },

    # ── Geo ──────────────────────────────────────────────────
    regions_file="regions_computed.csv",
    # geo_anchor=(lat, lon),                                    # city/venue coords if needed

    # ── Site hooks ───────────────────────────────────────────
    hooks=TemplateClientHooks(),                                  # swap for NoOpClientHooks if nothing to hook

    # ── Forecast hierarchy ────────────────────────────────────
    hierarchy=tuple(TEMPLATE_HIERARCHY),

    # ── Donor tranche rules (Phase 2 — not yet wired) ─────────
    tranche_rules=(),
    tranche_weights={},
)


if __name__ == "__main__":
    # Smoke-check the config. Run `python template_client_config.py` to see
    # which fields are still empty.
    from pprint import pprint
    print(f"ClientConfig for {TEMPLATE_CONFIG.client_name!r}:")
    for field_name in TEMPLATE_CONFIG.__dataclass_fields__:
        val = getattr(TEMPLATE_CONFIG, field_name)
        empty = val in ({}, (), "", None) or (isinstance(val, Path) and str(val) == "/absolute/path/to/this/client/repo")
        marker = " ← FILL IN" if empty else ""
        print(f"  {field_name:28s} = {val!r}{marker}")
