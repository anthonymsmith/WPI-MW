"""
ClientConfig — single container for client-specific configuration.

Phase 0 of the arts-core extraction plan: everything client-variable
lives in one dataclass instance, threaded through the pipeline as a
function argument. In Phase 1, this moves to arts-core as the shared
contract that every client's config implements.

See project-arts-core-architecture memory + the architecture artifact
for the full extraction plan.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class ClientConfig:
    """Client-variable settings. One instance per client (per-process).

    Fields marked (Phase 0) are populated in this pass. Fields marked
    (Phase 1+) are placeholders — they'll fill in as the extraction
    completes and more client-variable logic gets pulled out of
    MW_functions.py / Model_functions.py / forecast_*.py.
    """

    # ─── Identity ──────────────────────────────────────────────── (Phase 0)
    client_name: str
    working_dir: Path

    # ─── Source adapter ────────────────────────────────────────── (Phase 0)
    source: str = "salesforce_mw"
    sales_file: str = "SalesforceLatest.csv"
    years_of_data: int = 15

    # ─── Season configuration ─────────────────────────────────── (Phase 0)
    forecast_season: str = ""
    all_seasons_ordered: Sequence[str] = field(default_factory=tuple)
    eval_seasons: Sequence[str] = field(default_factory=tuple)
    season_weights: Mapping[str, float] = field(default_factory=dict)
    include_comps: bool = True

    # ─── Forecast tuning ──────────────────────────────────────── (Phase 0)
    lift_shrinkage_k: float = 3.0

    # ─── Adapter-level instance remap ─────────────────────────── (Phase 0)
    # InstanceId → synthetic EventId for virtual performances sharing an
    # EventId with a Live parent (older-era SF convention). See
    # sources/salesforce_mw.py:_INSTANCE_EVENT_REMAP.
    instance_event_remap: Mapping[str, str] = field(default_factory=dict)

    # ─── Taxonomy (patron scoring column lists) ────────────── (Phase 1)
    # Will replace hardcoded venue/class/genre lists in MW_functions.py
    # (event_counts + get_patron_details scoring blocks).
    patron_score_venues: Sequence[str] = field(default_factory=tuple)
    patron_score_classes: Sequence[str] = field(default_factory=tuple)
    patron_score_genres: Sequence[str] = field(default_factory=tuple)
    event_types_counted: Sequence[str] = field(
        default_factory=lambda: ("Live", "Virtual", "Subscriptions")
    )

    # ─── Discount-filter patterns ─────────────────────────────── (Phase 1)
    # Discount codes to exclude from full-price rate. MW: chorus + card
    # programs + ebt. Was _EXCLUDED_DISCOUNT_PATTERNS at MW_functions.py:689.
    excluded_discount_patterns: Sequence[str] = field(default_factory=tuple)

    # ─── Roster files ─────────────────────────────────────────── (Phase 1)
    # Client-specific roster files feeding patron flags (ChorusMember,
    # Board/Corporators). Keys are the flag column name.
    roster_files: Mapping[str, str] = field(default_factory=dict)

    # ─── Geo ──────────────────────────────────────────────────── (Phase 1)
    geo_anchor: Optional[tuple] = None  # (lat, lon), e.g. Worcester coords
    regions_file: str = "regions_computed.csv"

    # ─── Donor classification (Phase 1) ───────────────────────── (Phase 1)
    tranche_rules: Sequence = field(default_factory=tuple)
    tranche_weights: Mapping[str, float] = field(default_factory=dict)

    # ─── Segmentation (Journey × Value) ──────────────────────── (Phase 1)
    # Season-anchored journey-stage rules (SegmentRule list; predicates
    # take (row, eval_season)) and snapshot-based value-tier rules
    # (ValueTier list; predicates take (row)). See
    # arts_core.patrons.segments for the dataclasses, priors.mw for
    # MW's seed rule sets.
    journey_rules: Sequence = field(default_factory=tuple)
    value_tiers: Sequence = field(default_factory=tuple)
    journey_model: Any = None   # Optional JourneyModel for stage grouping

    # ─── Forecast hierarchy ───────────────────────────────────── (Phase 1)
    # Will become list[HierarchyBucket] once that dataclass exists.
    hierarchy: Sequence = field(default_factory=tuple)

    # ─── Site hooks ───────────────────────────────────────────── (Phase 1)
    # ClientHooks protocol instance for client-specific pre-processing
    # (venue normalize, patron flags, etc.).
    hooks: Any = None
