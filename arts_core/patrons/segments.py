"""
arts_core.patrons.segments — pluggable segmentation primitives.

Two orthogonal axes for describing a patron (Bolero-inspired):

  JourneyStage — season-anchored lifecycle state
    SegmentRule(name, predicate, rank), predicate signature (row, eval_season).
    Examples: New, Returning, Re-engaged, At-Risk, Lapsed, Deep Lapsed.

  ValueTier — snapshot-based economic/engagement tier
    ValueTier(name, predicate, rank), predicate signature (row).
    Examples: Best, High, Standard, Low.

Clients supply their own rule lists via ClientConfig. The generic
apply_* functions iterate rules first-match-wins and return a Series
of labels, one per patron row.

Design notes:
  - Season-anchored predicates take eval_season as their second arg so
    the same rule list can be applied at any point in time: today
    (snapshot), each season cutoff (lifecycle panel), or a backfill date.
  - Ranks are display-order hints (lower = earlier). Logical priority
    comes from rule order in the sequence, not rank.
  - The fallback label handles "no rule matched" — real rule sets should
    have an always-true catch-all last so this stays unused.
"""

from dataclasses import dataclass, field
from typing import Callable, Sequence, Tuple

import pandas as pd


# ─── Axis 1: JourneyStage — season-anchored ────────────────────────────

@dataclass(frozen=True)
class SegmentRule:
    """One rule in a journey-stage rule set.

    predicate: callable (row: pd.Series, eval_season: str) -> bool
        Returns True if this patron row belongs in this stage at the
        given season. `eval_season` is a string like '24-25'.
    rank: display-order hint (not logical priority — rule-list order drives that).
    """
    name: str
    predicate: Callable[[pd.Series, str], bool]
    description: str = ""
    rank: int = 0


# ─── Axis 2: ValueTier — snapshot-based ────────────────────────────────

@dataclass(frozen=True)
class ValueTier:
    """One tier in a value/engagement rule set.

    predicate: callable (row: pd.Series) -> bool
        Returns True if this patron row belongs in this tier. Snapshot-
        only — doesn't take a season. If you need a season-dependent
        value rule, express it as a journey-stage rule instead.
    """
    name: str
    predicate: Callable[[pd.Series], bool]
    description: str = ""
    rank: int = 0


# ─── Journey model (stage grouping + healthy flows) ────────────────────

@dataclass(frozen=True)
class LifecycleStage:
    """Higher-level grouping of journey stages for cohort/flow analysis."""
    name: str
    stages: Tuple[str, ...]           # names from the journey rule set
    is_terminal: bool = False         # churn / final stages


@dataclass(frozen=True)
class JourneyModel:
    """Metadata about expected patron flow through stages.

    stages: higher-level groupings (Acquisition / Retention / Churn).
    healthy_transitions: (from_stage, to_stage) tuples that represent
        the normal cohort progression. Anything not in this list is a
        candidate churn/alert signal in panel analysis.
    """
    stages: Sequence[LifecycleStage] = field(default_factory=tuple)
    healthy_transitions: Sequence[Tuple[str, str]] = field(default_factory=tuple)


# ─── Rule application ──────────────────────────────────────────────────

def apply_segment_rules(
    df: pd.DataFrame,
    rules: Sequence[SegmentRule],
    eval_season: str,
    fallback: str = "Unclassified",
) -> pd.Series:
    """Apply SegmentRule list first-match-wins across rows of df.

    Returns a Series of label strings aligned to df.index. The first
    rule whose predicate returns True owns the row; later rules
    see only unassigned rows.

    Fast-path: once every row is assigned, remaining rules are skipped.
    """
    result = pd.Series(fallback, index=df.index, dtype=object)
    assigned = pd.Series(False, index=df.index)
    for rule in rules:
        if assigned.all():
            break
        remaining = df[~assigned]
        if remaining.empty:
            break
        mask_local = remaining.apply(
            lambda r: rule.predicate(r, eval_season), axis=1,
        )
        hits = remaining.index[mask_local]
        result.loc[hits] = rule.name
        assigned.loc[hits] = True
    return result


def apply_value_tiers(
    df: pd.DataFrame,
    tiers: Sequence[ValueTier],
    fallback: str = "Unclassified",
) -> pd.Series:
    """Apply ValueTier list first-match-wins. Snapshot-based — no season."""
    result = pd.Series(fallback, index=df.index, dtype=object)
    assigned = pd.Series(False, index=df.index)
    for tier in tiers:
        if assigned.all():
            break
        remaining = df[~assigned]
        if remaining.empty:
            break
        mask_local = remaining.apply(tier.predicate, axis=1)
        hits = remaining.index[mask_local]
        result.loc[hits] = tier.name
        assigned.loc[hits] = True
    return result


# ─── Season-attendance helpers ─────────────────────────────────────────

def _season_from_date(date) -> str:
    """Fiscal-year season label ('24-25') from a date (Jul-Jun boundary)."""
    import pandas as _pd
    d = _pd.to_datetime(date)
    start_year = d.year if d.month >= 7 else d.year - 1
    end_year = start_year + 1
    return f"{str(start_year)[-2:]}-{str(end_year)[-2:]}"


def _season_offset(season: str, n: int) -> str:
    """Return the season label n fiscal years offset from `season`.

    e.g. _season_offset('24-25', -1) → '23-24'
         _season_offset('24-25', 1)  → '25-26'
    """
    start = int(season.split('-')[0])
    # Handle 20-year rollover for 2-digit season labels
    new_start = start + n
    new_end = new_start + 1
    return f"{new_start % 100:02d}-{new_end % 100:02d}"


def seasons_since(attended_seasons, eval_season: str) -> int:
    """How many seasons since the most recent attendance <= eval_season.

    Returns 0 if attended in eval_season, 1 if attended last season but
    not this one, etc. Returns 9999 if never attended by eval_season.
    """
    if not attended_seasons:
        return 9999
    # Convert to list of (start_year_int, label) for comparison
    def _start(s):
        return int(s.split('-')[0])
    eval_start = _start(eval_season)
    prior_or_equal = [s for s in attended_seasons if _start(s) <= eval_start]
    if not prior_or_equal:
        return 9999
    most_recent = max(prior_or_equal, key=_start)
    return eval_start - _start(most_recent)
