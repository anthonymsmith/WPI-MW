"""
arts_core.patrons.lifecycle — longitudinal patron segmentation.

Produces a (Patron × Season) panel of journey + value labels, computed
as of each season's end using only data available through that cutoff.
Complements the snapshot view in `analytics.py` + `segments.py`.

Core function:
  build_panel(datamerge_df, journey_rules, value_tiers, logger)
    Returns a long-format DataFrame: one row per (AccountId, Season)
    carrying journey/value labels + the derived features that drive them.

Derivation functions (built on top of a panel):
  transition_matrix(panel, from_season, to_season, axis='JourneyStage')
  cohort_journey(panel, entry_season, entry_stage='New')
  preference_evolution(panel, dimension='EventGenre')

Design notes:
  - Season-anchored predicates (step 14) need `FirstSeason` and
    `AttendedSeasons` filtered to seasons <= eval_season. We build those
    cumulatively per-patron so the same rule list works at every cutoff.
  - Value tiers depend on a snapshot RFMScore. We compute R/F/M at each
    season end from cumulative aggregates; the binning matches
    analytics.calculate_patron_metrics' approach (5-point bins).
  - The panel is wide-enough to be useful on its own (spend/events per
    season, preferred genre at each cutoff) without recomputing.
"""

from typing import Sequence, Optional

import numpy as np
import pandas as pd

from arts_core.patrons.segments import (
    SegmentRule,
    ValueTier,
    apply_segment_rules,
    apply_value_tiers,
)


def _season_start(s: str) -> int:
    """Integer start-year of a 'YY-YY' season label."""
    return int(s.split('-')[0])


def _rfm_score_from_components(r: int, f: int, m: int) -> int:
    """Simple RFM score from 1-5 component bins — sum, matches analytics.py."""
    return int(r) + int(f) + int(m)


def _bin_series_5(s: pd.Series, reverse: bool = False) -> pd.Series:
    """Quantile-bin a Series into 1..5. reverse=True → low values get high scores
    (used for Recency: more recent = better = higher score)."""
    ranks = s.rank(method='min', pct=True)
    scores = np.ceil(ranks * 5).clip(lower=1, upper=5).astype(int)
    if reverse:
        scores = 6 - scores
    return scores


def build_panel(
    datamerge_df: pd.DataFrame,
    journey_rules: Sequence[SegmentRule],
    value_tiers: Sequence[ValueTier],
    logger,
    seasons: Optional[Sequence[str]] = None,
    monetary_col: str = 'Monetary',
) -> pd.DataFrame:
    """Build (Patron × Season) longitudinal panel.

    Args:
      datamerge_df: transaction-level DataFrame. Required columns:
        AccountId, Season, EventName. Optional: EventGenre, EventClass,
        EventVenue, Monetary (or Quantity + ItemPrice to derive it).
      journey_rules, value_tiers: rule lists from ClientConfig.
      seasons: optional explicit season list (e.g. config.all_seasons_ordered).
        If None, uses all distinct seasons in datamerge.
      monetary_col: column holding per-row spend; derived if missing.

    Returns a DataFrame with one row per (AccountId, Season) carrying:
      - JourneyStage, ValueTier (labels from the rule sets)
      - attended_this, events_this_season, spend_this_season
      - cum_events, cum_spend (through end of Season)
      - first_season, last_attended_season (through end of Season)
      - seasons_since_last_event (0 if attended this season)
      - PreferredEventGenre, PreferredEventClass (modal through end of Season)
      - RFMScore, RecencyScore, FrequencyScore, MonetaryScore
    """
    df = datamerge_df.copy()
    df = df.dropna(subset=['AccountId', 'Season'])

    # Derive Monetary if not present
    if monetary_col not in df.columns:
        df[monetary_col] = (
            pd.to_numeric(df.get('Quantity', 0), errors='coerce').fillna(0)
            * pd.to_numeric(df.get('ItemPrice', 0), errors='coerce').fillna(0)
        )

    # Per-(patron, season) aggregates
    agg_cols = {'events_this_season': ('EventName', 'nunique'),
                'spend_this_season':  (monetary_col, 'sum')}
    per_season = df.groupby(['AccountId', 'Season']).agg(**agg_cols).reset_index()
    per_season['attended_this'] = True

    # Preferred genre / class per (patron, season) — modal event-genre in that season
    for dim, out_col in (('EventGenre', 'PreferredEventGenre'),
                         ('EventClass', 'PreferredEventClass')):
        if dim in df.columns:
            mode_df = (df.dropna(subset=[dim])
                         .groupby(['AccountId', 'Season'])[dim]
                         .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
                         .reset_index()
                         .rename(columns={dim: out_col}))
            per_season = per_season.merge(mode_df, on=['AccountId', 'Season'], how='left')

    # Build the full (patron × season) grid
    all_patrons = per_season['AccountId'].unique()
    all_seasons = sorted(
        (seasons if seasons is not None else per_season['Season'].unique()),
        key=_season_start,
    )
    logger.info('Building lifecycle panel: %d patrons × %d seasons = %d rows',
                len(all_patrons), len(all_seasons), len(all_patrons) * len(all_seasons))
    grid = pd.MultiIndex.from_product(
        [all_patrons, all_seasons], names=['AccountId', 'Season']
    )
    panel = per_season.set_index(['AccountId', 'Season']).reindex(grid).reset_index()
    panel['attended_this'] = panel['attended_this'].fillna(False).astype(bool)
    panel['events_this_season'] = panel['events_this_season'].fillna(0).astype(int)
    panel['spend_this_season'] = panel['spend_this_season'].fillna(0.0)

    # Sort chronologically within each patron for cumulative ops
    panel['_season_start'] = panel['Season'].map(_season_start)
    panel = panel.sort_values(['AccountId', '_season_start']).reset_index(drop=True)

    # Cumulative rollups
    g = panel.groupby('AccountId', sort=False)
    panel['cum_events'] = g['events_this_season'].cumsum()
    panel['cum_spend'] = g['spend_this_season'].cumsum()

    # First and last attended season through each cutoff
    def _first_through(group):
        attended = group[group['attended_this']]['Season'].tolist()
        out = []
        earliest = None
        for s, att in zip(group['Season'], group['attended_this']):
            if att and earliest is None:
                earliest = s
            out.append(earliest)
        return pd.Series(out, index=group.index)

    def _last_through(group):
        out = []
        latest = None
        for s, att in zip(group['Season'], group['attended_this']):
            if att:
                latest = s
            out.append(latest)
        return pd.Series(out, index=group.index)

    def _attended_seasons_through(group):
        acc = set()
        out = []
        for s, att in zip(group['Season'], group['attended_this']):
            if att:
                acc.add(s)
            out.append(frozenset(acc))
        return pd.Series(out, index=group.index)

    panel['FirstSeason'] = g.apply(_first_through).reset_index(level=0, drop=True)
    panel['LastAttendedSeason'] = g.apply(_last_through).reset_index(level=0, drop=True)
    panel['AttendedSeasons'] = g.apply(_attended_seasons_through).reset_index(level=0, drop=True)

    # Seasons since last event (relative to each row's Season)
    panel['seasons_since_last_event'] = panel.apply(
        lambda r: 9999 if r['LastAttendedSeason'] is None
                   else _season_start(r['Season']) - _season_start(r['LastAttendedSeason']),
        axis=1,
    ).astype(int)

    # Preferred-genre forward-fill through time within each patron so the "no
    # events this season" rows inherit the running top-genre.
    for col in ('PreferredEventGenre', 'PreferredEventClass'):
        if col in panel.columns:
            panel[col] = g[col].ffill()

    # Snapshot RFM at each cutoff. Frequency = cum_events, Monetary = cum_spend,
    # Recency component = seasons_since_last_event (reversed: fewer = higher score).
    # Binning is global across all (patron, season) cells so comparability holds
    # across time — otherwise a sleepy season's "high" binds different patrons.
    active_mask = panel['cum_events'] > 0
    rfm = panel.copy()
    rfm['RecencyScore'] = 1
    rfm['FrequencyScore'] = 1
    rfm['MonetaryScore'] = 1
    rfm.loc[active_mask, 'RecencyScore'] = _bin_series_5(
        panel.loc[active_mask, 'seasons_since_last_event'], reverse=True
    )
    rfm.loc[active_mask, 'FrequencyScore'] = _bin_series_5(panel.loc[active_mask, 'cum_events'])
    rfm.loc[active_mask, 'MonetaryScore'] = _bin_series_5(panel.loc[active_mask, 'cum_spend'])
    panel['RecencyScore'] = rfm['RecencyScore']
    panel['FrequencyScore'] = rfm['FrequencyScore']
    panel['MonetaryScore'] = rfm['MonetaryScore']
    panel['RFMScore'] = panel['RecencyScore'] + panel['FrequencyScore'] + panel['MonetaryScore']
    panel['Monetary'] = panel['cum_spend']

    # Apply journey rules at each season cutoff. Because the predicates read
    # AttendedSeasons/FirstSeason (which we've already set per-row to the
    # value *through* that Season), we can evaluate per-season in a loop.
    logger.info('Applying journey rules across %d seasons...', len(all_seasons))
    panel['JourneyStage'] = 'Unclassified'
    for season in all_seasons:
        mask = panel['Season'] == season
        if not mask.any():
            continue
        labels = apply_segment_rules(panel.loc[mask], journey_rules, season)
        panel.loc[mask, 'JourneyStage'] = labels

    # Value tier is snapshot-based; apply globally (RFMScore is per-row already)
    panel['ValueTier'] = apply_value_tiers(panel, value_tiers)

    panel = panel.drop(columns=['_season_start'])
    logger.info('Panel built: %d rows', len(panel))
    return panel


def transition_matrix(
    panel: pd.DataFrame,
    from_season: str,
    to_season: str,
    axis: str = 'JourneyStage',
    normalize: str = 'rows',
) -> pd.DataFrame:
    """Transition matrix: rows = `axis` value in from_season,
    columns = `axis` value in to_season.

    normalize: 'rows' (row-% — "of patrons X in from, Y% became Z in to"),
               'cols', 'none' (raw counts).
    """
    before = panel[panel['Season'] == from_season][['AccountId', axis]].rename(columns={axis: f'{axis}_from'})
    after = panel[panel['Season'] == to_season][['AccountId', axis]].rename(columns={axis: f'{axis}_to'})
    joined = before.merge(after, on='AccountId', how='inner')
    counts = pd.crosstab(joined[f'{axis}_from'], joined[f'{axis}_to'])
    if normalize == 'rows':
        return counts.div(counts.sum(axis=1), axis=0).fillna(0.0)
    if normalize == 'cols':
        return counts.div(counts.sum(axis=0), axis=1).fillna(0.0)
    return counts


def cohort_journey(
    panel: pd.DataFrame,
    entry_season: str,
    entry_stage: str = 'New',
    axis: str = 'JourneyStage',
) -> pd.DataFrame:
    """Track patrons in `entry_stage` at `entry_season` through all later seasons.

    Returns a wide DataFrame: rows = subsequent seasons, columns = journey-stage
    values, cells = count of cohort members in that stage that season.
    """
    cohort_ids = panel[
        (panel['Season'] == entry_season) & (panel[axis] == entry_stage)
    ]['AccountId'].unique()
    follow = panel[panel['AccountId'].isin(cohort_ids)].copy()
    follow['_season_start'] = follow['Season'].map(_season_start)
    follow = follow[follow['_season_start'] >= _season_start(entry_season)]
    wide = (follow
            .groupby(['Season', axis])
            .size()
            .unstack(fill_value=0)
            .sort_index(key=lambda idx: idx.map(_season_start)))
    wide.attrs['cohort_size'] = len(cohort_ids)
    wide.attrs['entry_season'] = entry_season
    wide.attrs['entry_stage'] = entry_stage
    return wide


def preference_evolution(
    panel: pd.DataFrame,
    dimension: str = 'PreferredEventGenre',
) -> pd.DataFrame:
    """Per-patron trajectory of preferred-dimension values across seasons.

    Returns a wide DataFrame: rows = AccountId, columns = Season, cells =
    preferred-dimension value. Useful for stability analysis (did a patron's
    preferred genre change over time?).
    """
    if dimension not in panel.columns:
        raise KeyError(f'{dimension} not in panel — check build_panel inputs')
    wide = (panel
            .pivot_table(index='AccountId', columns='Season', values=dimension,
                         aggfunc='first')
            .reindex(columns=sorted(panel['Season'].unique(), key=_season_start)))
    return wide


def preference_stability(
    panel: pd.DataFrame,
    dimension: str = 'PreferredEventGenre',
) -> pd.DataFrame:
    """Per-patron stability metrics for a preference dimension.

    Returns per-patron DataFrame: first_preference, last_preference,
    n_distinct, shifted (did it change at all?).
    """
    wide = preference_evolution(panel, dimension)
    firsts = wide.apply(lambda row: row.dropna().iloc[0] if row.dropna().any() else np.nan, axis=1)
    lasts = wide.apply(lambda row: row.dropna().iloc[-1] if row.dropna().any() else np.nan, axis=1)
    n_distinct = wide.apply(lambda row: row.dropna().nunique(), axis=1)
    return pd.DataFrame({
        f'first_{dimension}': firsts,
        f'last_{dimension}':  lasts,
        'n_distinct':         n_distinct,
        'shifted':            n_distinct > 1,
    })
