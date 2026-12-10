#!/usr/bin/env python
"""
Patron Lifecycle Panel — step 15 deliverable for MW.

Builds a longitudinal (Patron × Season) panel using the journey + value
rule sets from MW_CONFIG, then produces:

  patron_lifecycle.csv           — the full panel (one row per patron per season)
  patron_lifecycle_transitions.xlsx — pairwise transition matrices
  patron_lifecycle_cohorts.xlsx  — cohort tracking for New-in-each-season
  patron_lifecycle_sankey.html   — interactive stage-flow diagram

Reads: DataMerge.csv (built by MWSalesSumm_run.py)
Writes: patron_lifecycle.csv + xlsx + html files (repo root)
"""

import logging
import os
import sys
from pathlib import Path

import pandas as pd

from arts_core.patrons.lifecycle import (
    build_panel,
    transition_matrix,
    cohort_journey,
    preference_stability,
)
from mw_client_config import MW_CONFIG


# ─── Setup ────────────────────────────────────────────────────────────────
os.chdir(str(MW_CONFIG.working_dir))

logger = logging.getLogger('lifecycle')
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
    logger.addHandler(h)


# ─── Load DataMerge ──────────────────────────────────────────────────────
logger.info('Loading DataMerge.csv...')
dm = pd.read_csv('DataMerge.csv', low_memory=False)
dm = dm[dm['EventStatus'].isin(['Complete', 'Future', 'Subscription'])]

# Derive per-row Monetary if not already present
if 'Monetary' not in dm.columns:
    dm['Monetary'] = (
        pd.to_numeric(dm['Quantity'], errors='coerce').fillna(0)
        * pd.to_numeric(dm['ItemPrice'], errors='coerce').fillna(0)
    )

logger.info('DataMerge: %d transactions', len(dm))


# ─── Build the panel ─────────────────────────────────────────────────────
panel = build_panel(
    datamerge_df=dm,
    journey_rules=MW_CONFIG.journey_rules,
    value_tiers=MW_CONFIG.value_tiers,
    logger=logger,
    seasons=MW_CONFIG.all_seasons_ordered or None,
)

# ─── Write panel ─────────────────────────────────────────────────────────
# AttendedSeasons is a frozenset — serialize as a sorted comma-joined string for portability
panel_out = panel.copy()
panel_out['AttendedSeasons'] = panel_out['AttendedSeasons'].apply(
    lambda s: ','.join(sorted(s, key=lambda x: int(x.split('-')[0]))) if s else ''
)
panel_out.to_csv('patron_lifecycle.csv', index=False)
logger.info('Wrote patron_lifecycle.csv: %d rows', len(panel_out))


# ─── Transition matrices ─────────────────────────────────────────────────
all_seasons_ordered = sorted(
    panel['Season'].unique(),
    key=lambda s: int(s.split('-')[0]),
)
logger.info('Writing transition matrices...')
with pd.ExcelWriter('patron_lifecycle_transitions.xlsx') as xw:
    # One sheet per consecutive-season pair (rows = row-%)
    for prev, nxt in zip(all_seasons_ordered[:-1], all_seasons_ordered[1:]):
        try:
            tm_pct = transition_matrix(panel, prev, nxt, axis='JourneyStage', normalize='rows')
            tm_pct = tm_pct.round(3)
            sheet = f'{prev}→{nxt}'[:31]  # Excel 31-char sheet-name limit
            tm_pct.to_excel(xw, sheet_name=sheet)
        except Exception as e:
            logger.warning('Transition matrix %s→%s failed: %s', prev, nxt, e)

    # Overall rate-of-attrition summary sheet
    summary_rows = []
    for prev, nxt in zip(all_seasons_ordered[:-1], all_seasons_ordered[1:]):
        counts = transition_matrix(panel, prev, nxt, axis='JourneyStage', normalize='none')
        if counts.empty:
            continue
        for from_stage in counts.index:
            retained = counts.loc[from_stage].get('Returning', 0) + counts.loc[from_stage].get('Re-engaged', 0)
            atrisk = counts.loc[from_stage].get('At-Risk', 0)
            lapsed = counts.loc[from_stage].get('Lapsed', 0) + counts.loc[from_stage].get('Deep Lapsed', 0)
            total = counts.loc[from_stage].sum()
            summary_rows.append({
                'From Season': prev,
                'To Season':   nxt,
                'From Stage':  from_stage,
                'Count':       int(total),
                'Retained %':  round(retained / total * 100, 1) if total else 0,
                'At-Risk %':   round(atrisk / total * 100, 1) if total else 0,
                'Lapsed %':    round(lapsed / total * 100, 1) if total else 0,
            })
    pd.DataFrame(summary_rows).to_excel(xw, sheet_name='Summary', index=False)

logger.info('Wrote patron_lifecycle_transitions.xlsx')


# ─── Cohort tracking ─────────────────────────────────────────────────────
logger.info('Writing cohort tracker...')
with pd.ExcelWriter('patron_lifecycle_cohorts.xlsx') as xw:
    for entry_season in all_seasons_ordered:
        try:
            wide = cohort_journey(panel, entry_season, entry_stage='New')
            if wide.empty:
                continue
            sheet = f'New in {entry_season}'[:31]
            wide.to_excel(xw, sheet_name=sheet)
        except Exception as e:
            logger.warning('Cohort %s failed: %s', entry_season, e)


# ─── Preference-evolution summary ─────────────────────────────────────────
try:
    stability = preference_stability(panel, dimension='PreferredEventGenre')
    stability.to_csv('patron_genre_stability.csv')
    shifted_pct = (stability['shifted'].sum() / len(stability) * 100) if len(stability) else 0
    logger.info('Genre preference stability: %.1f%% of patrons shifted genre at least once',
                shifted_pct)
except Exception as e:
    logger.warning('Preference stability failed: %s', e)


# ─── Sankey diagram (plotly) ──────────────────────────────────────────────
try:
    import plotly.graph_objects as go
except ImportError:
    logger.warning('plotly not installed — skipping Sankey diagram')
    go = None

if go is not None:
    logger.info('Building Sankey diagram...')
    # Focus on the last 6 seasons so the diagram stays legible
    recent_seasons = all_seasons_ordered[-6:] if len(all_seasons_ordered) >= 6 else all_seasons_ordered
    stage_order = ['New', 'Returning', 'Re-engaged', 'At-Risk', 'Lapsed', 'Deep Lapsed']

    # Nodes: one per (Season, Stage) combination
    nodes = []
    node_index = {}
    for season in recent_seasons:
        for stage in stage_order:
            label = f'{season}\n{stage}'
            node_index[(season, stage)] = len(nodes)
            nodes.append(label)

    # Edges: counts of patrons flowing from (S, stage) to (S+1, stage)
    sources, targets, values = [], [], []
    for prev, nxt in zip(recent_seasons[:-1], recent_seasons[1:]):
        counts = transition_matrix(panel, prev, nxt, axis='JourneyStage', normalize='none')
        for from_stage in counts.index:
            if from_stage not in stage_order:
                continue
            for to_stage in counts.columns:
                if to_stage not in stage_order:
                    continue
                v = int(counts.loc[from_stage, to_stage])
                if v > 0:
                    sources.append(node_index[(prev, from_stage)])
                    targets.append(node_index[(nxt, to_stage)])
                    values.append(v)

    stage_colors = {
        'New':         'rgba(102, 187, 106, 0.8)',
        'Returning':   'rgba(66, 165, 245, 0.8)',
        'Re-engaged':  'rgba(171, 71, 188, 0.8)',
        'At-Risk':     'rgba(255, 167, 38, 0.8)',
        'Lapsed':      'rgba(239, 83, 80, 0.8)',
        'Deep Lapsed': 'rgba(120, 120, 120, 0.6)',
    }
    node_colors = [stage_colors[s.split('\n')[1]] for s in nodes]

    fig = go.Figure(data=[go.Sankey(
        arrangement='snap',
        node=dict(
            pad=15,
            thickness=18,
            line=dict(color='rgba(0,0,0,0.3)', width=0.5),
            label=nodes,
            color=node_colors,
        ),
        link=dict(source=sources, target=targets, value=values),
    )])
    fig.update_layout(
        title_text=f'MW patron journey flow — {recent_seasons[0]} through {recent_seasons[-1]}',
        font_size=11,
        height=700,
    )
    fig.write_html('patron_lifecycle_sankey.html', include_plotlyjs='cdn')
    logger.info('Wrote patron_lifecycle_sankey.html')


logger.info('Done. Deliverables:')
logger.info('  - patron_lifecycle.csv          (the panel)')
logger.info('  - patron_lifecycle_transitions.xlsx (per-pair transition matrices)')
logger.info('  - patron_lifecycle_cohorts.xlsx (New-cohort tracking)')
logger.info('  - patron_genre_stability.csv    (per-patron genre stability)')
logger.info('  - patron_lifecycle_sankey.html  (Sankey flow diagram)')
