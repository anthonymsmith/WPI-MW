"""
Centralized configuration for the Music Worcester forecast pipeline.

Single source of truth for season weights, target-season labels, and shared
constants used across forecast_2526_*.py, forecast_eval_*.py,
forecast_calibration.py, forecast_weight_optim.py, forecast_revenue_hindcast.py,
and build_fallback_ci_calibration.py.

Change a value here; every consumer picks it up on next run.
"""

import pandas as pd

# ─── Repo location ────────────────────────────────────────────────────────
# Scripts hard-chdir to this before I/O. Set once here instead of per-file
# (previously duplicated verbatim in 14 scripts). Override at the shell with
# `MW_WORKING_DIR=/path/elsewhere` if running on another machine.
import os as _os
WORKING_DIR = _os.environ.get('MW_WORKING_DIR', '/Users/antho/Documents/WPI-MW')

# ─── Comp-ticket handling ────────────────────────────────────────────────
# True: use all tickets (paid + comp) for training/eval.
# False: paid only (TicketTotal > 0). Flip here, every consumer picks it up.
INCLUDE_COMPS = True

# ─── Shared Bayesian-shrinkage K for PWYW and Side lifts ─────────────────
# Both lifts shrink the empirical geometric-mean ratio toward 1.0 using the
# Beta-style update: lift = (n * empirical + K * 1.0) / (n + K). With K=3,
# a sample of n=3 observations gives 50/50 blend. Used by build_lift in
# forecast_2526_comparison.
LIFT_SHRINKAGE_K = 3.0

# ─── Season weights for training ──────────────────────────────────────────
# Empirical Bayes shrinkage tuned on pre-pandemic + recovery seasons.
# forecast_weight_optim.py can override this by passing a custom weights
# dict to assign_season_weight().
WEIGHTS = {
    '19-20': 1.0,  # pre-pandemic
    '20-21': 0.3,  # pandemic — minimal programming
    '21-22': 0.4,  # still significantly distancing-constrained through spring 2022
                   # (prior 0.7 was too generous — the season was ~40% operational)
    '22-23': 2.0,  # full return of normal audiences
    '23-24': 3.0,
    '24-25': 3.0,
    '25-26': 3.0,  # most recent complete season
}

# ─── Target season + evaluation windows ───────────────────────────────────
FORECAST_SEASON = '26-27'

# Temporal-holdout evaluation seasons (each eval script trains on everything
# before the target, predicts the target, computes MAPE/WAPE/Bias).
EVAL_SEASONS = ['23-24', '24-25', '25-26']

# Full ordered season history — scaffolding for honest-eval loops and
# calibration scripts that need to find the next season after an arbitrary
# target. Extend when a new season starts tracking.
ALL_SEASONS_ORDERED = [
    '14-15', '15-16', '16-17', '17-18', '18-19',
    '19-20', '20-21', '21-22', '22-23', '23-24',
    '24-25', '25-26', '26-27',
]


def assign_season_weight(season, weights=None):
    """Return the training weight for a season, defaulting to WEIGHTS.

    Pre-19-20 seasons and unknown seasons default to 1.0. Pass a custom
    `weights` dict (e.g. from forecast_weight_optim.py's tuner) to override
    the shared WEIGHTS without mutating module state.
    """
    if pd.isnull(season):
        return 1.0
    if season < '19-20':
        return 1.0
    return (weights if weights is not None else WEIGHTS).get(season, 1.0)


def load_data_eval():
    """Minimal loader used by the un-patched eval scripts.

    Returns (event_manifest, merged_history). Pulls only the base manifest
    columns the 3-level hierarchy eval cares about (EventName, Season,
    EventType, EventStatus, EventClass, EventVenue, EventGenre,
    EventCapacity). Deliberately distinct from forecast_2526_comparison's
    richer load_data() — the patched eval scripts (eval_honest_patched,
    partial_eval, build_fallback_ci_calibration, full_season) use the
    richer loader because the 5-level hierarchy needs EventLoB, EventRepeat,
    SeatFormat, VenueType, and FestivalRole.
    """
    _os.chdir(WORKING_DIR)
    history_df = pd.read_csv("anon_DataMerge.csv")
    # Load event metadata from the three-table catalog (event_classification +
    # venues) instead of the retired EventManifest.xlsx. See load_data in
    # forecast_2526_comparison.py for the same swap.
    event_manifest = pd.read_csv("event_classification.csv")
    _v = pd.read_csv("venues.csv")
    event_manifest.columns = event_manifest.columns.str.strip()
    _v.columns = _v.columns.str.strip()
    event_manifest['EventCapacity'] = pd.to_numeric(event_manifest['EventCapacity'], errors='coerce')
    event_manifest = event_manifest.merge(
        _v.rename(columns={'default_capacity': '_venue_cap', 'venue_type': 'VenueType'})
          [['EventVenue', '_venue_cap', 'VenueType']],
        on='EventVenue', how='left', validate='many_to_one',
    )
    event_manifest['EventCapacity'] = event_manifest['EventCapacity'].fillna(event_manifest['_venue_cap'])
    event_manifest = event_manifest.drop(columns=['_venue_cap'])
    # Derive Season (fiscal Jul-Jun) from EventDate — same as event_catalog.py.
    event_manifest['EventDate'] = pd.to_datetime(event_manifest['EventDate'], errors='coerce')
    _y = event_manifest['EventDate'].dt.year
    _start = _y.where(event_manifest['EventDate'].dt.month >= 7, _y - 1)
    event_manifest['Season'] = (
        _start.astype('Int64').astype(str).str[-2:] + '-' +
        (_start + 1).astype('Int64').astype(str).str[-2:]
    ).where(event_manifest['EventDate'].notna(), None)

    history_df.columns = history_df.columns.str.strip()
    history_df['EventDate'] = pd.to_datetime(history_df.get('EventDate'), errors='coerce')

    history_df = history_df.drop(columns=[
        'EventName', 'Season', 'EventType', 'EventStatus',
        'EventClass', 'EventVenue', 'EventGenre'
    ], errors='ignore')

    manifest_deduped = event_manifest.drop_duplicates(subset='EventId')
    merged_history = history_df.merge(
        manifest_deduped[['EventId', 'EventName', 'Season', 'EventType', 'EventStatus',
                          'EventClass', 'EventVenue', 'EventGenre', 'EventCapacity']],
        on='EventId', how='left'
    )

    for c in ['EventType', 'EventStatus', 'TicketStatus']:
        if c in merged_history.columns:
            merged_history[c] = merged_history[c].astype(str).str.strip().str.title()

    merged_history['Quantity'] = pd.to_numeric(merged_history.get('Quantity'), errors='coerce').fillna(0)
    merged_history['TicketTotal'] = pd.to_numeric(merged_history.get('TicketTotal'), errors='coerce').fillna(0)
    merged_history['EventCapacity'] = pd.to_numeric(merged_history.get('EventCapacity'), errors='coerce')

    return event_manifest, merged_history
