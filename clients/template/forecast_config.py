"""
Template forecast configuration for a new Nolichucky arts client.

To adapt:
  1. Update FORECAST_SEASON to the current target season (e.g. '26-27')
  2. Update EVAL_SEASONS to the three most recent complete seasons
  3. Extend ALL_SEASONS_ORDERED with all seasons tracked
  4. Adjust WEIGHTS if client-specific season calibration applies
     (defaults are seeded from arts_core.priors.mw)
  5. Update WORKING_DIR to this client's absolute repo path

Phase 2+ work: the forecast_*.py scripts (currently copied over from the
MW repo) read from this module. Eventually they'll move under
arts_core.pipelines.stage_forecast and read entirely from ClientConfig.
"""

import os as _os

from arts_core.priors.mw import (
    SEASON_WEIGHTS as _MW_SEASON_WEIGHTS,
    LIFT_SHRINKAGE_K as _MW_LIFT_SHRINKAGE_K,
)

# ─── Repo location ────────────────────────────────────────────────────────
# ★ Update to this client's absolute path. Override at the shell with
# `<CLIENT>_WORKING_DIR=/path/elsewhere` if running on another machine.
WORKING_DIR = _os.environ.get(
    'TEMPLATE_WORKING_DIR',
    '/absolute/path/to/this/client/repo',
)

# ─── Comp-ticket handling ────────────────────────────────────────────────
INCLUDE_COMPS = True

# ─── Shared Bayesian-shrinkage K for PWYW and Side lifts ─────────────────
LIFT_SHRINKAGE_K = _MW_LIFT_SHRINKAGE_K

# ─── Season weights for training ──────────────────────────────────────────
# Start with MW's calibration. Override per-season after this client has
# enough history (usually after 2-3 seasons).
WEIGHTS = dict(_MW_SEASON_WEIGHTS)

# ─── Target season + evaluation windows ───────────────────────────────────
FORECAST_SEASON = ''                         # ★ e.g. '26-27'
EVAL_SEASONS = []                            # ★ e.g. ['23-24', '24-25', '25-26']

ALL_SEASONS_ORDERED = [                      # ★ extend as history grows
    # '18-19', '19-20', '20-21', '21-22',
    # '22-23', '23-24', '24-25', '25-26',
    # '26-27',
]


def assign_season_weight(season, weights=None):
    """Return the training weight for a season, defaulting to WEIGHTS.

    Pre-19-20 seasons and unknown seasons default to 1.0.
    """
    import pandas as pd
    if pd.isnull(season):
        return 1.0
    if season < '19-20':
        return 1.0
    return (weights if weights is not None else WEIGHTS).get(season, 1.0)
