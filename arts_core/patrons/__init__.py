"""
arts_core.patrons — patron analytics primitives.

Re-exports from analytics.py so consumers can do either:

    from arts_core.patrons import calculate_event_scores, assign_segment
    # or
    from arts_core.patrons.analytics import calculate_event_scores

Analytics module holds the generic (non-client-specific) math:
  - calculate_event_scores     — TF-IDF-style preference scoring by venue/class/genre
  - calculate_growth_score     — patron growth-year metric
  - calculate_regularity       — regularity metric
  - calculate_patron_metrics   — RFM + composite metrics
  - assign_segment             — New/Returning/Lapsed/Re-engaged assignment
  - load_anonymized_dataset    — anon-dataset loader
  - plot_RFM, plot_*_scatter   — viz helpers (optional, require matplotlib)

Phase 1 kept the module intact (single-file move). May split into
scores / metrics / segments / viz submodules if the file grows or if
a future client needs to override just one piece.
"""

from .analytics import (
    assign_segment,
    calculate_event_scores,
    calculate_growth_score,
    calculate_patron_metrics,
    calculate_regularity,
    load_anonymized_dataset,
    plot_2D_scatter,
    plot_3D_scatter,
    plot_RFM,
    safe_divide,
)

__all__ = [
    "assign_segment",
    "calculate_event_scores",
    "calculate_growth_score",
    "calculate_patron_metrics",
    "calculate_regularity",
    "load_anonymized_dataset",
    "plot_2D_scatter",
    "plot_3D_scatter",
    "plot_RFM",
    "safe_divide",
]
