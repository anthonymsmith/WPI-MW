"""
SiteHooks protocol — client-specific pre-processing hooks.

Phase 0 step 3 of the arts-core extraction. Lets core pipeline functions
delegate client-variable logic to a client-supplied hooks object. The
protocol itself is generic and lives in arts-core (eventually); each
client ships an implementation.

Current hooks (populated as logic moves out of MW_functions.py):
  normalize_sales(df, logger) → df
    Pre-catalog sales cleanup (venue name normalization, data hygiene).
    MW use: Mechanics Hall name normalization ("Mechanics Hall", "Mechanics
    Hall Worcester", etc. → "Mechanics Hall").

Future hooks (Phase 0 step 3 continues):
  pre_patron_flags(df, logger) → df
    Add client-specific patron flags (ChorusMember, PatronStatus, etc.)
  excluded_discount_patterns() → list[str]
    Discount codes to filter out of full-price-rate computation.
  instance_event_remap() → dict[str, str]
    Already on ClientConfig; could move here if we want all adapter
    customization in one place.
"""

from typing import Protocol

import pandas as pd


class SiteHooks(Protocol):
    """Protocol — any client-specific hooks object implements these."""

    def normalize_sales(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Pre-catalog sales DataFrame cleanup. Default is a no-op."""
        ...


class NoOpSiteHooks:
    """Default hooks — no client-specific logic. Suitable as a starting
    point for a new client where nothing special is needed yet."""

    def normalize_sales(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        return df
