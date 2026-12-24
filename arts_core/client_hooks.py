"""
ClientHooks protocol — client-specific pre-processing hooks.

Phase 0 of the arts-core extraction. Lets core pipeline functions
delegate client-variable logic to a client-supplied hooks object. The
protocol itself is generic and lives in arts-core (eventually); each
client ships an implementation.

Hook methods all take (df, config, logger) so they can read roster
paths, discount patterns, etc. from the config without needing hook
state. Methods return the (possibly modified) DataFrame.

Current hooks:
  normalize_sales(df, config, logger) → df
    Pre-catalog sales cleanup (venue name normalization, data hygiene).

  pre_patron_flags(df, config, logger) → df
    Add client-specific patron flags (chorus membership, board status,
    DuesTxn, Student). Replaces the roster-loading block previously
    inside venue_and_attribute_processing.

Future hooks (Phase 0 continues):
  excluded_discount_patterns() → list[str]
    Already on ClientConfig; could also live here for symmetry.
"""

from typing import Protocol

import pandas as pd


class ClientHooks(Protocol):
    """Protocol — any client-specific hooks object implements these."""

    def normalize_sales(self, df: pd.DataFrame, config, logger) -> pd.DataFrame:
        """Pre-catalog sales DataFrame cleanup."""
        ...

    def pre_patron_flags(self, df: pd.DataFrame, config, logger) -> pd.DataFrame:
        """Add client-specific patron flag columns."""
        ...


class NoOpClientHooks:
    """Default hooks — no client-specific logic. Suitable as a starting
    point for a new client where nothing special is needed yet."""

    def normalize_sales(self, df: pd.DataFrame, config, logger) -> pd.DataFrame:
        return df

    def pre_patron_flags(self, df: pd.DataFrame, config, logger) -> pd.DataFrame:
        return df
