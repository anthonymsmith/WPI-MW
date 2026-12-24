"""
Template ClientHooks for a new Nolichucky arts client.

To adapt:
  1. Rename this file to <client>_client_hooks.py
  2. Rename TemplateClientHooks to <Client>ClientHooks
  3. Override `normalize_sales` or `pre_patron_flags` as needed
  4. If neither override is needed, delete this file entirely and use
     `hooks=NoOpClientHooks()` in the client config

Both hook methods take (df, config, logger) and return the (possibly
modified) DataFrame. See arts_core/client_hooks.py for the full protocol.
"""

from arts_core.client_hooks import NoOpClientHooks


class TemplateClientHooks(NoOpClientHooks):
    """Starter ClientHooks for a new client.

    By default, inherits NoOpClientHooks (pass-through on both methods).
    Override methods below to add client-specific pre-processing.
    """

    def normalize_sales(self, df, config, logger):
        """Pre-catalog sales cleanup — venue-name canonicalization etc.

        Example (MW's actual hook): collapse all Mechanics-Hall name
        variants to canonical "Mechanics Hall" before the catalog merge.

            mask = df['VenueName_sales'].fillna('').str.contains('Mechanics')
            df.loc[mask, 'VenueName_sales'] = 'Mechanics Hall'

        If the vendor export's venue names already match the client's
        canonical venues.csv rows, delete this override.
        """
        return df

    def pre_patron_flags(self, df, config, logger):
        """Add client-specific roster-based patron flag columns.

        Called after sales_initial_prep + normalize_sales, before the
        event catalog merge. Patron flags added here flow through the
        patron-metrics pipeline unchanged.

        Example (MW's actual hook): adds ChorusMember, PatronStatus,
        DuesTxn, Student flags from external roster files pointed to
        by config.roster_files. See mw_client_hooks.py for the full MW
        implementation.

        If this client has no rosters, delete this override and leave
        config.roster_files empty.
        """
        return df
