"""
Music Worcester SiteHooks implementation.

Phase 0 step 3: client-specific pre-processing extracted from
MW_functions.py. Each method below replaces a specific MW-only block
that was previously hardcoded in the "shared" pipeline.

In Phase 1, core pipeline functions call `config.hooks.<method>(df,
logger)` at well-defined extension points, and the MW-specific logic
lives entirely in this file. Non-MW clients supply their own
implementation (or inherit NoOpSiteHooks for sensible defaults).
"""

import pandas as pd


class MWSiteHooks:
    """Music Worcester's pre-processing hooks."""

    def normalize_sales(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Pre-catalog sales cleanup for MW's SF export quirks.

        Currently: collapse all Mechanics-Hall variants to the canonical
        "Mechanics Hall" venue name. SF exports sometimes carry
        "Mechanics Hall Worcester", "Mechanics Hall, Worcester, MA",
        etc.; the three-table catalog expects one canonical form.
        """
        before = df['VenueName_sales'].astype(str).value_counts().get('Mechanics Hall', 0)
        mask = df['VenueName_sales'].fillna('').str.contains('Mechanics')
        df.loc[mask, 'VenueName_sales'] = 'Mechanics Hall'
        after = df['VenueName_sales'].astype(str).value_counts().get('Mechanics Hall', 0)
        if logger and after > before:
            logger.debug('MWSiteHooks: normalized %s Mechanics Hall variants', after - before)
        return df
