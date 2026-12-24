"""
Music Worcester ClientHooks implementation.

Phase 0 of the arts-core extraction: client-specific pre-processing
extracted from MW_functions.py. Each method here replaces a specific
MW-only block that was previously hardcoded in the "shared" pipeline.

In Phase 1, core pipeline functions call `config.hooks.<method>(df,
config, logger)` at well-defined extension points, and the MW-specific
logic lives entirely in this file. Non-MW clients supply their own
implementation (or inherit NoOpClientHooks for sensible defaults).
"""

import pandas as pd


class MWClientHooks:
    """Music Worcester's pre-processing hooks."""

    def normalize_sales(self, df: pd.DataFrame, config, logger) -> pd.DataFrame:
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
            logger.debug('MWClientHooks: normalized %s Mechanics Hall variants', after - before)
        return df

    def pre_patron_flags(self, df: pd.DataFrame, config, logger) -> pd.DataFrame:
        """Add MW-specific patron flags from roster files + discount codes.

        Columns added:
          ChorusMember   — True if AccountName is on the chorus roster OR
                           if the order used the "Chorus Dues" discount code
          PatronStatus   — "board" / "corporator" / "patron" based on
                           BoardCorporators.csv match on FirstName+LastName
          DuesTxn        — True if DiscountCode contains "Chorus Dues"
                           (used to infer chorus membership)
          Student        — True if TicketType contains "Student"

        Roster file paths come from config.roster_files, which keys by
        the flag name (ChorusMember, BoardCorporator).
        """
        # Chorus members from the external roster
        chorus_file = config.roster_files['ChorusMember']
        chorus_members = set(
            pd.read_excel(chorus_file, usecols=['Account Name'])
            .dropna()['Account Name']
        )
        df['ChorusMember'] = df['AccountName'].isin(chorus_members)

        # Board / corporator status — merge on FirstName + LastName
        board_file = config.roster_files['BoardCorporator']
        board_df = pd.read_csv(board_file).dropna()
        board_df[['FirstName', 'LastName']] = \
            board_df['AccountName'].str.split(pat=' ', n=1, expand=True)
        df = df.merge(
            board_df[['FirstName', 'LastName', 'PatronStatus']],
            on=['FirstName', 'LastName'], how='left',
        )
        df['PatronStatus'] = df['PatronStatus'].fillna('patron')

        # Chorus-dues discount → also marks chorus membership
        df['DuesTxn'] = df['DiscountCode'].str.contains('Chorus Dues', na=False)
        df['ChorusMember'] = df['ChorusMember'] | df['DuesTxn']

        # Student ticket type (generic — kept here because MW cares; a
        # non-MW client without student pricing would skip)
        df['Student'] = df['TicketType'].str.contains('Student', na=False)

        if logger:
            logger.debug(
                'MWClientHooks: flagged %s ChorusMember, %s DuesTxn, %s Student',
                int(df['ChorusMember'].sum()),
                int(df['DuesTxn'].sum()),
                int(df['Student'].sum()),
            )
        return df
