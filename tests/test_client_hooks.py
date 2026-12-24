"""ClientHooks + NoOpClientHooks + MWClientHooks protocol tests."""

import pandas as pd

from arts_core.client_hooks import ClientHooks, NoOpClientHooks


def test_noop_hooks_pass_through_df(silent_logger):
    """NoOpClientHooks returns the DataFrame unchanged."""
    df = pd.DataFrame({'VenueName_sales': ['Big Hall', 'Small Room'],
                       'AccountName': ['Alice', 'Bob']})
    hooks = NoOpClientHooks()
    out1 = hooks.normalize_sales(df, config=None, logger=silent_logger)
    assert out1 is df  # same object, not a copy
    out2 = hooks.pre_patron_flags(df, config=None, logger=silent_logger)
    assert out2 is df


def test_noop_hooks_satisfies_protocol():
    """NoOpClientHooks is a valid ClientHooks implementation."""
    hooks = NoOpClientHooks()
    # Protocol check (structural — no inheritance required)
    assert hasattr(hooks, 'normalize_sales')
    assert hasattr(hooks, 'pre_patron_flags')
    assert callable(hooks.normalize_sales)
    assert callable(hooks.pre_patron_flags)


def test_mw_hooks_normalize_mechanics_hall_variants(silent_logger):
    """MWClientHooks.normalize_sales collapses Mechanics-Hall variants."""
    from mw_client_hooks import MWClientHooks
    df = pd.DataFrame({
        'VenueName_sales': [
            'Mechanics Hall',
            'Mechanics Hall Worcester',
            'Mechanics Hall, Worcester MA',
            'The Hanover Theatre',
            None,
        ],
    })
    out = MWClientHooks().normalize_sales(df, config=None, logger=silent_logger)
    # All Mechanics-* rows collapse to canonical "Mechanics Hall"
    assert (out.loc[0:2, 'VenueName_sales'] == 'Mechanics Hall').all()
    # Non-Mechanics venues untouched
    assert out.loc[3, 'VenueName_sales'] == 'The Hanover Theatre'


def test_mw_config_hooks_is_mwclient_hooks():
    """MW_CONFIG ships with MWClientHooks wired in."""
    from mw_client_config import MW_CONFIG
    from mw_client_hooks import MWClientHooks
    assert isinstance(MW_CONFIG.hooks, MWClientHooks)
