"""SiteHooks + NoOpSiteHooks + MWSiteHooks protocol tests."""

import pandas as pd

from arts_core.site_hooks import SiteHooks, NoOpSiteHooks


def test_noop_hooks_pass_through_df(silent_logger):
    """NoOpSiteHooks returns the DataFrame unchanged."""
    df = pd.DataFrame({'VenueName_sales': ['Big Hall', 'Small Room'],
                       'AccountName': ['Alice', 'Bob']})
    hooks = NoOpSiteHooks()
    out1 = hooks.normalize_sales(df, config=None, logger=silent_logger)
    assert out1 is df  # same object, not a copy
    out2 = hooks.pre_patron_flags(df, config=None, logger=silent_logger)
    assert out2 is df


def test_noop_hooks_satisfies_protocol():
    """NoOpSiteHooks is a valid SiteHooks implementation."""
    hooks = NoOpSiteHooks()
    # Protocol check (structural — no inheritance required)
    assert hasattr(hooks, 'normalize_sales')
    assert hasattr(hooks, 'pre_patron_flags')
    assert callable(hooks.normalize_sales)
    assert callable(hooks.pre_patron_flags)


def test_mw_hooks_normalize_mechanics_hall_variants(silent_logger):
    """MWSiteHooks.normalize_sales collapses Mechanics-Hall variants."""
    from mw_site_hooks import MWSiteHooks
    df = pd.DataFrame({
        'VenueName_sales': [
            'Mechanics Hall',
            'Mechanics Hall Worcester',
            'Mechanics Hall, Worcester MA',
            'The Hanover Theatre',
            None,
        ],
    })
    out = MWSiteHooks().normalize_sales(df, config=None, logger=silent_logger)
    # All Mechanics-* rows collapse to canonical "Mechanics Hall"
    assert (out.loc[0:2, 'VenueName_sales'] == 'Mechanics Hall').all()
    # Non-Mechanics venues untouched
    assert out.loc[3, 'VenueName_sales'] == 'The Hanover Theatre'


def test_mw_config_hooks_is_mwsite_hooks():
    """MW_CONFIG ships with MWSiteHooks wired in."""
    from mw_client_config import MW_CONFIG
    from mw_site_hooks import MWSiteHooks
    assert isinstance(MW_CONFIG.hooks, MWSiteHooks)
