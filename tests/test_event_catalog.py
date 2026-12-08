"""
Tests for sources/event_catalog.py — auto-placeholder, instance exclusion,
capacity resolution chain.
"""

import pandas as pd
import pytest

from arts_core.catalog.loader import (
    _auto_tag_new_event,
    _derive_season,
    _derive_event_type,
    _derive_event_status,
)


def test_derive_season_jul_jun_boundary():
    """Fiscal year boundary — July = new season, June = tail of prior."""
    dates = pd.Series(pd.to_datetime([
        '2024-07-01',  # start of 24-25
        '2024-12-15',  # middle of 24-25
        '2025-06-30',  # end of 24-25
        '2025-07-01',  # start of 25-26
    ]))
    seasons = _derive_season(dates)
    assert seasons.tolist() == ['24-25', '24-25', '24-25', '25-26']


def test_derive_season_handles_nan():
    dates = pd.Series([pd.NaT, pd.Timestamp('2024-10-15')])
    seasons = _derive_season(dates)
    assert seasons.iloc[0] is None
    assert seasons.iloc[1] == '24-25'


def test_derive_event_type_patterns():
    """Subscription/voucher names → Subscription; else Live."""
    assert _derive_event_type('2024-25 Subscriptions') == 'Subscription'
    assert _derive_event_type('Voucher: Pick 5') == 'Subscription'
    assert _derive_event_type('Messiah 2024') == 'Live'
    assert _derive_event_type(None) == 'Live'


def test_derive_event_status_future_vs_complete():
    """EventDate > as_of → Future, else Complete."""
    as_of = pd.Timestamp('2024-12-01')
    assert _derive_event_status(pd.Timestamp('2024-11-15'), as_of) == 'Complete'
    assert _derive_event_status(pd.Timestamp('2025-03-10'), as_of) == 'Future'
    assert _derive_event_status(pd.NaT, as_of) is None


def test_auto_tag_detects_placeholder_patterns():
    """New-event auto-tagging recognizes subscription/test/template names."""
    inc, note = _auto_tag_new_event('2026-2027 Subscriptions')
    assert inc is False
    assert 'subscription' in note.lower()

    inc, note = _auto_tag_new_event('Staff Test Event')
    assert inc is False
    assert 'test' in note.lower()

    inc, note = _auto_tag_new_event('Template: Standard Ticket')
    assert inc is False
    assert 'template' in note.lower()


def test_auto_tag_marks_normal_events_for_review():
    """Regular event names → active + needs_capacity_review."""
    inc, note = _auto_tag_new_event('Yo-Yo Ma with Boston Symphony')
    assert inc is True
    assert 'review' in note.lower() or 'please classify' in note.lower()


def test_auto_tag_handles_voucher_variants():
    """Pick/voucher/placeholder names also auto-excluded."""
    for name in ('Pick 5 Subscription', 'pick later - select later',
                 'Dual Voucher 2025', 'PLACEHOLDER event'):
        inc, _ = _auto_tag_new_event(name)
        assert inc is False, f'{name!r} should auto-exclude'
