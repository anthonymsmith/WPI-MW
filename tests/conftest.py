"""
Shared fixtures for the test suite.

Fixtures here are synthetic — no real MW data. Each test module uses
these to exercise generic library code (canonical schema, catalog
loader, hierarchy) in a client-agnostic way. Phase 1 of the arts-core
extraction expects these fixtures to move alongside the code into the
new library repo.
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import pytest


# Make the repo root importable (same layout as production)
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def silent_logger():
    """A quiet logger — tests don't need to see INFO output."""
    lg = logging.getLogger("test-silent")
    lg.setLevel(logging.CRITICAL)
    return lg


@pytest.fixture
def mini_sales_df():
    """Minimal canonical sales frame — 6 rows across 3 events, 2 venues.

    Shape matches post-adapter output (canonical column names + _sales
    sidecars retained for the manifest merge).
    """
    return pd.DataFrame({
        'EventId_sales': ['E1', 'E1', 'E2', 'E2', 'E3', 'E3'],
        'InstanceId_sales': ['I1', 'I1', 'I2', 'I2', 'I3', 'I3'],
        'EventName_sales': ['Alpha Concert', 'Alpha Concert',
                            'Beta Recital', 'Beta Recital',
                            'Test Preview', 'Test Preview'],
        'EventInstance_sales': ['Fri 8pm'] * 2 + ['Sat 7pm'] * 2 + ['Rehearsal'] * 2,
        'EventDate_sales': ['2024-10-15'] * 2 + ['2024-11-20'] * 2 + ['2024-10-01'] * 2,
        'VenueName_sales': ['Big Hall', 'Big Hall', 'Small Room', 'Small Room',
                            'Big Hall', 'Big Hall'],
        'AccountName': ['Alice', 'Bob', 'Alice', 'Carol', 'Bob', 'Dave'],
        'Quantity': [2, 1, 1, 2, 1, 1],
        'ItemPrice': [50.0, 50.0, 25.0, 25.0, 0.0, 0.0],
        'TicketTotal': [100.0, 50.0, 25.0, 50.0, 0.0, 0.0],
        'OrderModifiedDate': pd.to_datetime([
            '2024-09-01', '2024-09-15',
            '2024-10-05', '2024-10-10',
            '2024-09-20', '2024-09-25',
        ]),
    })


@pytest.fixture
def mini_venues_df():
    """Synthetic venues.csv shape."""
    return pd.DataFrame({
        'EventVenue': ['Big Hall', 'Small Room'],
        'default_capacity': [1000, 200],
        'venue_type': ['Large', 'Small'],
    })


@pytest.fixture
def mini_classification_df():
    """Synthetic event_classification.csv shape.

    E1 is active, E2 is active with explicit capacity, E3 is auto-added
    placeholder. Covers the three main classification states.
    """
    return pd.DataFrame({
        'EventId': ['E1', 'E2'],
        'EventName': ['Alpha Concert', 'Beta Recital'],
        'EventDate': ['10/15/2024', '11/20/2024'],
        'EventVenue': ['Big Hall', 'Small Room'],
        'EventStatus': ['Complete', 'Complete'],
        'EventType': ['Live', 'Live'],
        'EventLoB': ['Concert', 'Concert'],
        'EventClass': ['Headliner', 'Standard'],
        'EventGenre': ['Classical', 'Classical'],
        'EventSubGenre': ['Orchestra', 'Piano'],
        'EventRepeat': [None, None],
        'PriceTier': ['Headliner', 'Standard'],
        'Pricing': [None, None],
        'FestivalRole': [None, None],
        'VenueConfig': ['Full', None],
        'EventCapacity': [None, 180],
        'needs_capacity_review': [False, False],
        'include_in_analytics': [True, True],
        'notes': [None, None],
    })


@pytest.fixture
def mini_overrides_df():
    """Synthetic instance_overrides.csv — one row excluding a test instance."""
    return pd.DataFrame({
        'EventName': ['Test Preview'],
        'EventInstance': ['Rehearsal'],
        'EventDate': ['2024-10-01'],
        'EventVenue': ['Big Hall'],
        'EventId': ['E3'],
        'InstanceId': ['I3'],
        'EventCapacity': [None],
        'EventCapacity_default': [None],
        'VenueConfig': [None],
        'VenueConfig_default': [None],
        'EventType': [None],
        'EventType_default': ['Live'],
        'include_in_analytics': [False],
        'notes': ['Test preview — not a real performance'],
    })
