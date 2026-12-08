"""Tests for the Salesforce adapter's instance → synthetic EventId remap."""

import pandas as pd

from sources.salesforce_mw import _remap_instance_event_ids, _INSTANCE_EVENT_REMAP


def test_remap_rewrites_known_instance(silent_logger):
    """An InstanceId in the remap table gets its EventId rewritten."""
    # Pick the first mapping from the actual remap table
    known_instance = next(iter(_INSTANCE_EVENT_REMAP))
    synthetic_eid = _INSTANCE_EVENT_REMAP[known_instance]

    df = pd.DataFrame({
        'InstanceId_sales': [known_instance, 'unrelated_instance'],
        'EventId_sales': ['original_eid', 'other_eid'],
    })
    out = _remap_instance_event_ids(df, silent_logger)
    assert out.loc[0, 'EventId_sales'] == synthetic_eid
    assert out.loc[1, 'EventId_sales'] == 'other_eid'


def test_remap_is_noop_without_matches(silent_logger):
    """No InstanceIds in the remap table → EventId_sales untouched."""
    df = pd.DataFrame({
        'InstanceId_sales': ['no_match_1', 'no_match_2'],
        'EventId_sales': ['A', 'B'],
    })
    out = _remap_instance_event_ids(df, silent_logger)
    assert out['EventId_sales'].tolist() == ['A', 'B']


def test_remap_table_has_expected_messiah_entries():
    """Regression test — the 4 Messiah entries that should be present."""
    assert 'a0F3o00000nij6O' in _INSTANCE_EVENT_REMAP  # Messiah '21 Live Stream
    assert 'a0F3o00000nima0' in _INSTANCE_EVENT_REMAP  # Messiah '21 On Demand
    assert 'a0FVU0000042hUn' in _INSTANCE_EVENT_REMAP  # Messiah 2025 On Demand
    assert 'a0FVU000005VxqX' in _INSTANCE_EVENT_REMAP  # Messiah 2026 On Demand
    # 2021 pair maps to the synthetic _V EventId
    assert _INSTANCE_EVENT_REMAP['a0F3o00000nij6O'] == 'a0S3o00001JujEy_V'
    assert _INSTANCE_EVENT_REMAP['a0F3o00000nima0'] == 'a0S3o00001JujEy_V'
