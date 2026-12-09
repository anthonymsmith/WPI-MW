"""Tests for the SF-PM adapter's instance → synthetic EventId remap.

Adapter is now generic — the remap dict comes from ClientConfig. These
tests exercise the function against both a stub dict and MW's actual
remap (via MW_INSTANCE_EVENT_REMAP in mw_client_config).
"""

import pandas as pd

from arts_core.sources.salesforce_pm import _remap_instance_event_ids


def test_remap_rewrites_known_instance(silent_logger):
    """An InstanceId in the remap gets its EventId rewritten."""
    remap = {'target_instance': 'synthetic_eid'}
    df = pd.DataFrame({
        'InstanceId_sales': ['target_instance', 'unrelated_instance'],
        'EventId_sales': ['original_eid', 'other_eid'],
    })
    out = _remap_instance_event_ids(df, remap, silent_logger)
    assert out.loc[0, 'EventId_sales'] == 'synthetic_eid'
    assert out.loc[1, 'EventId_sales'] == 'other_eid'


def test_remap_is_noop_without_matches(silent_logger):
    """No InstanceIds in the remap → EventId_sales untouched."""
    remap = {'something_else': 'synth'}
    df = pd.DataFrame({
        'InstanceId_sales': ['no_match_1', 'no_match_2'],
        'EventId_sales': ['A', 'B'],
    })
    out = _remap_instance_event_ids(df, remap, silent_logger)
    assert out['EventId_sales'].tolist() == ['A', 'B']


def test_remap_empty_dict_is_noop(silent_logger):
    """Empty remap (default for clients without shared-EventId cases)."""
    df = pd.DataFrame({'InstanceId_sales': ['a', 'b'], 'EventId_sales': ['A', 'B']})
    out = _remap_instance_event_ids(df, {}, silent_logger)
    assert out['EventId_sales'].tolist() == ['A', 'B']


def test_mw_remap_has_expected_messiah_entries():
    """Regression — MW's remap still carries the 4 Messiah entries."""
    from mw_client_config import MW_INSTANCE_EVENT_REMAP as r
    assert 'a0F3o00000nij6O' in r   # Messiah '21 Live Stream
    assert 'a0F3o00000nima0' in r   # Messiah '21 On Demand
    assert 'a0FVU0000042hUn' in r   # Messiah 2025 On Demand
    assert 'a0FVU000005VxqX' in r   # Messiah 2026 On Demand
    assert r['a0F3o00000nij6O'] == 'a0S3o00001JujEy_V'
    assert r['a0F3o00000nima0'] == 'a0S3o00001JujEy_V'
