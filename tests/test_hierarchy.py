"""HierarchyBucket + MW_HIERARCHY tests."""

import pytest

from arts_core.forecast.hierarchy import HierarchyBucket


def test_hierarchy_bucket_constructs_with_fields():
    b = HierarchyBucket(wa_col='WA_f1', label='F1 (Class+Venue+SubGenre)',
                        sf_eligible=True)
    assert b.wa_col == 'WA_f1'
    assert b.label == 'F1 (Class+Venue+SubGenre)'
    assert b.sf_eligible is True


def test_hierarchy_bucket_is_frozen():
    b = HierarchyBucket(wa_col='WA_f1', label='Test', sf_eligible=False)
    with pytest.raises((AttributeError, Exception)):
        b.wa_col = 'WA_f2'


def test_hierarchy_bucket_equality():
    """Two buckets with identical fields are equal (frozen dataclass behavior)."""
    b1 = HierarchyBucket(wa_col='WA_f1', label='F1', sf_eligible=True)
    b2 = HierarchyBucket(wa_col='WA_f1', label='F1', sf_eligible=True)
    assert b1 == b2
    assert hash(b1) == hash(b2)


def test_mw_hierarchy_ordering_and_contents():
    """MW's hierarchy has 7 buckets in the expected priority order."""
    from mw_hierarchy import MW_HIERARCHY
    assert len(MW_HIERARCHY) == 7
    # First bucket is Primary (most specific)
    assert MW_HIERARCHY[0].wa_col == 'WA_p'
    assert 'Primary' in MW_HIERARCHY[0].label
    # Last bucket is F4 (SubGenre-only, coarsest before F5)
    assert MW_HIERARCHY[-1].wa_col == 'WA_f4'
    assert 'F4' in MW_HIERARCHY[-1].label
    # Exactly three buckets are sf_eligible (F1, F2, F3)
    eligible = [b for b in MW_HIERARCHY if b.sf_eligible]
    assert len(eligible) == 3
    assert [b.wa_col for b in eligible] == ['WA_f1', 'WA_f2', 'WA_f3']
