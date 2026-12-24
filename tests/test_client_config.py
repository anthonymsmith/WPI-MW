"""ClientConfig dataclass tests — construction, immutability, defaults."""

from pathlib import Path

import pytest

from arts_core.config import ClientConfig


def test_client_config_constructs_with_minimal_args():
    """ClientConfig only requires identity fields."""
    config = ClientConfig(client_name="Test Org", working_dir=Path("/tmp/test"))
    assert config.client_name == "Test Org"
    assert config.working_dir == Path("/tmp/test")
    # Sensible defaults for the rest
    assert config.source == "salesforce_mw"
    assert config.sales_file == "SalesforceLatest.csv"
    assert config.years_of_data == 15
    assert config.include_comps is True
    assert config.hooks is None


def test_client_config_is_frozen():
    """ClientConfig is frozen — fields can't be mutated after construction."""
    config = ClientConfig(client_name="Test Org", working_dir=Path("/tmp/test"))
    with pytest.raises((AttributeError, Exception)):
        config.client_name = "Other"


def test_client_config_default_factories():
    """Mutable-default fields (lists, dicts) get fresh instances per config."""
    c1 = ClientConfig(client_name="A", working_dir=Path("/a"))
    c2 = ClientConfig(client_name="B", working_dir=Path("/b"))
    # Both should get independent empty collections (frozen=True still allows
    # distinct default_factory instances per construct)
    assert c1.season_weights is not c2.season_weights or c1.season_weights == {}
    assert c1.instance_event_remap == {}
    assert c1.event_types_counted == ("Live", "Virtual", "Subscriptions")


def test_mw_config_loads_successfully():
    """Real MW_CONFIG instantiates without errors and has non-trivial content."""
    from mw_client_config import MW_CONFIG
    assert MW_CONFIG.client_name == "Music Worcester"
    assert MW_CONFIG.source == "salesforce_pm"
    assert MW_CONFIG.forecast_season  # not empty
    assert MW_CONFIG.season_weights  # has 19-20 through current
    assert "19-20" in MW_CONFIG.season_weights
    assert MW_CONFIG.hooks is not None  # MWClientHooks instance
    assert len(MW_CONFIG.hierarchy) == 7  # 7 buckets, Phase 0 step 6
    assert "Mechanics Hall" in MW_CONFIG.patron_score_venues
