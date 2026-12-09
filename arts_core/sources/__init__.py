"""Ticketing-system adapters that produce canonical-schema DataFrames.

Add a new source by creating sources/<vendor>.py with a public `load(path,
yearsOfData, logger) -> pd.DataFrame`. Register it in `_ADAPTERS` below and
it becomes available via `MWSalesSumm_run.py --source <vendor>`.

See arts_core/canonical/schema.py for the DataFrame contract adapters
must satisfy.
"""

from arts_core.canonical import schema as canonical_schema

from . import salesforce_pm

_ADAPTERS = {
    'salesforce_pm': salesforce_pm.load,
    # Back-compat alias — MW_CONFIG used this name pre-Phase-1.
    'salesforce_mw': salesforce_pm.load,
}


def load(source, path, yearsOfData, logger, config=None):
    """Dispatch to the named adapter and return its canonical frame.

    `config` is a ClientConfig instance; adapters that need client-
    specific values (e.g., the SF-PM adapter's instance_event_remap)
    read them from it. Legacy adapters that ignore config still work.
    """
    if source not in _ADAPTERS:
        raise ValueError(
            f"Unknown source {source!r}. Available: {sorted(_ADAPTERS)}"
        )
    return _ADAPTERS[source](path, yearsOfData, logger, config=config)


def available_sources():
    """List of registered adapter names."""
    return sorted(_ADAPTERS)


def validate_canonical(df, source, logger):
    """Pipeline-friendly audit of a merged ticket frame against canonical_schema.

    Called after combine_sales_and_events when canonical identity columns
    (EventId / EventName / InstanceId / EventDate / EventInstance / VenueName)
    have been populated from the manifest side of the merge.

    Runs canonical_schema.validate() in non-strict mode (unknown columns
    logged as warnings, not errors) and catches any SchemaValidationError so
    the pipeline continues. The intent is audit telemetry: surface schema
    violations without gating the run. Hard gating lives in tests and CI, not
    in the pipeline entry point.

    Known expected warnings for the SF adapter:
      - Unknown columns: SF sidecars (EventDate_sales, EventId_sales,
        InstanceId_sales, EventName_sales, EventInstance_sales,
        VenueName_sales), pipeline-derived columns (AccountId,
        PatronStatus, ChorusMember, DuesTxn, Student, Subscriber,
        IsComp), and unused SF carry-overs (Total, PaymentTxnId,
        OrderCreatedDate).
      - Null-in-non-nullable on EventId / EventName / InstanceId / EventDate:
        happens for orphan sales rows that didn't match the manifest; the
        pipeline already surfaces these to missing_events.csv.
    """
    try:
        canonical_schema.validate(df, source=source, strict=False)
        logger.info('[%s] canonical schema validation: clean', source)
    except canonical_schema.SchemaValidationError as e:
        logger.warning('[%s] canonical schema validation issues:\n%s', source, e)
