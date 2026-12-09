"""
arts_core.pipelines.stage1 — stage-1 orchestration.

Takes a ClientConfig + output paths + run options and produces:
  - DataMerge.csv              (full processed transaction table)
  - anon_DataMerge.csv         (same, with PII stripped)
  - RetChurnRates.csv          (per-season retention/churn)
  - Patrons.csv                (per-patron metrics)
  - anon_Patrons.csv           (same, anonymized)
  - missing_events.csv         (diagnostic: sales rows that didn't join)

All stage functions live in arts_core.pipelines.stages.  Client-specific
pre-processing (venue name normalization, roster-based patron flags)
flows through config.hooks.

Phase 1 step 11 extracted this orchestrator from MWSalesSumm_run.main().
The client script now imports and calls run_stage1 instead of
duplicating the flow.
"""

from dataclasses import dataclass

from arts_core.catalog.loader import load_event_catalog
from arts_core.pipelines import stages as stg
import arts_core.sources as sources


@dataclass(frozen=True)
class Stage1Outputs:
    """Standard stage-1 output filenames. Overridable per-client."""
    data_merge: str = "DataMerge.csv"
    anon_data_merge: str = "anon_DataMerge.csv"
    rates: str = "RetChurnRates.csv"
    patrons: str = "Patrons.csv"


@dataclass(frozen=True)
class Stage1Options:
    """Stage-1 run tuning (geocoding, segmentation thresholds)."""
    anonymized: bool = False
    rfm_score_threshold: int = 0        # Below this, don't look up Lat/Long
    get_lat_long: bool = False          # Geocoding disabled by default
    new_threshold: int = 250            # days since First Event for "New"
    reengaged_threshold: float = 2.5    # years since previous event for "Returning"


def run_stage1(config, outputs=None, options=None, *, logger):
    """Run the full stage-1 pipeline.

    Parameters
    ----------
    config : ClientConfig
        Client-variable settings — source, sales file, roster paths,
        hierarchy, hooks, taxonomy, etc.
    outputs : Stage1Outputs, optional
        Output filenames; defaults to Stage1Outputs() standard names.
    options : Stage1Options, optional
        Run tuning (anonymized, geocoding, segmentation thresholds).
    logger : logging.Logger
        Required — stage functions log heavily and tests rely on it.

    Returns
    -------
    pandas.DataFrame
        The final Patrons DataFrame.
    """
    outputs = outputs or Stage1Outputs()
    options = options or Stage1Options()

    if not options.anonymized:
        logger.info('Using full dataset')

        # 1. Source adapter → canonical ticket schema
        sales_df = sources.load(
            config.source, config.sales_file,
            config.years_of_data, logger, config=config,
        )

        # 2. Source-agnostic initial cleanup
        sales_df = stg.sales_initial_prep(sales_df, logger)

        # 3. Client-specific sales normalization (venue names etc.)
        if config.hooks is not None:
            sales_df = config.hooks.normalize_sales(sales_df, config, logger)

        # 4. Client-specific roster-based patron flags (chorus, board, etc.)
        if config.hooks is not None:
            sales_df = config.hooks.pre_patron_flags(sales_df, config, logger)

        # 5. Core: Subscriber flag + EventName coercion
        sales_df = stg.venue_and_attribute_processing(sales_df, logger)

        # 6. Build event catalog from three-table structure + sales
        event_df, excluded_instance_ids = load_event_catalog(sales_df, logger)

        # 7. Drop sales rows for instance-level exclusions
        if excluded_instance_ids:
            before = len(sales_df)
            sales_df = sales_df[
                ~sales_df['InstanceId_sales'].isin(excluded_instance_ids)
            ].copy()
            logger.info(
                'Dropped %s sales rows for instance-level exclusions',
                f'{before - len(sales_df):,}',
            )

        # 8. Merge sales with event metadata
        sales_events_df = stg.combine_sales_and_events(sales_df, event_df, logger)

        # 9. Canonical schema audit (warns-only)
        sources.validate_canonical(sales_events_df, source=config.source, logger=logger)

        # 10. Per-patron event-attribute counts (feeds patron scoring)
        for col in ('EventGenre', 'EventClass', 'EventVenue'):
            sales_events_df = stg.event_counts(sales_events_df, logger, event_column=col)

        # 11. Final transaction aggregation + DataMerge output
        sales_events_df = stg.final_processing_and_output(
            sales_events_df, outputs.data_merge, config, logger, processDonations=True,
        )
    else:
        logger.info('Using anonymized dataset')
        sales_events_df = stg.load_anonymized_dataset(outputs.anon_data_merge, logger)

    # 12. Retention / churn rates
    rates_df = stg.calculate_retention_and_churn(sales_events_df, logger)
    rates_df.to_csv(outputs.rates)
    logger.info('Retention rate data written to %s', outputs.rates)

    # 13. Patron details → Patrons.csv (+ anon_Patrons.csv)
    patrons_df = stg.get_patron_details(
        sales_events_df,
        rates_df,
        options.rfm_score_threshold,
        options.get_lat_long,
        config.regions_file,
        outputs.patrons,
        options.anonymized,
        options.new_threshold,
        options.reengaged_threshold,
        config,
        logger,
    )
    return patrons_df
