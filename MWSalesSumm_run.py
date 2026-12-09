#!/usr/bin/env python
"""
Copyright (c) Nolichucky Associates 2024. All Rights Reserved.

This software is the confidential and proprietary information of Nolichucky Associates.
You shall not disclose such Confidential Information and shall use it only in accordance
 with the terms of the license agreement you entered into with Nolichucky Associates.

Unauthorized copying of this file, via any medium, is strictly prohibited.
Proprietary and confidential.

Project: Music Worcester Patron and Event Analytics

Author: Anthony Smith
Date: September, 2024

Usage:
    .venv1/bin/python MWSalesSumm_run.py [--anonymize] [--log-level DEBUG]
                                         [--data-dir /path] [--sales-file name.csv]
                                         [--source salesforce_mw]
"""
import argparse
import dataclasses
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import MW_functions as mw
import arts_core.sources as sources
from mw_client_config import MW_CONFIG

DEFAULT_DATA_DIR = str(MW_CONFIG.working_dir)
DEFAULT_SALES_FILE = MW_CONFIG.sales_file
DEFAULT_SOURCE = MW_CONFIG.source


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Run the Music Worcester sales/patron processing pipeline (stage 1).'
    )
    p.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                   help=f'Working directory (default: {DEFAULT_DATA_DIR})')
    p.add_argument('--sales-file', default=DEFAULT_SALES_FILE,
                   help=f'Ticket export filename (default: {DEFAULT_SALES_FILE})')
    p.add_argument('--source', default=DEFAULT_SOURCE,
                   choices=sources.available_sources(),
                   help=f'Ticketing-system adapter to use (default: {DEFAULT_SOURCE}). '
                        f'See sources/ for available adapters.')
    p.add_argument('--anonymize', action='store_true',
                   help='Use anonymized dataset (skip identity + geo processing)')
    p.add_argument('--log-level', default='INFO',
                   choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                   help='Console log level (default: INFO). File log is always DEBUG.')
    return p.parse_args(argv)


args = _parse_args()

# Build the active config by overlaying CLI args on MW_CONFIG. Anything
# not CLI-exposed (season weights, roster files, geo, etc.) stays at its
# MW_CONFIG default. In Phase 1, main() reads from config throughout.
config = dataclasses.replace(
    MW_CONFIG,
    working_dir=Path(args.data_dir),
    sales_file=args.sales_file,
    source=args.source,
)
anonymized = args.anonymize
numeric_level = getattr(logging, args.log_level.upper())

os.chdir(str(config.working_dir))

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    f_handler = logging.FileHandler(os.path.join(str(config.working_dir), 'sales.log'), mode='w')
    f_handler.setFormatter(logging.Formatter('%(asctime)s - %(lineno)s - %(levelname)s - %(message)s'))
    f_handler.setLevel(logging.DEBUG)
    logger.addHandler(f_handler)

    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
    c_handler.setLevel(numeric_level)
    logger.addHandler(c_handler)

# Output / run constants — not yet config fields (Phase 1 candidates when
# output paths get parameterized).
output_file       = 'DataMerge.csv'
anon_output_file  = 'anon_' + output_file
rates_file        = 'RetChurnRates.csv'
patrons_file      = 'Patrons.csv'

RFMScoreThreshold   = 0      # RFM score below which we don't look up lat/long
# Geocoding disabled by default — ZIP-based region assignment is sufficient for
# current regional views. Flip to True (and export GOOGLE_GEOCODE_API_KEY) to
# re-enable Lat/Long lookup.
GetLatLong          = False
new_threshold       = 250    # days since First Event for "New"
reengaged_threshold = 2.5    # years since previous event for "Returning"

logger.info('Client: %s', config.client_name)
logger.info('Input files:  %s, %s', config.sales_file, config.regions_file)
logger.info('Output file:  %s', output_file)
logger.info('Mode: %s  Source: %s', 'anonymized' if anonymized else 'full', config.source)


def main(config, output_file):
    """Orchestrate stage-1 processing: load sales + event catalog, produce DataMerge + Patrons.

    Takes a ClientConfig instance. In Phase 1, this becomes the only
    argument (output paths move onto config too) and the logic moves into
    arts-core/pipelines/stage1.py.
    """
    if not anonymized:
        logger.info('Using full dataset')

        # Source adapter converts a vendor ticket export to the canonical schema
        # (see canonical_schema.py). Default source is salesforce_mw.
        sales_df = sources.load(config.source, config.sales_file,
                                config.years_of_data, logger, config=config)

        # Source-agnostic initial cleanup (AccountId hash, test-event filter, NA fills)
        sales_df = mw.sales_initial_prep(sales_df, logger)

        # Client-specific sales normalization (venue name canonicalization etc.)
        if config.hooks is not None:
            sales_df = config.hooks.normalize_sales(sales_df, config, logger)

        # Client-specific roster-based patron flags (chorus, board, dues, student)
        if config.hooks is not None:
            sales_df = config.hooks.pre_patron_flags(sales_df, config, logger)

        # Core: Subscriber flag + EventName coercion. No client-specific
        # arguments needed now that roster flags moved to hooks.
        sales_df = mw.venue_and_attribute_processing(sales_df, logger)

        # Build event catalog from the three-table structure (venues.csv,
        # event_classification.csv, instance_overrides.csv) + the sales frame.
        # Replaces load_event_manifest; produces the equivalent event_df shape.
        # Returns excluded_instance_ids for instance-level exclusions.
        from arts_core.catalog.loader import load_event_catalog
        event_df, excluded_instance_ids = load_event_catalog(sales_df, logger)

        # Drop sales rows for instance-level exclusions (rehearsals, previews,
        # receptions, "do not use" tests) so they don't flow into DataMerge.
        if excluded_instance_ids:
            before = len(sales_df)
            sales_df = sales_df[~sales_df['InstanceId_sales'].isin(excluded_instance_ids)].copy()
            logger.info('Dropped %s sales rows for instance-level exclusions',
                        f'{before - len(sales_df):,}')

        # Merge sales with event attributes
        sales_events_df = mw.combine_sales_and_events(sales_df,
                                                  event_df,
                                                  logger)

        # Audit merged frame against the canonical schema (warns-only, non-gating)
        sources.validate_canonical(sales_events_df, source=config.source, logger=logger)

        # Determine event counts for genres, classes, and venues
        #sales_events_df = mw.genre_counts(sales_events_df, logger)
        sales_events_df = mw.event_counts(sales_events_df, logger, event_column='EventGenre')  # Count genres
        sales_events_df = mw.event_counts(sales_events_df, logger, event_column='EventClass')  # Count classes
        sales_events_df = mw.event_counts(sales_events_df, logger, event_column='EventVenue')  # Count venues

        # Final cleanup and write output file
        sales_events_df = mw.final_processing_and_output(sales_events_df,
                                                         output_file,
                                                         config,
                                                         logger,
                                                         processDonations = True)
    else:
        logger.info(f'Using anonymized dataset')
        sales_events_df= mw.load_anonymized_dataset(anon_output_file, logger)

    rates_df = mw.calculate_retention_and_churn(sales_events_df,logger)
    rates_df.to_csv(rates_file)
    logger.info(f'Retention rate data written to {rates_file}')

# Final write patron details file
    patrons_df = mw.get_patron_details(sales_events_df,
                                       rates_df,
                                       RFMScoreThreshold, GetLatLong,
                                       config.regions_file,
                                       patrons_file,
                                       anonymized,
                                       new_threshold,
                                       reengaged_threshold,
                                       config,
                                       logger)

if __name__ == '__main__':
    try:
        start = perf_counter()
        main(config, output_file)
        elapsed = timedelta(seconds=(perf_counter() - start)).total_seconds()
        print(f'Success. Total Time: {elapsed:.2f}s')
    except Exception:
        logger.exception('Pipeline failed')
        sys.exit(1)




