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

import arts_core.sources as sources
from arts_core.pipelines.stage1 import run_stage1, Stage1Options, Stage1Outputs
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


_outputs = Stage1Outputs(
    data_merge=output_file,
    anon_data_merge=anon_output_file,
    rates=rates_file,
    patrons=patrons_file,
)
_options = Stage1Options(
    anonymized=anonymized,
    rfm_score_threshold=RFMScoreThreshold,
    get_lat_long=GetLatLong,
    new_threshold=new_threshold,
    reengaged_threshold=reengaged_threshold,
)


if __name__ == '__main__':
    try:
        start = perf_counter()
        run_stage1(config, outputs=_outputs, options=_options, logger=logger)
        elapsed = timedelta(seconds=(perf_counter() - start)).total_seconds()
        print(f'Success. Total Time: {elapsed:.2f}s')
    except Exception:
        logger.exception('Pipeline failed')
        sys.exit(1)




