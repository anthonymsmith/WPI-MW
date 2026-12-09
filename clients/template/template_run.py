#!/usr/bin/env python
"""
Template stage-1 runner for a new Nolichucky arts client.

To adapt:
  1. Rename to <client>_run.py (e.g. wcms_run.py)
  2. Update the import at the top to point at your client config
  3. Adjust DEFAULT_* constants if the vendor export or working dir differ

Usage:
    python <client>_run.py [--anonymize] [--log-level DEBUG]
                           [--data-dir /path] [--sales-file name.csv]
                           [--source salesforce_pm]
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

# ★ Update this import to your client's config module
from template_client_config import TEMPLATE_CONFIG as CLIENT_CONFIG


DEFAULT_DATA_DIR = str(CLIENT_CONFIG.working_dir)
DEFAULT_SALES_FILE = CLIENT_CONFIG.sales_file
DEFAULT_SOURCE = CLIENT_CONFIG.source


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=f'Run the {CLIENT_CONFIG.client_name} stage-1 pipeline.'
    )
    p.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                   help=f'Working directory (default: {DEFAULT_DATA_DIR})')
    p.add_argument('--sales-file', default=DEFAULT_SALES_FILE,
                   help=f'Ticket export filename (default: {DEFAULT_SALES_FILE})')
    p.add_argument('--source', default=DEFAULT_SOURCE,
                   choices=sources.available_sources(),
                   help=f'Ticketing-system adapter (default: {DEFAULT_SOURCE})')
    p.add_argument('--anonymize', action='store_true',
                   help='Use anonymized dataset (skip identity + geo processing)')
    p.add_argument('--log-level', default='INFO',
                   choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                   help='Console log level (default: INFO). File log is always DEBUG.')
    return p.parse_args(argv)


args = _parse_args()

# Overlay CLI args onto the client config
config = dataclasses.replace(
    CLIENT_CONFIG,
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

logger.info('Client: %s', config.client_name)
logger.info('Input files: %s, %s', config.sales_file, config.regions_file)
logger.info('Mode: %s  Source: %s', 'anonymized' if anonymized else 'full', config.source)


_outputs = Stage1Outputs(
    data_merge='DataMerge.csv',
    anon_data_merge='anon_DataMerge.csv',
    rates='RetChurnRates.csv',
    patrons='Patrons.csv',
)

_options = Stage1Options(
    anonymized=anonymized,
    rfm_score_threshold=0,
    get_lat_long=False,
    new_threshold=250,
    reengaged_threshold=2.5,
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
