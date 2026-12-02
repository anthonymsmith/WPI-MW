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
"""
import argparse
import logging
import os
import sys
from datetime import timedelta
from time import perf_counter

import MW_functions as mw

DEFAULT_DATA_DIR = '/Users/antho/Documents/WPI-MW'
DEFAULT_SALES_FILE = 'SalesforceLatest.csv'


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Run the Music Worcester sales/patron processing pipeline (stage 1).'
    )
    p.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                   help=f'Working directory (default: {DEFAULT_DATA_DIR})')
    p.add_argument('--sales-file', default=DEFAULT_SALES_FILE,
                   help=f'Raw Salesforce export CSV (default: {DEFAULT_SALES_FILE})')
    p.add_argument('--anonymize', action='store_true',
                   help='Use anonymized dataset (skip identity + geo processing)')
    p.add_argument('--log-level', default='INFO',
                   choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                   help='Console log level (default: INFO). File log is always DEBUG.')
    return p.parse_args(argv)


args = _parse_args()
data_dir = args.data_dir
anonymized = args.anonymize
sales_file = args.sales_file
numeric_level = getattr(logging, args.log_level.upper())

os.chdir(data_dir)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    f_handler = logging.FileHandler(os.path.join(data_dir, 'sales.log'), mode='w')
    f_handler.setFormatter(logging.Formatter('%(asctime)s - %(lineno)s - %(levelname)s - %(message)s'))
    f_handler.setLevel(logging.DEBUG)
    logger.addHandler(f_handler)

    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
    c_handler.setLevel(numeric_level)
    logger.addHandler(c_handler)

# input file names
manifest_file = 'EventManifest.xlsx'            # Manually created with event attributes
PnL_file      = 'Budget/EventPnL.xlsx'          # Manually updated Event Profit and Loss file
chorus_file   = 'Worcester Chorus current members.xlsx'  # Chorus members (manual)
regions_file  = 'regions_computed.csv'          # Region mapping
board_file    = 'BoardCorporators.csv'          # Board/corporators

# output file names
PnLProcessed_file = 'Budget/EventPnLProcessed.csv'
output_file       = 'DataMerge.csv'
anon_output_file  = 'anon_' + output_file
rates_file        = 'RetChurnRates.csv'
patrons_file      = 'Patrons.csv'

# Static parameters
usps_userid         = '3MUSIC10O3813'
RFMScoreThreshold   = 0      # RFM score below which we don't look up lat/long
# Geocoding disabled by default — ZIP-based region assignment is sufficient for
# current regional views. Flip to True (and export GOOGLE_GEOCODE_API_KEY) to
# re-enable Lat/Long lookup.
GetLatLong          = False
yearsOfData         = 15     # transaction history to keep
new_threshold       = 250    # days since First Event for "New"
reengaged_threshold = 2.5    # years since previous event for "Returning"

logger.info('Input files:  %s, %s, %s, %s', manifest_file, PnL_file, sales_file, regions_file)
logger.info('Output files: %s, %s', PnLProcessed_file, output_file)
logger.info('Mode: %s', 'anonymized' if anonymized else 'full')

"""
Function: main

Description:
    This is the main function that orchestrates the processing of event, sales, and financial data.
    It loads and processes the event manifest, merges profit and loss (PnL) data with event data,
    processes sales data, and combines all datasets for further analysis.
    The function also generates patron details, including venue and genre segmentation,
    and outputs the final processed data to specified files.

Parameters:
    manifest_file (str): The file path to the event manifest Excel file.
    PnL_file (str): The file path to the Excel file containing PnL data.
    PnLProcessed_file (str): The file path where the processed PnL data will be saved as a CSV.
    sales_file (str): The file path to the Salesforce sales data CSV file.
    regions_file (str): The file path to the CSV file containing regional mapping data.
    output_file (str): The file path where the final combined and processed data will be saved as a CSV.

Process:
    1. **Load Event Manifest**: Loads event data from the manifest file.
    2. **Merge PnL Data**: Merges PnL data with event information and writes the processed PnL data to a file.
    3. **Load Sales Data**: Loads sales data from the Salesforce report.
    4. **Initial Sales Cleanup**: Performs initial cleanup on the sales data, including removing redundant data and filling missing values.
    5. **Venue and Attribute Processing**: Processes venue names and adds attributes like chorus membership, student status, and subscription status.
    6. **Merge Sales with Event Data**: Combines sales and event data to create a unified dataset.
    7. **Genre Segment Processing**: Calculates genre preferences and other segments for each account.
    8. **Final Processing and Output**: Cleans up the combined dataset and writes the final processed data to an output file.
    9. **Generate Patron Details**: Generates detailed patron data, including RFM scores and segment assignments, and writes this to the specified file.

Returns:
    None: The processed data is written to the specified output files.

Exceptions:
    - Catches any exceptions during the execution and logs them.
"""
def main(manifest_file,
         PnL_file,
         PnLProcessed_file,
         sales_file, # Updated52
         regions_file,
         output_file): # Updated

    if not anonymized:
        logger.info(f'Using full dataset')

        # Load event manifest containing event attributes
        #logger.debug(f'Loading events data')
        event_df = mw.load_event_manifest(manifest_file,
                                          logger)

        # Merge PnL data with manifest and write out PnL_Processed file.
        #logger.debug(f'Processing PnL data')
        event_df = mw.add_PnL_data(event_df,
                                   PnL_file,
                                   PnLProcessed_file,
                                   logger)

        # Load sales data from Salesforce report
        sales_df = mw.load_sales_file(sales_file,
                                      yearsOfData,
                                      logger)

        # Initial cleanup of Salesforce data
        sales_df = mw.sales_initial_prep(sales_df, logger)

        # Determine venue and intial segments
        sales_df = mw.venue_and_attribute_processing(sales_df,
                                                     chorus_file,
                                                     board_file,
                                                     logger)

        # Merge sales with event attributes
        sales_events_df = mw.combine_sales_and_events(sales_df,
                                                  event_df,
                                                  logger)

        # Determine event counts for genres, classes, and venues
        #sales_events_df = mw.genre_counts(sales_events_df, logger)
        sales_events_df = mw.event_counts(sales_events_df, logger, event_column='EventGenre')  # Count genres
        sales_events_df = mw.event_counts(sales_events_df, logger, event_column='EventClass')  # Count classes
        sales_events_df = mw.event_counts(sales_events_df, logger, event_column='EventVenue')  # Count venues

        # Final cleanup and write output file
        sales_events_df = mw.final_processing_and_output(sales_events_df,
                                                         output_file,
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
                                       RFMScoreThreshold,GetLatLong,
                                       regions_file,
                                       patrons_file,
                                       anonymized,
                                       new_threshold,
                                       reengaged_threshold,
                                       logger)

if __name__ == '__main__':
    try:
        start = perf_counter()
        main(manifest_file,
             PnL_file,
             PnLProcessed_file,
             sales_file,
             regions_file,
             output_file)
        elapsed = timedelta(seconds=(perf_counter() - start)).total_seconds()
        print(f'Success. Total Time: {elapsed:.2f}s')
    except Exception:
        logger.exception('Pipeline failed')
        sys.exit(1)




