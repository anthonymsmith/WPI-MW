"""Adapter: Salesforce Patron Manager export → canonical ticket schema.

Owns all Salesforce-specific concerns: byte-level corruption repair, column
rename to canonical names, the final-state contract filter (drop
TicketStatus='Deleted' subscription-slot placeholders), and dtype coercion
for the two date columns the pipeline relies on downstream.

Not yet owned (future work, deliberately deferred to keep this commit a
pure behavior-preserving extraction):
  - The subscription-donation dedup in MW_functions.final_processing_and_output
    (SF duplicates ticket-time donations across every chosen performance;
    the fix suppresses ~$790k of phantom donation in current data). Would
    move here cleanly since it operates only on OrderNumber + EventName,
    both present after the rename.
  - Rename of CreatedDate → OrderModifiedDate per the canonical schema.
    Current adapter emits CreatedDate for downstream back-compat; 13
    references exist across MW_functions, Model_functions, and sales_timing
    that will update together in a follow-up commit.
  - validate() against canonical_schema — not called yet because the
    current emitted shape includes SF-specific sidecar columns
    (EventDate_sales, EventId_sales, InstanceId_sales, VenueName_sales,
    EventInstance_sales) that get consumed and dropped by
    combine_sales_and_events. Wiring validate() requires splitting those
    out first.
"""

import os
import shutil
from datetime import datetime, timedelta
from time import perf_counter

import pandas as pd


_SF_TO_CANONICAL = {
    'Ticket Order': 'OrderNumber',
    'Ticket Order Item': 'OrderItem',
    'Ticket Order: First Name': 'FirstName',
    'Ticket Order: Last Name': 'LastName',
    'Ticket Allocation': 'Allocation',
    'Ticket Price Level: Name': 'TicketType',
    'Effective Item Price': 'ItemPrice',
    'Ticket Order: Order Status': 'OrderStatus',
    'Ticket Order: Street Address': 'Address',
    'Ticket Order: City': 'City',
    'Ticket Order: State': 'State',
    'Ticket Order: Postal Code': 'ZIP',
    'Ticket Order: Amount Paid': 'AmountPaid',
    'Ticket Order: Delivery Method': 'Method',
    'Ticket Order: Order Origin': 'Origin',
    'Ticket Order: Order Total': 'Total',
    'Ticket Order: Payment Method': 'PaymentMethod',
    'Contact: Contact ID': 'ContactId',
    'Contact: Account Name: Account Name': 'AccountName',
    'Ticket Order: Order Source': 'OrderSource',
    'Ticket Price Level: Price': 'PriceLevel',
    'Ticket Order: Created Date': 'OrderCreatedDate',
    'Event Instance: Date': 'EventDate_sales',
    'Ticket Order: Donation Amount': 'DonationAmount',
    'Ticket Order: Donation': 'DonationName',
    'Ticket Order: Payment Transaction ID': 'PaymentTxnId',
    'Venue Name': 'VenueName_sales',
    'Ticketable Event: Ticketable Event ID': 'EventId_sales',
    'Ticket Price Level: Ticket Allocation: Event Instance: Event Instance ID': 'InstanceId_sales',
    'Status': 'TicketStatus',
    'Discount Code: Name': 'DiscountCode',
    'Discount Total': 'DiscountTotal',
    'Pre-Discount Total': 'PreDiscountTotal',
    'Unit Discount Amount': 'UnitDiscount',
    'Unit Discount Type': 'UnitDiscountType',
    'Ticket Order: Email': 'Email',
    'Contact: Email': 'ContactEmail',
    'Created Date': 'CreatedDate',  # really the order *modified* date
    'Ticketable Event: Name': 'EventName_sales',
    'Event Instance': 'EventInstance_sales',
}


def _repair_sf_export(sales_file, logger):
    """Repair extended-ASCII field-boundary corruption in the Salesforce CSV export.

    The SF export occasionally collapses `<char>","` (closing quote + comma +
    opening quote between two quoted fields) into a single non-ASCII byte
    followed by `"`, eating the field separator. The CSV parser then shifts
    all subsequent columns on the row and downstream filters drop the record.

    Fix: at every position where a non-ASCII byte is followed by `"` and the
    next byte is NOT a separator (`,`, `\\r`, `\\n`, or EOF), insert `,"` after
    the `"`. The mangled character itself stays lost (a single byte is gone)
    but the transaction row is preserved.

    Idempotent — a clean file has no breaks and the call is a no-op. First
    repair writes a `.bak` alongside the source; subsequent repairs on fresh
    exports do not overwrite the existing backup.
    """
    if not os.path.exists(sales_file):
        logger.warning(f'{sales_file} not found; skipping SF export repair')
        return

    with open(sales_file, 'rb') as f:
        data = f.read()

    seps = {ord(','), ord('\r'), ord('\n')}
    quote = ord('"')
    breaks = []
    for i in range(len(data) - 2):
        if data[i] < 0x80:
            continue
        if data[i + 1] != quote:
            continue
        if data[i + 2] in seps:
            continue
        breaks.append(i)

    if not breaks:
        logger.debug(f'No extended-ASCII field-boundary breaks in {sales_file}')
        return

    pieces = []
    last = 0
    for pos in breaks:
        pieces.append(data[last:pos + 2])
        pieces.append(b',"')
        last = pos + 2
    pieces.append(data[last:])
    fixed = b''.join(pieces)

    bak = sales_file + '.bak'
    if not os.path.exists(bak):
        shutil.copy2(sales_file, bak)
        logger.info(f'Pre-repair backup written: {bak}')

    with open(sales_file, 'wb') as f:
        f.write(fixed)
    logger.info(f'Repaired {len(breaks)} extended-ASCII field-boundary breaks in {sales_file}')


def load(sales_file, yearsOfData, logger):
    """Load and canonicalize a Music Worcester Salesforce ticket export.

    Returns a DataFrame with canonical column names, SF-specific sidecar
    columns (EventDate_sales, EventId_sales, InstanceId_sales,
    EventName_sales, EventInstance_sales, VenueName_sales) retained for
    the manifest merge in combine_sales_and_events, old records pruned,
    and final-state contract enforced (TicketStatus='Deleted' rows removed).
    """
    start = perf_counter()

    _repair_sf_export(sales_file, logger)

    # SF Patron Manager exports latin-1-encoded CSV
    sales_df = pd.read_csv(sales_file, encoding='latin1', low_memory=False)
    logger.debug(f'Raw sales file: {sales_df.shape}')

    sales_df = sales_df.rename(columns=_SF_TO_CANONICAL)

    # Date dtype conversions the pipeline downstream relies on
    sales_df['CreatedDate'] = pd.to_datetime(sales_df['CreatedDate'], errors='coerce')
    sales_df['EventDate_sales'] = pd.to_datetime(sales_df['EventDate_sales'], format='mixed').dt.date

    # Prune records older than yearsOfData years
    beginning_date = datetime.now() - timedelta(days=365 * yearsOfData)
    sales_df = sales_df[sales_df['CreatedDate'] > beginning_date]

    # Final-state contract: drop subscription-slot placeholders that have
    # been superseded by the subscriber's chosen-performance rows. See
    # canonical_schema.py for the invariant.
    before = len(sales_df)
    sales_df = sales_df[sales_df['TicketStatus'] != 'Deleted']
    logger.info(
        'Dropped %s SF Deleted (superseded) rows; final-state contract',
        f'{before - len(sales_df):,}',
    )

    elapsed = perf_counter() - start
    logger.info(f'[salesforce_mw] Sales loaded. Execution Time: {elapsed:.2f}')
    return sales_df
