"""Adapter: Salesforce Patron Manager export → canonical ticket schema.

Owns all Salesforce-specific concerns: byte-level corruption repair, column
rename to canonical names, the final-state contract filter (drop
TicketStatus='Deleted' subscription-slot placeholders), and dtype coercion
for the two date columns the pipeline relies on downstream.

SF-specific sidecar columns (EventDate_sales, EventId_sales, InstanceId_sales,
VenueName_sales, EventInstance_sales) are emitted with their _sales suffix
because combine_sales_and_events merges against the manifest using them as
left-join keys. The manifest provides the canonical EventId / EventName /
EventDate / InstanceId / EventInstance / VenueName downstream. Canonical-
schema validation therefore runs post-merge (see sources.validate_canonical),
not at adapter exit.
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
    'Created Date': 'OrderModifiedDate',  # SF "Created Date" is actually order last-modified
    'Ticketable Event: Name': 'EventName_sales',
    'Event Instance': 'EventInstance_sales',
}


# Instance-level EventId remapping: certain older-era InstanceIds share an
# EventId with a Live performance but are actually different events (virtual
# streaming). Remapping them to a synthetic EventId lets them be classified
# separately in event_classification.csv (as their own Virtual event) rather
# than relying on per-instance EventType overrides. The synthetic EventId
# must have a matching row in event_classification.csv.
_INSTANCE_EVENT_REMAP = {
    # WC Handel Messiah '21 virtual instances — share EventId a0S3o00001JujEy
    # with the Live 12/4/2021 performance in SF. Remapped to synthetic EventId
    # so they join the recurring "Virtual Messiah" series in classification
    # (alongside the Livestream/On Demand entries for other years).
    'a0F3o00000nij6O': 'a0S3o00001JujEy_V',  # Live Stream: 12/4/2021 at 8:00 PM
    'a0F3o00000nima0': 'a0S3o00001JujEy_V',  # On Demand: Dec 6-31, 2021

    # Messiah Livestream / On Demand pairs — treat as a single Virtual event
    # per year (Live Stream and On Demand are the same product, two delivery
    # modes). 2022-2024 Messiah Virtuals were already single-entry; this
    # restores that convention for 2025 and 2026. Remaps the On Demand
    # InstanceId to the Livestream EventId.
    'a0FVU0000042hUn': 'a0SVU000001eJzR',    # 2025 On Demand → Livestream 2025
    'a0FVU000005VxqX': 'a0SVU000003Vu0z',    # 2026 On Demand → Livestream 2026
}


def _remap_instance_event_ids(sales_df, logger):
    """Rewrite EventId_sales for InstanceIds in _INSTANCE_EVENT_REMAP."""
    if not _INSTANCE_EVENT_REMAP:
        return sales_df
    remap_target = sales_df['InstanceId_sales'].map(_INSTANCE_EVENT_REMAP)
    mask = remap_target.notna()
    n = int(mask.sum())
    if n:
        sales_df.loc[mask, 'EventId_sales'] = remap_target[mask]
        logger.info(
            'Remapped %s sales rows to synthetic EventIds (%s InstanceIds configured)',
            f'{n:,}', len(_INSTANCE_EVENT_REMAP)
        )
    return sales_df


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

    # Remap specific InstanceIds to synthetic EventIds (see _INSTANCE_EVENT_REMAP).
    sales_df = _remap_instance_event_ids(sales_df, logger)

    # Date dtype conversions the pipeline downstream relies on
    sales_df['OrderModifiedDate'] = pd.to_datetime(sales_df['OrderModifiedDate'], errors='coerce')
    sales_df['EventDate_sales'] = pd.to_datetime(sales_df['EventDate_sales'], format='mixed').dt.date

    # Prune records older than yearsOfData years
    beginning_date = datetime.now() - timedelta(days=365 * yearsOfData)
    sales_df = sales_df[sales_df['OrderModifiedDate'] > beginning_date]

    # Final-state contract: drop subscription-slot placeholders that have
    # been superseded by the subscriber's chosen-performance rows. See
    # canonical_schema.py for the invariant.
    before = len(sales_df)
    sales_df = sales_df[sales_df['TicketStatus'] != 'Deleted']
    logger.info(
        'Dropped %s SF Deleted (superseded) rows; final-state contract',
        f'{before - len(sales_df):,}',
    )

    # Final-state contract (continued): SF duplicates ticket-time donations
    # across every chosen performance in a subscription order (~7× inflation,
    # ~$790k of phantom donation without the fix on current MW data). Keep the
    # amount on the Subscription row and zero it on the chosen-performance
    # rows in the same order. The donation is still fully recorded once per
    # subscribing patron, but downstream totals don't double-count.
    sales_df = _dedupe_subscription_donations(sales_df, logger)

    # Canonical TicketTotal = ItemPrice × Quantity, computed on the vendor
    # side so every adapter emits line-level revenue. Downstream aggregation
    # sums it; no need to recompute post-groupby. Coerce the two inputs to
    # numeric first so SF rows with blank ItemPrice/Quantity don't propagate
    # NaN into TicketTotal (final-state contract: canonical TicketTotal is
    # required non-null per canonical_schema).
    sales_df['ItemPrice'] = pd.to_numeric(sales_df['ItemPrice'], errors='coerce').fillna(0)
    sales_df['Quantity'] = pd.to_numeric(sales_df['Quantity'], errors='coerce').fillna(0)
    sales_df['TicketTotal'] = sales_df['ItemPrice'] * sales_df['Quantity']

    elapsed = perf_counter() - start
    logger.info(f'[salesforce_mw] Sales loaded. Execution Time: {elapsed:.2f}')
    return sales_df


def _dedupe_subscription_donations(sales_df, logger):
    """Zero DonationAmount on non-Subscription rows in subscription orders.

    See `load` for the rationale. Idempotent: a second pass finds no
    non-Subscription rows with a non-zero DonationAmount, so does nothing.
    """
    sub_mask = sales_df['EventName_sales'].fillna('').str.contains('subscription', case=False)
    sub_orders = sales_df.loc[sub_mask, 'OrderNumber'].unique()
    order_mask = sales_df['OrderNumber'].fillna('').isin(sub_orders)
    indices_to_zero = sales_df.loc[order_mask & ~sub_mask].index
    n_zeroed = int((sales_df.loc[indices_to_zero, 'DonationAmount'].fillna(0) != 0).sum())
    sales_df.loc[indices_to_zero, 'DonationAmount'] = 0
    logger.info(
        'Subscription-donation dedup: %s subscription orders, %s rows zeroed',
        f'{len(sub_orders):,}', f'{n_zeroed:,}',
    )
    return sales_df
