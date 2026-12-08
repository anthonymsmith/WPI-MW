"""
Event catalog loader — assembles a per-(EventId, InstanceId) event frame
from the three-table structure (venues.csv, event_classification.csv,
instance_overrides.csv) plus the canonical sales frame.

Replaces MW_functions.load_event_manifest. Downstream consumers of the
returned frame see the same column set (EventName, EventId, EventInstance,
InstanceId, EventDate, EventVenue, EventCapacity, Season, EventStatus,
EventLoB, EventType, EventClass, EventGenre, EventSubGenre, EventRepeat,
VenueType, VenueConfig, FestivalRole, Pricing, PriceTier) so
combine_sales_and_events and downstream code work unchanged.

Capacity resolution chain (first non-null wins):
  1. instance_overrides.EventCapacity (per InstanceId)
  2. event_classification.EventCapacity (per EventId)
  3. venues.default_capacity (by EventVenue lookup)
  4. NaN

Rows with include_in_analytics=False in event_classification are
filtered out before return — subscription placeholders, canceled events,
test entries, admin stubs, etc. Instance-level include_in_analytics in
instance_overrides.csv additionally drops individual InstanceIds for
non-performance rows inside otherwise-real events (rehearsals, previews,
receptions, "do not use" test instances). load_event_catalog returns
(event_df, excluded_instance_ids) so the caller can drop matching sales
rows before downstream merges.

Future events — EventIds present in event_classification but with no
matching sales data — are emitted with a synthesized InstanceId = f"{EventId}::planned"
so the forecast pipeline can project them. These never join to sales
rows (no matching InstanceId), so they're invisible in DataMerge.
"""

import os
import re

import pandas as pd


# Auto-classification patterns for new events (same patterns as migrate_manifest.py).
# Names matching these get include_in_analytics=False on first appearance so they
# don't skew analytics before a human reviews them.
_PLACEHOLDER_PAT = re.compile(r'(?:subscription|pick later|placeholder|^pick \d|voucher)', re.I)
_TEST_DNU_PAT = re.compile(r'\b(?:test|do\s*not\s*use)\b', re.I)
_SYSTEM_PAT = re.compile(r'\btemplate\b', re.I)


def _auto_tag_new_event(name):
    """Infer (include_in_analytics, notes) for a brand-new event from its name."""
    s = str(name) if name is not None else ''
    if _TEST_DNU_PAT.search(s):
        return False, 'Auto-added: test/do-not-use event name'
    if _PLACEHOLDER_PAT.search(s):
        return False, 'Auto-added: subscription/voucher/placeholder'
    if _SYSTEM_PAT.search(s):
        return False, 'Auto-added: template/system event'
    return True, 'Auto-added placeholder — please classify (EventType, EventClass, EventGenre, EventRepeat, capacity)'


def _append_missing_events_to_classification(sales_df, classes, logger):
    """Detect EventIds present in sales but missing from classification; append
    placeholder rows (auto-classified where possible) to event_classification.csv
    and the in-memory classes DataFrame.

    Called at the top of load_event_catalog so a fresh sales pull doesn't
    silently drop new events. Rows flagged needs_capacity_review=True and
    include_in_analytics=True are the ones requiring human review; auto-
    excluded rows (subscriptions, tests, templates) can usually stay as-is.
    """
    sales_eids = set(sales_df['EventId_sales'].dropna().unique())
    known_eids = set(classes['EventId'].dropna().unique())
    missing_eids = sales_eids - known_eids
    if not missing_eids:
        return classes

    sales_meta = sales_df[sales_df['EventId_sales'].isin(missing_eids)].copy()
    def _mode_or_first(s):
        s = s.dropna()
        if s.empty:
            return None
        m = s.mode()
        return m.iloc[0] if not m.empty else s.iloc[0]

    placeholders = sales_meta.groupby('EventId_sales').agg(
        EventName=('EventName_sales', _mode_or_first),
        EventDate=('EventDate_sales', 'min'),
        EventVenue=('VenueName_sales', _mode_or_first),
    ).reset_index().rename(columns={'EventId_sales': 'EventId'})

    tagged = placeholders['EventName'].apply(_auto_tag_new_event)
    placeholders['include_in_analytics'] = tagged.apply(lambda t: t[0])
    placeholders['notes'] = tagged.apply(lambda t: t[1])
    placeholders['needs_capacity_review'] = placeholders['include_in_analytics']

    # Blank classification columns the human will fill in
    for col in ['EventStatus', 'EventType', 'EventLoB', 'EventClass', 'EventGenre',
                'EventSubGenre', 'EventRepeat', 'PriceTier', 'Pricing', 'FestivalRole',
                'VenueConfig', 'EventCapacity']:
        if col not in placeholders.columns:
            placeholders[col] = None

    # Match existing column order
    placeholders = placeholders.reindex(columns=classes.columns)
    augmented = pd.concat([classes, placeholders], ignore_index=True)
    augmented.to_csv(_CLASS, index=False)

    n_active = int(placeholders['include_in_analytics'].sum())
    logger.warning(
        'Added %s new event placeholder(s) to event_classification.csv (%s active, %s auto-excluded). '
        'Review rows with needs_capacity_review=True.',
        len(placeholders), n_active, len(placeholders) - n_active,
    )
    for _, row in placeholders.iterrows():
        status = 'active' if row['include_in_analytics'] else 'auto-excluded'
        logger.info('  + %s | %s | %s | %s | %s',
                    row['EventId'], row['EventName'], row['EventDate'],
                    row['EventVenue'] if pd.notna(row['EventVenue']) else '-', status)
    return augmented


# Paths climb from arts_core/catalog/loader.py → repo root (3 levels).
# Phase 1 TODO: these three CSV paths should move to ClientConfig so the
# library doesn't hardcode paths relative to its own install location.
_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
_VENUES    = os.path.join(_HERE, 'venues.csv')
_CLASS     = os.path.join(_HERE, 'event_classification.csv')
_OVERRIDES = os.path.join(_HERE, 'instance_overrides.csv')

# Per-event classification columns (one value per EventId, classification wins over sales)
_EVENT_IDENTITY_COLS = ['EventName', 'EventVenue', 'EventType', 'EventStatus']
_EVENT_CLASS_COLS = [
    'EventLoB', 'EventClass', 'EventGenre', 'EventSubGenre',
    'EventRepeat', 'PriceTier', 'Pricing', 'FestivalRole',
    'VenueConfig', 'EventCapacity',
]
# Per-InstanceId overrides (checked against classification defaults). EventType
# is an override because the same event can have simultaneous Live and Virtual
# instances (e.g., Messiah '21 with in-person + streaming), each needing its
# own classification for forecast filters.
_INSTANCE_OVERRIDE_COLS = ['EventCapacity', 'VenueConfig', 'FestivalRole', 'EventType']


def _derive_season(date_series):
    """Jul-Jun fiscal year → '24-25' style label."""
    d = pd.to_datetime(date_series, errors='coerce')
    y = d.dt.year
    start = y.where(d.dt.month >= 7, y - 1)
    end = start + 1
    return (start.astype('Int64').astype(str).str[-2:]
            + '-' + end.astype('Int64').astype(str).str[-2:]).where(d.notna(), None)


def _derive_event_type(name):
    """Classify EventType from EventName. Subscription/voucher patterns →
    Subscription; everything else → Live. Matches current manifest conventions."""
    if pd.isna(name):
        return 'Live'
    return 'Subscription' if re.search(r'subscription|voucher', str(name), re.I) else 'Live'


def _derive_event_status(date, as_of):
    """Future if the event date is beyond the data as-of cutoff, else Complete.

    The cutoff is the latest OrderModifiedDate in the sales feed — intrinsic
    to the data, not the wall clock. This keeps the pipeline honest with
    stale SF exports: an event in March 2025 isn't retroactively 'Complete'
    just because today is October; it's only Complete if the data we have
    actually covers it.
    """
    if pd.isna(date):
        return None
    return 'Future' if pd.to_datetime(date) > as_of else 'Complete'


def load_event_catalog(sales_df, logger):
    """Build the event_df equivalent of load_event_manifest from the three
    canonical tables + sales. Returns a DataFrame with one row per
    (EventId, InstanceId) that's either:
      (a) present in sales (historical/current events), or
      (b) in event_classification but with no sales (future events, synth InstanceId).
    """
    venues  = pd.read_csv(_VENUES)
    classes = pd.read_csv(_CLASS)
    # Auto-append placeholder rows for any EventIds present in sales but
    # missing from classification. Writes to event_classification.csv so the
    # user sees them next time they open the file.
    classes = _append_missing_events_to_classification(sales_df, classes, logger)
    overrides = pd.read_csv(_OVERRIDES) if os.path.exists(_OVERRIDES) else pd.DataFrame()

    # Data as-of cutoff: latest OrderModifiedDate in the sales feed.
    # Used to classify events as Complete/Future — tied to the data's own
    # recency so a stale SF export doesn't retroactively mark unobserved
    # events as "Complete". Falls back to today only if OrderModifiedDate
    # is missing (defensive; adapters always populate it).
    if 'OrderModifiedDate' in sales_df.columns and sales_df['OrderModifiedDate'].notna().any():
        as_of = pd.to_datetime(sales_df['OrderModifiedDate']).max()
    else:
        as_of = pd.Timestamp.today().normalize()
    logger.info('Event catalog as-of: %s (max OrderModifiedDate in sales feed)',
                as_of.strftime('%Y-%m-%d'))

    logger.info(
        'Event catalog: %s venues, %s classifications (%s active), %s instance overrides',
        len(venues), len(classes), int(classes['include_in_analytics'].sum()), len(overrides),
    )

    # Keep only active classification rows
    active = classes[classes['include_in_analytics'].astype(bool)].copy()

    # --- Part A: per-(EventId, InstanceId) rows for events present in sales ---
    # Per-InstanceId identity (EventInstance + EventDate) comes from sales; everything
    # else (EventName, EventVenue, EventType, EventStatus, classification columns)
    # comes from classification where available.
    sales_instances = (
        sales_df.dropna(subset=['EventId_sales', 'InstanceId_sales'])
        .groupby(['EventId_sales', 'InstanceId_sales'], dropna=False)
        .agg(
            EventInstance=('EventInstance_sales', 'first'),
            EventDate=('EventDate_sales', 'first'),
        )
        .reset_index()
        .rename(columns={'EventId_sales': 'EventId', 'InstanceId_sales': 'InstanceId'})
    )
    sales_instances = sales_instances[sales_instances['EventId'].isin(active['EventId'])]

    identity_class_cols = [c for c in _EVENT_IDENTITY_COLS if c in active.columns]
    curated_class_cols = [c for c in _EVENT_CLASS_COLS if c in active.columns]
    class_subset = active[['EventId'] + identity_class_cols + curated_class_cols]
    past = sales_instances.merge(class_subset, on='EventId', how='left', validate='many_to_one')

    # --- Part B: future events (in classification, no sales) ---
    sales_event_ids = set(sales_instances['EventId'])
    future_rows = active[~active['EventId'].isin(sales_event_ids)].copy()
    future_rows['InstanceId'] = future_rows['EventId'].astype(str) + '::planned'
    future_rows['EventInstance'] = None
    # Use classification.EventDate for future events (no sales to source from)
    # (classification carries min EventDate; for a single-performance future event
    # that's the one and only date)
    future = future_rows[['EventId', 'InstanceId', 'EventInstance', 'EventDate']
                         + identity_class_cols + curated_class_cols]

    event_df = pd.concat([past, future], ignore_index=True)

    # --- Apply instance-level overrides where present ---
    excluded_instance_ids = set()
    if len(overrides):
        existing_cols = [c for c in _INSTANCE_OVERRIDE_COLS if c in overrides.columns]
        if existing_cols:
            inst_subset = overrides[['InstanceId'] + existing_cols].copy()
            inst_subset.columns = ['InstanceId'] + [c + '__ov' for c in existing_cols]
            event_df = event_df.merge(inst_subset, on='InstanceId', how='left', validate='many_to_one')
            for c in existing_cols:
                ov = event_df[c + '__ov']
                event_df[c] = ov.combine_first(event_df[c])
                event_df.drop(columns=[c + '__ov'], inplace=True)

        # Instance-level include_in_analytics: drop specific non-performance
        # InstanceIds (rehearsals, previews, receptions, "do not use" tests).
        if 'include_in_analytics' in overrides.columns:
            excluded = overrides[overrides['include_in_analytics'].astype(str).str.lower() == 'false']
            excluded_instance_ids = set(excluded['InstanceId'].dropna())
            if excluded_instance_ids:
                before = len(event_df)
                event_df = event_df[~event_df['InstanceId'].isin(excluded_instance_ids)]
                logger.info(
                    'Instance-level exclusions: dropped %s event-catalog rows (%s InstanceIds)',
                    before - len(event_df), len(excluded_instance_ids)
                )

    # --- Capacity fallback: fill blank EventCapacity from venue default ---
    venue_cap = dict(zip(venues['EventVenue'], venues['default_capacity']))
    venue_type = dict(zip(venues['EventVenue'], venues['venue_type']))
    event_df['EventCapacity'] = event_df.apply(
        lambda r: r['EventCapacity'] if pd.notna(r['EventCapacity'])
        else venue_cap.get(r['EventVenue']) if pd.notna(r.get('EventVenue')) else None,
        axis=1,
    )
    event_df['VenueType'] = event_df['EventVenue'].map(venue_type)

    # --- Derived columns ---
    # Season always derived from EventDate (Jul-Jun fiscal year).
    event_df['EventDate'] = pd.to_datetime(event_df['EventDate'], errors='coerce')
    event_df['Season'] = _derive_season(event_df['EventDate'])

    # EventStatus: for operational states (Canceled/Postponed/Subscription),
    # keep classification's value — those are facts, not date-based. For
    # everything else (Complete/Future/blank/other), re-derive from the
    # data as-of cutoff so stale feeds don't mislabel unobserved events.
    if 'EventStatus' not in event_df.columns:
        event_df['EventStatus'] = None
    derived_status = event_df['EventDate'].apply(lambda d: _derive_event_status(d, as_of))
    operational = event_df['EventStatus'].isin(['Canceled', 'Postponed', 'Subscription'])
    event_df['EventStatus'] = event_df['EventStatus'].where(operational, derived_status)

    # EventType: classification wins where present (Live/Virtual/Test/Misc/etc.);
    # derive only as fallback.
    if 'EventType' not in event_df.columns:
        event_df['EventType'] = None
    derived_type = event_df['EventName'].apply(_derive_event_type)
    event_df['EventType'] = event_df['EventType'].fillna(derived_type)

    # Ensure the column set matches the legacy manifest frame shape
    final_cols = [
        'EventName', 'EventId', 'EventInstance', 'InstanceId', 'EventDate',
        'Season', 'EventStatus', 'EventLoB', 'EventType', 'EventClass',
        'EventGenre', 'EventSubGenre', 'EventRepeat', 'EventVenue',
        'EventCapacity', 'VenueType', 'VenueConfig', 'FestivalRole',
        'Pricing', 'PriceTier',
    ]
    for c in final_cols:
        if c not in event_df.columns:
            event_df[c] = None
    event_df = event_df[final_cols + [c for c in event_df.columns if c not in final_cols]]
    event_df = event_df.sort_values(by=['EventDate', 'EventName', 'EventInstance'],
                                    ascending=False, na_position='last').reset_index(drop=True)

    logger.info(
        'Event catalog built: %s rows (%s past/current, %s future).',
        f'{len(event_df):,}', f'{len(past):,}', f'{len(future):,}',
    )
    return event_df, excluded_instance_ids
