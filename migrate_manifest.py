"""
One-time migration: split EventManifest.xlsx into the three-table layout
(venues.csv, event_classification.csv, instance_overrides.csv).

Phase A of the manifest redesign: preserves current classification
VALUES byte-for-byte so the pipeline run with the new tables produces
an identical DataMerge.csv. Phase B (capacity unclipping, placeholder
exclusion) is a separate step with its own A/B.

Usage: .venv1/bin/python migrate_manifest.py
Output:
  venues.csv                — venue → default_capacity + venue_type
  event_classification.csv  — one row per EventId; curated columns
  instance_overrides.csv    — InstanceId-level deltas vs EventId row
  migration_audit.csv       — round-trip check: reconstructed manifest
                              vs original, row-by-row diffs
"""
import os
import re
import sys

import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

MANIFEST = 'EventManifest.xlsx'
VENUES_OUT = 'venues.csv'
CLASS_OUT = 'event_classification.csv'
INSTANCE_OVERRIDES_OUT = 'instance_overrides.csv'
AUDIT_OUT = 'migration_audit.csv'

# Subscription / placeholder detection (same regex as the new pipeline would use).
# 'voucher' catches "The Complete Bach Vouchers" — voucher bookkeeping entries
# are subscription-type and not real performance events.
PLACEHOLDER_PAT = re.compile(r'(?:subscription|pick later|placeholder|^pick \d|voucher)', re.I)

# Test / do-not-use detection — events marked "test" or "do not use" anywhere
# in the name are infrastructure/dev entries that shouldn't drive analytics.
TEST_DNU_PAT = re.compile(r'\b(?:test|do\s*not\s*use)\b', re.I)

# System / template detection — venue-config templates stored as pseudo-events
# in the manifest for pricing/seating tooling. Not real performances.
SYSTEM_PAT = re.compile(r'\btemplate\b', re.I)

# Per-EventId manual exclusions that can't be pattern-detected. Extend as
# needed; each entry is EventId → notes text written into event_classification.
MANUAL_EXCLUSIONS = {
    'a0S3o00001JVPsp': 'COVID PYOS - distancing-constrained capacity, demand uncapped (Trey McLaughlin)',
    # Admin / non-concert entries that can't be pattern-detected
    'a0SVU000002wC65': 'placeholder — Beethoven Circle, 2199-12-31 date, not a real event',
    'a0SVU000002b2Eb': 'admin — Annual Meeting 2025',
    'a0Sd0000000BMkp': 'admin — VIP Drink Ticket, not a real event',
    'a0S3o00001HaORE': 'admin — Future Concert Credit, not a real event',
    'a0S3o00001IRsI9': 'admin — Office Live Stream, infrastructure',
    'a0Sd0000003hFen': 'admin — CD sales, not a real event',
    'a0S0V00000wWQAj': 'admin — Socket, not a real event',
}

# Columns that live at EventId grain
EVENTID_LEVEL = [
    'EventType',
    'EventLoB', 'EventClass', 'EventGenre', 'EventSubGenre',
    'EventRepeat', 'PriceTier', 'Pricing', 'FestivalRole',
    'VenueConfig', 'EventCapacity',
]

# Columns that can meaningfully differ per InstanceId
INSTANCE_LEVEL = ['EventCapacity', 'VenueConfig', 'FestivalRole']


def load_manifest():
    em = pd.read_excel(MANIFEST, sheet_name='EventManifest')
    em.columns = [str(c).strip() for c in em.columns]
    em = em.rename(columns={'Venue Type': 'VenueType'})
    # Normalize EventType case ('virtual' → 'Virtual')
    if 'EventType' in em.columns:
        em['EventType'] = em['EventType'].astype(str).str.strip().str.title().where(
            em['EventType'].notna(), None
        )
    return em


def build_venues_table(em):
    """One row per venue: most-common capacity as default + venue type."""
    v = em.dropna(subset=['EventVenue']).copy()
    # Default capacity per venue = mode of EventCapacity values seen for that venue
    def _mode(s):
        vals = s.dropna()
        return vals.mode().iloc[0] if len(vals) else None
    agg = v.groupby('EventVenue').agg(
        default_capacity=('EventCapacity', _mode),
        venue_type=('VenueType', _mode),
        n_rows=('EventVenue', 'size'),
    ).reset_index()
    return agg.sort_values('n_rows', ascending=False)


def build_eventid_classification(em, venues_df):
    """One row per EventId. Keep EventCapacity only when it differs from venue default.

    Also emits include_in_analytics (bool, default True) + notes (str) so
    non-MW / cancelled / placeholder events can be excluded via one-row
    classification edits rather than code changes. Defaults:
      - False for placeholder patterns (subscription-slot bookkeeping)
      - False for EventStatus in {Canceled, Postponed}
      - False for Vista Phil (non-MW; Groton Hill production the WC guests at)
    """
    curated_cols = [c for c in EVENTID_LEVEL if c in em.columns]

    def _rep(g):
        g = g.copy()
        g['_score'] = g[curated_cols].notna().sum(axis=1)
        return g.sort_values('_score', ascending=False).iloc[0]

    rep = em.dropna(subset=['EventId']).groupby('EventId', group_keys=False).apply(_rep)
    rep = rep.reset_index(drop=True)

    name_map = em.dropna(subset=['EventId']).groupby('EventId').agg(
        EventName=('EventName', 'first'),
        EventDate=('EventDate', 'min'),
        EventVenue=('EventVenue', 'first'),
        EventStatus=('EventStatus', lambda s: s.dropna().iloc[0] if s.dropna().size else None),
    ).reset_index()

    out = name_map.merge(rep[['EventId'] + curated_cols], on='EventId', how='left')

    # include_in_analytics + notes
    is_placeholder = out['EventName'].astype(str).str.contains(PLACEHOLDER_PAT, na=False)
    is_test_dnu   = out['EventName'].astype(str).str.contains(TEST_DNU_PAT, na=False)
    is_system     = out['EventName'].astype(str).str.contains(SYSTEM_PAT, na=False)
    is_cancelled  = out['EventStatus'].isin(['Canceled', 'Postponed'])
    is_vista_phil = out['EventName'].astype(str).str.contains(r'vista phil', case=False, na=False, regex=True)
    is_manual     = out['EventId'].isin(MANUAL_EXCLUSIONS)

    out['include_in_analytics'] = ~(is_placeholder | is_test_dnu | is_system | is_cancelled | is_vista_phil | is_manual)

    def _notes(row):
        reasons = []
        name = str(row['EventName']) if pd.notna(row['EventName']) else ''
        if PLACEHOLDER_PAT.search(name):
            reasons.append('subscription/placeholder')
        if TEST_DNU_PAT.search(name):
            reasons.append('test/do-not-use event')
        if SYSTEM_PAT.search(name):
            reasons.append('venue-config template (system entry)')
        if row['EventStatus'] in ('Canceled', 'Postponed'):
            reasons.append(f"EventStatus={row['EventStatus']}")
        if 'vista phil' in name.lower():
            reasons.append('non-MW (Groton Hill production)')
        if row['EventId'] in MANUAL_EXCLUSIONS:
            reasons.append(MANUAL_EXCLUSIONS[row['EventId']])
        return '; '.join(reasons) if reasons else ''
    out['notes'] = out.apply(_notes, axis=1)

    # Drop EventCapacity where it equals the venue default (inherit from venues.csv)
    venue_cap = dict(zip(venues_df['EventVenue'], venues_df['default_capacity']))
    def _cap_override(row):
        vd = venue_cap.get(row['EventVenue'])
        ec = row['EventCapacity']
        if pd.isna(ec) or pd.isna(vd):
            return ec
        return ec if ec != vd else None
    out['EventCapacity'] = out.apply(_cap_override, axis=1)

    # Flag events whose capacity won't resolve at the EventId level — either
    # no override, no venue, or venue has no default. Easy to miss during
    # review since the blank cell looks the same whether it inherits from
    # venues.csv or falls through to NaN. Only flagged when include=True
    # (excluded events don't need capacity).
    def _needs_cap_review(row):
        if not row['include_in_analytics']:
            return False
        if pd.notna(row['EventCapacity']):
            return False
        vn = row['EventVenue']
        if pd.notna(vn) and pd.notna(venue_cap.get(vn)):
            return False
        return True
    out['needs_capacity_review'] = out.apply(_needs_cap_review, axis=1)

    # Column order: identity → classification → capacity → exclusion metadata
    col_order = (
        ['EventId', 'EventName', 'EventDate', 'EventVenue', 'EventStatus']
        + [c for c in EVENTID_LEVEL if c in out.columns]
        + ['needs_capacity_review', 'include_in_analytics', 'notes']
    )
    # Sort by date so review-reading is chronological (newest first)
    return out[col_order].sort_values('EventDate', ascending=False, na_position='last').reset_index(drop=True)


def build_instance_overrides(em, class_df):
    """For InstanceIds whose attributes differ from their EventId row.

    Carries EventName + EventInstance + EventDate alongside the overrides
    so the file reads cleanly in a human review — otherwise it's a wall
    of opaque InstanceIds.
    """
    class_lookup = class_df.set_index('EventId')
    rows = []
    for _, r in em.dropna(subset=['InstanceId']).iterrows():
        eid = r.get('EventId')
        if pd.isna(eid) or eid not in class_lookup.index:
            continue
        class_row = class_lookup.loc[eid]
        overrides = {}
        for c in INSTANCE_LEVEL:
            if c not in em.columns:
                continue
            instance_val = r.get(c)
            default_val = class_row.get(c)
            # Normalize NaN comparisons
            if pd.isna(instance_val) and pd.isna(default_val):
                continue
            if instance_val != default_val:
                overrides[c] = instance_val
        if overrides:
            rows.append({
                'EventName': r.get('EventName'),
                'EventInstance': r.get('EventInstance'),
                'EventDate': r.get('EventDate'),
                'EventVenue': r.get('EventVenue'),
                'EventId': eid,
                'InstanceId': r['InstanceId'],
                **overrides,
            })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(['EventDate', 'EventName', 'EventInstance'],
                              ascending=[False, True, True],
                              na_position='last').reset_index(drop=True)
    return out


def audit_round_trip(em, venues_df, class_df, instance_df):
    """Reconstruct the manifest from the three tables and diff against original."""
    venue_cap = dict(zip(venues_df['EventVenue'], venues_df['default_capacity']))
    class_lookup = class_df.set_index('EventId')
    inst_lookup = instance_df.set_index('InstanceId') if len(instance_df) else None

    audit_rows = []
    for _, r in em.iterrows():
        eid = r.get('EventId')
        iid = r.get('InstanceId')
        ename = r.get('EventName')
        einst = r.get('EventInstance')
        edate = r.get('EventDate')
        reconstructed = {}
        for c in EVENTID_LEVEL:
            if c not in em.columns:
                continue
            # Start from class row (if any)
            val = None
            if pd.notna(eid) and eid in class_lookup.index:
                val = class_lookup.loc[eid].get(c)
            # Apply instance override if present
            if inst_lookup is not None and pd.notna(iid) and iid in inst_lookup.index and c in inst_lookup.columns:
                iv = inst_lookup.loc[iid].get(c)
                if pd.notna(iv):
                    val = iv
            # For EventCapacity, fall back to venue default
            if c == 'EventCapacity' and (val is None or pd.isna(val)):
                vn = r.get('EventVenue')
                if pd.notna(vn):
                    val = venue_cap.get(vn)
            # Compare to original
            orig = r.get(c)
            same = (pd.isna(val) and pd.isna(orig)) or (val == orig)
            if not same:
                audit_rows.append({
                    'EventName': ename,
                    'EventInstance': einst,
                    'EventDate': edate,
                    'InstanceId': iid,
                    'EventId': eid,
                    'column': c,
                    'original': orig,
                    'reconstructed': val,
                })
    out = pd.DataFrame(audit_rows)
    # Sort so related rows cluster (same EventId's mismatches appear together)
    if len(out):
        out = out.sort_values(['EventName', 'EventId', 'EventInstance', 'column']).reset_index(drop=True)
    return out


def main():
    em = load_manifest()
    print(f"Loaded manifest: {len(em)} rows, {em['EventId'].nunique()} unique EventIds, "
          f"{em['InstanceId'].nunique()} unique InstanceIds")

    # Orphan rows with no EventId — they can't be migrated to the EventId-keyed
    # classification table. Usually free/door-sale side events not tracked in
    # Salesforce (small-venue BACHtoberfest sessions, non-MW guest spots).
    orphan = em[em['EventId'].isna()]
    if len(orphan):
        print(f"\nOrphan manifest rows (EventId=NaN, no SF link — dropped by migration):")
        print(f"  {len(orphan)} rows across {orphan['EventName'].nunique()} distinct names")
        print(orphan[['EventName', 'EventVenue', 'EventDate', 'EventStatus']].drop_duplicates().to_string(index=False))
    print()

    venues_df = build_venues_table(em)
    print(f"venues.csv: {len(venues_df)} venues")
    print(venues_df.to_string(index=False))
    print()

    class_df = build_eventid_classification(em, venues_df)
    excluded = (~class_df['include_in_analytics']).sum()
    print(f"event_classification.csv: {len(class_df)} rows "
          f"({excluded} with include_in_analytics=False, "
          f"{len(class_df) - excluded} active for analytics)")
    if excluded:
        print(f"  exclusion reasons:")
        for reason, n in class_df.loc[~class_df['include_in_analytics'], 'notes'].value_counts().items():
            print(f"    {reason:50s}  {n}")

    # Capacity-review flag: events where resolution chain would produce NaN
    needs_cap = class_df.loc[class_df['needs_capacity_review']]
    if len(needs_cap):
        print(f"\n  ⚠ {len(needs_cap)} active events have needs_capacity_review=True")
        print(f"    (no explicit override, no venue default, no venue set).")
        print(f"    Review and fill either EventVenue or EventCapacity in event_classification.csv:")
        print(needs_cap[['EventName', 'EventDate', 'EventVenue', 'EventStatus']].head(20).to_string(index=False))
    # Per-column fill rate
    curated = [c for c in EVENTID_LEVEL if c in class_df.columns]
    print(f"  non-null fill rate per curated column:")
    for c in curated:
        n = class_df[c].notna().sum()
        print(f"    {c:20s}  {n}/{len(class_df)}  ({100*n/len(class_df):.0f}%)")
    print()

    instance_df = build_instance_overrides(em, class_df)
    print(f"instance_overrides.csv: {len(instance_df)} rows "
          f"(InstanceIds whose attributes differ from their EventId default)")
    if len(instance_df):
        print(f"  by column:")
        for c in INSTANCE_LEVEL:
            if c in instance_df.columns:
                n = instance_df[c].notna().sum()
                print(f"    {c:20s}  {n} overrides")
    print()

    audit_df = audit_round_trip(em, venues_df, class_df, instance_df)
    print(f"migration_audit.csv: {len(audit_df)} per-cell mismatches "
          f"(round-trip from 3 tables → compared to original manifest)")
    if len(audit_df):
        print("  mismatches by column:")
        print(audit_df['column'].value_counts().to_string())
        print("\n  Sample mismatches:")
        print(audit_df.head(10).to_string(index=False))

    # Write outputs
    venues_df.to_csv(VENUES_OUT, index=False)
    class_df.to_csv(CLASS_OUT, index=False)
    instance_df.to_csv(INSTANCE_OVERRIDES_OUT, index=False)
    audit_df.to_csv(AUDIT_OUT, index=False)
    print(f"\n✓ Wrote {VENUES_OUT}, {CLASS_OUT}, {INSTANCE_OVERRIDES_OUT}, {AUDIT_OUT}")


if __name__ == '__main__':
    main()
