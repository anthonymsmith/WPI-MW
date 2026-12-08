"""
Compare forecasting approaches for 25-26 season to date:
  Model A: Current hierarchy — (Class,Venue,LoB,SubGenre) → (Class,Venue,SubGenre)
           → (Class,Venue,Genre) → (Class,Venue) → (SubGenre)
  Model B: Event name matching — use event's own history first, fall back to Model A

Training: all seasons through 24-25 (temporal holdout for 25-26).
"""

import pandas as pd
import numpy as np
import os
import warnings
from forecast_artist_adjustment import apply_artist_adjustment, print_adjustment_summary
# WEIGHTS, FORECAST_SEASON, assign_season_weight live in forecast_config now;
# re-exported from this module so downstream `from forecast_2526_comparison
# import WEIGHTS, …` imports keep working.
from forecast_config import (
    WEIGHTS, FORECAST_SEASON, assign_season_weight,
    WORKING_DIR, INCLUDE_COMPS, LIFT_SHRINKAGE_K,
)  # noqa: F401

warnings.filterwarnings("ignore", category=DeprecationWarning)

# Minimum observations for EventRepeat tag to fire the repeat level.
# Major artists rarely visit MW 3+ times, so a single prior visit should
# inform the forecast. Temporal holdout (below) prevents partial-sales
# future events from contaminating backward hindcasts.
MIN_REPEAT_OBS = 1

# Rolling window for the repeat layer. Recurring holiday/series events
# (Messiah, WC Orch) trend upward post-pandemic; averaging 10+ years of
# history dilutes the current trajectory. Take only the N most recent
# seasons per repeat tag.
REPEAT_ROLLING_WINDOW = 3

# Pandemic-era events are excluded from the repeat layer — attendance during
# shutdown / restricted-capacity periods doesn't reflect recurring-event draw.
# (Other hierarchy levels still use this data, weighted by season.)
PANDEMIC_START = pd.Timestamp('2020-03-10')
PANDEMIC_END   = pd.Timestamp('2022-06-30')

# Minimum observations for a (Class, Venue, LoB, SubGenre, SeatFormat) bucket
# to anchor its own prediction. Below this, fall through to the
# non-SeatFormat bucket, adjusted by the venue-wide Floor-vs-Full ratio.
MIN_SEATFORMAT_OBS = 3

# Empirical Bayes shrinkage strength for thin Primary / F1 buckets.
# Primary bucket mean is blended toward the broader (Class, Venue) fallback:
#   shrunk = (N * WA + K * WA_fallback) / (N + K)
# With K=3, a bucket with N=2 is ~40% its own mean + 60% fallback; a bucket
# with N=15 is ~83% own + 17% fallback. Motivation: thin buckets like
# (Standard, MH, Concert, World/Crossover) [n=2, Chinese Acrobats + Martial
# Artists] were dragging predictions toward 933 while the broader
# Standard-at-MH prior sits around 500.
SHRINKAGE_K = 3.0


def load_data():
    os.chdir(WORKING_DIR)
    df = pd.read_csv("anon_DataMerge.csv")
    # Load event metadata from the three-table catalog (event_classification +
    # venues) instead of the retired EventManifest.xlsx. Classification rows
    # drive EventLoB, EventRepeat, Pricing, FestivalRole, VenueConfig etc.;
    # venues.csv supplies the capacity fallback + VenueType when the
    # classification row doesn't set an explicit capacity.
    em = pd.read_csv("event_classification.csv")
    _v = pd.read_csv("venues.csv")
    em.columns = em.columns.str.strip()
    _v.columns = _v.columns.str.strip()
    em['EventCapacity'] = pd.to_numeric(em['EventCapacity'], errors='coerce')
    em = em.merge(
        _v.rename(columns={'default_capacity': '_venue_cap', 'venue_type': 'VenueType'})
          [['EventVenue', '_venue_cap', 'VenueType']],
        on='EventVenue', how='left', validate='many_to_one',
    )
    em['EventCapacity'] = em['EventCapacity'].fillna(em['_venue_cap'])
    em = em.drop(columns=['_venue_cap'])
    # Derive Season (fiscal Jul-Jun) from EventDate — classification doesn't
    # carry it directly; event_catalog.py does the same derivation.
    em['EventDate'] = pd.to_datetime(em['EventDate'], errors='coerce')
    _y = em['EventDate'].dt.year
    _start = _y.where(em['EventDate'].dt.month >= 7, _y - 1)
    em['Season'] = (
        _start.astype('Int64').astype(str).str[-2:] + '-' +
        (_start + 1).astype('Int64').astype(str).str[-2:]
    ).where(em['EventDate'].notna(), None)
    df.columns = df.columns.str.strip()

    for c in ['EventType', 'EventStatus', 'TicketStatus']:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.title()

    df['Quantity'] = pd.to_numeric(df.get('Quantity'), errors='coerce').fillna(0)
    df['TicketTotal'] = pd.to_numeric(df.get('TicketTotal'), errors='coerce').fillna(0)

    # Merge from manifest: EventLoB + EventRepeat + Pricing + SeatFormat + VenueType
    # (EventSubGenre stays from CSV to avoid collision)
    meta_cols = ['EventId', 'EventName', 'EventStatus', 'EventType', 'EventClass',
                 'EventVenue', 'EventGenre', 'EventLoB', 'EventRepeat', 'EventCapacity']
    if 'Pricing' in em.columns:
        meta_cols.append('Pricing')
    if 'Seat Format' in em.columns:
        em = em.rename(columns={'Seat Format': 'SeatFormat'})
    if 'SeatFormat' in em.columns:
        meta_cols.append('SeatFormat')
    if 'Venue Type' in em.columns:
        em = em.rename(columns={'Venue Type': 'VenueType'})
    if 'VenueType' in em.columns:
        meta_cols.append('VenueType')
    if 'FestivalRole' in em.columns:
        meta_cols.append('FestivalRole')
    manifest_meta = em.drop_duplicates(subset='EventId')[meta_cols].copy()
    for c in ['EventStatus', 'EventType']:
        manifest_meta[c] = manifest_meta[c].astype(str).str.strip().str.title()

    merged = df.merge(manifest_meta, on='EventId', how='left', suffixes=('', '_m'))
    for c in ['EventStatus', 'EventType', 'EventClass', 'EventVenue', 'EventGenre', 'EventLoB']:
        col_m = c + '_m'
        if col_m in merged.columns:
            merged[c] = merged[c].combine_first(merged[col_m])
            merged.drop(columns=[col_m], inplace=True, errors='ignore')
    for c in ['EventType', 'EventStatus', 'TicketStatus']:
        if c in merged.columns:
            merged[c] = merged[c].astype(str).str.strip().str.title()

    merged['EventCapacity'] = pd.to_numeric(merged.get('EventCapacity'), errors='coerce')
    merged['EventLoB'] = merged['EventLoB'].fillna('Concert')
    if 'EventSubGenre' not in merged.columns:
        merged['EventSubGenre'] = np.nan
    if 'EventRepeat' in merged.columns:
        merged['EventRepeat'] = merged['EventRepeat'].astype(str).str.strip()
        merged.loc[merged['EventRepeat'].isin(['nan', 'None', '']), 'EventRepeat'] = pd.NA
    if 'Pricing' in merged.columns:
        merged['Pricing'] = merged['Pricing'].astype(str).str.strip()
        merged.loc[merged['Pricing'].isin(['nan', 'None', '']), 'Pricing'] = pd.NA
    if 'SeatFormat' in merged.columns:
        merged['SeatFormat'] = merged['SeatFormat'].astype(str).str.strip()
        merged.loc[merged['SeatFormat'].isin(['nan', 'None', '']), 'SeatFormat'] = pd.NA
    if 'VenueType' in merged.columns:
        merged['VenueType'] = merged['VenueType'].astype(str).str.strip()
        merged.loc[merged['VenueType'].isin(['nan', 'None', '']), 'VenueType'] = pd.NA
    if 'FestivalRole' in merged.columns:
        merged['FestivalRole'] = merged['FestivalRole'].astype(str).str.strip()
        merged.loc[merged['FestivalRole'].isin(['nan', 'None', '']), 'FestivalRole'] = pd.NA

    return em, merged


def get_training_df(merged, training_seasons):
    # PWYW / free-admission events are excluded from bucket priors (their draw
    # reflects pricing, not artist pull), but kept separately for PWYW-lift
    # calibration — see build_pwyw_lift().
    mask = merged['Quantity'] > 0 if INCLUDE_COMPS else merged['TicketTotal'] > 0
    pricing = merged.get('Pricing', pd.Series(pd.NA, index=merged.index))
    is_paid = ~pricing.astype(str).str.upper().isin(['PWYW', 'FREE'])
    filtered = merged[
        (merged['Season'].isin(training_seasons)) &
        (merged['EventType'] == 'Live') &
        (merged['EventStatus'] == 'Complete') &
        (merged['TicketStatus'] == 'Active') &
        is_paid &
        mask
    ].copy()
    filtered['Weight'] = filtered['Season'].apply(assign_season_weight)
    return filtered


def _build_lift(merged, training_seasons, hierarchy_args,
                *, mask_fn, extra_group_cols=(), floor=None,
                K=LIFT_SHRINKAGE_K):
    """Shared implementation for the PWYW and Side multiplicative lifts.

    Both lifts follow the same recipe: filter training rows by a predicate,
    aggregate to per-event actuals, predict with the bucket hierarchy (no
    lift), compute the geometric mean of actual/predicted, then Bayesian-
    shrink toward 1.0. PWYW floors at 1.0 (never predict free < paid);
    Side has no floor (side events may legitimately draw < their bucket
    prior).

    hierarchy_args is the positional tuple
    (repeat_model, primary_sf, sf_ratio, primary, f1, f2, f3, f3a, f3b, f4, f5)
    passed through to predict_model_a.

    Returns (lift, samples_df) — samples_df holds per-event ratios for logging.
    """
    subset = merged[
        (merged['Season'].isin(training_seasons)) &
        (merged['EventType'] == 'Live') &
        (merged['EventStatus'] == 'Complete') &
        (merged['TicketStatus'] == 'Active') &
        mask_fn(merged) &
        (merged['Quantity'] > 0 if INCLUDE_COMPS else merged['TicketTotal'] > 0)
    ]
    if subset.empty:
        return 1.0, pd.DataFrame()
    gb = ['EventId', 'EventName', 'EventClass', 'EventVenue',
          'EventGenre', 'EventLoB', 'EventSubGenre', 'EventRepeat']
    if 'SeatFormat' in subset.columns:
        gb.append('SeatFormat')
    for col in extra_group_cols:
        if col in subset.columns:
            gb.append(col)
    events = (
        subset.groupby(gb, group_keys=False, dropna=False)
        .agg(Actual=('Quantity', 'sum'),
             EventCapacity=('EventCapacity', 'max'))
        .reset_index()
    )
    # Predict WITHOUT this lift (defaults to 1.0) to get the bucket-prior denominator.
    fc = predict_model_a(events, *hierarchy_args)
    valid = fc[(fc['Pred_A'] > 0) & fc['Actual'].notna()].copy()
    if valid.empty:
        return 1.0, valid
    valid['Ratio'] = valid['Actual'] / valid['Pred_A']
    lift_empirical = float(np.exp(np.log(valid['Ratio']).mean()))
    n = len(valid)
    lift = (n * lift_empirical + K * 1.0) / (n + K)
    if floor is not None:
        lift = max(lift, floor)
    return lift, valid[['EventName', 'Actual', 'Pred_A', 'Ratio']]


def build_pwyw_lift(merged, training_seasons, repeat_model, primary_sf, sf_ratio,
                    primary, f1, f2, f3, f3a, f3b, f4, f5):
    """Multiplicative PWYW lift (floored at 1.0 — PWYW never under-draws paid).

    Current calibration sample is n=1 (Dinnerstein 16-17 fully-free orchestra
    headliner) — not representative of typical PWYW which has tiered pricing
    with a $0-5 floor. Shrinkage toward 1.0 with K=3 keeps it conservative
    until more data accumulates: at N=1 empirical ≈2.88, shrunk ≈ 1.47.
    """
    if 'Pricing' not in merged.columns:
        return 1.0, pd.DataFrame()
    return _build_lift(
        merged, training_seasons,
        (repeat_model, primary_sf, sf_ratio, primary, f1, f2, f3, f3a, f3b, f4, f5),
        mask_fn=lambda df: df['Pricing'].astype(str).str.upper() == 'PWYW',
        floor=1.0,
    )


def build_side_lift(merged, training_seasons, repeat_model, primary_sf, sf_ratio,
                    primary, f1, f2, f3, f3a, f3b, f4, f5):
    """Multiplicative lift for festival side events (FestivalRole=='Side').

    Festival programming is supply-constrained: high-draw evening slots go to
    headliners, side events (cantatas, organ, daytime keyboards) are
    mission-driven lower-draw. The bucket hierarchy doesn't know this, so a
    side-event tag systematically over-forecasts. No floor — Side events are
    expected to draw less than their bucket prior would predict.
    """
    if 'FestivalRole' not in merged.columns:
        return 1.0, pd.DataFrame()
    return _build_lift(
        merged, training_seasons,
        (repeat_model, primary_sf, sf_ratio, primary, f1, f2, f3, f3a, f3b, f4, f5),
        mask_fn=lambda df: df['FestivalRole'].astype(str).str.strip() == 'Side',
        extra_group_cols=('VenueType',),
    )


def build_hierarchy_models(filtered):
    """Hierarchy: EventRepeat (if tagged) → Primary_SF (if tagged, n≥MIN_SEATFORMAT_OBS)
       → (Class,Venue,LoB,SubGenre) × SeatFormatRatio (when thinly tagged)
       → (Class,Venue,LoB,SubGenre) → (Class,Venue,SubGenre)
       → (Class,Venue,Genre) → (Class,Venue) → (SubGenre) → (EventClass)"""
    gb_cols = ['EventId', 'EventName', 'EventClass', 'EventVenue',
               'EventGenre', 'EventLoB', 'EventSubGenre', 'Season']
    if 'EventRepeat' in filtered.columns:
        gb_cols = gb_cols + ['EventRepeat']
    if 'SeatFormat' in filtered.columns:
        gb_cols = gb_cols + ['SeatFormat']
    if 'VenueType' in filtered.columns:
        gb_cols = gb_cols + ['VenueType']
    ea = (
        filtered
        .groupby(gb_cols, group_keys=False, dropna=False)
        .agg(TotalTickets=('Quantity', 'sum'), Weight=('Weight', 'first'),
             EventCapacity=('EventCapacity', 'max'),
             EventDate=('EventDate', 'max'))
        .reset_index()
    )
    ea['EventDate'] = pd.to_datetime(ea['EventDate'], errors='coerce')

    def wg_avg(g):
        wt = (g['TotalTickets'] * g['Weight']).sum()
        tw = g['Weight'].sum()
        return wt / tw if tw > 0 else np.nan

    # Repeat-series bucket — uses manual EventRepeat tag. Same artist across
    # venues/subgenres shares this prior (e.g. Yo-Yo Ma, Vengerov, MacMaster).
    # Rolling window: take the REPEAT_ROLLING_WINDOW most recent seasons per tag
    # so upward trends (Messiah post-pandemic) aren't diluted by ancient history.
    def rolling_wg_avg(g):
        recent = g.sort_values('Season', ascending=False).head(REPEAT_ROLLING_WINDOW)
        return wg_avg(recent)

    if 'EventRepeat' in ea.columns:
        pandemic_mask = ea['EventDate'].between(PANDEMIC_START, PANDEMIC_END)
        ea_rep = ea[ea['EventRepeat'].notna() & (ea['EventRepeat'] != '') & ~pandemic_mask]
        repeat_model = (
            ea_rep.groupby(['EventRepeat'], group_keys=False)
            .apply(lambda g: pd.Series({'WA_rep': rolling_wg_avg(g),
                                         'RepeatCount': min(len(g), REPEAT_ROLLING_WINDOW)}))
            .reset_index()
        )
    else:
        repeat_model = pd.DataFrame(columns=['EventRepeat', 'WA_rep', 'RepeatCount'])

    # SeatFormat-aware primary bucket — same dims as Primary plus SeatFormat.
    # Fires when the event carries a SeatFormat tag AND the bucket has
    # enough observations to anchor its own mean. Sparse cases fall through
    # and get the venue-wide ratio treatment below.
    if 'SeatFormat' in ea.columns:
        ea_sf = ea[ea['SeatFormat'].notna() & (ea['SeatFormat'] != '')]
        primary_sf = (
            ea_sf.groupby(['EventClass', 'EventVenue', 'EventLoB',
                           'EventSubGenre', 'SeatFormat'], group_keys=False)
            .apply(lambda g: pd.Series({'WA_psf': wg_avg(g), 'N_psf': len(g)}))
            .reset_index()
        )
        # Per-venue Full/Floor/Intimate ratios vs Full (within-venue, n≥3).
        venue_sf_mean = (
            ea_sf.groupby(['EventVenue', 'SeatFormat'], group_keys=False)
            .apply(lambda g: pd.Series({'sf_mean': wg_avg(g), 'sf_n': len(g)}))
            .reset_index()
        )
        full_mean = venue_sf_mean[venue_sf_mean['SeatFormat'] == 'Full'] \
            .rename(columns={'sf_mean': 'full_mean'})[['EventVenue', 'full_mean']]
        sf_ratio = venue_sf_mean.merge(full_mean, on='EventVenue', how='left')
        sf_ratio['Ratio'] = sf_ratio['sf_mean'] / sf_ratio['full_mean']
        sf_ratio.loc[sf_ratio['sf_n'] < MIN_SEATFORMAT_OBS, 'Ratio'] = np.nan
        sf_ratio = sf_ratio[['EventVenue', 'SeatFormat', 'Ratio']]
    else:
        primary_sf = pd.DataFrame(columns=['EventClass', 'EventVenue',
                                            'EventLoB', 'EventSubGenre',
                                            'SeatFormat', 'WA_psf', 'N_psf'])
        sf_ratio = pd.DataFrame(columns=['EventVenue', 'SeatFormat', 'Ratio'])

    # A bucket is "recurring" if at least one EventName within it appears in
    # 2+ prior seasons. Those buckets are trusted as-is: the signal is a real
    # series, not noise. Non-recurring thin buckets (random spectacle events
    # that share a bucket only by happenstance) are the ones we shrink.
    def _has_recurring(g):
        return int((g.groupby('EventName')['Season'].nunique() >= 2).any())

    def _raw_bucket(key_cols, label, has_recurring=False):
        """Groupby + weighted avg + N + optional HasRecurring flag.

        Returns a frame with columns: key_cols + WA_<label>_raw + N_<label>
        (+ HasRecurring_<label> if requested). The `_raw` suffix signals
        this is the empirical mean before Bayesian shrinkage.
        """
        def _apply(g):
            out = {f'WA_{label}_raw': wg_avg(g), f'N_{label}': len(g)}
            if has_recurring:
                out[f'HasRecurring_{label}'] = _has_recurring(g)
            return pd.Series(out)
        return (
            ea.groupby(key_cols, group_keys=False)
            .apply(_apply).reset_index()
        )

    primary = _raw_bucket(['EventClass', 'EventVenue', 'EventLoB', 'EventSubGenre'],
                          'p', has_recurring=True)
    f1 = _raw_bucket(['EventClass', 'EventVenue', 'EventSubGenre'],
                     'f1', has_recurring=True)
    f2 = _raw_bucket(['EventClass', 'EventVenue', 'EventGenre'], 'f2')
    f3 = _raw_bucket(['EventClass', 'EventVenue'], 'f3')

    # Venue-type pooled fallbacks — slotted between F3 and F4.
    # F3a: (Class, VenueType, SubGenre) — keeps genre specificity, pools venues
    # F3b: (Class, VenueType)           — pooled venue-tier prior
    # These rescue thin-venue events (Curtis Hall, JMAC, small churches) where
    # the venue-specific chain collapses to 1-2 observations.
    if 'VenueType' in ea.columns:
        ea_vt = ea[ea['VenueType'].notna()]
        f3a = (
            ea_vt.groupby(['EventClass', 'VenueType', 'EventSubGenre'], group_keys=False)
            .apply(lambda g: pd.Series({'WA_f3a': wg_avg(g)})).reset_index()
        )
        f3b = (
            ea_vt.groupby(['EventClass', 'VenueType'], group_keys=False)
            .apply(lambda g: pd.Series({'WA_f3b': wg_avg(g)})).reset_index()
        )
    else:
        f3a = pd.DataFrame(columns=['EventClass', 'VenueType', 'EventSubGenre', 'WA_f3a'])
        f3b = pd.DataFrame(columns=['EventClass', 'VenueType', 'WA_f3b'])

    # F3 shrinkage toward F3b (pooled venue-tier). Symmetric — unlike Primary/F1,
    # thin F3 buckets at small venues tend to sit *below* the venue-tier pool
    # (Curtis Hall Standard = 107 vs Standard-at-Small tier ~250), so asymmetric
    # wouldn't rescue them. With K=3, a thin venue with N=2 gets ~40% own mean +
    # 60% pool; a well-trafficked venue (MH, N=50) barely moves.
    if 'VenueType' in ea.columns:
        venue_vt = (ea[['EventVenue', 'VenueType']]
                    .dropna().drop_duplicates('EventVenue'))
        f3 = f3.merge(venue_vt, on='EventVenue', how='left', validate='many_to_one')
        f3 = f3.merge(f3b, on=['EventClass', 'VenueType'], how='left', validate='many_to_one')
        f3['WA_f3_shrunk'] = (
            (f3['N_f3'] * f3['WA_f3_raw'] + SHRINKAGE_K * f3['WA_f3b'])
            / (f3['N_f3'] + SHRINKAGE_K)
        )
        f3['WA_f3'] = f3['WA_f3_shrunk'].fillna(f3['WA_f3_raw'])
        f3 = f3.drop(columns=['WA_f3_raw', 'WA_f3_shrunk', 'N_f3',
                              'WA_f3b', 'VenueType'])
    else:
        f3 = f3.rename(columns={'WA_f3_raw': 'WA_f3'}).drop(columns=['N_f3'])

    def _shrink_toward(df, parent_df, parent_key, label, parent_label,
                       asymmetric=False, shrinkage_k=SHRINKAGE_K):
        """Bayesian-blend WA_<label>_raw toward WA_<parent_label>.

        Symmetric (default): always blend thin buckets toward the parent mean.
        Asymmetric: only blend when the raw mean exceeds the parent AND the
        bucket has no recurring series (HasRecurring_<label>=0). Leaves
        genuinely-low thin buckets and legitimately-high repeat series alone.

        After shrinking, drops the intermediate columns so `df` carries
        WA_<label> cleanly for downstream merges.
        """
        parent_col = f'WA_{parent_label}'
        raw_col    = f'WA_{label}_raw'
        n_col      = f'N_{label}'
        shrunk_col = f'WA_{label}_shrunk'
        final_col  = f'WA_{label}'
        out = df.merge(parent_df[parent_key + [parent_col]],
                       on=parent_key, how='left', validate='many_to_one')
        out[shrunk_col] = (
            (out[n_col] * out[raw_col] + shrinkage_k * out[parent_col])
            / (out[n_col] + shrinkage_k)
        )
        if asymmetric:
            recur_col = f'HasRecurring_{label}'
            out[final_col] = np.where(
                (out[raw_col] > out[parent_col]) & (out[recur_col] == 0),
                out[shrunk_col],
                out[raw_col],
            )
        else:
            out[final_col] = out[shrunk_col]
        out[final_col] = out[final_col].fillna(out[raw_col])
        drop_cols = [raw_col, shrunk_col, n_col, parent_col]
        if asymmetric:
            drop_cols.append(f'HasRecurring_{label}')
        return out.drop(columns=drop_cols)

    # F2 shrinkage toward (already-shrunk) F3. Thin buckets like Catherine
    # Russell at JMAC (one Jazz event) sit below the venue pool; shrink
    # symmetrically toward the all-genre venue mean.
    f2 = _shrink_toward(f2, f3, parent_key=['EventClass', 'EventVenue'],
                        label='f2', parent_label='f3')

    # Primary + F1 shrinkage toward F3 (Class, Venue) — not their natural F2
    # parent. F3 is the stable pool with the most data; routing through
    # already-shrunk F2 would compound uncertainty. Asymmetric with
    # HasRecurring exemption so real repeat series (Messiah) aren't pulled.
    primary = _shrink_toward(primary, f3, parent_key=['EventClass', 'EventVenue'],
                             label='p', parent_label='f3', asymmetric=True)
    f1 = _shrink_toward(f1, f3, parent_key=['EventClass', 'EventVenue'],
                        label='f1', parent_label='f3', asymmetric=True)

    f4 = (
        ea.groupby(['EventSubGenre'], group_keys=False)
        .apply(lambda g: pd.Series({'WA_f4': wg_avg(g)})).reset_index()
    )
    # F5 — ultimate fallback: EventClass mean. Guarantees no NaN for
    # one-off subgenre × new-venue combinations (e.g. Fusion @ JMAC).
    f5 = (
        ea.groupby(['EventClass'], group_keys=False)
        .apply(lambda g: pd.Series({'WA_f5': wg_avg(g)})).reset_index()
    )
    return repeat_model, primary_sf, sf_ratio, primary, f1, f2, f3, f3a, f3b, f4, f5


def build_name_model(filtered):
    """Weighted avg attendance per EventName."""
    ea = (
        filtered
        .groupby(['EventId', 'EventName', 'Season'], group_keys=False)
        .agg(TotalTickets=('Quantity', 'sum'), Weight=('Weight', 'first'))
        .reset_index()
    )
    name_model = (
        ea.groupby('EventName', group_keys=False)
        .apply(lambda g: pd.Series({
            'NameWeightedAvg': (g['TotalTickets'] * g['Weight']).sum() / g['Weight'].sum(),
            'NameOccurrences': len(g),
            'NameSeasons': g['Season'].nunique()
        }))
        .reset_index()
    )
    return name_model


def predict_model_a(events_df, repeat_model, primary_sf, sf_ratio,
                    primary, f1, f2, f3, f3a, f3b, f4, f5=None,
                    pwyw_lift=1.0, side_lift=1.0):
    fc = events_df.copy()
    for col in ['EventClass', 'EventVenue', 'EventGenre', 'EventLoB', 'EventSubGenre']:
        fc[col] = fc[col].astype(str).str.strip()
    if 'VenueType' in fc.columns:
        fc['VenueType'] = fc['VenueType'].astype(str).str.strip()
        fc.loc[fc['VenueType'].isin(['nan', 'None', '']), 'VenueType'] = pd.NA

    has_repeat_col = 'EventRepeat' in fc.columns and repeat_model is not None \
                     and not repeat_model.empty
    if has_repeat_col:
        fc = fc.merge(repeat_model, on='EventRepeat', how='left', validate='many_to_one')
        # Gate single-obs repeat tags — one observation is too thin a prior
        # and leaks into unrelated sub-events that share the same tag.
        fc.loc[fc['RepeatCount'] < MIN_REPEAT_OBS, 'WA_rep'] = np.nan
    else:
        fc['WA_rep'] = np.nan

    # SeatFormat layer: direct bucket match (n≥MIN_SEATFORMAT_OBS) OR
    # venue-wide ratio applied to the non-SF primary prediction.
    has_sf_col = 'SeatFormat' in fc.columns and sf_ratio is not None \
                 and not sf_ratio.empty
    if has_sf_col:
        fc = fc.merge(primary_sf,
                      on=['EventClass', 'EventVenue', 'EventLoB',
                          'EventSubGenre', 'SeatFormat'], how='left',
                      validate='many_to_one')
        fc.loc[fc['N_psf'].fillna(0) < MIN_SEATFORMAT_OBS, 'WA_psf'] = np.nan
        fc = fc.merge(sf_ratio, on=['EventVenue', 'SeatFormat'], how='left', validate='many_to_one')
    else:
        fc['WA_psf'] = np.nan
        fc['Ratio'] = np.nan

    fc = fc.merge(primary, on=['EventClass', 'EventVenue', 'EventLoB', 'EventSubGenre'], how='left', validate='many_to_one')
    fc = fc.merge(f1, on=['EventClass', 'EventVenue', 'EventSubGenre'], how='left', validate='many_to_one')
    fc = fc.merge(f2, on=['EventClass', 'EventVenue', 'EventGenre'], how='left', validate='many_to_one')
    fc = fc.merge(f3, on=['EventClass', 'EventVenue'], how='left', validate='many_to_one')
    has_vt = 'VenueType' in fc.columns and f3a is not None and not f3a.empty
    if has_vt:
        fc = fc.merge(f3a, on=['EventClass', 'VenueType', 'EventSubGenre'], how='left', validate='many_to_one')
        fc = fc.merge(f3b, on=['EventClass', 'VenueType'], how='left', validate='many_to_one')
    else:
        fc['WA_f3a'] = np.nan
        fc['WA_f3b'] = np.nan
    fc = fc.merge(f4, on='EventSubGenre', how='left', validate='many_to_one')
    if f5 is not None:
        fc = fc.merge(f5, on='EventClass', how='left', validate='many_to_one')

    # Fallback hierarchy driving both the combine_first chain (for the numeric
    # prediction) and the np.select chain (for the FallbackLevel label).
    # Order is priority: the first WA_* col with a non-null value wins.
    # sf_eligible: whether this level participates in the "× SF ratio" variant
    # when WA_psf/WA_p/WA_f1 are all missing. Primary_SF (WA_psf) and Repeat
    # (WA_rep) are special-cased before this list; F5 is appended dynamically
    # when f5 is provided.
    hierarchy = [
        ('WA_p',   'Primary (Class+Venue+LoB+SubGenre)', False),
        ('WA_f1',  'F1 (Class+Venue+SubGenre)',          True),
        ('WA_f2',  'F2 (Class+Venue+Genre)',             True),
        ('WA_f3',  'F3 (Class+Venue)',                   True),
        ('WA_f3a', 'F3a (Class+VenueType+SubGenre)',     False),
        ('WA_f3b', 'F3b (Class+VenueType)',              False),
        ('WA_f4',  'F4 (SubGenre)',                      False),
    ]

    # Base (non-SF) prediction: WA_rep → hierarchy → optional WA_f5.
    base = fc['WA_rep']
    for wa_col, _, _ in hierarchy:
        base = base.combine_first(fc[wa_col])
    if f5 is not None:
        base = base.combine_first(fc['WA_f5'])

    # SeatFormat ratio adjustment — only when falling to F2 or coarser.
    # F1 (Class+Venue+SubGenre) is still SubGenre-specific and may already
    # be Floor-dominated (e.g. Piano at MH is mostly Hamelin-type recitals).
    # F2+ averages across SubGenres, so a venue-wide SF ratio is appropriate.
    apply_ratio = (
        fc['WA_psf'].isna() & fc['WA_p'].isna() & fc['WA_f1'].isna()
        & fc['Ratio'].notna()
    )
    base_adj = np.where(apply_ratio, base * fc['Ratio'], base)
    fc['Pred_A'] = np.where(fc['WA_psf'].notna(), fc['WA_psf'], base_adj)

    # Build FallbackLevel labels from the hierarchy. Special cases first
    # (Primary_SF, Repeat); then SF-ratio variants in hierarchy order over
    # the eligible levels past Primary; then plain variants over all levels
    # past Primary. np.select is first-wins, so this order matches the
    # original hand-written chain exactly.
    conditions = [fc['WA_psf'].notna(), fc['WA_rep'].notna(), fc['WA_p'].notna()]
    choices = ['Primary_SF (Class+Venue+LoB+SubGenre+SF)',
               'Repeat (EventRepeat)',
               hierarchy[0][1]]

    tail = hierarchy[1:]

    # SF-ratio variants over eligible tail levels
    cum_isna = pd.Series(True, index=fc.index)
    for wa_col, label, sf_eligible in tail:
        if sf_eligible:
            conditions.append(apply_ratio & cum_isna & fc[wa_col].notna())
            choices.append(label.split(' (')[0] + ' × SF ratio')
        cum_isna = cum_isna & fc[wa_col].isna()

    # Plain variants over all tail levels
    cum_isna = pd.Series(True, index=fc.index)
    for wa_col, label, _ in tail:
        conditions.append(cum_isna & fc[wa_col].notna())
        choices.append(label)
        cum_isna = cum_isna & fc[wa_col].isna()

    fc['FallbackLevel'] = np.select(conditions, choices, default='F5 (EventClass)')

    # PWYW lift — multiplicative boost for pay-what-you-will / free events
    # (calibrated from historical PWYW residuals vs paid-bucket predictions).
    if 'Pricing' in fc.columns and pwyw_lift != 1.0:
        is_pwyw = fc['Pricing'].astype(str).str.upper() == 'PWYW'
        fc.loc[is_pwyw, 'Pred_A'] = fc.loc[is_pwyw, 'Pred_A'] * pwyw_lift
        fc.loc[is_pwyw, 'FallbackLevel'] = (
            fc.loc[is_pwyw, 'FallbackLevel'] + f' × PWYW lift {pwyw_lift:.2f}'
        )

    # Side-event lift — festival side slots (cantatas, organ, daytime keyboards)
    # systematically draw below their bucket prior. Calibrated from prior-season
    # FestivalRole='Side' residuals, shrunk toward 1.0 with K=3.
    if 'FestivalRole' in fc.columns and side_lift != 1.0:
        is_side = fc['FestivalRole'].astype(str).str.strip() == 'Side'
        fc.loc[is_side, 'Pred_A'] = fc.loc[is_side, 'Pred_A'] * side_lift
        fc.loc[is_side, 'FallbackLevel'] = (
            fc.loc[is_side, 'FallbackLevel'] + f' × Side lift {side_lift:.2f}'
        )
    return fc


def predict_model_b(events_df_with_a, name_model):
    """Model B: use event name history (≥2 seasons); otherwise fall back to Model A."""
    fc = events_df_with_a.copy()
    fc = fc.merge(name_model, on='EventName', how='left', validate='one_to_one')

    has_name_history = fc['NameSeasons'] >= 2
    fc['Pred_B'] = np.where(has_name_history, fc['NameWeightedAvg'], fc['Pred_A'])
    fc['Model_B_Source'] = np.where(
        has_name_history,
        fc['NameSeasons'].apply(lambda n: f'Name ({int(n) if pd.notna(n) else 0} seasons)'),
        'Fallback → Model A'
    )
    return fc


def cap_at_capacity(pred_series, capacity_series):
    return pred_series.combine(capacity_series, lambda p, c:
        min(p, c) if pd.notna(p) and pd.notna(c) else p)


def print_metrics(label, comp, pred_col):
    valid = comp[(comp['Actual'] > 0) & comp[pred_col].notna()].copy()
    valid['AbsErr'] = (valid['Actual'] - valid[pred_col]).abs()
    valid['PctErr'] = valid['AbsErr'] / valid['Actual']
    valid['SignedPct'] = (valid[pred_col] - valid['Actual']) / valid['Actual']
    mape = valid['PctErr'].mean() * 100
    wape = valid['AbsErr'].sum() / valid['Actual'].sum() * 100
    bias = valid['SignedPct'].mean() * 100
    print(f"  {label:<40} MAPE={mape:.1f}%  WAPE={wape:.1f}%  Bias={bias:+.1f}%  (n={len(valid)})")


def main():
    em, merged = load_data()

    # Training: everything before 25-26
    all_prior = sorted([s for s in merged['Season'].dropna().unique() if s < FORECAST_SEASON])
    filtered_train = get_training_df(merged, all_prior)

    # Build models
    (repeat_model, primary_sf, sf_ratio, primary, f1, f2, f3, f3a, f3b, f4, f5
     ) = build_hierarchy_models(filtered_train)
    name_model = build_name_model(filtered_train)

    # PWYW lift calibrated on prior-season PWYW events only (no leakage)
    pwyw_lift, pwyw_samples = build_pwyw_lift(
        merged, all_prior, repeat_model, primary_sf, sf_ratio,
        primary, f1, f2, f3, f3a, f3b, f4, f5)
    print(f"\nPWYW lift: {pwyw_lift:.2f}x  (calibrated on n={len(pwyw_samples)} prior-season PWYW events)")
    if len(pwyw_samples):
        print(pwyw_samples.to_string(index=False))

    side_lift, side_samples = build_side_lift(
        merged, all_prior, repeat_model, primary_sf, sf_ratio,
        primary, f1, f2, f3, f3a, f3b, f4, f5)
    print(f"\nSide-event lift: {side_lift:.2f}x  (calibrated on n={len(side_samples)} prior-season Side events)")
    if len(side_samples):
        print(side_samples.to_string(index=False))

    # Get 25-26 completed events with actuals
    actuals_gb = ['EventId', 'EventName', 'EventClass', 'EventVenue',
                  'EventGenre', 'EventLoB', 'EventSubGenre', 'EventRepeat']
    for c in ('SeatFormat', 'Pricing', 'VenueType', 'FestivalRole'):
        if c in merged.columns:
            actuals_gb.append(c)
    actuals_2526 = (
        merged[
            (merged['Season'] == FORECAST_SEASON) &
            (merged['EventType'] == 'Live') &
            (merged['EventStatus'] == 'Complete') &
            (merged['TicketStatus'] == 'Active') &
            (merged['Quantity'] > 0 if INCLUDE_COMPS else merged['TicketTotal'] > 0)
        ]
        .groupby(actuals_gb, group_keys=False, dropna=False)
        .agg(Actual=('Quantity', 'sum'))
        .reset_index()
    )

    # Capacity from manifest
    cap = em.drop_duplicates('EventId')[['EventId', 'EventCapacity']].copy()
    cap['EventCapacity'] = pd.to_numeric(cap['EventCapacity'], errors='coerce')
    actuals_2526 = actuals_2526.merge(cap, on='EventId', how='left')

    # Generate predictions
    fc = predict_model_a(actuals_2526, repeat_model, primary_sf, sf_ratio,
                         primary, f1, f2, f3, f3a, f3b, f4, f5,
                         pwyw_lift=pwyw_lift, side_lift=side_lift)
    fc = predict_model_b(fc, name_model)
    fc['Pred_A'] = cap_at_capacity(fc['Pred_A'], fc['EventCapacity'])
    fc['Pred_B'] = cap_at_capacity(fc['Pred_B'], fc['EventCapacity'])

    # Build labelled history for artist adjustment training
    # Event-level actuals from training seasons
    hist_gb = ['EventId', 'EventName', 'EventClass', 'EventVenue',
               'EventGenre', 'EventLoB', 'EventSubGenre', 'EventRepeat']
    for c in ('SeatFormat', 'Pricing', 'VenueType', 'FestivalRole'):
        if c in filtered_train.columns:
            hist_gb.append(c)
    hist_actuals = (
        filtered_train
        .groupby(hist_gb, group_keys=False, dropna=False)
        .agg(Actual=('Quantity', 'sum'))
        .reset_index()
    )
    hist_actuals = hist_actuals.merge(cap, on='EventId', how='left')
    hist_fc = predict_model_a(hist_actuals, repeat_model, primary_sf, sf_ratio,
                               primary, f1, f2, f3, f3a, f3b, f4, f5)

    fc = apply_artist_adjustment(
        fc,
        merged_history=hist_fc,
        actuals_history=hist_fc['Actual'],
        bucket_preds_history=hist_fc['Pred_A'],
    )
    print_adjustment_summary(fc)

    has_history = fc['NameSeasons'] >= 2
    n_total = len(fc)
    n_history = has_history.sum()

    # ── Summary metrics ──────────────────────────────────────────────────
    print("=" * 75)
    print(f"25-26 FORECAST vs ACTUALS  (n={n_total} completed events)")
    print("=" * 75)
    print_metrics("Model A: Hierarchy (all events)", fc, 'Pred_A')
    print_metrics("Model B: Name history + fallback (all events)", fc, 'Pred_B')
    print_metrics("Model A + Artist Bayesian adj (all events)", fc, 'Pred_Adj')
    print()
    print_metrics(f"Model A: Hierarchy  (prior-season events only, n={n_history})",
                  fc[has_history], 'Pred_A')
    print_metrics(f"Model B: Name history  (prior-season events only, n={n_history})",
                  fc[has_history], 'Pred_B')

    # ── Event-level detail ───────────────────────────────────────────────
    print("\nEVENT-LEVEL DETAIL")
    hdr = f"{'EventName':<45} {'Class':<10} {'SubGenre':<18} {'Actual':>7} {'Pred_A':>7} {'Pred_Adj':>8} {'Err_A':>7} {'Err_Adj':>8}  AdjSource"
    print(hdr)
    print("-" * len(hdr))
    for _, row in fc.sort_values(['EventClass', 'EventName']).iterrows():
        err_a   = f"{(row['Pred_A']   - row['Actual']) / row['Actual'] * 100:+.0f}%" if pd.notna(row['Pred_A']) else "N/A"
        err_adj = f"{(row['Pred_Adj'] - row['Actual']) / row['Actual'] * 100:+.0f}%" if pd.notna(row.get('Pred_Adj')) else "N/A"
        marker = "★" if row['NameSeasons'] >= 2 else " "
        print(f"{marker}{str(row['EventName']):<44} {str(row['EventClass']):<10} "
              f"{str(row['EventSubGenre']):<18} "
              f"{row['Actual']:>7.0f} {row['Pred_A']:>7.0f} {row.get('Pred_Adj', float('nan')):>8.0f} "
              f"{err_a:>7} {err_adj:>8}  {row.get('Adj_Source', '')}")
    print("  ★ = event has ≥2 seasons of prior name history")

    # ── Name model coverage ──────────────────────────────────────────────
    print(f"\nNAME MODEL COVERAGE")
    print(f"  Events with ≥2 seasons of name history: {n_history} / {n_total}")
    print(f"  New events (fallback to Model A):        {n_total - n_history} / {n_total}")

    # ── Write output ─────────────────────────────────────────────────────
    out = fc[['EventName', 'EventClass', 'EventVenue', 'EventGenre', 'EventLoB', 'EventSubGenre',
              'EventCapacity', 'Actual', 'Pred_A', 'FallbackLevel',
              'Pred_Adj', 'Pred_Adj_Lo', 'Pred_Adj_Hi', 'Adj_LogFactor', 'Adj_Source',
              'Pred_B', 'Model_B_Source', 'NameSeasons', 'NameWeightedAvg']].copy()
    out['Error_A_Pct']   = ((out['Pred_A']   - out['Actual']) / out['Actual'] * 100).round(1)
    out['Error_Adj_Pct'] = ((out['Pred_Adj'] - out['Actual']) / out['Actual'] * 100).round(1)
    out['Error_B_Pct']   = ((out['Pred_B']   - out['Actual']) / out['Actual'] * 100).round(1)

    # Atomic write: build to a dot-prefixed staging .xlsx then replace, so a
    # crash mid-write doesn't corrupt the existing file and a file open in
    # Excel can't abort the run. Dot-prefix + .xlsx suffix satisfies both the
    # pandas extension check and keeps the staging file hidden on macOS.
    out_path = "forecasting/Forecast_2526_Comparison.xlsx"
    tmp_path = "forecasting/.Forecast_2526_Comparison.staging.xlsx"
    with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="2526_Comparison", index=False)
        name_model.sort_values('NameSeasons', ascending=False).to_excel(
            writer, sheet_name="Name_History", index=False)
    try:
        os.replace(tmp_path, out_path)
    except PermissionError:
        raise PermissionError(
            f"Could not replace {out_path} — is it open in Excel? "
            f"Close it and the staged file at {tmp_path} will replace it on the next run."
        )

    print(f"\n✅ Written to {out_path}")


if __name__ == "__main__":
    main()
