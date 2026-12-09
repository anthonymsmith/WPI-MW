"""
Music Worcester 25-26/26-27 forecast comparison — client script entry.

Thin script layer around the arts_core.forecast.models library. This
module is responsible for:
  - load_data()       — reading MW's anon_DataMerge.csv + event_classification.csv
  - main()            — orchestrating the full run and writing the output xlsx
  - print_metrics()   — stdout summary used by the script

Library functions (get_training_df, build_hierarchy_models, build_pwyw_lift,
build_side_lift, build_name_model, predict_model_a, predict_model_b,
cap_at_capacity, _build_lift) and tuning constants are re-exported below
for back-compat with existing consumers that do:

    from forecast_2526_comparison import build_hierarchy_models, predict_model_a

New code should import directly from arts_core.forecast.models.
"""

import os
import warnings

import pandas as pd
import numpy as np

from arts_core.forecast.artist_adj import apply_artist_adjustment, print_adjustment_summary
from arts_core.forecast.models import (
    # Public library functions
    get_training_df,
    _build_lift,
    build_pwyw_lift,
    build_side_lift,
    build_hierarchy_models,
    build_name_model,
    predict_model_a,
    predict_model_b,
    cap_at_capacity,
    # Tuning constants (re-exported for back-compat)
    MIN_REPEAT_OBS,
    REPEAT_ROLLING_WINDOW,
    PANDEMIC_START,
    PANDEMIC_END,
    MIN_SEATFORMAT_OBS,
    SHRINKAGE_K,
)  # noqa: F401 — intentional re-exports
from forecast_config import (
    WEIGHTS, FORECAST_SEASON, assign_season_weight,
    WORKING_DIR, INCLUDE_COMPS, LIFT_SHRINKAGE_K,
)  # noqa: F401

warnings.filterwarnings("ignore", category=DeprecationWarning)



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
    _season_tag = FORECAST_SEASON.replace('-', '')
    out_path = f"forecasting/Forecast_{_season_tag}_Comparison.xlsx"
    tmp_path = f"forecasting/.Forecast_{_season_tag}_Comparison.staging.xlsx"
    with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name=f"{_season_tag}_Comparison", index=False)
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
