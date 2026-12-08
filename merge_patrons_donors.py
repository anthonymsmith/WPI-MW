"""
One-off cross-reference helper: start from summary_Patrons.xlsx (all 24,104
patrons) and left-join Tranche + Campaign columns from the donor
classification output. Used to spot patrons MW staff have on their
prospect lists that don't appear in our donor tranches (or vice-versa).

Inputs:
    summary_Patrons.xlsx                          - all patrons (display-named cols)
    donors/Donor_Classification.xlsx              - 'All Tranches' sheet (Tranche + Giving Season)
    DonationsLatest.xlsx                          - raw donation transactions (for most-recent gift)

Output:
    donors/Patrons_with_Tranche.xlsx              - single sheet, all patrons,
                                                    with Tranche / Giving Season / Campaign /
                                                    Most Recent Donation Name / Most Recent Donation
                                                    Amount / Most Recent Donation Date appended

Campaign rules mirror DonorClassifier._build_campaign_frame:
    Major / Growth / Active / Dormant donor tranches:
        GivingSeason == 'Fall'   -> Fall
        GivingSeason == 'Spring' -> Spring
        GivingSeason in ('Both','Mixed') -> Both
    Prime Non-Donor Prospects -> Both
    Lapsed Donors - Review    -> (blank, not in any campaign)
    Untranched patrons        -> (blank)
"""
import os
import pandas as pd

os.chdir('/Users/antho/Documents/WPI-MW')

PATRONS_FILE   = 'summary_Patrons.xlsx'
CLASSIFY_FILE  = 'donors/Donor_Classification.xlsx'
DONATIONS_FILE = 'DonationsLatest.xlsx'
OUTPUT_FILE    = 'donors/Patrons_with_Tranche.xlsx'

DONOR_TRANCHES = {
    'Major Patrons',
    'Growth Prospects',
    'Active Donors - Renew',
    'Dormant Donors - Reactivate',
}


def campaign_for(tranche, giving_season):
    if tranche in DONOR_TRANCHES:
        if giving_season == 'Fall':   return 'Fall'
        if giving_season == 'Spring': return 'Spring'
        if giving_season in ('Both', 'Mixed'): return 'Both'
        return ''
    if tranche == 'Prime Non-Donor Prospects':
        return 'Both'
    return ''


patrons = pd.read_excel(PATRONS_FILE)
tranches = pd.read_excel(CLASSIFY_FILE, sheet_name='All Tranches')

cross = tranches[['Account Name', 'Tranche', 'Giving Season']].copy()
# Account ID may not match across exports; Account Name is the conventional
# join key for this project (see CLAUDE.md / project notes).
merged = patrons.merge(cross, on='Account Name', how='left')

# Surface any duplicate-name collisions so they aren't silently inflated
dup_n = len(merged) - len(patrons)
if dup_n:
    dup_names = (cross.groupby('Account Name').size()
                 .loc[lambda s: s > 1].index.tolist())
    print(f'WARNING: {dup_n} extra row(s) introduced by duplicate Account Names in '
          f'tranche file ({len(dup_names)} name(s)). First 5: {dup_names[:5]}')
merged['Campaign'] = merged.apply(
    lambda r: campaign_for(r['Tranche'], r['Giving Season']), axis=1
)

# Most recent donation per Account Name (campaign label + amount + date)
donations = pd.read_excel(DONATIONS_FILE)
donations['Close Date'] = pd.to_datetime(donations['Close Date'], errors='coerce')
most_recent = (
    donations.sort_values('Close Date', ascending=False)
    .drop_duplicates(subset='Account Name', keep='first')
    [['Account Name', 'Donation Name', 'Amount', 'Close Date']]
    .rename(columns={
        'Donation Name': 'Most Recent Donation Name',
        'Amount':        'Most Recent Donation Amount',
        'Close Date':    'Most Recent Donation Date',
    })
)
merged = merged.merge(most_recent, on='Account Name', how='left')

# Most recent donation per Account Name with Amount >= $100 (filters out
# small recurring debits and surfaces the last meaningful gift)
latest_100 = (
    donations[donations['Amount'] >= 100]
    .sort_values('Close Date', ascending=False)
    .drop_duplicates(subset='Account Name', keep='first')
    [['Account Name', 'Donation Name', 'Amount', 'Close Date']]
    .rename(columns={
        'Donation Name': 'Latest $100+ Donation Name',
        'Amount':        'Latest $100+ Donation Amount',
        'Close Date':    'Latest $100+ Donation Date',
    })
)
merged = merged.merge(latest_100, on='Account Name', how='left')

print(f'Patrons:        {len(patrons):>6}')
print(f'In a tranche:   {merged["Tranche"].notna().sum():>6}')
print(f'In a campaign:  {(merged["Campaign"] != "").sum():>6}')
print()
print('Tranche breakdown:')
print(merged['Tranche'].fillna('(none)').value_counts().to_string())
print()
print('Campaign breakdown:')
print(merged['Campaign'].replace('', '(none)').value_counts().to_string())

with pd.ExcelWriter(OUTPUT_FILE, engine='xlsxwriter',
                    datetime_format='mm/dd/yyyy', date_format='mm/dd/yyyy') as writer:
    merged.to_excel(writer, sheet_name='Patrons', index=False)
    ws = writer.sheets['Patrons']
    ws.freeze_panes(1, 0)
    ws.autofilter(0, 0, len(merged), len(merged.columns) - 1)

print(f'\nWritten: {OUTPUT_FILE}')
