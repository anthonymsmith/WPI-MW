"""
Music Worcester — calibrated priors for seeding new-client configs.

These values were calibrated against MW's 2012-2026 historical data.
They capture decisions and patterns that are likely transferable to
similar performing-arts clients (classical/choral presenter, mid-size
metro, mix of resident chorus + guest artists + residency program):

  SEASON_WEIGHTS           — Empirical Bayes shrinkage for training
  LIFT_SHRINKAGE_K         — PWYW + Side lift shrinkage toward 1.0
  PWYW_LIFT_DEFAULT        — Multiplicative boost for PWYW / free events
  SIDE_LIFT_DEFAULT        — Festival Side-event uplift
  ARTIST_SIGNAL_WEIGHTS    — Bayesian artist-adjustment feature weights
  EVENT_TYPES_COUNTED      — EventType values included in event_counts
  DEFAULT_HIERARCHY_SHAPE  — Fallback hierarchy topology (buckets by key)

The point of this module is *importability*. A new client's config can
do:

  from arts_core.priors.mw import SEASON_WEIGHTS, PWYW_LIFT_DEFAULT
  MY_CONFIG = ClientConfig(
      ...,
      season_weights=SEASON_WEIGHTS,
      lift_shrinkage_k=LIFT_SHRINKAGE_K,
  )

…and then override anything that differs from MW. When the new client
has enough seasons to calibrate their own values, they move to
`priors.<themselves>` or inline their values directly.

Nothing in arts_core reads these constants automatically. They are
*seeds* for new ClientConfig instances, not defaults the library
falls back to.
"""

# ─── Season weights (Empirical Bayes shrinkage) ────────────────────────
#
# Weight applied to historical seasons when training forecast buckets.
# Pandemic years are dropped sharply (20-21), with a slow recovery
# through 21-22 as MW was still distancing-constrained through spring
# 2022. Recent seasons at 3.0 reflect the "normal operations" baseline
# the forecast should lean on. Weights extend forward as new seasons
# close — maintainer bumps the latest season to 3.0 each year.
SEASON_WEIGHTS = {
    '19-20': 1.0,  # pre-pandemic baseline
    '20-21': 0.3,  # pandemic — minimal programming
    '21-22': 0.4,  # still significantly distancing-constrained
    '22-23': 2.0,  # full return of normal audiences
    '23-24': 3.0,
    '24-25': 3.0,
    '25-26': 3.0,
}

# ─── Lift calibration ──────────────────────────────────────────────────
#
# Both the PWYW lift and Side-event lift shrink the empirical geometric-
# mean ratio toward 1.0 via a Beta-style update:
#   lift = (n * empirical + K * 1.0) / (n + K)
# With K=3, a sample of n=3 observations gives a 50/50 blend between
# the observed ratio and the no-lift baseline. Tuned on MW's prior-
# season residuals; same K applies to both lifts for consistency.
LIFT_SHRINKAGE_K = 3.0

# Default PWYW lift when no prior-season PWYW events exist to calibrate
# against. Set to the long-run mean MW observed before the shrinkage
# calibration — a free/pay-what-you-will event typically draws ~50%
# above its paid-event bucket prior.
PWYW_LIFT_DEFAULT = 1.50

# Default Side-event lift (festival side slots like TCB cantatas,
# small-chamber afternoon programs). Historical MW observation: side
# events draw slightly above their non-festival bucket counterparts
# because of festival-pass crossover, but the lift is small — closer
# to 1.0 than PWYW. Shrunk toward 1.0 by LIFT_SHRINKAGE_K.
SIDE_LIFT_DEFAULT = 1.01

# ─── Artist Bayesian adjustment ────────────────────────────────────────
#
# Weights for the artist-signal features in the Bayesian adjustment
# layer (see forecast_artist_adjustment.py). The adjustment layer blends
# the bucket prior with a log-linear artist-signal regression; these
# weights are the priors for each feature.
#
# Values empirically calibrated 2026-04 on MW's artist-signal cache
# (Last.fm listeners, Wikipedia pageviews, Deezer fan count).
ARTIST_SIGNAL_WEIGHTS = {
    'lastfm_listeners_log':    0.08,
    'wikipedia_monthly_log':   0.06,
    'deezer_fans_log':         0.05,
    'deezer_albums_log':       0.04,
    'spotify_popularity':      0.03,
}

# ─── Taxonomy defaults ─────────────────────────────────────────────────
#
# EventType values that feed the event_counts aggregation and the
# forecast's training set. Test / Misc / Pandemic / Credit EventTypes
# are deliberately excluded from both.
EVENT_TYPES_COUNTED = ('Live', 'Virtual', 'Subscriptions')


# ─── Donor-classification seeds ─────────────────────────────────────────
#
# MW's tranche thresholds — new clients can import these as starting
# values and override per their donor-history reality. Thresholds are
# denominated in USD for dollar amounts and months for recency windows.
DONOR_MAJOR_LIFETIME     = 5000   # Lifetime significant-gift threshold for Major Patrons
DONOR_MAJOR_GIFT_MIN     = 500    # Single-gift threshold for a "significant" donation
DONOR_ACTIVE_MONTHS      = 18     # Donation recency for "active donor"
DONOR_PRIME_RECENCY      = 12     # Ticket recency for Prime Non-Donor Prospects
DONOR_GROWTH_RECENCY     = 18     # Ticket recency for Growth Prospects
DONOR_MIN_SEASON_GIFT    = 100    # Minimum gift amount counted toward season determination

# Propensity-score weights per tranche. Each tuple list sums to 1.0
# (or close) and drives the _propensity_score() weighted combination.
# Field names match Patrons.csv columns + some derived _-prefixed
# columns computed inside the classifier.
DONOR_T1_MAJOR_WEIGHTS = [
    ('AverageDonation',  0.25), ('Regularity',       0.22),
    ('GrowthScore',      0.15), ('_DonorDueScore',   0.10),
    ('_IsChorus',        0.10), ('_PatronRank',      0.10),
    ('_SubscriberRank',  0.08),
]
DONOR_T2_GROWTH_WEIGHTS = [
    ('GrowthScore',      0.23), ('AYM',              0.22),
    ('Regularity',       0.13), ('_DonorDueScore',   0.10),
    ('AverageDonation',  0.10), ('_PatronRank',      0.12),
    ('_SubscriberRank',  0.10),
]
DONOR_T3_ACTIVE_WEIGHTS = [
    ('_DonorDueScore',   0.27), ('Regularity',       0.22),
    ('AverageDonation',  0.15), ('RFMScore',         0.13),
    ('_PatronRank',      0.13), ('_SubscriberRank',  0.10),
]
DONOR_T4_DORMANT_WEIGHTS = [
    ('_DormantRecency',  0.27), ('RFMScore',         0.22),
    ('AverageDonation',  0.20), ('Regularity',       0.13),
    ('_IsChorus',        0.09), ('_PatronRank',      0.09),
]
DONOR_T5_PRIME_WEIGHTS = [
    ('AYM',              0.20), ('GrowthScore',      0.22),
    ('RFMScore',         0.18), ('Regularity',       0.14),
    ('_PatronRank',      0.12), ('_SubscriberRank',  0.14),
]
DONOR_T6_LAPSED_WEIGHTS = [
    ('AverageDonation',  0.37), ('RFMScore',         0.22),
    ('Regularity',       0.14), ('_PatronRank',      0.14),
    ('_SubscriberRank',  0.13),
]


# ─── Segmentation seeds (2D: Journey × Value) ──────────────────────────
#
# MW's starting rule sets for the two orthogonal segmentation axes.
# Bolero-inspired: "New" is season-anchored (first-ever event is in the
# current season), not a days-since-first threshold. "Re-engaged" fires
# after a 2+ consecutive-season absence.
#
# Each client picks these up as seeds and overrides per their own
# definitions / taxonomy. See arts_core.patrons.segments for the
# SegmentRule and ValueTier dataclasses these instantiate.

from arts_core.patrons.segments import (
    SegmentRule,
    ValueTier,
    LifecycleStage,
    JourneyModel,
    seasons_since,
)


def _prev_season(eval_season: str, n: int = 1) -> str:
    """Return the season label n fiscal years before eval_season."""
    start = int(eval_season.split('-')[0])
    new_start = start - n
    new_end = new_start + 1
    return f"{new_start % 100:02d}-{new_end % 100:02d}"


# ─── Axis 1: Journey stages (season-anchored) ──────────────────────────

MW_JOURNEY_RULES = [
    # New: first-ever event is in eval_season
    SegmentRule(
        name="New",
        predicate=lambda r, s: r.get('FirstSeason') == s,
        description="First-ever event falls in this season",
        rank=1,
    ),
    # Re-engaged: present this season after 2+ consecutive absent seasons.
    # Checked before Returning so a long-gap return doesn't just read as
    # "returning after one break".
    SegmentRule(
        name="Re-engaged",
        predicate=lambda r, s: (
            s in (r.get('AttendedSeasons') or ())
            and r.get('FirstSeason') != s   # exclude truly new patrons
            and _prev_season(s, 1) not in (r.get('AttendedSeasons') or ())
            and _prev_season(s, 2) not in (r.get('AttendedSeasons') or ())
        ),
        description="Present this season after 2+ absent seasons",
        rank=3,
    ),
    # Returning: present this season, attended at least one of the prior
    # 2 seasons (gap of 0 or 1 season).
    SegmentRule(
        name="Returning",
        predicate=lambda r, s: (
            s in (r.get('AttendedSeasons') or ())
            and r.get('FirstSeason') != s
        ),
        description="Present this season, continuing from recent activity",
        rank=2,
    ),
    # At-Risk: absent this season, attended last season.
    SegmentRule(
        name="At-Risk",
        predicate=lambda r, s: (
            s not in (r.get('AttendedSeasons') or ())
            and _prev_season(s, 1) in (r.get('AttendedSeasons') or ())
        ),
        description="Attended last season, absent this season",
        rank=4,
    ),
    # Lapsed: 2 consecutive absent seasons through eval_season.
    SegmentRule(
        name="Lapsed",
        predicate=lambda r, s: (
            s not in (r.get('AttendedSeasons') or ())
            and _prev_season(s, 1) not in (r.get('AttendedSeasons') or ())
            and seasons_since(r.get('AttendedSeasons') or frozenset(), s) < 3
        ),
        description="Absent 2 consecutive seasons",
        rank=5,
    ),
    # Deep Lapsed: 3+ absent seasons through eval_season.
    SegmentRule(
        name="Deep Lapsed",
        predicate=lambda r, s: (
            seasons_since(r.get('AttendedSeasons') or frozenset(), s) >= 3
        ),
        description="Absent 3+ consecutive seasons",
        rank=6,
    ),
]


# ─── Axis 2: Value tiers (RFM + Monetary cuts) ─────────────────────────

MW_VALUE_TIERS = [
    ValueTier(
        name="Best",
        predicate=lambda r: (
            r.get('RFMScore', 0) >= 13
            and r.get('Monetary', 0) >= 1500
        ),
        description="Top RFM + high lifetime spend",
        rank=1,
    ),
    ValueTier(
        name="High",
        predicate=lambda r: r.get('RFMScore', 0) >= 10,
        description="Strong RFM but short of Best threshold",
        rank=2,
    ),
    ValueTier(
        name="Standard",
        predicate=lambda r: r.get('RFMScore', 0) >= 6,
        description="Mid-range engagement",
        rank=3,
    ),
    ValueTier(
        name="Low",
        predicate=lambda r: True,  # catch-all
        description="Low engagement / comp-only",
        rank=4,
    ),
]


# ─── Journey model: stage grouping + healthy transitions ───────────────

MW_JOURNEY_MODEL = JourneyModel(
    stages=(
        LifecycleStage("Acquisition", ("New",)),
        LifecycleStage("Retention",   ("Returning",)),
        LifecycleStage("Reactivation",("Re-engaged",)),
        LifecycleStage("Decay",       ("At-Risk",)),
        LifecycleStage("Churn",       ("Lapsed", "Deep Lapsed"), is_terminal=True),
    ),
    healthy_transitions=(
        # New → Returning is the happy-path acquisition→retention flow
        ("New", "Returning"),
        # Returning → Returning is the long-tail loyal pattern
        ("Returning", "Returning"),
        # Re-engaged → Returning recovers a lapsed patron
        ("Re-engaged", "Returning"),
        # At-Risk → Returning catches a save
        ("At-Risk", "Returning"),
        # Lapsed → Re-engaged is a win-back
        ("Lapsed", "Re-engaged"),
    ),
)


# ─── Fallback hierarchy shape ──────────────────────────────────────────
#
# Default list[HierarchyBucket] topology for a classical/choral presenter.
# Documented here as a *shape reference* for new clients — the actual
# MW hierarchy instance lives in `mw_hierarchy.py`. New clients import
# the shape, duplicate it, and adjust bucket keys to match their own
# taxonomy before wiring into their ClientConfig.
#
#   Priority: WA_rep (EventRepeat) → list below → WA_f5 (EventClass)
#
#   Primary     — Class + Venue + LoB + SubGenre   (most specific)
#   F1          — Class + Venue + SubGenre         (sf_eligible)
#   F2          — Class + Venue + Genre            (sf_eligible)
#   F3          — Class + Venue                    (sf_eligible)
#   F3a         — Class + VenueType + SubGenre
#   F3b         — Class + VenueType
#   F4          — SubGenre                         (coarsest before F5)
DEFAULT_HIERARCHY_SHAPE = [
    # (name, wa_col, label, sf_eligible)
    ('Primary',          'WA_p',   'Primary (Class+Venue+LoB+SubGenre)', False),
    ('F1_ClassVenueSub', 'WA_f1',  'F1 (Class+Venue+SubGenre)',          True),
    ('F2_ClassVenueGen', 'WA_f2',  'F2 (Class+Venue+Genre)',             True),
    ('F3_ClassVenue',    'WA_f3',  'F3 (Class+Venue)',                   True),
    ('F3a',              'WA_f3a', 'F3a (Class+VenueType+SubGenre)',     False),
    ('F3b',              'WA_f3b', 'F3b (Class+VenueType)',              False),
    ('F4_SubGenre',      'WA_f4',  'F4 (SubGenre)',                      False),
]
