# Arts-core / MW — Design summary

*Last updated 2026-12-24. Written for review alongside the code.*

## What this is

This repo holds two things:

1. **`arts_core/`** — a generic, client-agnostic analytics library for
   performing-arts organizations (patron processing, event catalog,
   forecast, donor classification, geo, orchestrators, a `priors/mw.py`
   module of MW-calibrated seed values new clients can import).
2. **`clients/template/`** plus the root-level MW scripts
   (`MWSalesSumm_run.py`, `mw_client_config.py`, `mw_client_hooks.py`,
   `mw_hierarchy.py`, `forecast_*.py`, roster + catalog CSVs,
   deliverables) — the Music Worcester *client* that consumes
   `arts_core` plus a copy-able template for future clients.

`arts_core` is importable as `nolichucky-arts-core` via `pyproject.toml`
but currently lives inside this repo. The intent was always to promote
it to its own git repo once a second client exists. We're not doing that
yet — see [Deliberate non-decisions](#deliberate-non-decisions).

## Package layout

```
arts_core/
├── canonical/schema.py        canonical ticket-row schema (vendor-neutral)
├── catalog/loader.py          three-table event catalog → event frame
├── client_hooks.py            ClientHooks protocol + NoOpClientHooks
├── config.py                  ClientConfig dataclass (the one container)
├── donor/classifier.py        tranche scoring engine; TrancheRule type
├── forecast/
│   ├── artist_adj.py          Bayesian artist-popularity adjustment
│   ├── bucket_ci.py           confidence intervals from bucket residuals
│   ├── comp_split.py          paid vs comp split model
│   ├── hierarchy.py           HierarchyBucket dataclass + builder helpers
│   └── models.py              hierarchy builder, PWYW/Side lifts, predict_a
├── geo/distance.py            region assignment (distance + bearing from anchor)
├── patrons/
│   ├── analytics.py           RFM, growth, segment assignment
│   ├── lifecycle.py           longitudinal (patron × season) panel
│   └── segments.py            2D Journey × Value segmentation
├── pipelines/
│   ├── stage1.py              sales → patrons orchestrator
│   └── stages.py              helpers used by stage1 (misnamed; see below)
├── priors/mw.py               MW-calibrated seeds for new client configs
├── sources/salesforce_pm.py   Salesforce Patron Manager → canonical schema

clients/template/              copy-able scaffold for a new client:
├── data/                      venues.csv, events.csv, overrides.csv
├── template_client_config.py  ClientConfig for the new client
├── template_client_hooks.py   NoOp hooks (fill in as needed)
├── template_hierarchy.py      forecast hierarchy (list[HierarchyBucket])
├── template_run.py            entry-point running stage1 + forecast
├── forecast_config.py         WEIGHTS, SEASONS, FORECAST_SEASON
└── README.md                  onboarding steps for a new client

Root (MW client — not inside arts_core):
  MWSalesSumm_run.py, MW_functions.py, Model_functions.py,
  mw_client_config.py, mw_client_hooks.py, mw_hierarchy.py,
  forecast_*.py, venues.csv / events.csv / overrides.csv,
  DonorClassifier.py, roster CSVs, forecasting/ + donors/ outputs.
```

## Three rings

The architecture was shaped as three concentric rings:

- **Ring 1 — `arts_core/`** (generic). No MW names, no MW constants, no
  hard-coded paths outside the package. Reads live data through
  `ClientConfig` only. Enforced by convention + grep, not by tooling.
- **Ring 2 — `clients/template/`** (per-client scaffold). The shape
  every client repeats: a ClientConfig instance, ClientHooks
  implementation, hierarchy list, taxonomy decisions, data files, a
  thin entry-point. MW's client code is this same shape, lifted into
  the repo root for historical reasons (pre-dates the template).
- **Ring 3 — MW specifics** (this repo's root). MW's ClientConfig,
  hierarchy, hooks, taxonomy, data, deliverables. In a two-repo world,
  this would live in `nolichucky-mw/` and import arts-core via pip.

Today all three rings are in this single repo. Ring 1 is isolated by
import path (`arts_core.*`) and the "no MW inside arts_core" rule.
A `pip install -e .` from inside `arts_core/` works today.

## Core abstractions

The five that do real work:

### `ClientConfig` (`arts_core/config.py`)
Frozen dataclass holding everything that varies between clients:
identity, working dir, source adapter name + sales file, season
configuration (`forecast_season`, `all_seasons_ordered`,
`eval_seasons`, `season_weights`), discount patterns, hierarchy,
tranche rules, geo anchor, hooks object. Threaded through the
pipeline as a function argument. Replaces a scattered pile of
module-level constants.

### `ClientHooks` protocol (`arts_core/client_hooks.py`)
Two methods today:
- `normalize_sales(df, config, logger) → df` — pre-catalog cleanup
  (venue name normalization, data hygiene)
- `pre_patron_flags(df, config, logger) → df` — client-specific flag
  columns (chorus membership, board status, dues, student)

`NoOpClientHooks` is the default. MW's implementation
(`mw_client_hooks.py`) does the Mechanics Hall venue normalization,
roster-based flag loading, and chorus-discount filtering. Protocol +
no-op default means a new client can start with nothing special and
add hook methods only when they need them.

### `HierarchyBucket` (`arts_core/forecast/hierarchy.py`)
A fallback level in Model A. Carries its key tuple, N threshold,
shrinkage target, and label. The forecast builder walks a
`list[HierarchyBucket]` instead of hardcoded fallback branches. MW's
hierarchy lives in `mw_hierarchy.py` and gets injected via
`ClientConfig.hierarchy`.

### `TrancheRule` + donor classifier (`arts_core/donor/classifier.py`)
Scoring math + orchestrator sit in core. Each client provides
tranche *predicates* (callable `(row) → bool`) through
`ClientConfig.tranche_rules`. MW's predicates live with the client
config, not inside core.

### `priors/mw.py`
MW's calibrated constants (SEASON_WEIGHTS, LIFT_SHRINKAGE_K,
PWYW_LIFT_DEFAULT, SIDE_LIFT_DEFAULT, ARTIST_SIGNAL_WEIGHTS,
EVENT_TYPES_COUNTED, DEFAULT_HIERARCHY_SHAPE). A new client
*imports* these as seeds and overrides what differs. **Core reads
none of these automatically** — they're starter values, not
library defaults.

## Pipeline flow

Three business-level pipelines, chained by files on disk:

1. **Sales / patron** — `MWSalesSumm_run.py` → `run_stage1(MW_CONFIG, …)` →
   `DataMerge.csv`, `Patrons.csv`, `RetChurnRates.csv`,
   `summary_Patrons.xlsx`.
2. **Donor classification** — `DonorClassifier.py` (reads `Patrons.csv`
   + `DonationsLatest.xlsx`) → `donors/`.
3. **Forecast** — `forecast_2526_comparison.py` is the model library
   (`load_data`, `build_hierarchy_models`, `predict_model_a`, lifts) +
   the per-event diagnostic; `forecast_2526_full_season.py` and the
   rest of the `forecast_*.py` family read chained outputs and write
   to `forecasting/`.

All three pipelines read the same three-table event catalog
(`venues.csv`, `events.csv`, `overrides.csv`) via
`arts_core.catalog.loader.load_event_catalog`.

## Three-table event catalog

Replaces the retired `EventManifest.xlsx`. One directory, three files:

- **`venues.csv`** — one row per venue; `default_capacity` + `venue_type`.
- **`events.csv`** — one row per logical EventId; classification columns
  (LoB, Class, Genre, SubGenre, Repeat, PriceTier, Pricing,
  FestivalRole, VenueConfig, EventCapacity, `needs_capacity_review`,
  `include_in_analytics`, notes).
- **`overrides.csv`** — small exception ledger (per-InstanceId capacity
  overrides, `include_in_analytics=False` for non-performance
  instances — rehearsals, previews, receptions).

Capacity resolution chain, first non-null wins:
`overrides.EventCapacity` → `events.EventCapacity` →
`venues.default_capacity` → NaN.

On a fresh SF pull, any EventId in sales but missing from `events.csv`
is auto-appended as a placeholder by
`_append_missing_events_to_classification` in
`arts_core/catalog/loader.py`. Subscription / test / template names
auto-flag `include_in_analytics=False`; everything else gets
`needs_capacity_review=True` for human review.

## Deliberate non-decisions

Things that are explicitly *not* in the current design, with reasoning.

### Two-repo split (nolichucky-arts-core)
The original plan called for cutting `arts_core/` out to its own git
repo and `pip install`-ing it from the MW repo. Not done. The real
test of a shared API is a second real client, and we have exactly
one; designing the final shape from one data point locks in whatever
MW happens to need. Phase 1 as implemented (in-tree package with
enforced boundary) delivers most of the reuse benefit without the
cross-repo friction (version bumps, two git histories, `pip install`
dance).

**Promote to its own repo when client #2 signs and is about to
start.** That's the moment the API shape gets real-world pressure.

### LoB as an event attribute (vs declared thematic set)
Core currently treats `EventLoB` as a column value — "a dimension you
groupby." That's thin. LoB (TCB, AiR, Standard, Bach) is how MW
*thinks* about its programs: each has an identity, a cohort, a
reporting arc, often different hierarchy priors. Treating it as a
first-class entity (`ClientConfig.lobs: list[LineOfBusiness]` with
per-LoB membership rules, reporting labels, and settings) is the right
shape. Not yet implemented — see
[Open follow-ups](#open-follow-ups).

### `pipelines/stages.py` (misnamed)
`stages.py` is a ~1,100-line helper library (sales prep, venue
normalize, state/city clean, ZIP clean, aggregation, patron details,
retention calc, geocoding, plotting) — not stages of a pipeline.
`stage1.py` is the only real orchestrator in `pipelines/`. The right
fix is to split `stages.py` into `patrons/processing.py` (+ bits into
`geo/`) and reserve `pipelines/` for orchestrators
(`stage1.py`, future `stage_forecast.py`, `stage_donor.py`). Deferred
as a structural move beyond this session's naming cleanup.

### Group-specific β slopes in artist adjustment
The artist Bayesian adjustment uses a global prior for all event
classes. Group-specific slopes (e.g., stronger β_lfm for Headliner
than Prestige) are theoretically sound but not worth adding until
15–20 obs per class. Revisit after 3–4 more seasons.

### `src/arts_core/` layout vs top-level `arts_core/`
`arts_core/` sits at the repo root rather than under `src/`. Either
works; `src/`-layout has better import-isolation properties but adds
`pip install -e .` as a hard requirement before scripts can import.
Not worth the churn for a one-client repo.

## Recent naming cleanups (2026-12-24)

Two commits this session:

- `2ffc8f6` — **Catalog CSV renames.** `event_classification.csv` →
  `events.csv`, `instance_overrides.csv` → `overrides.csv`. Role
  prefixes (`event_`, `instance_`) existed to distinguish the tables
  from the retired `EventManifest.xlsx`; with the manifest gone, shorter
  names read better everywhere. Internal constants in
  `arts_core/catalog/loader.py` also updated (`_CLASS` → `_EVENTS_PATH`,
  parallel renames for venues/overrides; local `classes` DataFrame →
  `events_df`) so a reader doesn't have to translate between filename
  and identifier.

- `99b65f6` — **`site_hooks` → `client_hooks`.** `arts_core/site_hooks.py`
  → `client_hooks.py` (`SiteHooks` → `ClientHooks`, plus `NoOp…`),
  and parallel renames to `mw_client_hooks.py`,
  `template_client_hooks.py`, `tests/test_client_hooks.py`. "Site"
  was too easily confused with "venue" (we talk about venues
  constantly in this domain) and there was never a real "site"
  concept separate from "client." If a future client ever has
  multiple operational envelopes under one engagement, add a
  `SiteConfig` nested under `ClientConfig` at that point — not now.

Both passes: 23/23 tests pass, pipeline semantics unchanged.

## Open follow-ups

Ordered by value, roughly:

1. **Fill 26-27 event placeholders** (13 Live rows in `events.csv` need
   EventClass / LoB / Genre / SubGenre / Venue / Capacity / VenueType /
   EventRepeat / FestivalRole / Pricing). Gates the corroboration
   worksheet and most forward forecasting work.
2. **CoPro_MW_Share column** on `events.csv` + revenue-side
   multiply. Needed for the director-facing corroboration worksheet
   to be apples-to-apples with MW-net budget.
3. **Director-facing corroboration worksheet** — his draft budget
   vs model forecast per event, color-coded by Δ%. Follows from #1
   and #2.
4. **Wire `FestivalRole=Side` into hierarchy above Repeat** for 26-27.
   With 25-26 in training the Side bucket is finally thick enough
   (n=10, mean 294 at Standard/MH).
5. **LoB as first-class entity.** Declare `ClientConfig.lobs:
   list[LineOfBusiness]` with per-LoB membership + settings + per-LoB
   hierarchy priors. Deliverables naturally organize at LoB level
   (TCB trajectory, AiR cohort tracker, festival funnel) once this
   exists.
6. **Split `pipelines/stages.py`** into `patrons/processing.py` +
   bits of `geo/`. Reserve `pipelines/` for orchestrators.
7. **Google geocode API key rotation.** The old key is still in git
   history (see earlier commits; grep is safer than quoting it here).
   Rotate at `console.cloud.google.com/apis/credentials`.
8. **Sales-over-time / ticket-price optimization.** The "I have
   ideas" thread — surface pace curves by price tier, elasticity per
   class/subgenre, dynamic pricing signals. SurvivalProbability.ipynb
   (Kaplan-Meier curves by EventClass) is the scaffold.
9. **Group-specific β slopes in artist adjustment** — revisit after
   3–4 more seasons accumulate per class.
10. **Two-repo extraction** — only when client #2 signs.

## How to review this

- Walk the package layout above and spot-check one module per section
  (catalog/loader.py, forecast/models.py, pipelines/stage1.py,
  patrons/analytics.py, donor/classifier.py).
- Read the three ClientConfig consumers: `mw_client_config.py`,
  `MWSalesSumm_run.py`, `clients/template/template_run.py`.
- Diff the two recent commits (`2ffc8f6`, `99b65f6`) against their
  parents — both are pure renames with no behavior change.
- Look at the "deliberate non-decisions" list and push back on
  anything that shouldn't be deferred.
- Ignore `stages.py` for now; it's on the follow-ups list.
