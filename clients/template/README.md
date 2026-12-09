# Client Template — Nolichucky Arts Analytics

Starting scaffold for a new performing-arts client. Copy this directory,
rename files, fill in client values, and you have a working stage-1
pipeline + forecast setup in roughly an hour.

## Onboarding checklist

### 1. Clone the scaffold

```sh
cp -r clients/template ../nolichucky-<client-slug>
cd ../nolichucky-<client-slug>
git init && git add -A && git commit -m "Initial import from clients/template"
```

### 2. Rename `template_*` files to `<client>_*`

```sh
# e.g. for Worcester Chamber Music Society:
mv template_client_config.py wcms_client_config.py
mv template_site_hooks.py    wcms_site_hooks.py
mv template_hierarchy.py     wcms_hierarchy.py
mv template_run.py           wcms_run.py
```

Update each file's internal imports and class names to match the new paths.

### 3. Fill in `*_client_config.py`

Walk through each field — most of them are explained inline in the template.
The essentials:

- `client_name` — human-readable name used in logs
- `working_dir` — absolute path to this client's repo
- `source` — usually `"salesforce_pm"` for Patron Manager clients
- `sales_file` — the ticket-export filename (same convention as MW)
- `season_weights` — can start with `priors.mw.SEASON_WEIGHTS` and adjust
  after enough seasons accumulate
- `patron_score_venues`, `patron_score_classes`, `patron_score_genres` —
  the per-client taxonomy values that show up as per-patron count columns
  in DataMerge
- `roster_files` — paths to client-specific patron roster files (empty
  dict if no chorus/board/etc.)
- `excluded_discount_patterns` — client's specific discount code names
  to exclude from full-price rate
- `regions_file` — usually `regions_computed.csv`
- `hooks` — instance of your `<client>SiteHooks`
- `hierarchy` — list of `HierarchyBucket` from your `<client>_hierarchy.py`

### 4. Implement `*_site_hooks.py`

The scaffold inherits `NoOpSiteHooks` and leaves both hooks as pass-through.
Override only what applies:

- `normalize_sales(df, config, logger)` — if the vendor export carries venue
  name variants that the catalog's canonical `venues.csv` doesn't match
  (e.g. "Mechanics Hall Worcester" → "Mechanics Hall").
- `pre_patron_flags(df, config, logger)` — if the client has roster-based
  patron flags (chorus membership, board, dues codes).

If neither applies, delete the file and use `hooks=NoOpSiteHooks()` in the
config.

### 5. Define `*_hierarchy.py`

The template imports `priors.mw.DEFAULT_HIERARCHY_SHAPE` and converts it to
`HierarchyBucket` instances. For most classical/choral presenters this is
the right starting shape. Adjust bucket keys if the client's taxonomy
differs materially (e.g. no `EventLoB` variation, no `EventRepeat` series).

### 6. Drop in data

Populate `data/`:

- `venues.csv` — one row per venue. Can be hand-written or lifted from a
  sibling client that books the same venues (Nolichucky-shared venue
  reference).
- `event_classification.csv` — can start empty with just the headers. The
  pipeline's auto-placeholder mechanism will add rows on the first run.
- `instance_overrides.csv` — usually starts empty.
- `regions_computed.csv` — copy from a sibling client in the same metro,
  or re-generate from a client-specific `generate_regions` script.

Drop the vendor export at the configured `sales_file` path (e.g.
`SalesforceLatest.csv`).

### 7. Run stage 1

```sh
python <client>_run.py
```

Expect warnings on first run:

- A dozen or more auto-added events in `event_classification.csv` with
  `include_in_analytics=True`, `needs_capacity_review=True`, `notes="Auto-added
  placeholder — please classify"`. Review and fill in the classification.
- Schema validation warnings for sidecar columns that aren't in the canonical
  schema. These are normal (see `arts_core/sources/__init__.py:validate_canonical`).

Iterate a couple of times, then the pipeline runs clean.

### 8. Forecast (optional first season)

The forecast scripts (currently under MW's root — `forecast_2526_*.py` etc.)
will be lifted into a `forecast/` subdirectory of the client template in a
future Nolichucky-core cleanup. For now, copy the ones you need from the MW
repo and adjust the `FORECAST_SEASON` and `WEIGHTS` imports in
`forecast_config.py`.

## What's in each template file

| File | Purpose |
|---|---|
| `template_client_config.py` | `ClientConfig` instance — every field with sensible defaults + inline comment |
| `template_site_hooks.py` | `SiteHooks` implementation inheriting `NoOpSiteHooks` |
| `template_hierarchy.py` | `list[HierarchyBucket]` cloned from `priors.mw.DEFAULT_HIERARCHY_SHAPE` |
| `template_run.py` | Thin stage-1 runner — argparse + logger + `run_stage1` call |
| `forecast_config.py` | Season weights, forecast target season, eval windows |
| `data/venues.csv` | Empty with headers |
| `data/event_classification.csv` | Empty with headers |
| `data/instance_overrides.csv` | Empty with headers |

## Going further

- **Donor classification**: copy `DonorClassifier.py` from the MW repo as a
  starting point. Tranche weights at the top of the file should be reviewed
  and tuned once the client has donation history.
- **Deliverables** (slides, briefs, memos): these are client-shaped by design.
  Keep them in the client repo, not arts_core.
