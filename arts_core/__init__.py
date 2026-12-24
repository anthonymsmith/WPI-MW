"""
Nolichucky Arts Core — reusable analytics library for performing arts clients.

Phase 1 of the extraction plan: generic, client-agnostic modules live
here. Each client (currently just MW; more coming) wires their own
ClientConfig, ClientHooks, HierarchyBucket list, taxonomy, and data files
on top, and runs stage-1 + forecast pipelines that read exclusively
from the config.

Next steps (Phase 1 cont'd):
  - arts_core.canonical.schema   (from canonical_schema.py)
  - arts_core.catalog.loader     (from sources/event_catalog.py)
  - arts_core.sources            (from sources/, adapter base + vendor-generic)
  - arts_core.patrons            (from Model_functions.py + patron-scoring in MW_functions)
  - arts_core.forecast           (hierarchy + lifts + artist_adj + comp_split + bucket_ci)
  - arts_core.donor              (from DonorClassifier.py — generic engine + TrancheRule type)
  - arts_core.geo                (region mapping with injectable anchor)
  - arts_core.pipelines          (stage1 + stage_forecast orchestration)
  - arts_core.priors.mw          (MW's calibrated defaults as importable seeds)

Eventually moves to its own repo (pip-installable via git). For now
lives inside the MW client repo as a staging area, with the package
boundary enforced via import paths (nothing MW-specific is allowed
inside arts_core).
"""

__version__ = "0.1.0.dev0"
