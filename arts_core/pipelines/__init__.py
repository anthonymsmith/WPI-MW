"""
arts_core.pipelines — stage-level orchestration and per-stage helpers.

Submodules:
  stage1   — run_stage1(config, ...) orchestrator for sales → DataMerge/Patrons
  stages   — individual stage functions (sales_initial_prep, event_counts,
             combine_sales_and_events, final_processing_and_output,
             load_anonymized_dataset, get_patron_details, retention, etc.)
             Extracted from the MW client's MW_functions.py in Phase 1
             step 11.

Note: a few functions still carry client-shaped behavior
(_load_city_corrections reads a client file; state_and_city_processing
applies MW's MA-focused city normalizations). These are flagged inline;
they'll either move to ClientHooks, take a path from ClientConfig, or
accept the city-corrections dict as an argument in a follow-up.
"""
