"""Ticketing-system adapters that produce canonical-schema DataFrames.

Add a new source by creating sources/<vendor>.py with a public `load(path,
yearsOfData, logger) -> pd.DataFrame`. Register it in `_ADAPTERS` below and
it becomes available via `MWSalesSumm_run.py --source <vendor>`.

See canonical_schema.py for the DataFrame contract adapters must satisfy.
"""

from . import salesforce_mw

_ADAPTERS = {
    'salesforce_mw': salesforce_mw.load,
}


def load(source, path, yearsOfData, logger):
    """Dispatch to the named adapter and return its canonical frame."""
    if source not in _ADAPTERS:
        raise ValueError(
            f"Unknown source {source!r}. Available: {sorted(_ADAPTERS)}"
        )
    return _ADAPTERS[source](path, yearsOfData, logger)


def available_sources():
    """List of registered adapter names."""
    return sorted(_ADAPTERS)
