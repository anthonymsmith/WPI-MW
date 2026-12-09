"""
Calibrated priors for seeding new client configurations.

Each submodule here (mw.py, etc.) exposes a set of *importable constants*
derived from a specific client's historical data. New clients can seed
their own ClientConfig by importing these — `from arts_core.priors.mw
import SEASON_WEIGHTS` — and then overriding where their programming or
audience differs.

Priors are **data, not defaults**: nothing in arts_core reads them
automatically. The import is explicit per client, so each client sees
exactly which calibrations it inherited. When a client runs enough
seasons to calibrate their own priors, they stop importing from
priors.mw and start exporting priors.<themselves>.

Design: these modules only hold constants and docstrings. No logic,
no side effects. Safe to import under any circumstance.
"""
