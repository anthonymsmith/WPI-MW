"""
arts_core.geo — generic geo-coding + distance helpers.

Current submodules:
  distance   — haversine_miles + compass_bearing utilities

Future (when the client-side region-assignment framework needs a
general home): a ``regions.py`` that lets clients plug in their own
anchor coord + region-label function and get a ZIP → region mapping
back. For MW that framework currently lives inline in
generate_regions.py (Worcester anchor + hardcoded MA sub-regions).
"""

from .distance import compass_bearing, haversine_miles

__all__ = ["haversine_miles", "compass_bearing"]
