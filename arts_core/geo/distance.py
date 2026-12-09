"""
arts_core.geo.distance — great-circle distance + compass bearing.

Generic geometry helpers extracted from the MW client's generate_regions.py
in Phase 1 step 12. Pure math, no dependencies outside the standard library.
Used by client-side region-assignment scripts where "distance from an anchor"
and "which compass sector" drive sub-region labels.

Each client supplies its own anchor (lat, lon) and interprets the output.
MW's anchor is Worcester (42.2626, -71.8023); another client would use
their city/venue coordinates.
"""

import math


def haversine_miles(lat1, lon1, lat2, lon2):
    """Great-circle distance in miles between two (lat, lon) points.

    Uses the standard haversine formula with Earth radius 3958.8 mi.
    Precision is sufficient for ZIP-level regionalization (sub-mile).
    """
    R = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def compass_bearing(lat1, lon1, lat2, lon2):
    """Compass bearing from point 1 to point 2 in degrees.

    Returns 0=N, 90=E, 180=S, 270=W. The result is the initial bearing
    along the great-circle path (not constant rhumb-line bearing).
    """
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360
