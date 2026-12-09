"""
MW_functions — back-compat shim re-exporting from arts_core.pipelines.stages.

Phase 1 step 11 moved this module's contents to arts_core.pipelines.stages.
Existing imports (`import MW_functions as mw`) keep working through the
star-import below. New code should import from arts_core.pipelines.stages
directly.
"""
from arts_core.pipelines.stages import *  # noqa: F401, F403
