"""
runtrace_builder.py
-------------------
Compatibility facade for the RunTrace builder.

The original monolithic implementation has been split into focused modules:
- runtrace_config.py
- runtrace_artifact_helpers.py
- runtrace_metrics.py
- runtrace_validation.py
- runtrace_builder_core.py

Public API remains unchanged:
RunConfig and RunTraceBuilder are re-exported from this module.
"""

from runtrace.runtrace_builder_core import RunTraceBuilder
from runtrace.runtrace_config import RunConfig

__all__ = ["RunConfig", "RunTraceBuilder"]
