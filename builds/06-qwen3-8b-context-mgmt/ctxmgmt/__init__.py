"""Thread 6 helpers: memory budget, context compaction, analysis, and services.

Everything in this package runs on CPU and is unit-tested in ../tests.
The GPU work itself runs through FoldAgent (verl agent loop) via ../scripts.
"""

__all__ = ["budget", "compaction", "analysis", "passrate"]
