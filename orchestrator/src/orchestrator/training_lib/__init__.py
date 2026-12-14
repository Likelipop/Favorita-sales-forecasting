"""Training-side libraries: dataset assembly, metrics, model zoo.

Pure functions — no Dagster imports — so they are unit-testable. Dagster
assets in ``defs/training/`` are thin wrappers (same pattern as
``compute/``).
"""
