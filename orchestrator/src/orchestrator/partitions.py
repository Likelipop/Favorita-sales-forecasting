"""Shared Dagster partition definitions.

``favorita_window`` is a single dynamic partition definition shared by every
window-partitioned asset in the medallion layers (``bronze_sales``,
``bronze_oil``, and their mirrored ``silver_*`` / ``gold_*``). Partition keys
are window labels of the form ``YYYY-MM-DD_YYYY-MM-DD`` (or ``reference`` /
``baseline`` for non-windowed arrivals).

Sharing one definition is required: downstream gold assets fan-in from
multiple upstream tables of the *same* window, and Dagster only allows
materializing assets with identical partitions definitions together. A
partition that has no pending entries for a given table simply
materializes empty — that is expected, not an error.
"""

import dagster as dg

WINDOW_PARTITIONS = dg.DynamicPartitionsDefinition(name="favorita_window")
