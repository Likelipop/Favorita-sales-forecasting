"""Feast entities for Corporación Favorita store-family forecasting.

- ``store_family``: composite key ``"<store_nbr>_<family>"`` produced by
  ``gold_sales_features`` — one entity per forecastable series.
- ``store``: raw ``store_nbr`` for store-level profiles.
- ``forecast_date``: the target date itself, used by date-grain feature views
  (calendar features are known-in-advance and keyed purely by date).
"""

from feast import Entity, ValueType

store_family = Entity(
    name="store_family",
    join_keys=["store_family_id"],
    value_type=ValueType.STRING,
    description="Composite entity '<store_nbr>_<family>' for sales features",
)

store = Entity(
    name="store",
    join_keys=["store_nbr"],
    value_type=ValueType.INT64,
    description="Retail store identifier",
)

forecast_date = Entity(
    name="forecast_date",
    join_keys=["date"],
    value_type=ValueType.UNIX_TIMESTAMP,
    description="Target forecast date for date-grain feature views",
)
