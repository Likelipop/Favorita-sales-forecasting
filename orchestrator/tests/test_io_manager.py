from unittest.mock import Mock

import polars as pl
from dagster import (
    AssetKey,
    StaticPartitionsDefinition,
    build_input_context,
    build_output_context,
)

import orchestrator.defs.resources as resources_module
from orchestrator.defs.resources import BronzeSilverIOManager


def test_load_input_reads_the_matching_bronze_window(monkeypatch):
    window_key = "2017-01-01_2017-01-07"
    partitions = StaticPartitionsDefinition([window_key])
    upstream_output = build_output_context(
        asset_key=AssetKey("bronze_sales"),
        partition_key=window_key,
        asset_partitions_def=partitions,
    )
    context = build_input_context(
        asset_key=AssetKey("bronze_sales"),
        upstream_output=upstream_output,
        partition_key=window_key,
        asset_partitions_def=partitions,
    )
    source_paths = []
    expected_frame = pl.DataFrame({"id": [1]})
    monkeypatch.setattr(
        pl,
        "scan_csv",
        lambda source: source_paths.append(source) or expected_frame.lazy(),
    )

    frame = BronzeSilverIOManager().load_input(context)

    assert source_paths == [
        "s3://bronze/sales/window=2017-01-01_2017-01-07/**/*.csv"
    ]
    assert frame.equals(expected_frame)


def test_load_input_reads_all_files_for_unpartitioned_bronze(monkeypatch):
    upstream_output = build_output_context(
        asset_key=AssetKey("bronze_stores")
    )
    context = build_input_context(
        asset_key=AssetKey("bronze_stores"),
        upstream_output=upstream_output,
    )
    source_paths = []
    expected_frame = pl.DataFrame({"store_nbr": [1]})
    monkeypatch.setattr(
        pl,
        "scan_csv",
        lambda source: source_paths.append(source) or expected_frame.lazy(),
    )

    frame = BronzeSilverIOManager().load_input(context)

    assert source_paths == ["s3://bronze/reference/stores/**/*.csv"]
    assert frame.equals(expected_frame)


def test_load_input_reads_silver_parquet(monkeypatch):
    upstream_output = build_output_context(
        asset_key=AssetKey("silver_sales")
    )
    context = build_input_context(
        asset_key=AssetKey("silver_sales"),
        upstream_output=upstream_output,
    )
    source_paths = []
    expected_frame = pl.DataFrame({"sales": [1.0]})
    monkeypatch.setattr(
        pl,
        "scan_parquet",
        lambda source: source_paths.append(source) or expected_frame.lazy(),
    )

    frame = BronzeSilverIOManager().load_input(context)

    assert source_paths == ["s3://silver/sales/**/*.parquet"]
    assert frame.equals(expected_frame)


def test_handle_output_writes_silver_date_partitions_and_flat_store(
    monkeypatch,
):
    written_files = []
    delete_prefix = Mock()
    monkeypatch.setattr(resources_module, "s3_client", lambda: object())
    monkeypatch.setattr(
        resources_module,
        "delete_s3_prefix",
        delete_prefix,
    )
    monkeypatch.setattr(
        pl.DataFrame,
        "write_parquet",
        lambda frame, path: written_files.append((frame.columns, path)),
    )

    manager = BronzeSilverIOManager(silver_root="s3://custom-silver")
    manager.handle_output(
        build_output_context(asset_key=AssetKey("silver_sales")),
        pl.DataFrame(
            {
                "dt": ["2017-01-01", "2017-01-02"],
                "sales": [1.0, 2.0],
            }
        ),
    )
    manager.handle_output(
        build_output_context(asset_key=AssetKey("silver_stores")),
        pl.DataFrame({"store_nbr": [1]}),
    )

    assert [call.args[0] for call in delete_prefix.call_args_list] == [
        "s3://custom-silver/sales/dt=2017-01-01",
        "s3://custom-silver/sales/dt=2017-01-02",
        "s3://custom-silver/stores",
    ]
    assert written_files == [
        (["sales"], "s3://custom-silver/sales/dt=2017-01-01/part-0.parquet"),
        (["sales"], "s3://custom-silver/sales/dt=2017-01-02/part-0.parquet"),
        (["store_nbr"], "s3://custom-silver/stores/part-0.parquet"),
    ]
