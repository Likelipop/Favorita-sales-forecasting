"""Blocking contract checks — one per ``bronze_*`` asset.

Checks validate the *local landing files* recorded in the manifest (cheap,
no S3 round-trip) for the table/window the asset just processed. A blocking
failure stops downstream silver/gold assets before bad data pollutes the
lakehouse; the Tier-3 self-healing playbook can then quarantine the batch.
"""

import csv
import io
import math
from datetime import date
from pathlib import Path
from typing import Any, Callable, TextIO

import dagster as dg

from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.landing_zone import (
    INCOMING_ROOT,
    entries_for_table,
)

REQUIRED_SALES_COLUMNS = {
    "id",
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion",
}
VALID_FAMILIES = frozenset(
    {
        "AUTOMOTIVE",
        "BABY CARE",
        "BEAUTY",
        "BEVERAGES",
        "BOOKS",
        "BREAD/BAKERY",
        "CELEBRATION",
        "CLEANING",
        "DAIRY",
        "DELI",
        "EGGS",
        "FROZEN FOODS",
        "GROCERY I",
        "GROCERY II",
        "HARDWARE",
        "HOME AND KITCHEN I",
        "HOME AND KITCHEN II",
        "HOME APPLIANCES",
        "HOME CARE",
        "LADIESWEAR",
        "LAWN AND GARDEN",
        "LINGERIE",
        "LIQUOR,WINE,BEER",
        "MAGAZINES",
        "MEATS",
        "PERSONAL CARE",
        "PET SUPPLIES",
        "PLAYERS AND ELECTRONICS",
        "POULTRY",
        "PREPARED FOODS",
        "PRODUCE",
        "SCHOOL AND OFFICE SUPPLIES",
        "SEAFOOD",
    }
)


def _new_result(object_name: str) -> dict[str, Any]:
    return {
        "object_key": object_name,
        "rows": 0,
        "issues": {},
        "examples": [],
    }


def _record(result: dict[str, Any], issue: str, row_number: int | None = None, detail: str | None = None) -> None:
    result["issues"][issue] = result["issues"].get(issue, 0) + 1
    if len(result["examples"]) < 10:
        result["examples"].append({"row": row_number, "issue": issue, "detail": detail})


def _check_date(value: str, column: str, row_number: int, result: dict[str, Any]) -> None:
    if not value or not value.strip():
        _record(result, f"null_{column}", row_number)
        return
    try:
        date.fromisoformat(value)
    except ValueError:
        _record(result, "invalid_date", row_number, value)


def _check_numeric(
    value: str | None,
    column: str,
    row_number: int,
    result: dict[str, Any],
    *,
    allow_empty: bool = False,
    minimum: float | None = None,
) -> None:
    if value is None or not value.strip():
        if not allow_empty:
            _record(result, f"null_{column}", row_number)
        return
    try:
        number = float(value)
    except ValueError:
        _record(result, f"invalid_{column}", row_number, value)
        return
    if not math.isfinite(number):
        _record(result, f"invalid_{column}", row_number, value)
    elif minimum is not None and number < minimum:
        _record(result, f"negative_{column}" if minimum == 0 else f"below_min_{column}", row_number, value)


def validate_sales_csv(stream: TextIO, object_name: str) -> dict[str, Any]:
    reader = csv.DictReader(stream)
    result = _new_result(object_name)

    if reader.fieldnames is None:
        _record(result, "missing_header", detail="CSV has no header row")
        _record(result, "empty_file", detail="CSV contains no data rows")
        return result

    missing_columns = sorted(REQUIRED_SALES_COLUMNS - set(reader.fieldnames))
    if missing_columns:
        _record(result, "missing_columns", detail=", ".join(missing_columns))
        return result

    for row_number, row in enumerate(reader, start=2):
        result["rows"] += 1
        if None in row:
            _record(result, "extra_values", row_number, "row has values beyond the header")

        for column in ("store_nbr", "date"):
            value = row.get(column)
            if value is None or not value.strip():
                _record(result, f"null_{column}", row_number)
        row_date = row.get("date", "")
        if row_date:
            try:
                date.fromisoformat(row_date)
            except ValueError:
                _record(result, "invalid_date", row_number, row_date)

        family = row.get("family", "")
        if family not in VALID_FAMILIES:
            _record(result, "unknown_family", row_number, family)

        _check_numeric(row.get("sales"), "sales", row_number, result, minimum=0)

    if result["rows"] == 0:
        _record(result, "empty_file", detail="CSV contains no data rows")
    return result


def validate_oil_csv(stream: TextIO, object_name: str) -> dict[str, Any]:
    """Oil contract: ``dcoilwtico`` may be empty (known gap pattern) but must
    be numeric when present."""
    reader = csv.DictReader(stream)
    result = _new_result(object_name)
    required = {"date", "dcoilwtico"}

    if reader.fieldnames is None:
        _record(result, "missing_header")
        _record(result, "empty_file")
        return result
    missing_columns = sorted(required - set(reader.fieldnames))
    if missing_columns:
        _record(result, "missing_columns", detail=", ".join(missing_columns))
        return result

    for row_number, row in enumerate(reader, start=2):
        result["rows"] += 1
        _check_date(row.get("date", ""), "date", row_number, result)
        _check_numeric(
            row.get("dcoilwtico"), "dcoilwtico", row_number, result, allow_empty=True
        )
    if result["rows"] == 0:
        _record(result, "empty_file")
    return result


def validate_stores_csv(stream: TextIO, object_name: str) -> dict[str, Any]:
    reader = csv.DictReader(stream)
    result = _new_result(object_name)
    required = {"store_nbr", "city", "state", "type", "cluster"}

    if reader.fieldnames is None:
        _record(result, "missing_header")
        _record(result, "empty_file")
        return result
    missing_columns = sorted(required - set(reader.fieldnames))
    if missing_columns:
        _record(result, "missing_columns", detail=", ".join(missing_columns))
        return result

    seen: set[str] = set()
    for row_number, row in enumerate(reader, start=2):
        result["rows"] += 1
        store_nbr = (row.get("store_nbr") or "").strip()
        if not store_nbr:
            _record(result, "null_store_nbr", row_number)
        elif not store_nbr.isdigit():
            _record(result, "invalid_store_nbr", row_number, store_nbr)
        elif store_nbr in seen:
            _record(result, "duplicate_store_nbr", row_number, store_nbr)
        else:
            seen.add(store_nbr)
        for column in ("city", "state", "type", "cluster"):
            if not (row.get(column) or "").strip():
                _record(result, f"null_{column}", row_number)
    if result["rows"] == 0:
        _record(result, "empty_file")
    return result


def validate_transactions_csv(stream: TextIO, object_name: str) -> dict[str, Any]:
    reader = csv.DictReader(stream)
    result = _new_result(object_name)
    required = {"date", "store_nbr", "transactions"}

    if reader.fieldnames is None:
        _record(result, "missing_header")
        _record(result, "empty_file")
        return result
    missing_columns = sorted(required - set(reader.fieldnames))
    if missing_columns:
        _record(result, "missing_columns", detail=", ".join(missing_columns))
        return result

    for row_number, row in enumerate(reader, start=2):
        result["rows"] += 1
        _check_date(row.get("date", ""), "date", row_number, result)
        store_nbr = (row.get("store_nbr") or "").strip()
        if not store_nbr:
            _record(result, "null_store_nbr", row_number)
        _check_numeric(
            row.get("transactions"), "transactions", row_number, result, minimum=0
        )
    if result["rows"] == 0:
        _record(result, "empty_file")
    return result


def validate_holidays_csv(stream: TextIO, object_name: str) -> dict[str, Any]:
    reader = csv.DictReader(stream)
    result = _new_result(object_name)
    required = {"date", "type", "locale", "locale_name", "description", "transferred"}

    if reader.fieldnames is None:
        _record(result, "missing_header")
        _record(result, "empty_file")
        return result
    missing_columns = sorted(required - set(reader.fieldnames))
    if missing_columns:
        _record(result, "missing_columns", detail=", ".join(missing_columns))
        return result

    for row_number, row in enumerate(reader, start=2):
        result["rows"] += 1
        _check_date(row.get("date", ""), "date", row_number, result)
        for column in ("type", "locale", "locale_name", "description", "transferred"):
            if not (row.get(column) or "").strip():
                _record(result, f"null_{column}", row_number)
    if result["rows"] == 0:
        _record(result, "empty_file")
    return result


Validator = Callable[[TextIO, str], dict[str, Any]]


def _partition_key(context: dg.AssetCheckExecutionContext) -> str | None:
    try:
        return context.partition_key  # type: ignore[attr-defined]
    except Exception:
        return None


def _run_contract_check(
    context: dg.AssetCheckExecutionContext,
    table: str,
    validator: Validator,
) -> dg.AssetCheckResult:
    window_key = _partition_key(context)
    entries = entries_for_table(table, window_key=window_key, incoming_dir=INCOMING_ROOT)
    if not entries:
        return dg.AssetCheckResult(
            passed=False,
            description=f"No manifest entries found for table '{table}' "
            f"(window={window_key or 'all'}).",
            metadata={"files": 0, "rows": 0},
        )

    results = []
    for entry in entries:
        local = INCOMING_ROOT / entry["dest"]
        object_name = entry["dest"]
        if not local.is_file():
            results.append(
                {
                    "object_key": object_name,
                    "rows": 0,
                    "issues": {"missing_file": 1},
                    "examples": [{"issue": "missing_file", "detail": str(local)}],
                }
            )
            continue
        try:
            with local.open(encoding="utf-8", newline="") as stream:
                results.append(validator(stream, object_name))
        except (UnicodeDecodeError, csv.Error) as error:
            results.append(
                {
                    "object_key": object_name,
                    "rows": 0,
                    "issues": {"invalid_csv": 1},
                    "examples": [{"issue": "invalid_csv", "detail": str(error)}],
                }
            )

    issue_counts: dict[str, int] = {}
    examples = []
    total_rows = 0
    for result in results:
        total_rows += result["rows"]
        for issue, count in result["issues"].items():
            issue_counts[issue] = issue_counts.get(issue, 0) + count
        for example in result["examples"]:
            if len(examples) < 10:
                examples.append({"object_key": result["object_key"], **example})

    passed = total_rows > 0 and not issue_counts
    context.log.info(
        "Contract check table=%s window=%s files=%s rows=%s issues=%s",
        table,
        window_key or "all",
        len(results),
        total_rows,
        issue_counts,
    )
    return dg.AssetCheckResult(
        passed=passed,
        description=(
            f"{table} data satisfies the contract."
            if passed
            else f"{table} data violates the contract; downstream assets are blocked."
        ),
        metadata={
            "table": table,
            "window_key": window_key or "all",
            "files": len(results),
            "rows": total_rows,
            "issue_counts": issue_counts,
            "examples": examples,
        },
    )


def _contract_check_def(asset_name: str, table: str, validator: Validator):
    @dg.asset_check(
        asset=asset_name,
        blocking=True,
        retry_policy=INFRA_RETRY_POLICY,
    )
    def _check(
        context: dg.AssetCheckExecutionContext,
    ) -> dg.AssetCheckResult:
        return _run_contract_check(context, table, validator)

    _check.__name__ = f"{asset_name}_contract"
    return _check


bronze_sales_contract = _contract_check_def("bronze_sales", "sales", validate_sales_csv)
bronze_oil_contract = _contract_check_def("bronze_oil", "oil", validate_oil_csv)
bronze_stores_contract = _contract_check_def("bronze_stores", "stores", validate_stores_csv)
bronze_transactions_contract = _contract_check_def(
    "bronze_transactions", "transactions", validate_transactions_csv
)
bronze_holidays_events_contract = _contract_check_def(
    "bronze_holidays_events", "holidays_events", validate_holidays_csv
)
