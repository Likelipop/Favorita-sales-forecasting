import csv
import io
import math
from datetime import date
from typing import Any, TextIO

import dagster as dg

from orchestrator.defs.resources import MinIOResource
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY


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


def validate_sales_csv(stream: TextIO, object_key: str) -> dict[str, Any]:
    reader = csv.DictReader(stream)
    result: dict[str, Any] = {
        "object_key": object_key,
        "rows": 0,
        "issues": {},
        "examples": [],
    }

    def record(issue: str, row_number: int | None = None, detail: str | None = None) -> None:
        result["issues"][issue] = result["issues"].get(issue, 0) + 1
        if len(result["examples"]) < 10:
            result["examples"].append(
                {
                    "row": row_number,
                    "issue": issue,
                    "detail": detail,
                }
            )

    if reader.fieldnames is None:
        record("missing_header", detail="CSV has no header row")
        record("empty_file", detail="CSV contains no data rows")
        return result

    missing_columns = sorted(REQUIRED_SALES_COLUMNS - set(reader.fieldnames))
    if missing_columns:
        record("missing_columns", detail=", ".join(missing_columns))
        return result

    for row_number, row in enumerate(reader, start=2):
        result["rows"] += 1
        if None in row:
            record("extra_values", row_number, "row has values beyond the header")

        for column in ("store_nbr", "date"):
            value = row.get(column)
            if value is None or not value.strip():
                record(f"null_{column}", row_number)
        row_date = row.get("date", "")
        if row_date:
            try:
                date.fromisoformat(row_date)
            except ValueError:
                record("invalid_date", row_number, row_date)

        family = row.get("family", "")
        if family not in VALID_FAMILIES:
            record("unknown_family", row_number, family)

        sales_value = row.get("sales")
        try:
            sales = float(sales_value) if sales_value is not None else math.nan
        except ValueError:
            sales = math.nan
        if not math.isfinite(sales):
            record("invalid_sales", row_number, str(sales_value))
        elif sales < 0:
            record("negative_sales", row_number, str(sales_value))

    if result["rows"] == 0:
        record("empty_file", detail="CSV contains no data rows")
    return result


@dg.asset_check(
    asset="raw_favorita",
    blocking=True,
    retry_policy=INFRA_RETRY_POLICY,
)
def raw_favorita_contract(
    context: dg.AssetCheckExecutionContext,
    raw_favorita: dict[str, Any],
    minio: MinIOResource,
) -> dg.AssetCheckResult:
    sales_keys = raw_favorita.get("sales_keys", [])
    if not sales_keys:
        return dg.AssetCheckResult(
            passed=False,
            description="No sales objects were uploaded to the Bronze bucket.",
            metadata={"sales_files": 0, "rows": 0},
        )

    client = minio.get_client()
    results = []
    for key in sales_keys:
        response = client.get_object(Bucket=raw_favorita["bucket"], Key=key)
        body = response["Body"]
        try:
            with io.TextIOWrapper(body, encoding="utf-8", newline="") as stream:
                result = validate_sales_csv(stream, key)
        except (UnicodeDecodeError, csv.Error) as error:
            result = {
                "object_key": key,
                "rows": 0,
                "issues": {"invalid_csv": 1},
                "examples": [{"issue": "invalid_csv", "detail": str(error)}],
            }
        results.append(result)

    issue_counts: dict[str, int] = {}
    examples = []
    total_rows = 0
    for result in results:
        total_rows += result["rows"]
        for issue, count in result["issues"].items():
            issue_counts[issue] = issue_counts.get(issue, 0) + count
        for example in result["examples"]:
            if len(examples) == 10:
                break
            examples.append({"object_key": result["object_key"], **example})

    passed = total_rows > 0 and not issue_counts
    context.log.info(
        "Validated %s Bronze sales CSVs containing %s rows; issues=%s",
        len(results),
        total_rows,
        issue_counts,
    )
    return dg.AssetCheckResult(
        passed=passed,
        description=(
            "Raw sales data satisfies the contract."
            if passed
            else "Raw sales data violates the contract; downstream assets are blocked."
        ),
        metadata={
            "sales_files": len(results),
            "rows": total_rows,
            "issue_counts": issue_counts,
            "examples": examples,
        },
    )
