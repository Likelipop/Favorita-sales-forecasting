"""Generate labeled future Favorita batches with controlled drift regimes."""

from __future__ import annotations

import argparse
import calendar
import csv
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
Regime = Literal["normal", "covariate_shift", "concept_drift", "bad_contract"]
REGIMES: tuple[Regime, ...] = (
    "normal",
    "covariate_shift",
    "concept_drift",
    "bad_contract",
)
SALES_FIELDS = ["id", "date", "store_nbr", "family", "sales", "onpromotion"]
OIL_FIELDS = ["date", "dcoilwtico"]
TARGET_SHIFT_FAMILIES = {"BEVERAGES", "GROCERY I"}


@dataclass(frozen=True)
class EmpiricalProfile:
    history_start: date
    history_end: date
    store_families: tuple[tuple[str, str], ...]
    means: dict[tuple[str, str], float]
    dispersions: dict[tuple[str, str], float]
    weekday_multipliers: dict[int, float]
    payday_multiplier: float
    promotion_uplifts: dict[str, float]
    promotions_by_family_weekday: dict[tuple[str, int], list[int]]
    promotions_by_family: dict[str, list[int]]
    store_metadata: dict[str, tuple[str, int]]
    oil_anchor: float
    oil_volatility: float
    max_id: int


def _parse_date(value: str, path: Path, row_number: int) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{path}:{row_number}: invalid date {value!r}") from error


def _read_number(value: str, name: str, path: Path, row_number: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}:{row_number}: invalid {name} value {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{path}:{row_number}: {name} must be finite")
    return result


def _is_payday(value: date) -> bool:
    return value.day in (15, calendar.monthrange(value.year, value.month)[1])


def _read_store_metadata(path: Path) -> dict[str, tuple[str, int]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"store_nbr", "city", "cluster"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain store_nbr, city, and cluster columns")
        metadata: dict[str, tuple[str, int]] = {}
        for row_number, row in enumerate(reader, start=2):
            try:
                metadata[row["store_nbr"]] = (row["city"], int(row["cluster"]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{row_number}: invalid store metadata") from error
    return metadata


def fit_empirical_profile(
    train_path: Path | str,
    oil_path: Path | str,
    stores_path: Path | str,
    history_days: int = 90,
) -> EmpiricalProfile:
    """Fit store/family, calendar, promotion, and oil behavior from recent history."""
    train_path = Path(train_path)
    oil_path = Path(oil_path)
    stores_path = Path(stores_path)
    if history_days < 1:
        raise ValueError("history_days must be at least 1")

    max_date: date | None = None
    max_id = -1
    with train_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(SALES_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{train_path} must contain {', '.join(SALES_FIELDS)} columns")
        for row_number, row in enumerate(reader, start=2):
            row_date = _parse_date(row["date"], train_path, row_number)
            max_date = row_date if max_date is None else max(max_date, row_date)
            try:
                max_id = max(max_id, int(row["id"]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{train_path}:{row_number}: invalid id {row['id']!r}") from error

    if max_date is None:
        raise ValueError(f"{train_path} contains no training rows")
    history_start = max_date - timedelta(days=history_days - 1)
    sums: defaultdict[tuple[str, str], float] = defaultdict(float)
    sum_squares: defaultdict[tuple[str, str], float] = defaultdict(float)
    counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    weekday_sums: defaultdict[int, float] = defaultdict(float)
    weekday_counts: defaultdict[int, int] = defaultdict(int)
    payday_sales = 0.0
    payday_count = 0
    regular_sales = 0.0
    regular_count = 0
    promotion_sales: defaultdict[str, float] = defaultdict(float)
    promotion_counts: defaultdict[str, int] = defaultdict(int)
    regular_family_sales: defaultdict[str, float] = defaultdict(float)
    regular_family_counts: defaultdict[str, int] = defaultdict(int)
    promotions_by_family_weekday: defaultdict[tuple[str, int], list[int]] = defaultdict(list)
    promotions_by_family: defaultdict[str, list[int]] = defaultdict(list)
    overall_sales = 0.0
    overall_count = 0

    with train_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        for row_number, row in enumerate(reader, start=2):
            row_date = _parse_date(row["date"], train_path, row_number)
            if not history_start <= row_date <= max_date:
                continue
            sales = _read_number(row["sales"], "sales", train_path, row_number)
            promotion = _read_number(
                row["onpromotion"], "onpromotion", train_path, row_number
            )
            pair = (row["store_nbr"], row["family"])
            sums[pair] += sales
            sum_squares[pair] += sales * sales
            counts[pair] += 1
            weekday_sums[row_date.weekday()] += sales
            weekday_counts[row_date.weekday()] += 1
            overall_sales += sales
            overall_count += 1
            if _is_payday(row_date):
                payday_sales += sales
                payday_count += 1
            else:
                regular_sales += sales
                regular_count += 1
            if promotion > 0:
                promotion_sales[row["family"]] += sales
                promotion_counts[row["family"]] += 1
            else:
                regular_family_sales[row["family"]] += sales
                regular_family_counts[row["family"]] += 1
            promotion_count = int(promotion)
            promotions_by_family_weekday[(row["family"], row_date.weekday())].append(
                promotion_count
            )
            promotions_by_family[row["family"]].append(promotion_count)

    if not overall_count:
        raise ValueError(
            f"{train_path} contains no rows in the final {history_days}-day history window"
        )

    means = {pair: sums[pair] / counts[pair] for pair in counts}
    dispersions = {}
    for pair, mean in means.items():
        variance = max(sum_squares[pair] / counts[pair] - mean * mean, 0.0)
        dispersions[pair] = max(math.sqrt(variance), math.sqrt(max(mean, 0.0)), 1.0)

    overall_mean = overall_sales / overall_count
    weekday_multipliers = {
        weekday: (weekday_sums[weekday] / weekday_counts[weekday]) / overall_mean
        if weekday_counts[weekday] and overall_mean > 0
        else 1.0
        for weekday in range(7)
    }
    payday_mean = payday_sales / payday_count if payday_count else 0.0
    regular_mean = regular_sales / regular_count if regular_count else 0.0
    payday_multiplier = payday_mean / regular_mean if regular_mean > 0 else 1.0

    all_promo_sales = sum(promotion_sales.values())
    all_promo_count = sum(promotion_counts.values())
    all_regular_sales = sum(regular_family_sales.values())
    all_regular_count = sum(regular_family_counts.values())
    global_uplift = (
        max(
            0.0,
            all_promo_sales
            / all_promo_count
            / (all_regular_sales / all_regular_count)
            - 1,
        )
        if all_promo_count and all_regular_count and all_regular_sales > 0
        else 0.0
    )
    promotion_uplifts = {}
    for family in set(promotion_counts) | set(regular_family_counts):
        if (
            promotion_counts[family]
            and regular_family_counts[family]
            and regular_family_sales[family] > 0
        ):
            uplift = (
                promotion_sales[family]
                / promotion_counts[family]
                / (regular_family_sales[family] / regular_family_counts[family])
                - 1
            )
            promotion_uplifts[family] = max(0.0, uplift)
        else:
            promotion_uplifts[family] = global_uplift

    store_metadata = _read_store_metadata(stores_path)
    missing_stores = sorted({store for store, _ in means} - store_metadata.keys())
    if missing_stores:
        raise ValueError(
            f"{stores_path} is missing stores present in training: {missing_stores}"
        )

    oil_points: list[tuple[date, float]] = []
    with oil_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not {"date", "dcoilwtico"}.issubset(reader.fieldnames):
            raise ValueError(f"{oil_path} must contain date and dcoilwtico columns")
        previous_oil_date: date | None = None
        for row_number, row in enumerate(reader, start=2):
            if not row["dcoilwtico"].strip():
                continue
            oil_date = _parse_date(row["date"], oil_path, row_number)
            if previous_oil_date is not None and oil_date < previous_oil_date:
                raise ValueError(f"{oil_path}:{row_number}: dates are not chronological")
            previous_oil_date = oil_date
            oil_value = _read_number(row["dcoilwtico"], "dcoilwtico", oil_path, row_number)
            oil_points.append((oil_date, oil_value))

    eligible_oil = [point for point in oil_points if point[0] <= max_date]
    if not eligible_oil:
        raise ValueError(f"{oil_path} contains no non-null oil price on or before {max_date}")
    oil_anchor = eligible_oil[-1][1]
    recent_oil = [
        value for oil_date, value in eligible_oil if history_start <= oil_date <= max_date
    ]
    oil_changes = [right - left for left, right in zip(recent_oil, recent_oil[1:])]
    oil_volatility = max(statistics.stdev(oil_changes), 0.05) if len(oil_changes) > 1 else 0.5

    return EmpiricalProfile(
        history_start=history_start,
        history_end=max_date,
        store_families=tuple(sorted(means, key=lambda pair: (int(pair[0]), pair[1]))),
        means=means,
        dispersions=dispersions,
        weekday_multipliers=weekday_multipliers,
        payday_multiplier=payday_multiplier,
        promotion_uplifts=promotion_uplifts,
        promotions_by_family_weekday=dict(promotions_by_family_weekday),
        promotions_by_family=dict(promotions_by_family),
        store_metadata=store_metadata,
        oil_anchor=oil_anchor,
        oil_volatility=oil_volatility,
        max_id=max_id,
    )


def _parse_cli_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid ISO date: {value!r}") from error


def _iter_windows(start: date, end: date, batch_days: int):
    current = start
    while current <= end:
        batch_end = min(current + timedelta(days=batch_days - 1), end)
        yield current, batch_end
        current = batch_end + timedelta(days=1)


def generate_synthetic_batches(
    train_path: Path | str = ROOT / "data/raw/train.csv",
    oil_path: Path | str = ROOT / "data/raw/oil.csv",
    stores_path: Path | str = ROOT / "data/raw/stores.csv",
    output_dir: Path | str = ROOT / "data/splits/synthetic_batches",
    regime: Regime = "normal",
    *,
    start_date: date | str = date(2017, 8, 16),
    end_date: date | str = date(2017, 12, 31),
    batch_days: int = 7,
    seed: int = 42,
) -> list[tuple[Path, Path]]:
    """Generate future sales and separate daily oil companion CSVs."""
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {', '.join(REGIMES)}")
    if batch_days < 1:
        raise ValueError("batch_days must be at least 1")
    if isinstance(start_date, str):
        start_date = date.fromisoformat(start_date)
    if isinstance(end_date, str):
        end_date = date.fromisoformat(end_date)
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")

    profile = fit_empirical_profile(train_path, oil_path, stores_path)
    regime_dir = Path(output_dir) / regime
    regime_dir.mkdir(parents=True, exist_ok=True)
    oil_rng = random.Random(seed)
    promotion_rng = random.Random(seed + 1)
    sales_rng = random.Random(seed + 2)
    oil_mean = profile.oil_anchor * (0.6 if regime == "covariate_shift" else 1.0)
    oil_current = oil_mean
    oil_prices: dict[date, float] = {}
    current_date = start_date
    while current_date <= end_date:
        oil_current = (
            oil_mean
            + 0.85 * (oil_current - oil_mean)
            + oil_rng.gauss(0.0, profile.oil_volatility)
        )
        oil_prices[current_date] = round(max(oil_current, 0.0), 2)
        current_date += timedelta(days=1)

    outputs: list[tuple[Path, Path]] = []
    next_id = profile.max_id + 1
    generated_rows = 0
    for window_start, window_end in _iter_windows(start_date, end_date, batch_days):
        sales_path = regime_dir / (
            f"batch_{window_start.isoformat()}_{window_end.isoformat()}.csv"
        )
        oil_output_path = regime_dir / (
            f"oil_{window_start.isoformat()}_{window_end.isoformat()}.csv"
        )
        outputs.append((sales_path, oil_output_path))

        with sales_path.open("w", newline="", encoding="utf-8") as sales_stream:
            sales_writer = csv.DictWriter(
                sales_stream, fieldnames=SALES_FIELDS, lineterminator="\n"
            )
            sales_writer.writeheader()
            generated_date = window_start
            while generated_date <= window_end:
                for store, family in profile.store_families:
                    city, cluster = profile.store_metadata[store]
                    promotion_pool = profile.promotions_by_family_weekday.get(
                        (family, generated_date.weekday()),
                        profile.promotions_by_family.get(family, [0]),
                    )
                    promotion = promotion_rng.choice(promotion_pool)
                    if regime == "covariate_shift" and family in TARGET_SHIFT_FAMILIES:
                        promotion = max(1, round(promotion * 3.5))

                    promotion_indicator = 1 if promotion > 0 else 0
                    uplift = profile.promotion_uplifts.get(family, 0.0)
                    if regime == "concept_drift":
                        uplift *= 0.5
                    expected_sales = (
                        profile.means[(store, family)]
                        * profile.weekday_multipliers[generated_date.weekday()]
                        * (profile.payday_multiplier if _is_payday(generated_date) else 1.0)
                        * (1.0 + uplift * promotion_indicator)
                    )
                    if regime == "concept_drift" and city == "Quito" and cluster == 14:
                        expected_sales *= 1.6

                    if expected_sales > 0:
                        sigma = profile.dispersions[(store, family)]
                        shape = max((expected_sales / sigma) ** 2, 0.1)
                        sales = sales_rng.gammavariate(shape, expected_sales / shape)
                    else:
                        sales = 0.0

                    row = {
                        "id": str(next_id),
                        "date": generated_date.isoformat(),
                        "store_nbr": store,
                        "family": family,
                        "sales": f"{sales:.6f}",
                        "onpromotion": str(promotion),
                    }
                    if regime == "bad_contract":
                        if generated_rows == 0:
                            row["sales"] = "-1"
                        elif generated_rows == 1:
                            row["store_nbr"] = ""
                        elif generated_rows == 2:
                            row["family"] = "CRYPTO_SNACKS"
                    sales_writer.writerow(row)
                    next_id += 1
                    generated_rows += 1
                generated_date += timedelta(days=1)

        with oil_output_path.open("w", newline="", encoding="utf-8") as oil_stream:
            oil_writer = csv.DictWriter(
                oil_stream, fieldnames=OIL_FIELDS, lineterminator="\n"
            )
            oil_writer.writeheader()
            generated_date = window_start
            while generated_date <= window_end:
                oil_writer.writerow(
                    {
                        "date": generated_date.isoformat(),
                        "dcoilwtico": f"{oil_prices[generated_date]:.2f}",
                    }
                )
                generated_date += timedelta(days=1)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--oil", type=Path, default=ROOT / "data/raw/oil.csv")
    parser.add_argument("--stores", type=Path, default=ROOT / "data/raw/stores.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/splits/synthetic_batches"
    )
    parser.add_argument("--regime", choices=REGIMES, default="normal")
    parser.add_argument("--start-date", type=_parse_cli_date, default=date(2017, 8, 16))
    parser.add_argument("--end-date", type=_parse_cli_date, default=date(2017, 12, 31))
    parser.add_argument("--batch-days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outputs = generate_synthetic_batches(
        args.train,
        args.oil,
        args.stores,
        args.output_dir,
        args.regime,
        start_date=args.start_date,
        end_date=args.end_date,
        batch_days=args.batch_days,
        seed=args.seed,
    )
    print(
        f"Generated {len(outputs)} {args.regime} batch(es) "
        f"in {args.output_dir / args.regime}"
    )
    for sales_path, oil_path in outputs:
        print(f"  sales: {sales_path}")
        print(f"  oil:   {oil_path}")


if __name__ == "__main__":
    main()
