"""Split Favorita training data into chronological CSV windows."""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path
from typing import TextIO

ROOT = Path(__file__).resolve().parents[1]
TRAIN_START = date(2013, 1, 1)
BASELINE_END = date(2016, 12, 31)
VALIDATION_START = date(2017, 1, 1)
VALIDATION_END = date(2017, 3, 31)
REPLAY_START = date(2017, 4, 1)
REPLAY_END = date(2017, 8, 15)


def _parse_date(value: str, path: Path, row_number: int) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{path}:{row_number}: invalid date {value!r}") from error


def _writer(stream: TextIO, fieldnames: list[str]) -> csv.DictWriter:
    result = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    result.writeheader()
    return result


def _batch_name(start: date, end: date, prefix: str = "batch") -> str:
    return f"{prefix}_{start.isoformat()}_{end.isoformat()}.csv"


def _get_replay_window(row_date: date, batch_days: int) -> tuple[date, date] | None:
    if not REPLAY_START <= row_date <= REPLAY_END:
        return None
    offset = (row_date - REPLAY_START).days
    window_start = REPLAY_START + timedelta(days=(offset // batch_days) * batch_days)
    window_end = min(window_start + timedelta(days=batch_days - 1), REPLAY_END)
    return window_start, window_end


def _write_oil_splits(
    oil_path: Path,
    output_dir: Path,
    batch_days: int,
) -> None:
    with oil_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not {"date", "dcoilwtico"}.issubset(reader.fieldnames):
            raise ValueError(f"{oil_path} must contain date and dcoilwtico columns")

        with ExitStack() as stack:
            baseline_writer = _writer(
                stack.enter_context((output_dir / "train_baseline" / "oil.csv").open(
                    "w", newline="", encoding="utf-8"
                )),
                reader.fieldnames,
            )
            validation_writer = _writer(
                stack.enter_context((output_dir / "val_holdout" / "oil.csv").open(
                    "w", newline="", encoding="utf-8"
                )),
                reader.fieldnames,
            )
            replay_writers: dict[tuple[date, date], csv.DictWriter] = {}
            previous_date: date | None = None

            for row_number, row in enumerate(reader, start=2):
                row_date = _parse_date(row["date"], oil_path, row_number)
                if previous_date is not None and row_date < previous_date:
                    raise ValueError(f"{oil_path}:{row_number}: dates are not chronological")
                previous_date = row_date

                if TRAIN_START <= row_date <= BASELINE_END:
                    baseline_writer.writerow(row)
                elif VALIDATION_START <= row_date <= VALIDATION_END:
                    validation_writer.writerow(row)
                else:
                    replay_window = _get_replay_window(row_date, batch_days)
                    if replay_window is None:
                        continue
                    if replay_window not in replay_writers:
                        window_start, window_end = replay_window
                        oil_output = output_dir / "replay_batches" / _batch_name(
                            window_start, window_end, "oil"
                        )
                        stream = stack.enter_context(
                            oil_output.open("w", newline="", encoding="utf-8")
                        )
                        replay_writers[replay_window] = _writer(stream, reader.fieldnames)
                    replay_writers[replay_window].writerow(row)


def split_data(
    train_path: Path | str = ROOT / "data/raw/train.csv",
    oil_path: Path | str = ROOT / "data/raw/oil.csv",
    output_dir: Path | str = ROOT / "data/splits",
    batch_days: int = 7,
) -> dict[str, list[Path]]:
    """Write baseline, validation, and historical replay CSVs without changing inputs."""
    train_path = Path(train_path)
    oil_path = Path(oil_path)
    output_dir = Path(output_dir)
    if batch_days < 1:
        raise ValueError("batch_days must be at least 1")

    baseline_dir = output_dir / "train_baseline"
    validation_dir = output_dir / "val_holdout"
    replay_dir = output_dir / "replay_batches"
    for directory in (baseline_dir, validation_dir, replay_dir):
        directory.mkdir(parents=True, exist_ok=True)

    baseline_count = 0
    validation_count = 0
    replay_counts: dict[tuple[date, date], int] = {}
    replay_paths: dict[tuple[date, date], Path] = {}

    with train_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "date" not in reader.fieldnames:
            raise ValueError(f"{train_path} must contain a date column")

        with ExitStack() as stack:
            baseline_writer = _writer(
                stack.enter_context((baseline_dir / "train.csv").open(
                    "w", newline="", encoding="utf-8"
                )),
                reader.fieldnames,
            )
            validation_writer = _writer(
                stack.enter_context((validation_dir / "val.csv").open(
                    "w", newline="", encoding="utf-8"
                )),
                reader.fieldnames,
            )
            previous_date: date | None = None

            for row_number, row in enumerate(reader, start=2):
                row_date = _parse_date(row["date"], train_path, row_number)
                if previous_date is not None and row_date < previous_date:
                    raise ValueError(f"{train_path}:{row_number}: dates are not chronological")
                previous_date = row_date

                if TRAIN_START <= row_date <= BASELINE_END:
                    baseline_writer.writerow(row)
                    baseline_count += 1
                elif VALIDATION_START <= row_date <= VALIDATION_END:
                    validation_writer.writerow(row)
                    validation_count += 1
                else:
                    replay_window = _get_replay_window(row_date, batch_days)
                    if replay_window is None:
                        continue
                    if replay_window not in replay_paths:
                        window_start, window_end = replay_window
                        replay_paths[replay_window] = replay_dir / _batch_name(
                            window_start, window_end
                        )
                        replay_writer = _writer(
                            stack.enter_context(
                                replay_paths[replay_window].open(
                                    "w", newline="", encoding="utf-8"
                                )
                            ),
                            reader.fieldnames,
                        )
                        replay_counts[replay_window] = 0
                    replay_writer.writerow(row)
                    replay_counts[replay_window] += 1

    if not baseline_count or not validation_count or not replay_counts:
        raise ValueError(
            "The input data must contain rows in the baseline, validation, and replay windows"
        )

    _write_oil_splits(oil_path, output_dir, batch_days)
    return {
        "train_baseline": [baseline_dir / "train.csv", baseline_dir / "oil.csv"],
        "val_holdout": [validation_dir / "val.csv", validation_dir / "oil.csv"],
        "replay_batches": [
            path for window, path in sorted(replay_paths.items(), key=lambda item: item[0])
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--oil", type=Path, default=ROOT / "data/raw/oil.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--batch-days", type=int, default=7)
    args = parser.parse_args()

    outputs = split_data(args.train, args.oil, args.output_dir, args.batch_days)
    for name, paths in outputs.items():
        print(f"{name}: {len(paths)} file(s)")
        for path in paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()
