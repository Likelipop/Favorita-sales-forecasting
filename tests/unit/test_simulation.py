import csv
from datetime import date, timedelta

from simulation.drift_generator import (
    OIL_FIELDS,
    SALES_FIELDS,
    fit_empirical_profile,
    generate_synthetic_batches,
)
from simulation.splitter import split_data


def _write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _make_training_fixture(tmp_path):
    train_path = tmp_path / "train.csv"
    oil_path = tmp_path / "oil.csv"
    stores_path = tmp_path / "stores.csv"
    train_rows = []
    start = date(2024, 1, 1)
    for day_index in range(100):
        current = start + timedelta(days=day_index)
        for store, family, base in (
            ("1", "BEVERAGES", 100.0),
            ("1", "GROCERY I", 140.0),
            ("2", "BEVERAGES", 70.0),
            ("2", "GROCERY I", 110.0),
        ):
            promotion = 2 if (day_index + int(store)) % 2 == 0 else 0
            weekday_multiplier = 1.3 if current.weekday() == 5 else 1.0
            payday_multiplier = 1.4 if current.day in (15, 31) else 1.0
            sales = base * weekday_multiplier * payday_multiplier
            sales *= 1.5 if promotion else 1.0
            train_rows.append(
                {
                    "id": str(len(train_rows)),
                    "date": current.isoformat(),
                    "store_nbr": store,
                    "family": family,
                    "sales": f"{sales:.2f}",
                    "onpromotion": str(promotion),
                }
            )

    oil_rows = [
        {
            "date": (start + timedelta(days=index)).isoformat(),
            "dcoilwtico": f"{48 + index * 0.01:.2f}",
        }
        for index in range(100)
    ]
    store_rows = [
        {"store_nbr": "1", "city": "Quito", "cluster": "14"},
        {"store_nbr": "2", "city": "Ambato", "cluster": "1"},
    ]
    _write_csv(train_path, SALES_FIELDS, train_rows)
    _write_csv(oil_path, OIL_FIELDS, oil_rows)
    _write_csv(stores_path, ["store_nbr", "city", "cluster"], store_rows)
    return train_path, oil_path, stores_path


def test_split_data_keeps_inclusive_windows_non_overlapping_and_oil_separate(tmp_path):
    train_path = tmp_path / "train.csv"
    oil_path = tmp_path / "oil.csv"
    source_dates = [
        "2013-01-01",
        "2016-12-31",
        "2017-01-01",
        "2017-03-31",
        "2017-04-01",
        "2017-04-07",
        "2017-04-08",
        "2017-08-15",
    ]
    train_rows = [
        {
            "id": str(index),
            "date": value,
            "store_nbr": "1",
            "family": "BEVERAGES",
            "sales": "12.5",
            "onpromotion": "0",
        }
        for index, value in enumerate(source_dates)
    ]
    oil_rows = [{"date": value, "dcoilwtico": "48.0"} for value in source_dates]
    _write_csv(train_path, SALES_FIELDS, train_rows)
    _write_csv(oil_path, OIL_FIELDS, oil_rows)
    original_train = train_path.read_bytes()

    output_dir = tmp_path / "splits"
    outputs = split_data(train_path, oil_path, output_dir)
    assert train_path.read_bytes() == original_train

    baseline = _read_csv(output_dir / "train_baseline" / "train.csv")
    validation = _read_csv(output_dir / "val_holdout" / "val.csv")
    replay_paths = sorted((output_dir / "replay_batches").glob("batch_*.csv"))
    replay = [row for path in replay_paths for row in _read_csv(path)]
    partitions = [
        {row["date"] for row in baseline},
        {row["date"] for row in validation},
        {row["date"] for row in replay},
    ]
    assert partitions == [
        {"2013-01-01", "2016-12-31"},
        {"2017-01-01", "2017-03-31"},
        {"2017-04-01", "2017-04-07", "2017-04-08", "2017-08-15"},
    ]
    assert not (partitions[0] & partitions[1])
    assert not (partitions[0] & partitions[2])
    assert not (partitions[1] & partitions[2])
    assert set.union(*partitions) == set(source_dates)
    assert all(list(row) == SALES_FIELDS for row in baseline + validation + replay)
    assert len(outputs["replay_batches"]) == len(replay_paths)

    oil_dates = set()
    for path in output_dir.rglob("oil*.csv"):
        oil_dates.update(row["date"] for row in _read_csv(path))
    assert oil_dates == set(source_dates)
    assert "dcoilwtico" not in SALES_FIELDS


def test_synthetic_regimes_preserve_schema_and_apply_expected_shifts(tmp_path):
    train_path, oil_path, stores_path = _make_training_fixture(tmp_path)
    output_dir = tmp_path / "synthetic"
    profile = fit_empirical_profile(train_path, oil_path, stores_path)
    assert profile.history_start == date(2024, 1, 11)
    assert profile.history_end == date(2024, 4, 9)

    dates = {"start_date": "2024-04-10", "end_date": "2024-04-16", "seed": 7}
    normal_outputs = generate_synthetic_batches(
        train_path, oil_path, stores_path, output_dir, "normal", **dates
    )
    covariate_outputs = generate_synthetic_batches(
        train_path, oil_path, stores_path, output_dir, "covariate_shift", **dates
    )
    concept_outputs = generate_synthetic_batches(
        train_path, oil_path, stores_path, output_dir, "concept_drift", **dates
    )
    bad_contract_outputs = generate_synthetic_batches(
        train_path, oil_path, stores_path, output_dir, "bad_contract", **dates
    )

    normal = _read_csv(normal_outputs[0][0])
    covariate = _read_csv(covariate_outputs[0][0])
    concept = _read_csv(concept_outputs[0][0])
    bad_contract = _read_csv(bad_contract_outputs[0][0])
    assert all(list(row) == SALES_FIELDS for row in normal)
    assert all(float(row["sales"]) >= 0 for row in normal)
    assert all(row["family"] in {"BEVERAGES", "GROCERY I"} for row in normal)
    assert list(_read_csv(normal_outputs[0][1])[0]) == OIL_FIELDS

    normal_by_key = {
        (row["date"], row["store_nbr"], row["family"]): row for row in normal
    }
    shifted_by_key = {
        (row["date"], row["store_nbr"], row["family"]): row for row in covariate
    }
    for key, row in normal_by_key.items():
        expected_promotion = max(1, round(int(row["onpromotion"]) * 3.5))
        assert int(shifted_by_key[key]["onpromotion"]) == expected_promotion
    normal_oil = _read_csv(normal_outputs[0][1])
    shifted_oil = _read_csv(covariate_outputs[0][1])
    assert sum(float(row["dcoilwtico"]) for row in shifted_oil) < sum(
        float(row["dcoilwtico"]) for row in normal_oil
    )

    normal_quito = [float(row["sales"]) for row in normal if row["store_nbr"] == "1"]
    concept_quito = [float(row["sales"]) for row in concept if row["store_nbr"] == "1"]
    assert sum(concept_quito) / len(concept_quito) > sum(normal_quito) / len(normal_quito)

    assert any(float(row["sales"]) < 0 for row in bad_contract)
    assert any(not row["store_nbr"] for row in bad_contract)
    assert any(row["family"] == "CRYPTO_SNACKS" for row in bad_contract)
