import json
from pathlib import Path

import pytest
import yaml

from orchestrator.defs.simulation.feed import expand_scenario, feed_step, load_scenario
from orchestrator.landing_zone import read_manifest


def _write(path: Path, content: str = "id,date\n1,2017-01-01\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "simulation" / "scenarios").mkdir(parents=True)
    (root / "data").mkdir()
    return root


def test_expand_batch_dir_pairs_sales_and_oil(tmp_path):
    root = _project(tmp_path)
    batch_dir = root / "data" / "splits" / "replay_batches"
    _write(batch_dir / "batch_2017-04-01_2017-04-07.csv")
    _write(batch_dir / "oil_2017-04-01_2017-04-07.csv", "date,dcoilwtico\n")
    _write(batch_dir / "batch_2017-04-08_2017-04-14.csv")

    spec = {
        "name": "act2_replay",
        "batch_dir": "data/splits/replay_batches",
        "expected_regime": "normal",
    }
    steps = expand_scenario(spec, root)
    assert len(steps) == 2
    assert steps[0].window_key == "2017-04-01_2017-04-07"
    assert steps[0].regime == "normal"
    tables = {f.table for f in steps[0].files}
    assert tables == {"sales", "oil"}
    # second batch has no oil pair -> sales only
    assert {f.table for f in steps[1].files} == {"sales"}


def test_feed_step_copies_files_and_appends_manifest(tmp_path):
    root = _project(tmp_path)
    batch_dir = root / "data" / "splits" / "replay_batches"
    _write(batch_dir / "batch_2017-04-01_2017-04-07.csv")
    _write(batch_dir / "oil_2017-04-01_2017-04-07.csv", "date,dcoilwtico\n")
    scenario_dir = root / "simulation" / "scenarios"
    (scenario_dir / "act2.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "act2",
                "batch_dir": "data/splits/replay_batches",
                "expected_regime": "normal",
            }
        )
    )
    incoming = tmp_path / "incoming"

    result = feed_step(
        "act2",
        project_root=root,
        incoming_dir=incoming,
        scenarios_dir=scenario_dir,
    )
    assert result["window_key"] == "2017-04-01_2017-04-07"
    assert len(result["copied"]) == 2
    assert (incoming / "sales" / "replay_batches__batch_2017-04-01_2017-04-07.csv").is_file()
    assert (incoming / "oil" / "replay_batches__oil_2017-04-01_2017-04-07.csv").is_file()

    manifest = read_manifest(incoming)
    assert len(manifest) == 2
    assert all(e["status"] == "pending" for e in manifest)
    # regime must NOT leak into the manifest (control plane only)
    assert all("regime" not in e for e in manifest)

    # re-running the same step is idempotent
    again = feed_step(
        "act2",
        step=0,
        project_root=root,
        incoming_dir=incoming,
        scenarios_dir=scenario_dir,
    )
    assert again["copied"] == []
    assert len(again["skipped"]) == 2
    assert len(read_manifest(incoming)) == 2


def test_feed_step_auto_picks_next_pending(tmp_path):
    root = _project(tmp_path)
    batch_dir = root / "data" / "splits" / "replay_batches"
    _write(batch_dir / "batch_2017-04-01_2017-04-07.csv")
    _write(batch_dir / "batch_2017-04-08_2017-04-14.csv")
    scenario_dir = root / "simulation" / "scenarios"
    (scenario_dir / "act2.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "act2",
                "batch_dir": "data/splits/replay_batches",
            }
        )
    )
    incoming = tmp_path / "incoming"

    first = feed_step(
        "act2", project_root=root, incoming_dir=incoming, scenarios_dir=scenario_dir
    )
    assert first["step"] == 0
    second = feed_step(
        "act2", project_root=root, incoming_dir=incoming, scenarios_dir=scenario_dir
    )
    assert second["step"] == 1
    assert second["window_key"] == "2017-04-08_2017-04-14"
    with pytest.raises(ValueError, match="no pending steps"):
        feed_step(
            "act2", project_root=root, incoming_dir=incoming, scenarios_dir=scenario_dir
        )


def test_explicit_steps_mode_and_collision_free_dest(tmp_path):
    root = _project(tmp_path)
    _write(root / "data" / "splits" / "concept_drift" / "batch_2017-08-16_2017-08-22.csv")
    _write(root / "data" / "splits" / "covariate_shift" / "batch_2017-08-16_2017-08-22.csv")
    scenario_dir = root / "simulation" / "scenarios"
    (scenario_dir / "mixed.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "mixed",
                "steps": [
                    {
                        "window_key": "2017-08-16_2017-08-22",
                        "expected_regime": "concept_drift",
                        "files": [
                            {
                                "source": "data/splits/concept_drift/batch_2017-08-16_2017-08-22.csv",
                                "table": "sales",
                            },
                            {
                                "source": "data/splits/covariate_shift/batch_2017-08-16_2017-08-22.csv",
                                "table": "sales",
                            },
                        ],
                    }
                ],
            }
        )
    )
    incoming = tmp_path / "incoming"
    result = feed_step(
        "mixed",
        project_root=root,
        incoming_dir=incoming,
        scenarios_dir=scenario_dir,
    )
    assert len(result["copied"]) == 2
    dests = {e["dest"] for e in read_manifest(incoming)}
    assert dests == {
        "sales/concept_drift__batch_2017-08-16_2017-08-22.csv",
        "sales/covariate_shift__batch_2017-08-16_2017-08-22.csv",
    }


def test_load_scenario_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_scenario("does_not_exist", scenarios_dir=tmp_path)
