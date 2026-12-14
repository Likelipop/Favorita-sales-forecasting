"""Simulation feed: drop the next batch from ``data/splits/`` into ``data/incoming/``.

Scenarios live in ``simulation/scenarios/*.yaml`` (control plane). They describe
*which* batch files arrive *in which order*; the ``expected_regime`` label is
metadata for evaluation only and never enters the data path.

Two scenario styles are supported:

- ``batch_dir`` mode: point at a directory of ``batch_*.csv`` (+ matching
  ``oil_*.csv``) files; each sales file becomes one step whose window key is
  parsed from the filename.
- ``steps`` mode: explicit list of steps with ``window_key`` + ``files`` — used
  for one-off bootstraps like ``act1_baseline``.
"""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import dagster as dg
import yaml

from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.landing_zone import (
    PROJECT_ROOT,
    TABLE_DIRS,
    append_manifest,
    ensure_incoming_dirs,
    incoming_root,
    read_manifest,
)
from orchestrator.partitions import WINDOW_PARTITIONS

SCENARIOS_DIR = PROJECT_ROOT / "simulation" / "scenarios"
_WINDOW_RE = re.compile(r"^(?:batch|oil)_(?P<window>\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2})$")


@dataclass(frozen=True)
class FileFeed:
    table: str
    source: str  # path relative to project root


@dataclass(frozen=True)
class FeedStep:
    index: int
    window_key: str
    regime: str | None
    files: tuple[FileFeed, ...]


def load_scenario(name: str, scenarios_dir: Path | None = None) -> dict[str, Any]:
    path = (scenarios_dir or SCENARIOS_DIR) / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown simulation scenario: {path}")
    with path.open(encoding="utf-8") as stream:
        spec = yaml.safe_load(stream)
    if not isinstance(spec, dict) or "name" not in spec:
        raise ValueError(f"Scenario {path} must be a mapping with a 'name' key")
    return spec


def _window_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    match = _WINDOW_RE.match(stem)
    if not match:
        raise ValueError(f"Cannot parse window key from filename: {filename}")
    return match.group("window")


def _rel_source(path: Path, project_root: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def _dest_name(source: str) -> str:
    """Collision-free landing filename: ``<parent_dir>__<filename>``.

    ``data/splits/synthetic_batches/concept_drift/batch_X.csv`` and the same
    filename under ``covariate_shift/`` must not overwrite each other, so the
    parent directory name is always prefixed.
    """
    path = Path(source)
    return f"{path.parent.name}__{path.name}"


def expand_scenario(
    spec: dict[str, Any],
    project_root: Path | None = None,
) -> list[FeedStep]:
    root = project_root or PROJECT_ROOT
    regime = spec.get("expected_regime")

    if "steps" in spec:
        steps = []
        for index, raw in enumerate(spec["steps"]):
            files = tuple(
                FileFeed(table=f["table"], source=f["source"])
                for f in raw["files"]
            )
            steps.append(
                FeedStep(
                    index=index,
                    window_key=raw["window_key"],
                    regime=raw.get("expected_regime", regime),
                    files=files,
                )
            )
        return steps

    if "batch_dir" not in spec:
        raise ValueError(
            f"Scenario '{spec.get('name')}' needs either 'steps' or 'batch_dir'"
        )

    batch_dir = root / spec["batch_dir"]
    sales_pattern = spec.get("sales_pattern", "batch_*.csv")
    steps = []
    for index, sales_path in enumerate(sorted(batch_dir.glob(sales_pattern))):
        window_key = _window_from_filename(sales_path.name)
        files = [FileFeed(table="sales", source=_rel_source(sales_path, root))]
        # oil files are named oil_<window>.csv and pair with the sales batch
        oil_candidate = batch_dir / f"oil_{window_key}.csv"
        if oil_candidate.is_file():
            files.append(FileFeed(table="oil", source=_rel_source(oil_candidate, root)))
        steps.append(
            FeedStep(
                index=index,
                window_key=window_key,
                regime=regime,
                files=tuple(files),
            )
        )
    return steps


def _entry_for(step: FeedStep, file_feed: FileFeed) -> dict[str, Any]:
    return {
        "scenario": "",  # filled by caller
        "step": step.index,
        "window_key": step.window_key,
        "table": file_feed.table,
        "source": file_feed.source,
        "dest": f"{TABLE_DIRS[file_feed.table]}/{_dest_name(file_feed.source)}",
    }


def find_pending_step(
    scenario_name: str,
    *,
    project_root: Path | None = None,
    incoming_dir: Path | None = None,
    scenarios_dir: Path | None = None,
) -> FeedStep | None:
    """Return the first scenario step that still has unrecorded files.

    Read-only counterpart of ``feed_step`` — used by ``daily_simulation``
    to decide whether a RunRequest is warranted without copying anything.
    """
    root = project_root or PROJECT_ROOT
    incoming = incoming_dir or incoming_root(root)
    spec = load_scenario(scenario_name, scenarios_dir)
    steps = expand_scenario(spec, root)
    manifest = read_manifest(incoming)
    recorded_ids = {
        (e.get("scenario"), e.get("step"), e.get("table"), e.get("dest"))
        for e in manifest
    }
    for candidate in steps:
        pending = [
            f
            for f in candidate.files
            if (
                scenario_name,
                candidate.index,
                f.table,
                f"{TABLE_DIRS[f.table]}/{_dest_name(f.source)}",
            )
            not in recorded_ids
        ]
        if pending:
            return candidate
    return None


def feed_step(
    scenario_name: str,
    step: int | None = None,
    *,
    project_root: Path | None = None,
    incoming_dir: Path | None = None,
    scenarios_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy one scenario step's files into the landing zone.

    Idempotent: manifest entries already recorded for a step are skipped, so
    re-running the same step is a no-op. ``step=None`` picks the first step
    that has not been fully recorded yet.
    """
    root = project_root or PROJECT_ROOT
    incoming = ensure_incoming_dirs(incoming_dir or incoming_root(root))
    spec = load_scenario(scenario_name, scenarios_dir)
    steps = expand_scenario(spec, root)
    if not steps:
        raise ValueError(f"Scenario '{scenario_name}' produced no steps")

    manifest = read_manifest(incoming)
    recorded_ids = {
        (e.get("scenario"), e.get("step"), e.get("table"), e.get("dest"))
        for e in manifest
    }

    if step is None:
        for candidate in steps:
            pending = [
                f
                for f in candidate.files
                if (
                    scenario_name,
                    candidate.index,
                    f.table,
                    f"{TABLE_DIRS[f.table]}/{_dest_name(f.source)}",
                )
                not in recorded_ids
            ]
            if pending:
                step = candidate.index
                break
        else:
            raise ValueError(
                f"Scenario '{scenario_name}' has no pending steps "
                f"({len(steps)} steps already recorded)"
            )

    chosen = steps[step]
    copied: list[str] = []
    skipped: list[str] = []
    new_entries: list[dict[str, Any]] = []

    for file_feed in chosen.files:
        entry = _entry_for(chosen, file_feed)
        entry["scenario"] = scenario_name
        key = (scenario_name, chosen.index, file_feed.table, entry["dest"])
        if key in recorded_ids:
            skipped.append(entry["dest"])
            continue

        source_path = root / file_feed.source
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Scenario '{scenario_name}' step {step}: missing source "
                f"{source_path}"
            )
        dest_path = incoming / entry["dest"]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, dest_path)
        new_entries.append(entry)
        copied.append(entry["dest"])

    if new_entries:
        append_manifest(new_entries, incoming)

    return {
        "scenario": scenario_name,
        "step": chosen.index,
        "window_key": chosen.window_key,
        "window_keys": [chosen.window_key],
        "regime": chosen.regime,
        "copied": copied,
        "skipped": skipped,
        "tables": sorted({f.table for f in chosen.files}),
        "incoming_dir": str(incoming),
    }


class FeedConfig(dg.Config):
    scenario: str = "act1_baseline"
    step: Optional[int] = None


@dg.asset(
    name="simulation_feed",
    group_name="simulation",
    retry_policy=INFRA_RETRY_POLICY,
)
def simulation_feed(
    context: dg.AssetExecutionContext,
    config: FeedConfig,
) -> dg.MaterializeResult:
    """Drop the next scenario batch into ``data/incoming/``.

    This is the *only* producer the pipeline sees — downstream bronze assets
    cannot distinguish simulated arrivals from real ones.
    """
    result = feed_step(config.scenario, config.step)

    new_partitions: dict[str, list[str]] = {}
    partitioned_tables = {"sales", "oil"}
    if partitioned_tables & set(result["tables"]):
        existing = set(
            context.instance.get_dynamic_partitions(WINDOW_PARTITIONS.name)
        )
        to_add = [k for k in result["window_keys"] if k not in existing]
        if to_add:
            context.instance.add_dynamic_partitions(WINDOW_PARTITIONS.name, to_add)
            new_partitions[WINDOW_PARTITIONS.name] = to_add

    context.log.info(
        "Feed %s step %s (window=%s): copied=%s skipped=%s",
        result["scenario"],
        result["step"],
        result["window_key"],
        result["copied"],
        result["skipped"],
    )
    return dg.MaterializeResult(
        metadata={
            "scenario": dg.MetadataValue.text(result["scenario"]),
            "step": result["step"],
            "window_key": dg.MetadataValue.text(result["window_key"]),
            "regime": dg.MetadataValue.text(str(result["regime"])),
            "copied_files": result["copied"],
            "new_partitions": {
                name: keys for name, keys in new_partitions.items()
            },
        }
    )
