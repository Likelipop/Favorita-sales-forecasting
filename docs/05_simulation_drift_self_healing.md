# 5. Simulation, Drift & Self-Healing

This document covers the parts of the system that make it more than a
static ETL: the **simulation harness** that generates labeled future
data, the **drift regimes** used to test robustness, and the planned
**monitoring + self-healing** loop.

## Why Simulate at All?

The Favorita training data ends in 2017. To demonstrate drift detection,
retraining triggers, and rollback — the interesting parts of MLOps — I
needed *future* data with known ground truth. Rather than waiting for
real data, I built a generator that extends the timeline with
controllable, labeled regimes.

## Data Splitting

`simulation/splitter.py` — a pure-stdlib CSV splitter (streaming
`DictReader`/`DictWriter`, no pandas) that cuts `data/raw/train.csv` +
`oil.csv` into chronological windows:

| Split | Range | Role |
|-------|-------|------|
| `train_baseline` | 2013-01-01 → 2016-12-31 | model fitting |
| `val_holdout` | 2017-01-01 → 2017-03-31 | champion gate |
| `replay_batches` | 2017-04-01 → 2017-08-15 | 20 weekly batches (7-day windows) fed one at a time |

Output lands in `data/splits/`. I chose streaming CSV over pandas
because the baseline file is 101MB — memory stays flat regardless of
input size.

## Synthetic Drift Generator

`simulation/drift_generator.py` fits an **empirical profile** on the
last 90 days of real history — per-(store, family) means and dispersions,
weekday multipliers, payday effects, promotion uplifts, oil anchor and
volatility — then samples future batches from a Gamma distribution
(shape/scale matched to history).

Four regimes (`Regime` literal):

| Regime | What it does | What it tests |
|--------|-------------|---------------|
| `normal` | faithful continuation of history | pipeline sanity |
| `covariate_shift` | oil price ×0.6; promotion intensity ×3.5 on BEVERAGES/GROCERY I | feature distribution shift |
| `concept_drift` | promotion uplift halved; Quito/cluster-14 sales ×1.6 | label relationship change |
| `bad_contract` | corrupt rows: negative sales, empty store_nbr, unknown family | contract checks + quarantine |

I generate **paired** sales + oil CSVs per 7-day window
(`batch_*.csv` + `oil_*.csv`) so the oil companion always arrives with
its sales batch.

## Scenario Engine

`orchestrator/src/orchestrator/defs/simulation/feed.py` +
`simulation/scenarios/*.yaml`

A scenario YAML is a **run plan**: an ordered list of steps, each naming
a window key and the files to drop. Two modes:

- `batch_dir`: glob a directory of generated batches (act2–act5)
- `steps`: explicit file lists (act1 bootstrap)

`simulation_feed` is the *only* producer the pipeline sees — it copies
the next unfed step's files into `data/incoming/`, appends manifest
entries, and registers the window as a Dagster dynamic partition.
`step=None` auto-selects the next unfed step, which makes sequential
replay a one-click operation in the UI.

The five acts:

| Scenario | Steps | Purpose |
|----------|-------|---------|
| `act1_baseline` | 2 | bootstrap: train_baseline + val_holdout |
| `act2_replay` | 20 | real replay batches, one per week |
| `act3_concept_drift` | 20 | replay + concept drift injected |
| `act4_covariate_shift` | 20 | replay + covariate shift |
| `act5_bad_contract` | 20 | replay + contract violations |

## Contract Checks → Quarantine (implemented)

`defs/ingestion/checks.py` — five blocking checks validate every bronze
batch against its table contract. `act5_bad_contract` exists specifically
to prove this path: negative `sales`, empty `store_nbr`, and unknown
`family` values must fail the check and stop silver/gold from consuming
the batch.

## Monitoring (planned)

- `monitoring/evidently/drift_report.py` — PSI / Wasserstein feature
  drift + trailing RMSLE reports (stub)
- `monitoring/evidently/prometheus_exporter.py` — exposes drift metrics
  on `:8001` for Prometheus (compose profile `observability`)
- `defs/monitoring/drift_evaluation.py` — Dagster asset wrapping the
  report (stub)
- Grafana dashboards provisioned under `monitoring/grafana/`

## Self-Healing Tiers (planned)

| Tier | Mechanism | Status |
|------|-----------|--------|
| 1 — Retry | `INFRA_RETRY_POLICY` (exponential backoff + jitter, 3 retries) on all compute/infra assets — `defs/self_healing/retry_policies.py` | **implemented** |
| 2 — Sensors | `failure_healing_sensor`, `drift_retrain_sensor` — detect failed runs / drift and trigger remediation jobs | stubs |
| 3 — Playbooks | `self_healer/playbooks.py` — quarantine bad batch, tune compute, expand/rollback window | stubs |
| — Triage | `self_healer/triage_agent.py` — LLM classifier with deterministic offline fallback | stub |

The design intent: Tier 1 handles transient infra failures silently;
Tier 2 turns drift signals into retrain/rollback decisions; Tier 3
executes safe, pre-approved remediations (never destructive) and logs
every action for auditability.
