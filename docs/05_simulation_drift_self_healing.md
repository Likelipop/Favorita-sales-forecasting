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

## Monitoring (implemented)

- `monitoring/evidently/drift_report.py` — per-feature **PSI** (numeric
  quantile bins + categorical frequency PSI) and **KS test** against a
  *trailing 28-day reference window*, plus **trailing RMSLE** scored by
  the current `@champion` pyfunc on windows that have ground truth.
  Output: `data/monitoring/drift_report_<window>.json` + canonical
  `drift_report.json`.
- `monitoring/evidently/prometheus_exporter.py` — reads the latest report
  and exposes `favorita_dataset_drift_score`,
  `favorita_drifted_features_count`, `favorita_trailing_rmsle`, and
  `favorita_drift_report_age_seconds` on `:8001` for Prometheus
  (compose profile `observability`).
- `defs/monitoring/drift_evaluation.py` — Dagster asset (window-partitioned)
  that runs the report per fed batch; `defs/monitoring/checks.py` —
  asset check that fails at `score >= 0.15` or `>= 3` drifted features.
- `defs/sensors/drift_retrain_sensor.py` — on a breached window launches
  `drift_alert`, which appends an incident to
  `data/monitoring/incidents.jsonl`. **Retrain stays manual** — the human
  gate is deliberate (see Self-Healing below).
- Grafana dashboard `Favorita MLOps Overview` auto-provisioned under
  `monitoring/grafana/provisioning/dashboards/`.

### Design decisions worth knowing

- **No `evidently` dependency.** PSI + KS over ~20 features is ~150 lines
  of numpy/scipy/polars — all already dependencies. Evidently's report
  stack was heavier than the signal we need.
- **Trailing reference, not the training baseline.** Level features
  (oil price, promotion intensity) legitimately differ across years —
  vs the 4-year baseline every batch false-alarms (measured: score 0.833
  on same-regime val data). Drift means *changed vs recent past*.
- **Calendar features excluded.** `day_of_month`, `weekday`, holiday
  flags etc. are deterministic given the date — comparing them across
  windows is guaranteed noise.
- **`MIN_SUPPORT=50`.** Sparse date-level features (the weekly oil index
  has ~5 distinct values per window) produce PSI noise, not signal —
  they are skipped, not scored.
- **KS test needs an effect-size gate.** At n≈300k rows the p-value is
  ~0 for *any* difference; `ks_statistic > 0.15` is required in addition
  to `p < 0.01`.
- **Concept drift is caught by RMSLE, not marginals.** The
  `concept_drift` regime changes P(y|X) — feature distributions may stay
  similar while predictions degrade; `trailing_rmsle` is the signal that
  sees it.

## Self-Healing Tiers

| Tier | Mechanism | Status |
|------|-----------|--------|
| 1 — Retry | `INFRA_RETRY_POLICY` (exponential backoff + jitter, 3 retries) on all compute/infra assets — `defs/self_healing/retry_policies.py` | **implemented** |
| 2 — Sensors | `failure_healing_sensor` records FAILED/CANCELED runs to `incidents.jsonl`; `drift_retrain_sensor` alerts on drift breaches → `drift_alert` incident | **implemented (record + alert only)** |
| 3 — Playbooks | `self_healer/playbooks.py`, `triage_agent.py`, `agentic_triage` asset — deterministic rule-based triage with audit log; LLM hook optional | **designed, stub** |

The implemented loop is deliberately human-in-the-loop: Tier 1 absorbs
transient infra failures silently; Tier 2 turns drift/failure signals
into durable incident records and Dagster-visible alerts; the retrain or
rollback decision stays a human action. Auto-retrain was rejected for
this deployment because the 2.6 GB Docker VM cannot safely run the arena
concurrently with serving — and because promotion deserves a reviewer
eye anyway.
