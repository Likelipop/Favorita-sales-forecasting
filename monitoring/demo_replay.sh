#!/usr/bin/env bash
# Demo replay driver — feeds act2 (normal) then act3 (concept_drift) batches
# through the full pipeline and evaluates drift on each window.
# Run inside the dagster container:
#   bash /opt/dagster/app/monitoring/demo_replay.sh
set -uo pipefail
cd /opt/dagster/app/orchestrator || exit 1
DAGSTER=".venv/bin/dagster asset materialize -m orchestrator.definitions"
LOG=/tmp/demo_replay.log
: > "$LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

feed() {  # $1 = scenario -> prints window_key
    cat > /tmp/feed_cfg.json <<EOF
{"ops":{"simulation_feed":{"config":{"scenario":"$1","step":null}}}}
EOF
    $DAGSTER --select simulation_feed --config /tmp/feed_cfg.json 2>&1 \
        | grep -oE 'window=[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}-[0-9]{2}-[0-9]{2}' \
        | tail -1 | cut -d= -f2
}

run_window() {  # $1 = window_key
    local w="$1"
    say "window $w: bronze+silver"
    if ! $DAGSTER --select bronze_sales,bronze_oil,silver_sales,silver_oil \
            --partition "$w" >>"$LOG" 2>&1; then
        say "FAIL bronze/silver $w"; return 1
    fi
    # gold assets MUST run one at a time — parallel steps each scan all of
    # silver on S3 and stall RustFS (issue I8)
    for asset in gold_calendar_features gold_sales_features gold_store_profile; do
        say "window $w: $asset"
        if ! $DAGSTER --select "$asset" --partition "$w" >>"$LOG" 2>&1; then
            say "FAIL $asset $w"; return 1
        fi
    done
    say "window $w: drift_evaluation"
    if ! $DAGSTER --select drift_evaluation --partition "$w" >>"$LOG" 2>&1; then
        say "FAIL drift_evaluation $w"; return 1
    fi
    say "DONE $w"
}

# --- backfill the orphaned act2 step0 partition (files fed, never ingested).
# Re-running feed with step=0 is idempotent on files but registers the
# dynamic partition the original feed never created.
say "register partition for act2 step0"
cat > /tmp/feed_cfg.json <<'EOF'
{"ops":{"simulation_feed":{"config":{"scenario":"act2_replay","step":0}}}}
EOF
$DAGSTER --select simulation_feed --config /tmp/feed_cfg.json >>"$LOG" 2>&1
say "backfill partition 2017-04-01_2017-04-07"
run_window "2017-04-01_2017-04-07" || say "backfill failed, continuing"

# --- act2_replay: remaining normal batches (steps 2..19)
for i in $(seq 1 18); do
    w=$(feed act2_replay)
    if [ -z "$w" ]; then say "act2 exhausted"; break; fi
    say "act2 next window: $w"
    run_window "$w" || { say "stopping on failure"; break; }
done

# --- act3_concept_drift: first 3 drifted batches
for i in 1 2 3; do
    w=$(feed act3_concept_drift)
    if [ -z "$w" ]; then say "act3 exhausted"; break; fi
    say "act3 next window: $w"
    run_window "$w" || { say "stopping on failure"; break; }
done

say "ALL DONE"
