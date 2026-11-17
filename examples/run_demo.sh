#!/usr/bin/env bash
# Steps 4-6 of the README on a slice of a universe: one batch of AFDB_DEMO_COUNT models, its
# dataset and, with AFDB_PAE=1, the PAE of the dataset's models.
#
#   AFDB_UNIVERSE=OUT/universe_k1.parquet bash examples/run_demo.sh [WORK]
#
# WORK is the workspace (default ./afdb_demo). Environment, defaults in brackets:
#   AFDB_UNIVERSE      universe Parquet written by afdb universe (required)
#   AFDB_RANK_START    first global_rank of the batch [auto: after the batches of WORK]
#   AFDB_DEMO_COUNT    models in the batch [200]
#   AFDB_CIF_DIR       CIF files you already have, imported before the download [none]
#   AFDB_PAE           1: run step 6 too [0]
#   AFDB_PAE_DIR       PAE files you already have, imported before the download [none]
#
# Needs afdb and mkdssp on PATH and, for the files not imported, network access to AlphaFold DB
# (about 26 MB of CIF files for 200 models). Each step writes WORK/logs/<step>.out and .err;
# WORK/logs/timings.tsv holds the wall time and exit code of each step.
set -uo pipefail

: "${AFDB_UNIVERSE:?set AFDB_UNIVERSE to the universe Parquet of afdb universe}"
WORK=${1:-./afdb_demo}
BATCH=$WORK/b000
LOGS=$WORK/logs
mkdir -p "$LOGS"
printf 'step\texit_code\tseconds\n' >"$LOGS/timings.tsv"

# run_step NAME COMMAND...: run with its output in WORK/logs, record wall time and exit code.
run_step() {
    local name=$1 start code seconds
    shift
    start=$(date +%s.%N)
    "$@" >"$LOGS/$name.out" 2>"$LOGS/$name.err"
    code=$?
    seconds=$(awk -v a="$start" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')
    printf '%s\t%s\t%s\n' "$name" "$code" "$seconds" >>"$LOGS/timings.tsv"
    printf '%-10s exit %s  %8ss\n' "$name" "$code" "$seconds"
    return "$code"
}

run_step prepare afdb batch prepare --universe "$AFDB_UNIVERSE" --batch-id b000 \
    --rank-start "${AFDB_RANK_START:-auto}" --count "${AFDB_DEMO_COUNT:-200}" --workspace-root "$WORK" || exit
if [ -n "${AFDB_CIF_DIR:-}" ]; then
    run_step import afdb batch import --batch-root "$BATCH" --from "$AFDB_CIF_DIR" || exit
fi
# Exit 3: transient download failures (HTTP 429 budget, 5xx...). One retry, later.
run_step run afdb batch run --batch-root "$BATCH"
code=$?
if [ "$code" -eq 3 ]; then
    sleep 600
    run_step retry afdb batch run --batch-root "$BATCH" --retry-failed || exit
elif [ "$code" -ne 0 ]; then
    exit "$code"
fi
run_step finalize afdb finalize --batch-root "$BATCH" --universe "$AFDB_UNIVERSE" --out "$WORK/dataset" || exit
if [ "${AFDB_PAE:-0}" = 1 ]; then
    run_step pae afdb pae --dataset "$WORK/dataset" ${AFDB_PAE_DIR:+--from "$AFDB_PAE_DIR"} || exit
fi
