#!/usr/bin/env bash
# Reproduce the demonstration run of examples/README.md: one batch of the first 200 models of
# the production universe, finalized into a dataset manifest and split into train/val/test.
#
#   AFDB_UNIVERSE=OUT/afdb_production_model_universe_avgplddt_gt85.parquet \
#       bash examples/run_demo.sh [WORK]
#
# WORK is the workspace root (default ./afdb_demo). Environment, defaults in brackets:
#   AFDB_UNIVERSE           universe Parquet written by `afdb universe` (required)
#   AFDB_UNIVERSE_MANIFEST  its production_universe_manifest.json [next to AFDB_UNIVERSE]
#   AFDB_DEMO_COUNT         models in the batch [200]
#   AFDB_BATCH_ID           batch id [b000]
#   MMSEQS, FOLDSEEK        executables of the split audit [mmseqs, foldseek]
#   AFDB_THREADS            threads of the split searches [8]
#   AFDB_SOURCE_COMMIT      commit recorded by finalize [git rev-parse --short HEAD]
#   AFDB_ACCEPT_TRANSIENT   1: accept the transient download failures left after the retry [0]
#
# Needs network access to AlphaFold DB (about 50 MB of CIF files for 200 models), `afdb` and
# `mkdssp` on PATH. Every command writes WORK/logs/<step>.out and .err; WORK/logs/timings.tsv
# holds the wall time and exit code of each step.
set -uo pipefail

: "${AFDB_UNIVERSE:?set AFDB_UNIVERSE to the production universe Parquet}"
UNIVERSE_MANIFEST=${AFDB_UNIVERSE_MANIFEST:-$(dirname "$AFDB_UNIVERSE")/production_universe_manifest.json}
COUNT=${AFDB_DEMO_COUNT:-200}
BATCH_ID=${AFDB_BATCH_ID:-b000}
MMSEQS=${MMSEQS:-mmseqs}
FOLDSEEK=${FOLDSEEK:-foldseek}
THREADS=${AFDB_THREADS:-8}
SOURCE_COMMIT=${AFDB_SOURCE_COMMIT:-$(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null || echo unknown)}
WORK=${1:-./afdb_demo}
BATCH=$WORK/$BATCH_ID
LOGS=$WORK/logs

mkdir -p "$LOGS"
printf 'step\texit_code\tseconds\n' >"$LOGS/timings.tsv"

# run_step NAME COMMAND...: run with its output in WORK/logs, record wall time and exit code.
run_step() {
    local name=$1 start end code seconds
    shift
    start=$(date +%s.%N)
    "$@" >"$LOGS/$name.out" 2>"$LOGS/$name.err"
    code=$?
    end=$(date +%s.%N)
    seconds=$(awk -v a="$start" -v b="$end" 'BEGIN { printf "%.1f", b - a }')
    printf '%s\t%s\t%s\n' "$name" "$code" "$seconds" >>"$LOGS/timings.tsv"
    printf '%-10s exit %s  %8ss\n' "$name" "$code" "$seconds"
    return "$code"
}

# Permanent download and parse failures recorded in batch_manifest.json (0 when none). Parse
# failures and definitive download failures (model absent from AlphaFold DB) become exclusions
# and the batch completes; transient download failures (HTTP 429, 5xx, timeouts...) keep it from
# completing: `afdb batch run` exits 3. Either way the failures are retried once.
permanent_failures() {
    python -c 'import json, sys
print((json.load(open(sys.argv[1])).get("permanent_failures") or {}).get("total", 0))' \
        "$BATCH/batch_manifest.json"
}

run_step prepare afdb batch prepare --universe "$AFDB_UNIVERSE" --batch-id "$BATCH_ID" \
    --rank-start auto --count "$COUNT" --workspace-root "$WORK" || exit
run_step batch_run afdb batch run --batch-root "$BATCH"
code=$?
failures=$(permanent_failures) || exit
if [ "$failures" -gt 0 ]; then
    accept=()
    [ "${AFDB_ACCEPT_TRANSIENT:-0}" = 1 ] && accept=(--accept-transient-failures)
    echo "$failures permanent failures: one retry ${accept[*]}"
    run_step batch_retry afdb batch run --batch-root "$BATCH" --retry-failed "${accept[@]}" || exit
elif [ "$code" -ne 0 ]; then
    exit "$code"
fi
run_step finalize afdb batch finalize --batch-manifest "$BATCH/batch_manifest.json" \
    --production-universe-manifest "$UNIVERSE_MANIFEST" --output "$WORK/dataset_manifest.json" \
    --source-commit "$SOURCE_COMMIT" || exit
run_step split afdb split --universe "$AFDB_UNIVERSE" --out "$WORK/split" --batch-root "$BATCH" \
    --mmseqs "$MMSEQS" --foldseek "$FOLDSEEK" --threads "$THREADS" || exit
cat "$LOGS/batch_run.out"
[ ! -f "$LOGS/batch_retry.out" ] || cat "$LOGS/batch_retry.out"
