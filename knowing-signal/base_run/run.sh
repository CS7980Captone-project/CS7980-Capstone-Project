#!/bin/bash
# The base pipeline on the papers for one model.
#   bash base_run/run.sh <qwen|llama|mistral> <run folder of that model>
# GPU, several hours (Llama also generates an answer per paper); continues where it stopped when called again.
# BASE_ARGS="--limit 50" for a smoke test. Llama's answers are scored with the released scorer: pip install "nameparser<2"
# unidecode, and check it first with  python -m base_run validate_scorer --model llama  (CPU, a minute).
set -eu
MODEL=$1
OUT=$2
cd "$(dirname "$0")/.."
echo "== run  $(date '+%F %T')"
python -m base_run run --model "$MODEL" --out_dir "$OUT" ${BASE_ARGS:-}
echo "== DONE $(date '+%F %T')   $OUT/merged.csv, $OUT/hidden.h5"
