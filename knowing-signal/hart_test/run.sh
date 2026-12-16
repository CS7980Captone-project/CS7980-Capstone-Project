#!/bin/bash
# Hart test from start to end for one model (after probe/run.sh: analyze needs <run folder>/probe/scores.npz).
#   bash hart_test/run.sh <qwen|llama|mistral> <run folder of that model>
set -eu
MODEL=$1
RUN=$2
cd "$(dirname "$0")/.."
for f in merged.csv probe/scores.npz; do [ -s "$RUN/$f" ] || { echo "missing $RUN/$f"; exit 1; }; done
echo "== items  $(date '+%F %T')"
python -m hart_test items --model "$MODEL" --run_dir "$RUN"
echo "== run  $(date '+%F %T')"                        # GPU: four options in four orders per question
python -m hart_test run --model "$MODEL" --run_dir "$RUN"
echo "== analyze  $(date '+%F %T')"
python -m hart_test analyze --model "$MODEL" --run_dir "$RUN"
echo "== DONE $(date '+%F %T')   $RUN/hart/summary.txt"
