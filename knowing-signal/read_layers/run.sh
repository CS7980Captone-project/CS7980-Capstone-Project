#!/bin/bash
# Read layers from start to end for one model.
#   bash read_layers/run.sh <qwen|llama|mistral> <run folder of that model>
# Needs in the run folder: merged.csv, probe_nopca/best_layers.csv.
# The swap step continues where it stopped when called again. Local weights or tokenizer: export KS_MODEL_PATH /
# KS_TOKENIZER before calling. fc_states.npy is large (layers x questions x dimensions, float16; Llama about 19 GB).
set -eu
MODEL=$1
RUN=$2
cd "$(dirname "$0")/.."
for f in merged.csv probe_nopca/best_layers.csv; do
  [ -s "$RUN/$f" ] || { echo "missing $RUN/$f"; exit 1; }
done
echo "== pairs  $(date '+%F %T')"                     # CPU, seconds
python -m read_layers pairs --model "$MODEL" --run_dir "$RUN"
echo "== states  $(date '+%F %T')"                    # GPU: '?' states of the decision prompt
[ -s "$RUN/interchange/fc_states.npy" ] || python -m read_layers states --model "$MODEL" --run_dir "$RUN"
echo "== fit  $(date '+%F %T')"                       # CPU: the readings, every layer, two sets of training questions
python -m read_layers fit --model "$MODEL" --run_dir "$RUN"
echo "== swap  $(date '+%F %T')"                      # GPU: one-layer swaps; the decision on the random sample
python -m read_layers swap --model "$MODEL" --run_dir "$RUN"
echo "== analyze  $(date '+%F %T')"                   # CPU: $RUN/locate/summary.txt
python -m read_layers analyze --model "$MODEL" --run_dir "$RUN"
echo "== DONE $(date '+%F %T')   $RUN/locate/summary.txt"
