#!/bin/bash
# LoRA readout repair from start to end for one model.
#   bash readout_repair/run.sh <qwen|llama|mistral> <run folder of that model>
# Needs in the run folder: merged.csv, probe_nopca/best_layers.csv, the folders interchange/ and rewire/ and the
# window locate/window.json that read_layers leaves there (bash read_layers/run.sh).
# A trained and evaluated variant is kept: call the script again to continue; a variant whose training was cut off
# starts again. Local weights or tokenizer: export KS_MODEL_PATH / KS_TOKENIZER before calling.
# Repetitions with other seeds (the PopQA table used seeds 0, 1, 2 of vq and vo):
#   RR_ARGS="--variants vq,vo --seeds 1,2" bash readout_repair/run.sh <model> <run folder>
set -eu
MODEL=$1
RUN=$2
cd "$(dirname "$0")/.."
for f in merged.csv probe_nopca/best_layers.csv interchange/items.csv interchange/design.json \
         rewire/design.json rewire/items.csv rewire/probes.npz rewire/readings.npz locate/window.json; do
  [ -s "$RUN/$f" ] || { echo "missing $RUN/$f"; exit 1; }
done
echo "== run  $(date '+%F %T')"                       # GPU: self-test, training and evaluation -> $RUN/readout
python -m readout_repair run --model "$MODEL" --run_dir "$RUN" ${RR_ARGS:-}
echo "== analyze  $(date '+%F %T')"                   # CPU: $RUN/readout/summary.txt
python -m readout_repair analyze --model "$MODEL" --run_dir "$RUN"
echo "== DONE $(date '+%F %T')   $RUN/readout/summary.txt"
