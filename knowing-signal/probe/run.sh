#!/bin/bash
# Probe from start to end for one model.
#   bash probe/run.sh <qwen|llama|mistral> <run folder of that model>
# Needs in the run folder: merged.csv (and probe_nopca/best_layers.csv for the three models of the paper: the main
# probe layer every experiment uses; written by fit when missing). hidden.h5 is large (questions x layers x dimensions,
# float16; Llama about 14 GB). fit on every layer is a long CPU job (Llama: hours); PROBE_LAYERS="34" fits one layer.
set -eu
MODEL=$1
RUN=$2
cd "$(dirname "$0")/.."
[ -s "$RUN/merged.csv" ] || { echo "missing $RUN/merged.csv"; exit 1; }
echo "== states  $(date '+%F %T')"                    # GPU: '?' states of the plain prompt -> $RUN/hidden.h5
python -m probe states --model "$MODEL" --run_dir "$RUN"
echo "== fit  $(date '+%F %T')"                       # CPU: probes at every layer, folds by subject -> $RUN/probe
python -m probe fit --model "$MODEL" --run_dir "$RUN" --layers "${PROBE_LAYERS:-}"
echo "== mlp  $(date '+%F %T')"                       # GPU, appendix: MLP against the linear probe
python -m probe mlp --model "$MODEL" --run_dir "$RUN"
python -m probe analyze --model "$MODEL" --run_dir "$RUN"
echo "== DONE $(date '+%F %T')   $RUN/probe/summary.txt"
