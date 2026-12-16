#!/usr/bin/env bash
# Rendered only: no job was submitted.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --partition=cpu
#SBATCH --account=p2026_0130_neu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --qos=normal
#SBATCH --signal=B:USR1@120
#SBATCH --output=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-fixed-ridge-20261029-continue01/logs/%x-%j.out
#SBATCH --error=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-fixed-ridge-20261029-continue01/logs/%x-%j.err
set -euo pipefail
# exec forwards batch USR1 directly to the existing Python safe-stop handlers.
exec /home/liu_ziqu_neu/envs/pgr-aicr-cpu-20261028/bin/python -u /home/liu_ziqu_neu/prevalence-aicr-qwen-20261028/checkouts/a5463e291ae3cf45159466c7d20eccd79084b08f/scripts/prevalence_pipeline.py stage4 --run /work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-fixed-ridge-20261029-continue01 --resume --selection-only
