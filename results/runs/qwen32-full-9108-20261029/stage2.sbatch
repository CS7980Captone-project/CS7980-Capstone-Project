#!/usr/bin/env bash
# Rendered only: no job was submitted.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --partition=rtx-devel,rtx-batch
#SBATCH --account=p2026_0130_neu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --qos=normal
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --signal=B:USR1@120
#SBATCH --output=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-full-9108-20261029/logs/%x-%j.out
#SBATCH --error=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-full-9108-20261029/logs/%x-%j.err
set -euo pipefail
# exec forwards batch USR1 directly to the existing Python safe-stop handlers.
exec /home/liu_ziqu_neu/envs/pgr-aicr-gpu-20261028-cu128/bin/python -u /home/liu_ziqu_neu/prevalence-aicr-qwen-20261028/checkouts/a5463e291ae3cf45159466c7d20eccd79084b08f/scripts/prevalence_pipeline.py stage2 --run /work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-full-9108-20261029
