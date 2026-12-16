#!/usr/bin/env bash
# Rendered only: no job was submitted.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --partition=cpu
#SBATCH --account=p2026_0130_neu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --qos=normal
#SBATCH --signal=B:USR1@120
#SBATCH --output=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-score-full-v2-20261104/logs/%x-%j.out
#SBATCH --error=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-score-full-v2-20261104/logs/%x-%j.err
set -euo pipefail
# Background telemetry sidecar (read-only, standard library); exits with the stage process.
/home/liu_ziqu_neu/envs/pgr-aicr-cpu-20261104/bin/python -u /home/liu_ziqu_neu/prevalence-guided-rag/.aicr/checkouts/6cf473c164f7a0bf31c46494eda01cac8adf1b79/src/prevalence_guided_rag/telemetry.py --run /work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-score-full-v2-20261104 --pid $$ --interval 30 >/dev/null 2>&1 &
# exec forwards batch USR1 directly to the existing Python safe-stop handlers.
exec /home/liu_ziqu_neu/envs/pgr-aicr-cpu-20261104/bin/python -u /home/liu_ziqu_neu/prevalence-guided-rag/.aicr/checkouts/6cf473c164f7a0bf31c46494eda01cac8adf1b79/scripts/prevalence_pipeline.py score --run /work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-score-full-v2-20261104
