#!/usr/bin/env bash
# Rendered only: no job was submitted.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --partition=cpu
#SBATCH --account=p2026_0130_neu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --qos=normal
#SBATCH --signal=B:USR1@300
#SBATCH --output=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-popqa-t-transfer-20261105/logs/%x-%j.out
#SBATCH --error=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-popqa-t-transfer-20261105/logs/%x-%j.err
set -euo pipefail
# Background telemetry sidecar (read-only, standard library); exits with the stage process.
/home/liu_ziqu_neu/envs/pgr-aicr-cpu-20261104/bin/python -u /home/liu_ziqu_neu/prevalence-guided-rag/.aicr/checkouts/19b9a036fa8848b06a0eda0d64aa27019ceedb78/src/prevalence_guided_rag/telemetry.py --run /work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-popqa-t-transfer-20261105 --pid $$ --interval 30 >/dev/null 2>&1 &
# exec forwards batch USR1 directly to the existing Python safe-stop handlers.
exec /home/liu_ziqu_neu/envs/pgr-aicr-cpu-20261104/bin/python -u /home/liu_ziqu_neu/prevalence-guided-rag/.aicr/checkouts/19b9a036fa8848b06a0eda0d64aa27019ceedb78/scripts/prevalence_pipeline.py popqa_t_transfer --run /work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-popqa-t-transfer-20261105
