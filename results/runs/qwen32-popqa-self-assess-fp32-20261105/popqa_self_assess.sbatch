#!/usr/bin/env bash
# Rendered only: no job was submitted.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --partition=rtx-batch
#SBATCH --account=p2026_0130_neu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --qos=normal
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --signal=B:USR1@120
#SBATCH --output=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-popqa-self-assess-fp32-20261105/logs/%x-%j.out
#SBATCH --error=/work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-popqa-self-assess-fp32-20261105/logs/%x-%j.err
set -euo pipefail
# Background telemetry sidecar (read-only, standard library); exits with the stage process.
/home/liu_ziqu_neu/envs/pgr-aicr-gpu-20261028-cu128/bin/python -u /home/liu_ziqu_neu/prevalence-guided-rag/.aicr/checkouts/cfc878f88b51f3837e51390205dcd5ae6e12704e/src/prevalence_guided_rag/telemetry.py --run /work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-popqa-self-assess-fp32-20261105 --pid $$ --interval 30 >/dev/null 2>&1 &
# exec forwards batch USR1 directly to the existing Python safe-stop handlers.
exec /home/liu_ziqu_neu/envs/pgr-aicr-gpu-20261028-cu128/bin/python -u /home/liu_ziqu_neu/prevalence-guided-rag/.aicr/checkouts/cfc878f88b51f3837e51390205dcd5ae6e12704e/scripts/prevalence_pipeline.py popqa_self_assess --run /work/neu/p2026_0130_neu/liu_ziqu_neu/prevalence-guided-rag/runs/qwen32-popqa-self-assess-fp32-20261105
