#!/bin/bash
# Inference time of ResNet-50 vs ResNet-152 (random weights) on the test set, single-crop and 10-crop,
# all on the same V100 node, through src/evaluate.py's loop (src/time_inference.py). From the repo root:
#   mkdir -p logs && sbatch slurm/time_inference.sbatch
# Results: grep RESULT logs/places-time-<jobid>.out
#SBATCH --job-name=places-time
#SBATCH --account=irahbari_1147
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

PY="${PY:-$HOME/.conda/envs/torch-env/bin/python}"
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

bash scripts/extract_data.sh /project2/irahbari_1147/places365 "$TMPDIR/places365"  # not timed

for arch in resnet50 resnet152; do
    for crop in "" --ten-crop; do
        echo; echo "=== $arch ${crop:-single-crop} ==="
        "$PY" src/time_inference.py --root "$TMPDIR/places365" --arch "$arch" $crop
    done
done
echo; grep -h RESULT "logs/places-time-$SLURM_JOB_ID.out" || true
