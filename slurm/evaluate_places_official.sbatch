#!/bin/bash
# Same-pipeline baseline: the Places authors' released ResNet-50 (resnet50_places365.pth.tar, trained on
# Places365-Standard by CSAILVision/places365) through our src/evaluate.py on our test set, single-crop
# and 10-crop. The class order of its output is fixed on load (src/evaluate.py, flattened_order).
# Download the weights first (see docs/task6_evaluation.md), then from the repo root:
#   mkdir -p logs && sbatch slurm/evaluate_places_official.sbatch
#SBATCH --job-name=places-eval-official
#SBATCH --account=irahbari_1147
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

PY="${PY:-$HOME/.conda/envs/torch-env/bin/python}"
WEIGHTS="${WEIGHTS:-/scratch1/$USER/places_official/resnet50_places365.pth.tar}"
OUT="$SLURM_SUBMIT_DIR/logs/task6"
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

bash scripts/extract_data.sh /project2/irahbari_1147/places365 "$TMPDIR/places365"
cp "$WEIGHTS" "$TMPDIR/official.pth.tar"

for crop in single 10crop; do
    name=places_official_r50; args=()
    [ "$crop" = 10crop ] && { name=${name}_10crop; args=(--ten-crop); }
    echo; echo "=== $name ==="
    "$PY" src/evaluate.py --root "$TMPDIR/places365" --checkpoint "$TMPDIR/official.pth.tar" --places-official \
        --out "$OUT" --name "$name" "${args[@]}"
done
ls -l "$OUT"
