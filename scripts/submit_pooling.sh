#!/bin/bash
# Submit three matched ResNet-50 jobs on CARC Discovery.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs runs
manifest_dir=$(mktemp -d "runs/pooling-XXXXXXXX")
series=${manifest_dir##*/}
echo "Job manifest: $manifest_dir/jobs.tsv"
printf 'pooling\tjob_id\trun\n' > "$manifest_dir/jobs.tsv"
for pooling in global global-2x2 global-2x1; do
    run="$series/$pooling"
    job=$(RUN="$run" sbatch --parsable --job-name="r50-$pooling" slurm/train_1gpu.sbatch \
        --pooling "$pooling" --lr 0.04 --epochs 10 --batch-size 256 --seed 0)
    printf '%s\t%s\t%s\n' "$pooling" "$job" "$run" | tee -a "$manifest_dir/jobs.tsv"
done
echo "Compare validation scores: python3 scripts/compare_pooling.py /scratch1/$USER/runs/$series"
