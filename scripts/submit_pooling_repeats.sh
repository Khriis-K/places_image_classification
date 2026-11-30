#!/bin/bash
# Run on Discovery. The original archive supplies every file used by the training jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
archive=runs/places-pooling.tar.gz
printf '%s  %s\n' a44f24a5a2e7794f67cae8e28c2ae7fcaf7afc63b80ba185f0ea7cf5774f63af "$archive" | sha256sum -c -
comparison="$PWD/scripts/compare_pooling.py"
stage=$(mktemp -d "$PWD/runs/pooling-repeat-XXXXXXXX")
series=${stage##*/}
tar -xzf "$archive" -C "$stage"
# train_1gpu.sbatch runs from SLURM_SUBMIT_DIR. Submit inside the frozen recipe.
cd "$stage/places-pooling"
mkdir -p logs
manifest="$stage/jobs.tsv"
printf 'seed\tpooling\tjob_id\trun\n' > "$manifest"
echo "Job manifest: $manifest"
scratch="/scratch1/$USER/runs"
printf 'Compare: python3 %q %q --repeats %q\n' "$comparison" "$scratch/pooling-j2lEpFjU" "$scratch/$series"
for seed in 1 2; do
    for pooling in global global-2x1; do
        run="$series/seed-$seed/$pooling"
        job=$(RUN="$run" sbatch --parsable --export=ALL --job-name="pool-$seed-$pooling" \
            slurm/train_1gpu.sbatch --seed "$seed" --pooling "$pooling" --epochs 10 --lr 0.04 --batch-size 256)
        printf '%s\t%s\t%s\t%s\n' "$seed" "$pooling" "$job" "$run" | tee -a "$manifest"
    done
done
