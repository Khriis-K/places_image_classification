# Repeat the Places365 top/bottom pooling comparison

Upload `places-pooling-repeats.tar.gz` to your Discovery home directory. Use the same training environment as the completed sweep.

```bash
cd ~
tar -xzf places-pooling-repeats.tar.gz
cd places-pooling-repeats
bash scripts/submit_pooling_repeats.sh
```

The launcher verifies the original seed-0 bundle by SHA-256, extracts it into a unique directory, and submits four independent one-V100 jobs from that copy. Keep the extracted directories in place until all jobs finish. The original trainer fixes the stratified split at seed 0 and takes the training seed separately. Each seed (1 and 2) gets a global head and a global + 2×1 head, with 10 epochs, LR 0.04, batch 256, and the original optimizer, augmentation, and evaluation settings. The default Python is `$HOME/.conda/envs/torch-env/bin/python`; an exported `PY` overrides it as in the original job.

The launcher prints the job manifest path and the exact comparison command. The manifest records each seed, head, Slurm job ID, and scratch run name. Slurm output goes to `runs/pooling-repeat-XXXXXXXX/places-pooling/logs/` under the upload directory. Checkpoints and timing logs go to `/scratch1/$USER/runs/pooling-repeat-XXXXXXXX/seed-{1,2}/{global,global-2x1}/`. Each submission creates a fresh series.

## Read the paired results

Run the printed command from the login node. It reads only the two specified heads from each seed. The seed-0 source is `/scratch1/$USER/runs/pooling-j2lEpFjU`. Its reported validation top-1 scores were 56.70% (global), 56.83% (global + 2×1), and 56.67% (global + 2×2). The first two give a paired difference of +0.13 percentage points.

For each completed run, the script selects the epoch with the highest validation top-1, prints top-5 from that epoch, and divides total training images by total training seconds over all ten epochs for throughput. It computes each difference as 2×1 minus global, then takes the arithmetic mean of the three seed differences. It uses full-precision logs when available. If the old seed-0 logs are unavailable, it uses the supplied rounded top-1 values and leaves the missing metrics blank. The three-seed mean stays pending until both heads at seeds 1 and 2 have ten logged epochs.

The frozen training source is `runs/places-pooling.tar.gz` (SHA-256 `a44f24a5a2e7794f67cae8e28c2ae7fcaf7afc63b80ba185f0ea7cf5774f63af`). The independent Grad-CAM/occlusion analysis at `703d981` uses a trained checkpoint for inference. All inputs to this comparison are single-crop internal validation results from the pooling sweeps.
