# Places365 Scene Classification — TAC 450 Capstone

Scene recognition on Places365-Standard (365 classes, 1.8M images) with PyTorch, trained on USC CARC Discovery.

## Layout

| Path | Contents |
|---|---|
| `src/` | Python: data loading, models, training, evaluation |
| `slurm/` | Slurm batch scripts for CARC |
| `scripts/` | One-off setup scripts (data download, env setup) |
| `docs/` | Assignment, Places paper, written answers per task |

The dataset, checkpoints, TensorBoard runs, and logs are **not** in git. They live on CARC (see below).

## Workflow

Code is edited locally and synced to CARC through git:

```bash
git push                                            # local
cd ~/places_image_classification && git pull        # CARC (OnDemand terminal or ssh)
```

Each teammate works on their own branch (e.g. `ckuizon/dev`) and merges into `main` through a pull request. Off campus, connect to the USC VPN before using CARC. OnDemand JupyterLab (https://ondemand.carc.usc.edu) is handy for terminals, TensorBoard and quick interactive checks.

Run all jobs under the course account: `--account=irahbari_1147`.

## Data on CARC

Run once from a JupyterLab terminal (or the transfer node, `hpc-transfer1.usc.edu`, if compute nodes can't reach the internet):

```bash
bash scripts/carc_download_data.sh /project2/<account>/places365
```

`myaccount` on CARC shows the project name to use for `<account>`.

## Training (single GPU)

From the repo root on CARC:

```bash
mkdir -p logs
RUN=r50_1gpu sbatch slurm/train_1gpu.sbatch
```

The job unpacks the dataset into node-local RAM, then runs `src/train.py`. Checkpoints and TensorBoard logs go to `/scratch1/$USER/runs/$RUN`. Resubmitting with the same `RUN` resumes from the last completed epoch; near the time limit the job requeues itself and resumes automatically. Extra arguments are passed through to `train.py` (e.g. `--epochs 1 --limit-train-batches 300` for a quick test).

## Spatial pooling experiments

Across three matched seeds, adding top/bottom pooling improved mean validation top-1 by 0.09 percentage points and reduced training throughput by about 0.9%. [Results by seed](docs/pooling_results.md)

From a checkout containing these changes on the CARC Discovery login node, run:

```bash
bash scripts/submit_pooling.sh
```

The launcher submits three independent one-V100 jobs. Each fine-tunes the same ImageNet V2 ResNet-50 for 10 epochs with peak LR 0.04, batch 256, seed 0, and the baseline augmentation and cosine schedule. It uses the same Python environment and dataset path as the single-GPU job above. Set `PY` to your training environment's Python executable if needed.

| Pooling | Input to the 365-class linear layer | Features |
|---|---|---:|
| `global` | Whole-map average | 2,048 |
| `global-2x2` | Whole-map average plus four quadrant averages | 10,240 |
| `global-2x1` | Whole-map average plus top and bottom averages | 6,144 |

Horizontal flips preserve the top and bottom regions and exchange the left and right quadrants. Adaptive average pooling on the 7×7 feature map includes the middle row or column in both adjacent bins along a split axis. The regional classifier weights start at zero and learn from the first update. All three heads start with the same global weights and bias. Adding regions also increases the classifier's parameter count.

Each submission prints the job IDs, saves them under `runs/pooling-*/jobs.tsv`, and prints the comparison command for its unique scratch directory. Run that command to see the best internal validation top-1, top-5 from the same epoch, and average training throughput. Check that all three rows have 10 logged epochs before comparing final scores. The historical one-V100 reference is **56.70% top-1 / 86.65% top-5**. [Baseline results](docs/task4_training.md)

To resume an interrupted job, use its exact `run` and `pooling` entries from the manifest, for example `RUN=pooling-XXXXXXXX/global-2x1 sbatch slurm/train_1gpu.sbatch --pooling global-2x1`. The training defaults match the sweep. Each run also saves its own `best.pt`, which `src/evaluate.py` can load for per-image comparisons with `--split val`.

## Task 9 profiling

Run `bash scripts/submit_task9.sh` on CARC Discovery to compare FP32, mixed precision and channels-last training on 1, 2, 4 and 8 V100s with the Task 8 node layouts. A dependent collector packages the validation accuracy, throughput, PyTorch traces and GPU utilization samples with a Markdown report. [Submission and retrieval instructions](docs/task9_profiling.md) · [Task 9 results (Word)](docs/Task9_Performance_Report.docx)
