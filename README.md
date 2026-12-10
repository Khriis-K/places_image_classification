# Places365 Scene Classification — TAC 450 Capstone

Scene recognition on Places365-Standard (365 classes, 1.8M images) with PyTorch, trained on USC CARC Discovery.

**Project page:** https://khriis-k.github.io/places_image_classification/ · [Paper (PDF)](https://khriis-k.github.io/places_image_classification/paper.pdf) · [Slides (PDF)](slides/slides.pdf)

## Results

- **Accuracy:** an ImageNet-pretrained ResNet-50, fine-tuned for 10 epochs, reaches **56.5% top-1 / 86.6% top-5** on the official Places365 validation set (57.2% / 87.1% with 10-crop averaging).
- **Fair baseline:** run through the same evaluation code, the Places authors' released ResNet-50 scores 55.5% / 85.8%, about 1 point lower.
- **Speed:** mixed precision and channels-last memory layout make training **3.1× faster** on one V100. Distributed data parallel on **8 GPUs across 4 nodes** cuts a 10-epoch run from 4 h 25 min to 37 min (**7.2×**, 90% efficiency) with no change in accuracy.

Details are in the paper and in `docs/task*.md`.

## Layout

| Path | Contents |
|---|---|
| `src/` | Python: data loading, models, training, evaluation |
| `slurm/` | Slurm batch scripts for CARC |
| `scripts/` | One-off setup scripts (data download, env setup) |
| `tests/` | Unit tests for the metric and evaluation code (`python -m pytest tests`) |
| `slides/` | Final presentation (`index.html`, exported to `slides.pdf`) |
| `docs/` | Assignment, Places paper, written answers per task; `index.html` and `paper.pdf` are the GitHub Pages site |
| `docs/paper/` | LaTeX source of the final report (NeurIPS 2026 template) and its figures |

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

## Training (multiple GPUs and nodes)

`slurm/train_ddp.sbatch` runs the same training with PyTorch distributed data parallel. The default is 2 nodes × 2 V100s; change the layout with `--nodes`:

```bash
RUN=r50_ddp_4n8g sbatch --nodes=4 slurm/train_ddp.sbatch   # 8 GPUs on 4 nodes
```

Each GPU keeps a batch of 256, and `train.py` scales the learning rate with the global batch. See `docs/task7_distributed.md` and `docs/task8_scaling.md`.

## Evaluation

```bash
sbatch slurm/evaluate.sbatch                   # our models, single-crop and 10-crop, on the test set
sbatch slurm/evaluate_places_official.sbatch   # the Places authors' released ResNet-50, same pipeline
```

Predictions are written to `logs/task6/`; `src/plot_evaluation.py` draws the figures. See `docs/task6_evaluation.md`.
