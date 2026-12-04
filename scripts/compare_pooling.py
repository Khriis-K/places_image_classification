"""Compare the three jobs in a CARC pooling sweep using their single-crop validation logs."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean


@dataclass
class Score:
    epoch: int
    top1: float
    top5: float
    rate: float


def read_score(run):
    log = run / "timing.jsonl"
    if not log.is_file():
        return set(), None
    epochs = {}
    for line in log.read_text().splitlines():
        row = json.loads(line)
        epochs[row["epoch"]] = row
    if not epochs:
        return set(), None
    best = max(epochs.values(), key=lambda row: row["val_top1"])
    rate = sum(r["train_images"] for r in epochs.values()) / sum(r["train_s"] for r in epochs.values())
    return set(epochs), Score(best["epoch"], best["val_top1"], best["val_top5"], rate)


def compare_repeats(original, repeats):
    reported = {"global": 0.5670, "global-2x1": 0.5683}
    full_run = set(range(1, 11))
    differences = []
    used_reported = False
    print("Seed  Pooling       Best epoch   Val top-1   Val top-5   Train img/s")
    for seed in (0, 1, 2):
        directory = original if seed == 0 else repeats / f"seed-{seed}"
        top1 = {}
        for pooling in reported:
            epochs, score = read_score(directory / pooling)
            if epochs == full_run:
                if seed == 0 and round(100 * score.top1, 2) != round(100 * reported[pooling], 2):
                    raise ValueError(f"{directory / pooling}: best top-1 disagrees with reported seed 0")
                print(f"{seed:>4}  {pooling:<12} {score.epoch:>10} {score.top1:>11.2%} "
                      f"{score.top5:>11.2%} {score.rate:>13,.0f}")
                top1[pooling] = score.top1
            elif seed == 0:
                used_reported = True
                top1[pooling] = reported[pooling]
                print(f"{seed:>4}  {pooling:<12} {'—':>10} {reported[pooling]:>11.2%} "
                      f"{'—':>11} {'—':>13}  reported")
            else:
                print(f"{seed:>4}  {pooling:<12} pending ({len(epochs)}/10 logged epochs)")
        if top1.keys() == reported.keys():
            diff = 100 * (top1["global-2x1"] - top1["global"])
            differences.append(diff)
            print(f"      Seed {seed} top-1 difference (2×1 minus global): {diff:+.2f} pp")
        else:
            print(f"      Seed {seed} top-1 difference pending")

    if len(differences) == 3:
        print(f"Mean paired top-1 difference (seeds 0, 1, 2): {mean(differences):+.2f} pp")
    else:
        print(f"Three-seed mean pending ({len(differences)}/3 complete pairs)")
    if used_reported:
        print("Seed 0 rows marked reported use rounded sweep results. Complete timing logs supply top-5 and throughput.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path, help="scratch directory containing the three run directories")
    parser.add_argument("--repeats", type=Path, help="four-job repeat directory to pair with pooling-j2lEpFjU")
    args = parser.parse_args()
    if args.repeats is not None:
        if args.series.name != "pooling-j2lEpFjU":
            parser.error("paired mode expects pooling-j2lEpFjU as the seed-0 series")
        compare_repeats(args.series, args.repeats)
        return
    if not args.series.is_dir():
        parser.error(f"series directory does not exist: {args.series}")

    print("Pooling       Logged epochs   Best epoch   Val top-1   Val top-5   Train img/s")
    for pooling in ("global", "global-2x2", "global-2x1"):
        epochs, score = read_score(args.series / pooling)
        if score is None:
            print(f"{pooling:<13} no logged epochs")
            continue
        print(f"{pooling:<13} {len(epochs):>6}/10 {score.epoch:>12} "
              f"{score.top1:>11.2%} {score.top5:>11.2%} {score.rate:>13,.0f}")


if __name__ == "__main__":
    main()
