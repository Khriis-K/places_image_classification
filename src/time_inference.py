"""Time test-set inference of a ResNet-50 vs ResNet-152 through the same loop as src/evaluate.py.

Weights are random (torchvision, 365-class head): accuracy is meaningless, only the time matters.
Same settings as src/evaluate.py: fp16 AMP, channels-last, cudnn.benchmark, batch 256 (32 images = 320
crops with --ten-crop), all CPUs as DataLoader workers, data already extracted to node-local storage.

Two numbers per run:
  loop     wall time of evaluate.predict() over the whole test set (data loading + forward + softmax),
           the same definition as the 26 s / 139 s in docs/task6_evaluation.md, but measured after a
           warm-up pass of --warmup-batches so cuDNN autotuning is not counted.
  forward  model forward only, on a random batch already on the GPU (no data loading), scaled to the
           number of test images: the GPU-bound lower limit.

Usage: python src/time_inference.py --root $TMPDIR/places365 --arch resnet152 [--ten-crop]
"""
import argparse
import time

import torch
from torch.utils.data import DataLoader
from torchvision import models

from data import available_cpus, build_datasets
from evaluate import predict, ten_crop_transform


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="extracted dataset (scripts/extract_data.sh)")
    p.add_argument("--arch", required=True, choices=["resnet50", "resnet152"])
    p.add_argument("--ten-crop", action="store_true")
    p.add_argument("--batch-size", type=int, default=None, help="images per batch (default 256, or 32 with --ten-crop)")
    p.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: all CPUs)")
    p.add_argument("--warmup-batches", type=int, default=10)
    p.add_argument("--forward-iters", type=int, default=50, help="timed batches for the forward-only number")
    return p.parse_args()


@torch.no_grad()
def forward_only(model, batch, iters, warmup=10):
    """Seconds per batch of the model forward pass alone, input already on the GPU."""
    for _ in range(warmup):
        with torch.autocast("cuda", dtype=torch.float16):
            model(batch)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.float16):
            model(batch)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "timing is only meaningful on the GPU"
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    memory_format = torch.channels_last
    workers = available_cpus() if args.workers is None else args.workers
    batch_size = args.batch_size or (32 if args.ten_crop else 256)
    crops = 10 if args.ten_crop else 1
    mode = "10-crop" if args.ten_crop else "single-crop"

    dataset = build_datasets(args.root)["test"]
    if args.ten_crop:
        dataset.transform = ten_crop_transform()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    model = getattr(models, args.arch)(weights=None, num_classes=365)
    model.to(device, memory_format=memory_format).eval()
    print(f"{args.arch} (random weights), {torch.cuda.get_device_name()}, {len(dataset)} images, {mode}, "
          f"batch {batch_size}, {workers} workers, AMP on")

    predict(model, loader, device, True, memory_format, limit=args.warmup_batches)  # cuDNN autotuning
    torch.cuda.synchronize()
    start = time.perf_counter()
    pred = predict(model, loader, device, True, memory_format)  # ends with .cpu(), which waits for the GPU
    loop_s = time.perf_counter() - start
    n = len(pred["labels"])

    batch = torch.randn(batch_size * crops, 3, 224, 224, device=device).to(memory_format=memory_format)
    fwd_s = forward_only(model, batch, args.forward_iters) / batch_size * n

    print(f"RESULT {args.arch} {mode}: loop {loop_s:.1f} s ({n / loop_s:.0f} img/s)  "
          f"forward-only {fwd_s:.1f} s ({n / fwd_s:.0f} img/s, {n * crops / fwd_s:.0f} crops/s)")


if __name__ == "__main__":
    main()
