"""Places365: compare Grad-CAM-guided occlusion with control masks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Save figures without needing a desktop window.
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# 1. Experimental settings: change these to scale up the experiment.
MASK_FRACTIONS = [0.10, 0.20, 0.30, 0.40]
RANDOM_TRIALS = 5
SEED = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
STRATEGIES = ['High relevance', 'Low relevance', 'Random', 'Center']

# Match the team's evaluation preprocessing, not training augmentation.
preprocess = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)
])


def load_model(checkpoint_path, device):
    # Reconstruct the architecture, then load the already trained weights.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 365)
    model.load_state_dict(checkpoint['model'])
    return model.to(device).eval()


def get_probabilities(model, tensor):
    # No gradients are needed for ordinary inference.
    with torch.no_grad():
        return torch.softmax(model(tensor), dim=1)


def find_regions(heatmap, size):
    # Average pooling with stride 1 slides a square across EVERY valid
    # position in the heatmap. Each output value is that square's mean relevance.
    heat = torch.from_numpy(heatmap).float()[None, None, :, :]
    scores = F.avg_pool2d(heat, kernel_size=size, stride=1)[0, 0].numpy()
    # Convert the flattened maximum/minimum index into (row, column).
    high_y, high_x = np.unravel_index(scores.argmax(), scores.shape)
    low_y, low_x = np.unravel_index(scores.argmin(), scores.shape)
    return (int(high_x), int(high_y)), (int(low_x), int(low_y)), scores


def apply_mask(tensor, x, y, size):
    # Clone so the original image stays unchanged for every experiment.
    masked = tensor.clone()
    # [batch, RGB channels, rows, columns]. Zero in normalized space
    # represents the ImageNet mean color, not black.
    masked[:, :, y:y+size, x:x+size] = 0
    return masked


def tensor_to_image(tensor):
    # Reverse normalization, then convert CHW to HWC for Matplotlib.
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    rgb = (tensor[0].detach().cpu() * std + mean).clamp(0, 1)
    return rgb.permute(1, 2, 0).numpy()


def record(probs, filename, actual_id, original_id, baseline, names,
           strategy, fraction=0.0, area=0.0, trial=0, x=None, y=None,
           size=0, relevance=None):
    # Always compare the SAME original class, even when the prediction changes.
    new_id = int(probs.argmax(dim=1).item())
    original_score = probs[0, original_id].item()
    actual_score = probs[0, actual_id].item()
    return dict(filename=filename, strategy=strategy, mask_fraction=fraction,
                actual_mask_fraction=area, trial=trial, mask_x=x, mask_y=y,
                mask_size=size, masked_region_relevance=relevance,
                actual_category=names[actual_id], original_category=names[original_id],
                predicted_category=names[new_id], confidence=probs[0, new_id].item(),
                original_class_probability=original_score,
                actual_class_probability=actual_score,
                probability_drop_pp=100*(baseline[0, original_id].item()-original_score),
                actual_probability_drop_pp=100*(baseline[0, actual_id].item()-actual_score),
                top1_correct=int(new_id == actual_id),
                top5_correct=int(actual_id in probs.topk(5, dim=1).indices[0].tolist()),
                prediction_changed=int(new_id != original_id))


def save_example(tensor, heatmap, examples, filename, output):
    # Show the original, its heatmap, and one example of each 20% mask.
    fig, axes = plt.subplots(1, 6, figsize=(19, 4))
    rgb = tensor_to_image(tensor)
    axes[0].imshow(rgb); axes[0].set_title('Baseline')
    axes[1].imshow(rgb); axes[1].imshow(heatmap, cmap='jet', alpha=.45, vmin=0, vmax=1)
    axes[1].set_title('Grad-CAM')
    for ax, strategy in zip(axes[2:], STRATEGIES):
        masked, result = examples[strategy]
        ax.imshow(tensor_to_image(masked))
        ax.set_title(f"{strategy}\nDrop: {result['probability_drop_pp']:.1f} pp")
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'{filename} | 20% masking (random trial 1)')
    fig.tight_layout()
    fig.savefig(output / f'{Path(filename).stem}_masks.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='models/best.pt')
    parser.add_argument('--root', default='places365_sample')
    parser.add_argument('--out', default='robustness_output')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    root, output = Path(args.root), Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    model = load_model(args.checkpoint, device)
    print('Model loaded on', device)
    # Metadata dictionaries let me look up class names and labels directly.
    categories = pd.read_csv(root/'categories_places365.txt', sep=r'\s+',
                             header=None, names=['category', 'class_id'])
    labels = pd.read_csv(root/'places365_val.txt', sep=r'\s+',
                         header=None, names=['filename', 'class_id'])
    names = dict(zip(categories.class_id, categories.category))
    actual_labels = {Path(f).name: int(i) for f, i in zip(labels.filename, labels.class_id)}
    paths = sorted((root/'val_256').glob('*.jpg'))[:args.limit]
    if not paths:
        raise FileNotFoundError(f'No JPG images in {root / "val_256"}')
    rng = np.random.default_rng(SEED)
    rows, skipped = [], []

    # 2. Loop over images. Generate Grad-CAM once per ORIGINAL image.
    with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        for index, path in enumerate(paths):
            actual_id = actual_labels[path.name]
            with Image.open(path) as image:
                tensor = preprocess(image.convert('RGB')).unsqueeze(0).to(device)
            baseline = get_probabilities(model, tensor)
            original_id = int(baseline.argmax(dim=1).item())
            heatmap = cam(input_tensor=tensor,
                          targets=[ClassifierOutputTarget(original_id)])[0]
            print(f'[{index+1}/{len(paths)}] {path.name}: {names[original_id]}')
            # A flat or invalid heatmap cannot distinguish high and low relevance.
            # Exclude it from ALL paired conditions and report the exclusion.
            if not np.isfinite(heatmap).all() or np.ptp(heatmap) <= 1e-8:
                skipped.append({'filename': path.name, 'reason': 'Flat or invalid CAM'})
                continue
            rows.append(record(baseline, path.name, actual_id, original_id,
                               baseline, names, 'Baseline'))
            height, width = heatmap.shape
            examples = {}

            # 3. Test the same mask area under all four strategies.
            for fraction in MASK_FRACTIONS:
                size = int(np.sqrt(height * width * fraction))
                area = size**2 / (height*width)
                high, low, scores = find_regions(heatmap, size)
                positions = [('High relevance', 1, *high),
                             ('Low relevance', 1, *low),
                             ('Center', 1, (width-size)//2, (height-size)//2)]
                # Sample random positions independently. Overlap is allowed:
                # excluding high-relevance regions would bias the random control.
                for trial in range(1, RANDOM_TRIALS+1):
                    x = int(rng.integers(0, width-size+1))
                    y = int(rng.integers(0, height-size+1))
                    positions.append(('Random', trial, x, y))
                # Batch the eight modified images in one forward pass.
                masked = [apply_mask(tensor, x, y, size) for _, _, x, y in positions]
                predictions = get_probabilities(model, torch.cat(masked, dim=0))
                for j, (strategy, trial, x, y) in enumerate(positions):
                    result = record(predictions[j:j+1], path.name, actual_id,
                                    original_id, baseline, names, strategy,
                                    fraction, area, trial, x, y, size, float(scores[y,x]))
                    rows.append(result)
                    if fraction == 0.20 and trial == 1:
                        examples[strategy] = (masked[j], result)
            # Save example figures for the first ten valid images only.
            if index < 10:
                save_example(tensor, heatmap, examples, path.name, output)

    pd.DataFrame(skipped, columns=['filename', 'reason']).to_csv(output/'skipped_images.csv', index=False)
    if not rows:
        raise RuntimeError('No valid CAMs; see skipped_images.csv')
    df = pd.DataFrame(rows)
    df.to_csv(output/'robustness_results.csv', index=False)

    # 4. Average the five random trials WITHIN each image first.
    # Otherwise random masking would count each image five times in comparisons.
    metrics = ['probability_drop_pp', 'actual_probability_drop_pp',
               'original_class_probability', 'actual_class_probability',
               'top1_correct', 'top5_correct', 'prediction_changed']
    per_image = df.groupby(['filename', 'strategy', 'mask_fraction'], as_index=False)[metrics].mean()
    per_image.to_csv(output/'per_image_results.csv', index=False)
    summary = per_image.groupby(['strategy', 'mask_fraction'])[metrics].mean().reset_index()
    summary['n_images'] = per_image.groupby(['strategy', 'mask_fraction']).size().to_numpy()
    summary.to_csv(output/'robustness_summary.csv', index=False)

    # Paired comparison: positive difference means targeted masking caused
    # a larger drop than the average random mask on the SAME image.
    pivot = per_image[per_image.strategy != 'Baseline'].pivot(
        index=['filename', 'mask_fraction'], columns='strategy', values='probability_drop_pp')
    pivot['high_minus_random_pp'] = pivot['High relevance'] - pivot['Random']
    pivot['high_minus_low_pp'] = pivot['High relevance'] - pivot['Low relevance']
    pivot['high_minus_center_pp'] = pivot['High relevance'] - pivot['Center']
    pivot.to_csv(output/'paired_comparisons.csv')

    # 5. Plot how the mean probability drop and accuracy change with mask size.
    for metric, ylabel, name, scale in [
        ('probability_drop_pp', 'Mean original-class probability drop (pp)', 'probability_drop.png', 1),
        ('top1_correct', 'Top-1 accuracy (%)', 'top1_accuracy.png', 100),
        ('top5_correct', 'Top-5 accuracy (%)', 'top5_accuracy.png', 100)]:
        fig, ax = plt.subplots(figsize=(8, 5))
        base = summary[summary.strategy == 'Baseline'][metric].iloc[0]
        for strategy in STRATEGIES:
            part = summary[summary.strategy == strategy].sort_values('mask_fraction')
            ax.plot([0]+(part.mask_fraction*100).tolist(),
                    [base*scale]+(part[metric]*scale).tolist(), marker='o', label=strategy)
        ax.set_xlabel('Nominal masked image area (%)')
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 10, 20, 30, 40]); ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(output/name, dpi=180); plt.close(fig)
    print('\n', summary.to_string(index=False))
    print(f'\nProcessed {len(paths)-len(skipped)} images; skipped {len(skipped)}.')
    print(f'Saved {len(df)} condition rows to {output}')


if __name__ == '__main__':
    main()
