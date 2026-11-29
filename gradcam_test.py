import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet50
from torchvision import transforms
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Save figures without requiring a graphical display.
import matplotlib.pyplot as plt
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# 1. EXPERIMENT CONFIGURATION
# These defaults match my local project. Command-line arguments let me
# reuse the script on CARC without changing the source code.
parser = argparse.ArgumentParser(description='Places365 Grad-CAM analysis')
parser.add_argument('--root', type=Path, default=Path('places365_sample'))
parser.add_argument('--checkpoint', type=Path, default=Path('models/best.pt'))
parser.add_argument('--out', type=Path, default=Path('gradcam_output'))
parser.add_argument('--limit', type=int, default=None)
parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
args = parser.parse_args()
if args.limit is not None and args.limit < 1:
    parser.error('--limit must be positive')

device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                      if args.device == 'auto' else args.device)
args.out.mkdir(parents=True, exist_ok=True)
print('Using device:', device)

# 2. LOAD THE TRAINED MODEL
# Reconstruct the architecture and replace the original classification
# layer with 365 outputs before loading Chris's trained weights.
checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
model = resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 365)
model.load_state_dict(checkpoint['model'])
model.to(device)
model.eval()  # Disable training behavior, but still allow Grad-CAM gradients.
print('Model successfully loaded!')

# 3. LOAD DATASET METADATA
categories = pd.read_csv(args.root / 'categories_places365.txt', sep=r'\s+',
                         header=None, names=['category', 'class_id'])
labels = pd.read_csv(args.root / 'places365_val.txt', sep=r'\s+',
                     header=None, names=['filename', 'class_id'])
# Dictionaries allow direct lookup instead of filtering a DataFrame each time.
category_names = dict(zip(categories['class_id'], categories['category']))
actual_labels = dict(zip(labels['filename'].map(lambda p: Path(p).name),
                         labels['class_id']))

# 4. DEFINE THE SAME EVALUATION PREPROCESSING AS THE TEAM MODEL
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])


def tensor_to_image(tensor):
    # Remove the batch dimension and reverse normalization so the displayed
    # image matches the exact 224 x 224 crop that the model received.
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    rgb = tensor[0].detach().cpu()
    rgb = (rgb * std + mean).clamp(0, 1)
    # PyTorch uses CHW; Matplotlib and show_cam_on_image use HWC.
    return rgb.permute(1, 2, 0).contiguous().numpy()


def category_name(class_id):
    # Remove the category's alphabetical folder prefix for readable figures.
    return category_names[class_id].strip('/').split('/', 1)[-1].replace('_', ' ')


def draw_panels(axes, panels, titles):
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10)
        ax.axis('off')


# 5. FIND ALL SAMPLE IMAGES
paths = sorted((args.root / 'val_256').glob('*.jpg'))
if args.limit is not None:
    paths = paths[:args.limit]
if not paths:
    raise FileNotFoundError(f'No JPG images found in {args.root / "val_256"}')
print(f'Processing {len(paths)} images')

# Store numerical results separately from visualizations.
results = []
combined_panels = []
# Use the last residual block because it retains spatial information.
target_layers = [model.layer4[-1]]

# 6. PROCESS EACH IMAGE
# Reuse one GradCAM object so its hooks are registered only once.
with GradCAM(model=model, target_layers=target_layers) as cam:
    for image_path in paths:
        filename = image_path.name
        actual_id = int(actual_labels[filename])
        with Image.open(image_path) as image:
            # Add batch dimension: [3,224,224] -> [1,3,224,224].
            input_tensor = preprocess(image.convert('RGB')).unsqueeze(0).to(device)

        # Regular inference does not require gradients.
        with torch.no_grad():
            probabilities = torch.softmax(model(input_tensor), dim=1)
            top5_probs, top5_ids = probabilities.topk(5, dim=1)

        predicted_id = int(top5_ids[0, 0].item())
        confidence = float(top5_probs[0, 0].item())
        actual_confidence = float(probabilities[0, actual_id].item())
        top1_correct = predicted_id == actual_id
        top5_correct = actual_id in top5_ids[0].tolist()

        # 7. GENERATE CLASS-SPECIFIC GRAD-CAM HEATMAPS
        # Grad-CAM needs gradients, so this is outside torch.no_grad().
        # ClassifierOutputTarget selects the class logit to explain.
        predicted_cam = cam(input_tensor=input_tensor,
                            targets=[ClassifierOutputTarget(predicted_id)])[0]
        if top1_correct:
            # Both targets are identical, so reuse the heatmap.
            actual_cam = predicted_cam.copy()
        else:
            actual_cam = cam(input_tensor=input_tensor,
                             targets=[ClassifierOutputTarget(actual_id)])[0]

        rgb_image = tensor_to_image(input_tensor)

        # A flat/nonfinite heatmap provides no useful spatial explanation.
        # Show the original crop instead of a misleading colored overlay.
        def make_overlay(heatmap):
            valid = bool(np.isfinite(heatmap).all() and np.ptp(heatmap) > 0)
            return (show_cam_on_image(rgb_image, heatmap, use_rgb=True)
                    if valid else rgb_image), valid

        predicted_overlay, predicted_valid = make_overlay(predicted_cam)
        actual_overlay, actual_valid = make_overlay(actual_cam)

        # 8. SAVE THE INDIVIDUAL COMPARISON FIGURE
        panels = [rgb_image, predicted_overlay, actual_overlay]
        titles = [
            f'Original: {category_name(actual_id)}',
            f'Predicted: {category_name(predicted_id)}\nProbability: {confidence:.2%}'
            + ('' if predicted_valid else '\nNo usable heatmap'),
            f'Ground truth: {category_name(actual_id)}\nProbability: {actual_confidence:.2%}'
            + ('' if actual_valid else '\nNo usable heatmap')
        ]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
        draw_panels(axes, panels, titles)
        fig.suptitle(f'{filename} | Top-1: {top1_correct} | Top-5: {top5_correct}')
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(args.out / f'{image_path.stem}_gradcam.png', dpi=200,
                    bbox_inches='tight')
        plt.close(fig)

        # Keep only the first ten images for the combined figure, so it
        # remains readable even if I later process a larger dataset.
        if len(combined_panels) < 10:
            combined_panels.append((panels, titles, filename))

        # 9. RECORD NUMERICAL RESULTS
        row = {
            'filename': filename,
            'actual_id': actual_id,
            'actual_category': category_names[actual_id],
            'predicted_id': predicted_id,
            'predicted_category': category_names[predicted_id],
            'confidence': confidence,
            'actual_class_probability': actual_confidence,
            'top1_correct': top1_correct,
            'top5_correct': top5_correct,
            'predicted_cam_valid': predicted_valid,
            'actual_cam_valid': actual_valid,
        }
        for rank, (class_id, prob) in enumerate(zip(top5_ids[0].tolist(),
                                                   top5_probs[0].tolist()), 1):
            row[f'top{rank}_category'] = category_names[class_id]
            row[f'top{rank}_probability'] = prob
        results.append(row)
        print(f'{filename}: {category_name(predicted_id)} ({confidence:.2%}) '
              f'| Actual: {category_name(actual_id)} | Top-5: {top5_correct}')

# 10. EXPORT RESULTS AND SAMPLE ACCURACY
results_df = pd.DataFrame(results)
results_df.to_csv(args.out / 'gradcam_results.csv', index=False)
summary = pd.DataFrame([{
    'num_images': len(results_df),
    'top1_accuracy': results_df['top1_correct'].mean(),
    'top5_accuracy': results_df['top5_correct'].mean(),
    'valid_predicted_cams': results_df['predicted_cam_valid'].sum(),
    'valid_actual_cams': results_df['actual_cam_valid'].sum(),
}])
summary.to_csv(args.out / 'gradcam_summary.csv', index=False)
print(f"\nSample top-1 accuracy: {summary.loc[0, 'top1_accuracy']:.2%}")
print(f"Sample top-5 accuracy: {summary.loc[0, 'top5_accuracy']:.2%}")

# 11. CREATE ONE COMBINED FIGURE
# Each row represents one image; each column represents one explanation.
fig, axes = plt.subplots(len(combined_panels), 3,
                         figsize=(12, 3.8 * len(combined_panels)), squeeze=False)
for row_axes, (panels, titles, filename) in zip(axes, combined_panels):
    draw_panels(row_axes, panels, [filename + '\n' + titles[0], *titles[1:]])
fig.suptitle('Places365 ResNet-50: Grad-CAM comparisons', fontsize=14)
fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(args.out / 'gradcam_all_images.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print(f'Grad-CAM analysis completed! Results saved in {args.out}')
