# Notes for Grad-CAM and Robustness Experiments Based on Trained Model (`r50_lr04.zip`)

## Model and Dataset Investigation

[ 1 ]

Model can be found in:

`/project2/irahbari_1147/models`

The trained model checkpoint is used for inference, Grad-CAM visualization, and robustness experimentation. No additional model training is performed in these experiments.

---

[ 2 ]

The dataset of images can be found in:

`/project2/irahbari_1147/places365`

* Use `filelist_places365-standard.tar` (containing image filenames, class labels, and dataset splits) to retrieve ground-truth labels.
* Use `val_256.tar` (containing the official validation images) for experimentation.
* The team uses the official Places365 validation dataset as its test dataset.

---

[ 3 ]

When viewing the contents of the archives:

```bash
tar -tf val_256.tar | head -20
tar -tf filelist_places365-standard.tar
```

Relevant contents:

* `val_256/` — Contains the actual JPEG images.
* `categories_places365.txt` — Maps numerical class IDs to scene categories.
* `places365_val.txt` — Contains the validation image filenames and their ground-truth labels.

---

[ 4 ]

Viewed the category metadata using:

```bash
head categories_places365.txt
```

The following samples demonstrate how numerical class IDs correspond to scene categories:

| Category | Class ID |
|---|---:|
| /a/airfield | 0 |
| /a/airplane_cabin | 1 |
| /a/airport_terminal | 2 |
| /a/alcove | 3 |
| /a/alley | 4 |
| /a/amphitheater | 5 |
| /a/amusement_arcade | 6 |
| /a/amusement_park | 7 |
| /a/apartment_building/outdoor | 8 |
| /a/aquarium | 9 |

The Places365 dataset contains 365 scene categories, with class IDs ranging from 0 to 364.

---

[ 5 ]

Retrieved the validation image metadata using:

```bash
head places365_val.txt
```

| Image Filename | Ground-Truth Class ID |
|---|---:|
| Places365_val_00000001.jpg | 165 |
| Places365_val_00000002.jpg | 358 |
| Places365_val_00000003.jpg | 93 |
| Places365_val_00000004.jpg | 164 |
| Places365_val_00000005.jpg | 289 |
| Places365_val_00000006.jpg | 106 |
| Places365_val_00000007.jpg | 81 |
| Places365_val_00000008.jpg | 121 |
| Places365_val_00000009.jpg | 150 |
| Places365_val_00000010.jpg | 302 |

By combining this metadata with `categories_places365.txt`, I can determine the actual scene category associated with each image.

---

[ 6 ]

When looking up the ground-truth label for a specific image, I can use:

```bash
grep "Places365_val_00000010.jpg" places365_val.txt
```

This returns the image filename and its numerical class ID.

Example:

```text
Places365_val_00000010.jpg 302
```

For my experiments, I randomly sampled 10 images from the validation archive.

The extracted sample directory contains:

```text
places365_sample/
├── categories_places365.txt
├── places365_val.txt
├── sample_images.txt
└── val_256/
    └── 10 sampled JPEG images
```

These same images are used for both Grad-CAM and robustness experiments to ensure consistency.

---

[ 7 ]

Printing the contents of the trained checkpoint in `inspect_model.py`:

```python
print(checkpoint.keys())
```

| Key | What It Contains |
|---|---|
| `model` | Trained model weights and other model state, such as batch normalization statistics |
| `epoch` | Epoch at which the checkpoint was saved |
| `val_top1` | Validation top-1 accuracy |
| `val_top5` | Validation top-5 accuracy |
| `args` | Arguments and configuration used during training |

#### Checkpoint Results

| Metric | Value |
|---|---:|
| Saved epoch index | 9 |
| Configured training epochs | 10 |
| Validation top-1 accuracy | 56.70% |
| Validation top-5 accuracy | 86.65% |

The epoch index is zero-based, so epoch 9 corresponds to the tenth epoch.

Top-1 accuracy measures whether the model's highest-ranked prediction matches the ground truth.

Top-5 accuracy measures whether the ground-truth category appears among the model's five highest-ranked predictions.

These values were retrieved from the trained checkpoint and should be distinguished from the accuracy measured on my 10-image sample.

---

[ 8 ]

Training hyperparameters extracted from `checkpoint["args"]`, together with the architecture identified from the team's implementation:

| Parameter | Value | Meaning |
|---|---|---|
| Architecture | ResNet-50 | CNN used for scene classification |
| Epochs | 10 | Number of training epochs configured |
| Batch size | 256 | Images per training batch in the saved configuration |
| Learning rate | 0.04 | Controls the magnitude of weight updates |
| Momentum | 0.9 | Helps stabilize optimization |
| Weight decay | 0.0001 | Regularization |
| Label smoothing | 0.1 | Helps reduce overconfidence |
| Warmup steps | 500 | Gradually increases the learning rate initially |
| AMP | True | Automatic mixed precision |
| Channels last | True | Memory layout optimization |
| Pretrained | True | Transfer learning |
| Seed | 0 | Supports reproducibility |

The model uses transfer learning from an ImageNet-pretrained ResNet-50 and is fine-tuned for the 365 Places365 scene categories.

---

[ 9 ]

Contents of `checkpoint["model"]`:

| Parameter | Purpose |
|---|---|
| `conv1.weight` | First convolutional layer's learned filters |
| `bn1.weight` | Batch normalization scaling parameter |
| `bn1.bias` | Batch normalization shifting parameter |
| `bn1.running_mean` | Running mean from training |
| `bn1.running_var` | Running variance from training |
| `layer1.0.conv1.weight` | Convolutional weights inside the first residual stage |

The checkpoint stores a state dictionary rather than a directly executable model.

Therefore, I need to reconstruct the ResNet-50 architecture before loading the trained weights.

```python
model = resnet50(weights=None)

model.fc = nn.Linear(model.fc.in_features, 365)

model.load_state_dict(checkpoint["model"])

model.eval()
```

* `weights=None` — Do not download pretrained weights because I already have the trained checkpoint.
* `model.fc` — Replace the original classification layer with one containing 365 outputs.
* `load_state_dict()` — Load the trained parameters and buffers.
* `model.eval()` — Set the model to evaluation mode rather than training mode.

---

[ 10 ]

Testing whether the reconstructed model works by passing a dummy image through it.

```python
dummy_image = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    output = model(dummy_image)

print(f"Input shape: {dummy_image.shape}")
print(f"Output shape: {output.shape}")
```

Results:

```text
Input shape: torch.Size([1, 3, 224, 224])
Output shape: torch.Size([1, 365])
```

| Dimension | Meaning |
|---|---|
| 1 | Batch size |
| 3 | RGB color channels |
| 224 | Image height |
| 224 | Image width |
| 365 | Scene classification logits |

The output confirms that the reconstructed model accepts the expected image dimensions and produces 365 classification scores.

#### Image Preprocessing

Using the same evaluation preprocessing as the team's `data.py`:

```python
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

| Operation | Purpose |
|---|---|
| Resize | Resize the shorter image dimension to 256 pixels |
| CenterCrop | Extract the central 224 × 224 region |
| ToTensor | Convert the image into a PyTorch tensor |
| Normalize | Normalize RGB channels using ImageNet statistics |
| unsqueeze(0) | Add the batch dimension |

Using the same preprocessing ensures that my experiments are consistent with the team's original evaluation pipeline.

---

## Grad-CAM Experiment — Qualitative Explainability

[ 11 ]

Investigating the trained model using Grad-CAM (Gradient-weighted Class Activation Mapping).

Grad-CAM generates class-specific heatmaps that highlight spatial regions associated with positive contributions to a selected class score.

For each testing image, I generate two heatmaps:

| Heatmap | What I Am Investigating |
|---|---|
| Predicted class | Which regions contributed to the model's prediction? |
| Ground-truth class | Which regions provide positive relevance to the actual category? |

For the initial hotel room image:

| Heatmap | What I Am Investigating |
|---|---|
| Dorm room (predicted class) | Which regions contributed to the incorrect prediction? |
| Hotel room (actual class) | Which regions provide evidence for the correct category? |

The purpose is to investigate the model's behavior beyond simply determining whether its predictions are correct or incorrect.

---

[ 12 ]

Observations from the initial sample experiment:

* Although the model incorrectly classified the image as a dorm room, several of its highest-ranked predictions are semantically related to the correct category.
* This suggests that the model may be successfully recognizing general scene characteristics but struggling to distinguish between visually similar environments.
* This example illustrates how semantically related predictions can contribute to the difference between the checkpoint's top-1 accuracy (56.70%) and top-5 accuracy (86.65%).

#### Top-5 Predictions for the Initial Image

| Rank | Predicted Category | Probability |
|---:|---|---:|
| 1 | Dorm room | 66.48% |
| 2 | Youth hostel | 12.53% |
| 3 | Hotel room | 6.23% |
| 4 | Bedroom | 2.45% |
| 5 | Berth | 0.96% |

Although the highest-ranked prediction is incorrect, the ground-truth category appears as the third-highest prediction.

---

[ 13 ]

Initial Hypothesis:

* The ResNet-50 model may struggle to distinguish between scene categories that share similar visual features, such as furniture, room layouts, and sleeping accommodations.
* The model may rely on overlapping visual characteristics when classifying semantically similar scenes.
* Grad-CAM may help identify these overlapping spatial regions.

This hypothesis requires further investigation and cannot be established from a single image.

---

[ 14 ]

### Initial Grad-CAM Experiment

**Model:** Fine-tuned ResNet-50 on Places365

**Image:** `Places365_val_00000454.jpg`

**Ground truth:** Hotel room

**Predicted class:** Dorm room

**Predicted class probability:** 66.48%

**Ground-truth class probability:** 6.23%

**Top-1 correctness:** False

**Top-5 correctness:** True

#### Observations

Both class-specific Grad-CAM heatmaps highlight similar central regions containing the person, bed, and surrounding objects.

The hotel room heatmap appears to extend further toward the left side of the bed, while the dorm room heatmap shows relatively greater relevance toward the right-side furniture.

#### Hypothesis

The model may struggle to distinguish semantically similar scene categories because they contain overlapping visual features.

#### Follow-Up Experiment

Evaluate the effect of masking high-relevance regions identified by Grad-CAM and compare the resulting predictions against equally sized random masks.

#### Limitations

* This initial experiment examines only one image.
* Grad-CAM heatmaps are independently normalized.
* Grad-CAM has limited spatial resolution.
* Additional samples and controlled perturbation experiments are necessary to investigate the hypothesis.
* The visual observations do not establish that the model understands the semantic meaning of the highlighted objects.

---

[ 15 ]

### `gradcam_test.py` — Multi-Image Grad-CAM Experiment

The completed script extends my initial single-image experiment to automatically analyze all 10 randomly sampled images from the Places365 validation dataset.

#### Purpose

* Investigate which spatial regions contribute to the model's predictions.
* Compare the regions associated with the predicted category and ground-truth category.
* Investigate potential reasons for incorrect classifications.
* Identify patterns in correct and incorrect classifications.
* Provide qualitative evidence to complement the quantitative robustness experiment.

#### Experimental Pipeline

1. Load the trained ResNet-50 checkpoint.
2. Reconstruct the model architecture with 365 output classes.
3. Load the dataset metadata and ground-truth labels.
4. Retrieve all sample images from the `val_256/` directory.
5. Preprocess each image using the team's evaluation preprocessing.
6. Generate top-1 and top-5 predictions.
7. Generate class-specific Grad-CAM heatmaps.
8. Reverse image normalization for visualization.
9. Overlay the Grad-CAM heatmaps onto the preprocessed image.
10. Save the visualizations and numerical results.

#### Understanding the Grad-CAM Target Layer

```python
target_layers = [model.layer4[-1]]
```

* `model.layer4` represents the final residual stage of ResNet-50.
* `[-1]` retrieves the last residual block within that stage.
* This layer contains high-level visual features while retaining spatial information.

For a 224 × 224 input image, the final residual block produces feature maps with spatial dimensions of approximately 7 × 7 and 2048 channels.

Grad-CAM uses these feature maps and the gradients associated with the targeted class to generate a relevance heatmap.

The resulting heatmap is resized to match the model's 224 × 224 input dimensions.

#### How Grad-CAM Works

1. Perform a forward pass through the model.
2. Select the class that I want to investigate.
3. Calculate the gradients of the selected class score with respect to the feature maps.
4. Average the gradients spatially to determine the importance weights of the feature maps.
5. Compute a weighted combination of the feature maps.
6. Apply ReLU to retain positive contributions.
7. Resize and normalize the resulting heatmap.

#### Understanding Heatmap Colors

| Color | Interpretation |
|---|---|
| Red | Relatively high positive relevance |
| Orange/Yellow | Moderate to high positive relevance |
| Green | Intermediate positive relevance |
| Blue | Relatively low positive relevance |

Warmer colors indicate regions that Grad-CAM identifies as having stronger positive contributions to the targeted class score.

However, the heatmaps are independently normalized, so their colors cannot be directly compared as absolute measures of activation strength.

Blue regions do not necessarily indicate negative contributions.

#### Understanding the Use of Gradients

During regular inference:

```python
with torch.no_grad():
    probabilities = torch.softmax(model(input_tensor), dim=1)
```

Gradient calculations are disabled because I only need the model's predictions.

During Grad-CAM:

```python
predicted_cam = cam(
    input_tensor=input_tensor,
    targets=[ClassifierOutputTarget(predicted_id)]
)[0]
```

Gradient calculations are necessary because Grad-CAM uses the gradients of the targeted class score with respect to the selected convolutional feature maps.

The model remains in evaluation mode throughout both processes. No training or weight updates occur.

#### Reversing Image Normalization

The image was normalized before being passed into ResNet-50. Therefore, I need to reverse that normalization before displaying its original colors.

```python
rgb_image = (rgb_image * std + mean).clamp(0, 1)
```

Normalization:

Normalized Pixel = (Original Pixel − Mean) / Standard Deviation

Denormalization:

Original Pixel = (Normalized Pixel × Standard Deviation) + Mean

The image is then converted from PyTorch's CHW format to Matplotlib's HWC format.

```python
rgb_image = rgb_image.permute(1, 2, 0).numpy()
```

* CHW — Channels, Height, Width
* HWC — Height, Width, Channels

---

[ 16 ]

### `gradcam_test.py` — Implementation Improvements and Evaluation Metrics

#### Computational Improvements

| Improvement | Purpose |
|---|---|
| Load the model only once | Avoid repeatedly reconstructing the architecture and loading weights |
| Automatic CPU/GPU selection | Utilize GPU acceleration when available |
| Dictionary-based metadata lookup | Avoid repeatedly filtering DataFrames |
| Reusable Grad-CAM object | Avoid repeatedly registering hooks |
| Reuse identical heatmaps | Avoid unnecessary Grad-CAM calculations |
| Disable gradients during regular inference | Reduce unnecessary computational and memory overhead |
| Limit combined visualization to 10 images | Prevent excessively large figures when expanding the experiment |

#### Reusing Heatmaps for Correct Predictions

```python
if top1_correct:
    actual_cam = predicted_cam.copy()
else:
    actual_cam = cam(
        input_tensor=input_tensor,
        targets=[ClassifierOutputTarget(actual_id)]
    )[0]
```

If the predicted category matches the ground-truth category, both Grad-CAM calculations would target the same class.

Therefore, I can reuse the predicted class heatmap instead of performing an additional forward and backward pass.

#### Evaluation Metrics

| Metric | Meaning |
|---|---|
| Predicted class probability | Probability assigned to the highest-ranked category |
| Ground-truth class probability | Probability assigned to the actual category |
| Top-1 correctness | Whether the highest-ranked category matches the ground truth |
| Top-5 correctness | Whether the ground truth appears among the five highest-ranked predictions |
| Top-1 accuracy | Proportion of sample images correctly classified as the highest-ranked prediction |
| Top-5 accuracy | Proportion of sample images whose ground truth appears among the five highest-ranked predictions |
| Predicted CAM validity | Whether the predicted class heatmap contains finite, nonconstant relevance values |
| Actual CAM validity | Whether the ground-truth class heatmap contains finite, nonconstant relevance values |

#### Calculating Sample Accuracy

```python
top1_accuracy = results_df["top1_correct"].mean()
top5_accuracy = results_df["top5_correct"].mean()
```

Boolean values are treated as numerical values when calculating their mean:

* `True` corresponds to 1.
* `False` corresponds to 0.

For example, if 6 out of 10 images are correctly classified, the sample top-1 accuracy would be 60%.

These accuracy values describe only my 10-image sample and should not be confused with the team's overall model evaluation.

---

[ 17 ]

### `gradcam_test.py` — Generated Outputs

The script creates a `gradcam_output/` directory containing the following files:

| File | Purpose |
|---|---|
| `Places365_val_*_gradcam.png` | Individual Grad-CAM comparison figures |
| `gradcam_all_images.png` | Combined visualization containing up to 10 images |
| `gradcam_results.csv` | Detailed numerical prediction results |
| `gradcam_summary.csv` | Aggregated sample accuracy and heatmap validity results |

#### Individual Visualization Structure

Each individual visualization contains three panels:

| Panel | Description |
|---|---|
| Original image | Displays the denormalized 224 × 224 image crop received by the model |
| Predicted class heatmap | Highlights regions with positive relevance to the predicted category |
| Ground-truth class heatmap | Highlights regions with positive relevance to the actual category |

#### Contents of `gradcam_results.csv`

| Column | Description |
|---|---|
| `filename` | Original image filename |
| `actual_id` | Ground-truth numerical class ID |
| `actual_category` | Ground-truth scene category |
| `predicted_id` | Predicted numerical class ID |
| `predicted_category` | Predicted scene category |
| `confidence` | Probability assigned to the predicted category |
| `actual_class_probability` | Probability assigned to the ground-truth category |
| `top1_correct` | Whether the top-1 prediction is correct |
| `top5_correct` | Whether the actual category appears among the top five predictions |
| `predicted_cam_valid` | Whether the predicted class heatmap is usable |
| `actual_cam_valid` | Whether the actual class heatmap is usable |
| `top1_category` through `top5_category` | Five highest-ranked predicted categories |
| `top1_probability` through `top5_probability` | Probabilities associated with the five highest-ranked predictions |

#### Contents of `gradcam_summary.csv`

| Column | Description |
|---|---|
| `num_images` | Total number of images analyzed |
| `top1_accuracy` | Top-1 accuracy across the sample |
| `top5_accuracy` | Top-5 accuracy across the sample |
| `valid_predicted_cams` | Number of usable predicted class heatmaps |
| `valid_actual_cams` | Number of usable ground-truth class heatmaps |

#### Running the Experiment

Test one image:

```bash
python gradcam_test.py --limit 1
```

Process all sample images:

```bash
python gradcam_test.py
```

#### Limitations

* The experiment examines only 10 randomly sampled images.
* Grad-CAM provides coarse spatial explanations rather than precise object segmentation.
* Grad-CAM does not establish that the model understands the semantic meaning of highlighted regions.
* Independently normalized heatmaps cannot be used to directly compare absolute relevance strengths.
* Flat or nonfinite heatmaps are considered unusable and should not be interpreted as meaningful explanations.

#### Connection to the Robustness Experiment

The Grad-CAM experiment provides a qualitative interpretation of the model's predictions, whereas the robustness experiment provides quantitative evidence about the influence of selected image regions.

By masking regions with high and low Grad-CAM relevance and comparing the resulting probability drops against random and center masking, I can investigate whether the regions identified by Grad-CAM are particularly influential to the model's predictions.

---

## Robustness Experiment — Quantitative Explainability

[ 18 ]

### `robustness_test.py` — Generated Outputs

The script creates a `robustness_output/` directory containing the following files:

| File | Purpose |
|---|---|
| `robustness_results.csv` | Every individual experimental prediction |
| `per_image_results.csv` | Results averaged within each image and strategy |
| `robustness_summary.csv` | Aggregated results across images |
| `paired_comparisons.csv` | High-relevance versus control comparisons |
| `skipped_images.csv` | Images with invalid or flat Grad-CAM heatmaps |
| `probability_drop.png` | Probability drop versus mask size |
| `top1_accuracy.png` | Top-1 accuracy versus mask size |
| `top5_accuracy.png` | Top-5 accuracy versus mask size |
| `Places365_val_*_masks.png` | Individual masking visualizations |

#### Running the Experiment

Test one image:

```bash
python robustness_test.py --limit 1
```

Process all sample images:

```bash
python robustness_test.py
```

Explicitly select the CPU:

```bash
python robustness_test.py --device cpu
```

---

[ 19 ]

### Understanding Probability Drop

Probability drop measures how much the probability assigned to the original predicted category changes after masking a region of the image.

The original predicted class ID remains constant throughout the experiment, even if the model predicts a different category after masking.

This allows me to investigate how influential a particular region was to the original prediction.

#### Formula

Probability Drop = Baseline Probability − Masked Probability

Conceptual Python implementation:

```python
targeted_drop = baseline_score - targeted_score
random_drop = baseline_score - random_score
```

To express the probability drop in percentage points (pp), multiply the difference by 100 when probabilities are represented as decimals.

```python
drop_pp = (baseline_score - masked_score) * 100
```

#### Example (Hypothetical Results)

Using the hotel room image that was originally classified as a dorm room with 66.48% confidence:

| Experimental Condition | Dorm Room Probability | Probability Drop |
|---|---:|---:|
| Baseline | 66.48% | 0.00 pp |
| High-relevance masking | 20.00% | 46.48 pp |
| Random masking | 50.00% | 16.48 pp |
| Low-relevance masking | 63.00% | 3.48 pp |

These values are hypothetical and demonstrate how probability drop is calculated.

A drop of 46.48 percentage points means that the probability assigned to the dorm room category decreased from 66.48% to 20.00%.

#### Interpreting Probability Drop

| Result | Interpretation |
|---|---|
| Large positive drop | Removing the region substantially decreased the original predicted class probability |
| Small positive drop | Removing the region had a relatively small negative effect |
| Zero drop | Removing the region did not change the original predicted class probability |
| Negative drop | Removing the region increased the original predicted class probability |

#### Why Keep the Original Predicted Class Constant?

Suppose the model originally predicts dorm room but predicts hotel room after masking.

I still retrieve the probability assigned to dorm room after masking because I want to measure how the perturbation affected the original prediction.

Comparing the highest-ranked probabilities of two different categories would not measure the same quantity.

#### Probability Drop vs. Classification Accuracy

Probability drop is not the same as a decrease in classification accuracy.

Probability drop measures the change in probability assigned to a fixed category, regardless of whether the original prediction was correct.

Top-1 and top-5 accuracy are measured separately to determine whether masking affects the model's ability to correctly classify images.

A probability drop can occur without changing the predicted category. Similarly, masking may sometimes improve classification accuracy by removing misleading information.

---

[ 20 ]

### Robustness Experiment — Different Masking Strategies

The purpose of this experiment is to investigate whether the regions identified by Grad-CAM are influential to the model's predictions.

#### Masking Strategies

| Masking Strategy | Description | Purpose |
|---|---|---|
| Baseline | Original image without masking | Establish the original prediction and probability |
| High-relevance masking | Mask the square region with the highest average Grad-CAM relevance | Investigate the importance of high-relevance regions |
| Low-relevance masking | Mask the square region with the lowest average Grad-CAM relevance | Investigate whether low-relevance regions have less influence |
| Random masking | Mask randomly selected regions of the same size | Provide a control for comparison |
| Center masking | Mask the center of the image | Investigate whether Grad-CAM provides useful information beyond simply selecting the center |

#### Mask Sizes

The experiment evaluates four different percentages of image occlusion:

| Mask Percentage | Approximate Mask Dimensions |
|---|---|
| 10% | 70 × 70 pixels |
| 20% | 100 × 100 pixels |
| 30% | 122 × 122 pixels |
| 40% | 141 × 141 pixels |

The dimensions are calculated based on the preprocessed image size of 224 × 224 pixels.

```python
mask_size = int(np.sqrt(height * width * mask_fraction))
```

Explanation:

* `height * width` — Total number of pixels.
* `mask_fraction` — Desired proportion of the image to cover.
* `np.sqrt()` — Calculate the side length of a square with the desired area.
* `int()` — Convert the side length into a whole number of pixels.

All masking strategies use identical mask dimensions at each occlusion level.

#### Finding High- and Low-Relevance Regions

Instead of selecting only the highest activation pixel, the completed experiment calculates the average Grad-CAM relevance of every possible square region of the selected mask size.

```python
heat = torch.from_numpy(heatmap).float()[None, None, :, :]

scores = F.avg_pool2d(
    heat,
    kernel_size=size,
    stride=1
)[0, 0].numpy()
```

Average pooling calculates the average relevance within each possible square window.

* `kernel_size=size` — Determines the dimensions of the square window.
* `stride=1` — Moves the window one pixel at a time.
* The resulting array contains the average relevance of each possible mask location.

Retrieve the highest-relevance region:

```python
high_y, high_x = np.unravel_index(
    scores.argmax(),
    scores.shape
)
```

Retrieve the lowest-relevance region:

```python
low_y, low_x = np.unravel_index(
    scores.argmin(),
    scores.shape
)
```

This makes the masking strategy more systematic than simply centering a square around the highest activation pixel.

#### Applying the Mask

Conceptual masking implementation:

```python
masked_tensor = tensor.clone()

masked_tensor[:, :, y:y+size, x:x+size] = 0
```

The tensor dimensions are:

```text
[batch, channels, height, width]
```

* The first colon selects all images in the batch.
* The second colon selects all RGB channels.
* `y:y+size` selects the vertical region.
* `x:x+size` selects the horizontal region.
* `clone()` ensures that the original tensor is not modified.

Because the tensor has already been normalized, setting its values to zero replaces the selected region with the ImageNet mean color rather than black.

#### Random Masking

Five random masks are generated independently for each image and mask size.

A random seed of 42 is used to support reproducibility.

Random masking is necessary because removing any part of an image could potentially reduce the model's probability for a category.

The random control helps determine whether the regions identified by Grad-CAM are particularly influential compared to randomly selected regions.

#### Batched Inference

The modified images can be combined into a batch using:

```python
torch.cat(masked, dim=0)
```

Rather than performing inference separately for each modified image, batching allows multiple images to be processed together.

This can improve computational efficiency, particularly when using a GPU.

---

[ 21 ]

### Robustness Experiment — Hypotheses

#### Hypothesis 1

Masking high-relevance regions identified by Grad-CAM will result in a larger probability drop than masking randomly selected regions.

High-Relevance Drop > Random Drop

#### Hypothesis 2

Masking high-relevance regions will result in a larger probability drop than masking low-relevance regions.

High-Relevance Drop > Low-Relevance Drop

#### Hypothesis 3

Grad-CAM-based high-relevance masking will result in a larger probability drop than center masking.

High-Relevance Drop > Center Drop

This would suggest that Grad-CAM provides useful spatial information beyond simply selecting the center of an image.

#### Hypothesis 4

Increasing the percentage of image occlusion will generally result in a larger probability drop and potentially lower classification accuracy.

These hypotheses will be evaluated using the actual experimental results rather than assuming that they are correct.

#### Understanding Paired Comparisons

Since the same images are used for every masking strategy, I can compare the probability drops within each image.

For example:

Paired Difference = High-Relevance Drop − Mean Random Drop

| Paired Difference | Interpretation |
|---|---|
| Positive | High-relevance masking caused a larger drop |
| Zero | Both strategies caused the same drop |
| Negative | Random masking caused a larger drop |

This comparison helps account for differences in baseline probabilities and image difficulty.

---

[ 22 ]

### Robustness Experiment — Experimental Variables

| Variable Type | Description |
|---|---|
| Independent variable | Masking strategy |
| Independent variable | Percentage of image occlusion |
| Dependent variable | Original predicted class probability drop |
| Dependent variable | Ground-truth class probability |
| Dependent variable | Top-1 and top-5 correctness |
| Dependent variable | Whether the original prediction changed |
| Controlled variable | Trained ResNet-50 model weights |
| Controlled variable | Input image and preprocessing |
| Controlled variable | Mask replacement color |
| Controlled variable | Mask shape |
| Control condition | Random masking |
| Additional comparison conditions | Low-relevance and center masking |
| Baseline condition | Original unmodified image |

#### Understanding the Baseline and Control

The baseline is the original image without modifications.

The random masking control determines how the model responds when a region is removed without using Grad-CAM information.

The high-relevance masking condition is compared against both the baseline and the control conditions.

This helps distinguish the general effect of masking an image from the effect of masking a region specifically identified by Grad-CAM.

---

[ 23 ]

### Robustness Experiment — Sample Size and Aggregation

The exploratory experiment is conducted on 10 randomly sampled images from the Places365 validation dataset.

#### Experimental Workload

| Experimental Condition | Number of Predictions |
|---|---:|
| Baseline | 10 |
| High-relevance masking | 40 |
| Low-relevance masking | 40 |
| Center masking | 40 |
| Random masking | 200 |
| Total | 330 |

Calculation:

* 10 images × 1 baseline = 10 predictions.
* 10 images × 4 mask sizes = 40 high-relevance predictions.
* 10 images × 4 mask sizes = 40 low-relevance predictions.
* 10 images × 4 mask sizes = 40 center predictions.
* 10 images × 4 mask sizes × 5 random trials = 200 random predictions.

Total = 330 prediction records.

This assumes that all 10 images have valid Grad-CAM heatmaps.

#### Why Average Random Masking Results Within Each Image?

Random masking is repeated five times for each image and mask size, while the other masking strategies are evaluated once.

Therefore, I first calculate the mean of the five random masking results for each image and mask size.

I then aggregate those per-image results across the sample.

This prevents random trials from receiving disproportionately greater weight when comparing strategies.

#### Important Distinction

Although the experiment generates 330 prediction records, it only examines 10 independent images.

The 330 records represent repeated measurements under different experimental conditions, not 330 independent image samples.

#### Limitations

* The sample is not necessarily representative of all 365 Places365 categories.
* Random masks may overlap with high-relevance regions.
* Masking introduces artificial visual information that may not occur naturally in the dataset.
* Large masks may remove multiple important regions simultaneously.
* Grad-CAM relevance is derived from a spatially coarse feature map.
* A larger probability drop supports the importance of a region under the selected masking procedure but does not prove that the model understands the semantic meaning of the objects within that region.
* Invalid or flat Grad-CAM heatmaps may reduce the number of images included in the masking comparisons.
* The experiment supplements the team's formal model evaluation rather than replacing it.

---

## Experimental Results and Analysis

[ 24 ]

### Grad-CAM Experiment — Actual Results

To be completed after running `gradcam_test.py` on all 10 sample images.

#### Sample Evaluation Results

| Metric | Result |
|---|---|
| Number of images analyzed | Pending |
| Top-1 accuracy | Pending |
| Top-5 accuracy | Pending |
| Valid predicted class heatmaps | Pending |
| Valid ground-truth class heatmaps | Pending |

#### Questions to Investigate

* Do correctly classified images highlight recognizable scene-specific features?
* Do incorrectly classified images highlight features shared by the predicted and actual categories?
* Are there images where the model appears to rely on background information?
* Are the incorrect predictions semantically related to the actual categories?
* Are there images where the predicted and ground-truth heatmaps highlight noticeably different regions?

#### Relevant Output Files

* `gradcam_results.csv`
* `gradcam_summary.csv`
* `gradcam_all_images.png`
* Individual Grad-CAM comparison figures

---

[ 25 ]

### Robustness Experiment — Actual Results

To be completed after running `robustness_test.py` on all 10 sample images.

#### Mean Original Class Probability Drop

| Mask Size | High Relevance | Low Relevance | Random | Center |
|---|---|---|---|---|
| 10% | Pending | Pending | Pending | Pending |
| 20% | Pending | Pending | Pending | Pending |
| 30% | Pending | Pending | Pending | Pending |
| 40% | Pending | Pending | Pending | Pending |

All probability drops should be reported in percentage points.

#### Questions to Investigate

* Does high-relevance masking produce larger probability drops than random masking?
* Does high-relevance masking produce larger probability drops than low-relevance masking?
* Does Grad-CAM-based masking outperform center masking in reducing the original predicted class probability?
* Does increasing the mask size generally increase the probability drop?
* How does masking affect top-1 and top-5 accuracy?
* Are there cases where masking improves an originally incorrect prediction?
* Are there cases where probability drop is negative?
* Are there noticeable differences between correctly and incorrectly classified images?

#### Relevant Output Files

* `robustness_results.csv`
* `per_image_results.csv`
* `robustness_summary.csv`
* `paired_comparisons.csv`
* `probability_drop.png`
* `top1_accuracy.png`
* `top5_accuracy.png`
* Individual masking visualizations

---

[ 26 ]

### Evaluating the Hypotheses

To be completed using the actual experimental results.

| Hypothesis | Expected Outcome | Actual Outcome |
|---|---|---|
| H1 | High-relevance drop > Random drop | Pending |
| H2 | High-relevance drop > Low-relevance drop | Pending |
| H3 | High-relevance drop > Center drop | Pending |
| H4 | Larger masks generally produce larger drops | Pending |

The hypotheses should be evaluated based on the observed results.

If the results contradict a hypothesis, this is still a meaningful finding and should be discussed rather than excluded.

Possible explanations for unexpected results include:

* Grad-CAM's limited spatial resolution.
* Redundant visual information throughout an image.
* Overlapping high- and low-relevance regions at larger mask sizes.
* Random masks covering influential regions.
* The model relying on contextual information.
* Artificial masking introducing unfamiliar visual patterns.
* Variability among scene categories.

---

## Conclusion and Future Work

[ 27 ]

### Overall Experimental Contribution

The purpose of my contribution is to extend the team's trained ResNet-50 model evaluation beyond traditional classification accuracy.

The experiments investigate both qualitative and quantitative aspects of model explainability.

| Experiment | Purpose |
|---|---|
| `inspect_model.py` | Understand the trained checkpoint, model architecture, and prediction pipeline |
| `gradcam_test.py` | Qualitatively investigate spatial regions associated with model predictions |
| `robustness_test.py` | Quantitatively investigate how removing selected regions affects model predictions |

The Grad-CAM experiment identifies potentially influential regions, while the robustness experiment evaluates the model's sensitivity to removing those regions.

Together, these experiments provide additional insight into the model's classification behavior, potential limitations, and possible areas of improvement.

#### Connection to TAC 450 Capstone Requirements

| Task | Connection |
|---|---|
| Task 2 — Data Preprocessing | Reuse the team's preprocessing pipeline |
| Task 3 — Model Selection | Investigate the behavior of the selected ResNet-50 architecture |
| Task 6 — Model Evaluation | Extend evaluation through explainability and controlled perturbation experiments |
| Task 10 — Conclusion and Future Work | Identify limitations and potential future improvements |

These experiments are supplementary analyses and do not replace the required formal model evaluation, TensorBoard visualizations, distributed training, scaling analysis, or performance profiling.

---

[ 28 ]

### Future Work

Potential extensions of the experiments:

#### Expand the Sample Size

Use a stratified sample across all 365 scene categories.

For example:

* 10 images per category.
* 365 categories.
* 3,650 total images.

This would provide broader category coverage and support more generalizable conclusions.

#### Additional Perturbation Experiments

| Perturbation | Purpose |
|---|---|
| Gaussian blur | Investigate sensitivity to loss of fine visual details |
| Brightness adjustments | Investigate sensitivity to lighting conditions |
| Contrast adjustments | Investigate sensitivity to differences in visual contrast |
| Gaussian noise | Investigate sensitivity to image noise |
| Cropping | Investigate sensitivity to partial scene visibility |

These perturbations are proposed future experiments and are not part of the current masking study.

#### Category-Level Analysis

* Compare robustness across different scene categories.
* Investigate whether indoor and outdoor scenes respond differently to masking.
* Investigate categories with visually similar environments.
* Compare correctly and incorrectly classified images.

#### Alternative Masking Methods

* Replace masked regions with blurred pixels.
* Replace masked regions with random noise.
* Replace masked regions with alternative constant colors.
* Compare square masks against irregular relevance-based masks.

This would help investigate whether the observed results depend on the specific masking method.

#### HPC Extensions

* Execute the experiments on CARC using GPU acceleration.
* Compare CPU and GPU inference performance.
* Investigate the effect of inference batch size on throughput.
* Measure the computational overhead associated with Grad-CAM.
* Scale the robustness experiment to a larger sample.

These would be additional inference-focused performance experiments rather than substitutes for the required training pipeline profiling.

#### Final Limitation

The current experiments are exploratory and examine only 10 randomly sampled images.

The findings should be interpreted as observations about the selected sample rather than definitive conclusions about the entire Places365 dataset.