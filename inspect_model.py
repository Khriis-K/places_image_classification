# Before implementing Grad-CAM will understand the model
import torch 
import torch.nn as nn
from torchvision.models import resnet50

# Loading the checkpoint into my local CPU
checkpoint = torch.load("models/best.pt", map_location="cpu", weights_only=True)

print(type(checkpoint))

if isinstance(checkpoint, dict):
    print(checkpoint.keys()) 

# Inspecting the training information:
# From dictionary accesing epoch, val_top1, valtop5, and args
print(f"Epoch: {checkpoint["epoch"]}")
print(f"Top-1 accuracy: {checkpoint["val_top1"]}")
print(f"Top-5 accruacy: {checkpoint["val_top5"]}")
print(f"Training arguments: {checkpoint["args"]}")

# Inspecting the model weights
# acessing the model from the dictionary (learned parameters)
model_weights = checkpoint['model']

print(type(model_weights)) #model_weights is a collection ordered dictionary

#Display the first 10 parameter names (these are the parameter names associated with resnet50 network architecture)
print(list(model_weights.keys())[:10])

# reconstruct the ResNet-50 architecture
model = resnet50(weights=None) #using weights=None because already have the trained weights

# change the final classification layer to 365 classes
model.fc = nn.Linear(model.fc.in_features, 365)

# Loading the trained model parameters
model.load_state_dict(checkpoint['model'])

# Switch the model to evalutation mode
model.eval() #changesthe behavior of layers such as batch normalization for evalation

print("Model successfully loaded!")

# Verifying the model's output dimensions
# before feeding it an actual image, testing it using a randomly generated tensor:

# Generate a dummy RGB image
dummy_image= torch.randn(1, 3, 224, 224)

# Performing inference without calculating gradients
with torch.no_grad():
    output = model(dummy_image)

print(f"Input shape: {dummy_image.shape}")
print(f"Output shape: {output.shape}")

# Loading my first actual image
from PIL import Image
import matplotlib.pyplot as plt

image_path = ("places365_sample/val_256/Places365_val_00000454.jpg")

image = Image.open(image_path). convert("RGB")

print("Original image size:", image.size)

plt.imshow(image)
plt.axis("off")
plt.savefig("original_image.png", bbox_inches="tight")
plt.close()

# Understanding preprocessing applying same evaluation used 
from torchvision import transforms

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Generating first prediction
input_tensor = preprocess(image)

print("Before unsqueeze:", input_tensor.shape)

input_tensor = input_tensor.unsqueeze(0)

print("After unsqueeze:", input_tensor.shape)

with torch.no_grad():
    output = model(input_tensor)

probabilities = torch.softmax(output, dim=1)

confidence, predicted_class = probabilities.max(dim=1)

print("Predicted class ID:", predicted_class.item())
print(f"Confidence: {confidence.item() * 100}%")

# Converting the predicted class ID into a category name ( to make it human-readbale scene category)
# using categories_places365.txt file
import pandas as pd

categories = pd.read_csv(
    "places365_sample/categories_places365.txt",
    sep=r"\s+",
    header=None,
    names=["category", "class_id"]
)

print(categories.head())

# retrieving the predicted category
predicted_id = predicted_class.item()

predicted_category = categories.loc[
    categories["class_id"] == predicted_id,
    "category"
].iloc[0]

print("Predicted category:", predicted_category)

# retrieving the actual ground truth label
# using places365_val.txt to do that
from pathlib import Path

labels = pd.read_csv(
    "places365_sample/places365_val.txt",
    sep=r"\s+",
    header=None,
    names=["filename", "class_id"]
)

filename = Path(image_path).name

actual_id = labels.loc[
    labels["filename"] == filename,
    "class_id"
].iloc[0]

actual_category = categories.loc[
    categories["class_id"] == actual_id,
    "category"
].iloc[0]

print("Actual class ID:", actual_id)
print("Actual category:", actual_category)

# Evaluating whether the prediction is correct
print("Predicted category:", predicted_category)
print("Actual category:", actual_category)
print("Confidence:", confidence.item() * 100, "%")
print("Correct prediction:", predicted_id == actual_id)

# Generating the top 5-predictions before implementing Grad-CAM, to see whether
# hotel room was at least amond the model's five highest predictions. 
top5_probs, top5_ids = torch.topk(probabilities, 5, dim=1)

print("\nTop 5 predictions:")

for prob, class_id in zip(top5_probs[0], top5_ids[0]):
    category = categories.loc[
        categories["class_id"] == class_id.item(),
        "category"
    ].iloc[0]

    print(f"{category}: {prob.item():.2%}")

print("Top-5 correct:", actual_id in top5_ids[0].tolist())