import torch

from breizhcrops.models.TempCNN import TempCNN
from mini_dataset import MiniBreizhDataset

from indices import *
from stress import *

# -------------------------------------------------
# Device
# -------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------
# Dataset
# -------------------------------------------------

dataset = MiniBreizhDataset()

# -------------------------------------------------
# Model
# -------------------------------------------------

model = TempCNN(
    input_dim=13,
    sequencelength=45,
    num_classes=3
)

model.load_state_dict(
    torch.load("crop_classifier.pth", map_location=device)
)

model.to(device)
model.eval()

# -------------------------------------------------
# Labels
# -------------------------------------------------

label_names = {
    0: "Barley",
    1: "Wheat",
    2: "Corn"
}

# -------------------------------------------------
# Get one sample
# -------------------------------------------------

raw_x, norm_x, y, pid = dataset[2001]

# -------------------------------------------------
# Crop Prediction
# -------------------------------------------------

with torch.no_grad():

    output = model(
        norm_x.unsqueeze(0).float().to(device)
    )

    probabilities = torch.exp(output)

    confidence, pred = torch.max(probabilities, dim=1)

crop = label_names[pred.item()]

# -------------------------------------------------
# Vegetation Indices
# -------------------------------------------------

ndvi = calculate_ndvi(raw_x)
ndwi = calculate_ndwi(raw_x)
ndmi = calculate_ndmi(raw_x)

avg_ndvi = ndvi.mean().item()
avg_ndwi = ndwi.mean().item()
avg_ndmi = ndmi.mean().item()

# -------------------------------------------------
# Moisture Stress
# -------------------------------------------------

stress = estimate_stress(
    ndvi,
    ndwi,
    ndmi
)

# -------------------------------------------------
# Results
# -------------------------------------------------

print("=" * 60)

print("Parcel ID        :", pid)
print("Ground Truth     :", label_names[y])
print("Predicted Crop   :", crop)
print(f"Confidence       : {confidence.item()*100:.2f}%")

print()

print(f"Average NDVI     : {avg_ndvi:.3f}")
print(f"Average NDWI     : {avg_ndwi:.3f}")
print(f"Average NDMI     : {avg_ndmi:.3f}")

print()

print("Moisture Stress  :", stress)

print("=" * 60)