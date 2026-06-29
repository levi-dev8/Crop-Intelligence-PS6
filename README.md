# 🌾 Crop Intelligence PS-6

AI-powered Crop Classification and Irrigation Decision Support System for Iron Hack2Skill Problem Statement 6.

---

# Current Features

* TempCNN-based crop classification
* Supported crops:

  * Wheat
  * Barley
  * Corn
* NDVI calculation
* NDWI calculation
* NDMI calculation
* Moisture stress estimation
* Irrigation decision engine (under development)

---

# Project Structure

```text
train_classifier.py          Train the crop classifier
predict.py                   Predict crop and generate report
mini_dataset.py              Dataset loader
generate_mini_dataset.py     Generate balanced dataset
indices.py                   NDVI, NDWI, NDMI calculations
stress.py                    Moisture stress estimation
decision_engine.py           Irrigation recommendation logic
models/TempCNN.py            TempCNN architecture
```

---

# Environment Setup

## Clone Repository

```bash
git clone https://github.com/levi-dev8/Crop-Intelligence-PS6.git

cd Crop-Intelligence-PS6
```

## Create Virtual Environment

```bash
python3 -m venv venv
```

Linux

```bash
source venv/bin/activate
```

Windows

```powershell
venv\Scripts\activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Dataset

Download the BreizhCrops dataset following the official project instructions.

Place the downloaded dataset inside:

```text
data/
```

---

# Generate Dataset

Generate a balanced dataset of:

* Wheat
* Barley
* Corn

```bash
python generate_mini_dataset.py
```

This creates

```text
mini_dataset.csv
```

---

# Train the Model

```bash
python train_classifier.py
```

Output

```text
crop_classifier.pth
```

---

# Run Prediction

```bash
python predict.py
```

Example output

```text
Parcel ID

Ground Truth

Predicted Crop

Confidence

NDVI

NDWI

NDMI

Moisture Stress
```

---

# Current Model

Architecture

TempCNN

Input

45 × 13 Sentinel-2 Time Series

Output Classes

* Wheat
* Barley
* Corn

Current Test Accuracy

76.22%

---

# Acknowledgements

This project builds upon the BreizhCrops dataset and TempCNN implementation. Additional modules for crop classification, vegetation index computation, moisture stress estimation, and irrigation decision support were developed for the Iron Hack2Skill PS-6 project.
