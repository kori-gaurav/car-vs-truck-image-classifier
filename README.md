# Car vs Truck Image Classifier (Streamlit UI)

An end-to-end image classification web app trained on `c:\GAURAV INTERACT\archive.zip` (**10,168 JPEG images**, 128×128 RGB — `Car` vs `Truck`).

## Live Demo
https://car-vs-truck-image-classifier-ipdjruuvv7znkcutif3rzn.streamlit.app/

## Dataset
- Source: https://www.kaggle.com/datasets/ryanholbrook/car-or-truck
- `dataset.csv` — filename, class, split and path for all 10,168 images

## Features
- **Single Image Classification**: Upload an image, capture via camera, or test immediately with random validation samples. Includes probability breakdown, latency metric, confidence threshold warnings, and **Grad-CAM focus heatmaps**.
- **Batch Classification**: Classify multiple images at once, filter predictions by class, and export results as CSV.
- **Model Performance Dashboard**: Interactive Plotly confusion matrix, ROC curve, Precision-Recall curve, confidence histogram, per-class metrics, 5-fold CV tuning table, and error analysis gallery.
- **Dataset Explorer**: Split distribution chart, integrity summary (corrupted check & train/valid hash overlap), and live sample browser.

## Project Structure
- `app.py` — Streamlit web application
- `model_def.py` — Shared PyTorch model architecture, transforms, and Grad-CAM utility
- `train.py` — Feature extraction, stratified CV training, evaluation, and checkpoint export
- `models/car_truck_model.pt` — Self-contained offline PyTorch checkpoint (MobileNetV2 + folded scaler/linear head)
- `models/metrics.json` — Full validation metrics and curve data
- `data/` — Extracted `train/` and `valid/` folders from `archive.zip`
- `run_app.bat` — One-click Windows launcher

## Run Locally
```powershell
cd "C:\Users\admin\.gemini\antigravity\scratch\car_truck_classifier"
.venv\Scripts\streamlit.exe run app.py
```

## Retrain
```powershell
.venv\Scripts\python.exe train.py
```
