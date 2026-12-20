<h1 align="center">ResNet50 Transfer Learning Classifier</h1>

<p align="center">
  <strong>End-to-end PyTorch Deep Learning &amp; Transfer Learning project using a fine-tuned ResNet50 CNN</strong><br/>
  Multi-class image classification (6 classes, ~82% validation accuracy) with hyperparameter tuning notebooks, FastAPI inference server, React + Vite UI, and PDF diagnostic reports.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-Transfer%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Backbone-ResNet50-00bcd4?style=flat-square"/>
  <img src="https://img.shields.io/badge/Val%20Accuracy-~82%25-4caf50?style=flat-square"/>
  <img src="https://img.shields.io/badge/Classes-6-ff9800?style=flat-square"/>
  <img src="https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Frontend-React%20%2B%20Vite-61dafb?style=flat-square&logo=react&logoColor=black"/>
</p>

---

## Demo

![Inference UI Demo](docs/ui-demo-v2.png)

---

## Overview

This repository showcases an end-to-end **Deep Learning & Transfer Learning** workflow in **PyTorch** — from data augmentation, backbone freezing, and systematic hyperparameter tuning to production-style model serving.

As a real-world computer vision benchmark, the fine-tuned **ResNet50** model classifies **6 front-and-rear vehicle condition categories** (~1,700 labeled images) in under **0.2 seconds** per image, exposed through a singleton-loaded **FastAPI** inference API and a responsive **React + Vite** web interface with downloadable **ReportLab** PDF diagnostic reports.

---

## Deep Learning & Transfer Learning Methodology

| Component | Details |
|---|---|
| **Pretrained Backbone** | `torchvision.models.resnet50` (ImageNet weights) |
| **Transfer Strategy** | Freeze pretrained convolutional feature extractor; replace final FC head with `Dropout(0.5) -> Linear(2048 -> 6)` |
| **Input Pipeline** | `224 x 224` RGB tensors with ImageNet normalization and training-time data augmentation |
| **Dataset Size** | ~1,700 labeled images across 6 classes |
| **Hyperparameter Tuning** | Systematic learning-rate and dropout experiments (`training/hyperparam_tuning.ipynb`) |
| **Validation Accuracy** | **~82%** across 6 classes |
| **Inference Runtime** | `< 0.2s` per image, auto-detected CPU/GPU, singleton model loaded once at startup |

### Training & Experimentation Pipeline

1. **Backbone Initialization:** Load ImageNet-pretrained ResNet50 weights via `torchvision`.
2. **Feature Extraction & Head Replacement:** Freeze convolutional layers to preserve general visual features and attach a regularized classifier head (`Dropout(0.5) -> Linear(2048 -> 6)`).
3. **Hyperparameter Optimization:** Tune learning rate schedules and dropout rates in `training/hyperparam_tuning.ipynb` to reduce overfitting on the ~1,700-image dataset.
4. **Full Training & Checkpointing:** Train and evaluate the best configuration in `training/damage_pred.ipynb`, exporting weights to `saved_model.pth`.
5. **Production Serving:** Load weights once in memory inside `ui/backend/model.py` (`CarClassifierResNet`) and serve predictions via FastAPI.

---

## Target Classes (6-Class Benchmark)

| Class | Label | Description |
|---|---|---|
| `F_Normal` | Front Normal | Front view — no visible damage |
| `F_Breakage` | Front Breakage | Front view — broken components (headlights, bumper, etc.) |
| `F_Crushed` | Front Crushed | Front view — severe crush damage |
| `R_Normal` | Rear Normal | Rear view — no visible damage |
| `R_Breakage` | Rear Breakage | Rear view — broken components (taillights, boot, etc.) |
| `R_Crushed` | Rear Crushed | Rear view — severe crush damage |

> **Note:** The classifier is trained on front and rear views. Clear, well-lit front or rear photos yield the highest-confidence predictions.

---

## Application Features

| Feature | Description |
|---|---|
| **Sub-200ms Inference** | ResNet50 forward pass with singleton model caching |
| **Per-Class Probabilities** | Full softmax confidence breakdown across all 6 classes |
| **PDF Diagnostic Report** | Downloadable ReportLab PDF containing the image, predicted label, confidence bar, and class probabilities |
| **Shareable Result Links** | UUID-based shareable endpoints (`/share/{id}`) |
| **Responsive Frontend** | Clean React 18 + Vite UI for desktop, tablet, and mobile |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Deep Learning** | PyTorch, torchvision, Jupyter Notebooks |
| **Backend API** | FastAPI, Uvicorn |
| **PDF Generation** | ReportLab |
| **Frontend** | React 18, Vite, Vanilla CSS |

---

## Project Structure

```text
resnet50-transfer-learning-classifier/
├── training/
│   ├── damage_pred.ipynb          # Full ResNet50 transfer learning training pipeline
│   └── hyperparam_tuning.ipynb    # Learning rate & dropout tuning experiments
├── ui/
│   ├── backend/
│   │   ├── main.py                # FastAPI inference & reporting endpoints
│   │   ├── model.py               # CarClassifierResNet definition & load_model()
│   │   ├── requirements.txt       # Backend dependencies
│   │   └── saved_model.pth        # Trained PyTorch weights (not tracked in git)
│   └── frontend/
│       ├── public/
│       │   └── car-icon.svg
│       └── src/
│           ├── App.jsx            # Main React inference dashboard
│           ├── App.css            # Custom styling
│           └── main.jsx           # Vite entry point
└── docs/
    └── ui-demo-v2.png             # Application screenshot
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- Node.js 18+
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/PradeepSomannavar/resnet50-transfer-learning-classifier.git
cd resnet50-transfer-learning-classifier
```

### 2. Backend Setup (FastAPI + PyTorch)

```bash
cd ui/backend
pip install -r requirements.txt
```

Place your trained `saved_model.pth` (generated via `training/damage_pred.ipynb`) inside `ui/backend/`, then start the API:

```bash
uvicorn main:app --port 8000 --reload
```

- API base URL: **[http://localhost:8000](http://localhost:8000)**
- Interactive Swagger docs: **[http://localhost:8000/docs](http://localhost:8000/docs)**

### 3. Frontend Setup (React + Vite)

In a second terminal:

```bash
cd ui/frontend
npm install
npm run dev
```

Open **[http://localhost:5173](http://localhost:5173)** in your browser.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check server and loaded model status |
| `GET` | `/stats` | Scan count, model accuracy, and system status |
| `POST` | `/predict` | Upload an image (`multipart/form-data`) for ResNet50 classification |
| `GET` | `/report/{id}` | Download formatted PDF diagnostic report |
| `POST` | `/share` | Create a shareable UUID link for a prediction |
| `GET` | `/share/{id}` | Retrieve a shared prediction result |

### Example Response (`POST /predict`)

```json
{
  "prediction_id": "8ad0a4f8-20fd-4390-bb6a-81e0b187fd0e",
  "predicted_class": "F_Crushed",
  "predicted_label": "Front Crushed",
  "confidence": 99.87,
  "all_probabilities": {
    "F_Breakage": 0.03,
    "F_Crushed": 99.87,
    "F_Normal": 0.02,
    "R_Breakage": 0.04,
    "R_Crushed": 0.02,
    "R_Normal": 0.02
  },
  "process_time_s": 0.118,
  "filename": "car_front.jpg",
  "timestamp": "2026-03-28T03:44:32Z"
}
```

---

## Important Notes

- `saved_model.pth` (~94 MB) is excluded from git. Train the model using `training/damage_pred.ipynb` and place the exported checkpoint at `ui/backend/saved_model.pth`.
- Shared prediction links (`/share/{id}`) are stored in memory and reset when the backend restarts.

---

## Author

**Pradeep Somannavar**  
[GitHub](https://github.com/PradeepSomannavar) · [resnet50-transfer-learning-classifier](https://github.com/PradeepSomannavar/resnet50-transfer-learning-classifier)
