# ResNet50 Transfer Learning Classifier

![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React%2018-Vite-61DAFB?style=flat-square&logo=react&logoColor=black)
![Backbone](https://img.shields.io/badge/Backbone-ResNet50%20(ImageNet)-1F2937?style=flat-square)

End-to-end **PyTorch transfer learning** system built on a pretrained **ResNet50** backbone for 6-class image classification (~82% validation accuracy on a ~1,700-image vehicle condition benchmark). The repository covers both the offline experimentation pipeline (training and hyperparameter tuning notebooks) and a low-latency inference stack (FastAPI lifespan-managed model server, React + Vite client, and ReportLab PDF diagnostic report generation).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Experimentation"]
        DS["Labeled Dataset<br/>(~1,700 images, 6 classes)"]
        BB["ImageNet ResNet50<br/>(Frozen Conv Backbone)"]
        HT["Hyperparameter Tuning<br/>(LR & Dropout Search)"]
        TR["Fine-Tuning Pipeline<br/>(damage_pred.ipynb)"]
        CKPT["Model Checkpoint<br/>(saved_model.pth)"]

        DS --> HT --> TR
        BB --> TR --> CKPT
    end

    subgraph Online["Online Inference & Reporting Service"]
        UI["React 18 + Vite Client"]
        API["FastAPI Server<br/>(Lifespan Singleton)"]
        PRE["Preprocessing<br/>Resize 224x224 + ImageNet Norm"]
        INF["CarClassifierResNet<br/>(eval mode, CPU/CUDA)"]
        MEM["In-Memory Store<br/>(Predictions & UUID Shares)"]
        PDF["ReportLab Engine<br/>(A4 Diagnostic PDF)"]

        UI -->|Multipart Upload| API
        CKPT -.->|Loaded once at startup| API
        API --> PRE --> INF --> MEM
        INF -->|JSON Probabilities| UI
        MEM --> PDF -->|Downloadable Report| UI
    end
```

---

## Model & Transfer Learning Specification

The inference model is defined in [`ui/backend/model.py`](ui/backend/model.py) (`CarClassifierResNet`):

| Parameter | Value |
|---|---|
| **Backbone** | `torchvision.models.resnet50` (ImageNet-pretrained weights during training) |
| **Feature Extractor** | Convolutional layers frozen (`requires_grad = False`) |
| **Classification Head** | `nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 6))` |
| **Input Resolution** | `224 x 224` RGB |
| **Normalization** | `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` |
| **Dataset** | ~1,700 labeled front/rear vehicle images across 6 classes |
| **Validation Accuracy** | ~82% |
| **Inference Latency** | < 200 ms per image (auto-selects CUDA when available, falls back to CPU) |

### Experimentation Workflow

1. **Backbone Freezing:** Retain general visual representations from ImageNet weights to prevent overfitting on a mid-sized dataset (~1,700 images).
2. **Hyperparameter Search:** Evaluate learning-rate schedules and dropout regularization in [`training/hyperparam_tuning.ipynb`](training/hyperparam_tuning.ipynb).
3. **Training & Export:** Train the selected configuration with data augmentation in [`training/damage_pred.ipynb`](training/damage_pred.ipynb) and export `state_dict` weights to `saved_model.pth`.
4. **Serving Lifecycle:** Load `saved_model.pth` once inside FastAPI's `lifespan` context manager (`model.eval()`) so every request reuses the in-memory singleton without reload overhead.

---

## Label Taxonomy

| Class Key | Display Label | Description |
|---|---|---|
| `F_Normal` | Front Normal | Front view — no visible damage |
| `F_Breakage` | Front Breakage | Front view — broken components (headlights, bumper, grille) |
| `F_Crushed` | Front Crushed | Front view — structural crush deformation |
| `R_Normal` | Rear Normal | Rear view — no visible damage |
| `R_Breakage` | Rear Breakage | Rear view — broken components (taillights, trunk/boot) |
| `R_Crushed` | Rear Crushed | Rear view — structural crush deformation |

---

## Repository Structure

```text
resnet50-transfer-learning-classifier/
├── training/
│   ├── damage_pred.ipynb          # End-to-end ResNet50 transfer learning pipeline
│   └── hyperparam_tuning.ipynb    # Learning rate and dropout tuning experiments
└── ui/
    ├── backend/
    │   ├── main.py                # FastAPI app, lifespan loader, inference & PDF routes
    │   ├── model.py               # CarClassifierResNet architecture and load_model()
    │   ├── requirements.txt       # Backend runtime dependencies
    │   └── saved_model.pth        # Trained weights (untracked; generated from training)
    └── frontend/
        ├── public/
        │   └── car-icon.svg
        └── src/
            ├── App.jsx            # Upload, inference visualization, PDF & share UI
            ├── App.css            # Application stylesheet
            └── main.jsx           # Vite entry point
```

---

## Local Development

### Prerequisites

- Python 3.9+
- Node.js 18+
- Trained checkpoint `saved_model.pth` placed at `ui/backend/saved_model.pth` (generated via `training/damage_pred.ipynb`)

### 1. Clone the Repository

```bash
git clone https://github.com/PradeepSomannavar/resnet50-transfer-learning-classifier.git
cd resnet50-transfer-learning-classifier
```

### 2. Run the Inference API (FastAPI + PyTorch)

```bash
cd ui/backend
python -m venv .venv
.\.venv\Scripts\activate      # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

- API base URL: `http://localhost:8000`
- OpenAPI / Swagger UI: `http://localhost:8000/docs`

### 3. Run the Frontend Client (React + Vite)

```bash
cd ui/frontend
npm install
npm run dev
```

- Web client: `http://localhost:5173`

---

## API Contract

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service liveness and model load status |
| `GET` | `/stats` | Aggregate scan count, reported validation accuracy, and status |
| `POST` | `/predict` | Accepts `multipart/form-data` (`file`) and returns top prediction + softmax distribution |
| `GET` | `/report/{id}` | Generates and streams an A4 ReportLab PDF diagnostic report |
| `POST` | `/share` | Registers a prediction under a shareable UUID |
| `GET` | `/share/{id}` | Retrieves a previously shared prediction payload |

### Sample Response (`POST /predict`)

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

## Operational Notes & Limitations

- **Artifact Management:** `saved_model.pth` (~94 MB) is intentionally excluded from Git. Train and export weights via `training/damage_pred.ipynb` before starting the backend; startup fails fast with `FileNotFoundError` if the checkpoint is missing.
- **Ephemeral State:** Prediction records (`_predictions`) and share links (`_shares`) are stored in-memory in `main.py` and reset across server restarts. For multi-worker or persistent deployments, replace with Redis or a relational store.
- **CORS Configuration:** `allow_origins=["*"]` is enabled for local development and should be restricted to explicit frontend origins in production.
- **Input Domain:** The model is trained strictly on front and rear vehicle perspectives; side-profile or heavily occluded images are out-of-distribution.

---

## Author

**Pradeep Somannavar** — [GitHub](https://github.com/PradeepSomannavar)
