
# Chest X-Ray Pneumonia Classifier (EfficientNet-B3)

End-to-end deep learning app for Pneumonia detection on Chest X-Ray images using **TensorFlow/Keras** (EfficientNet-B3), **FastAPI** backend, **SQLite** logging, **Docker** deployment, and a simple **HTML/CSS/JS** frontend.

## Features
- Dataset: Kaggle *Chest X-Ray Images (Pneumonia)*
- Transfer Learning with **EfficientNet-B3**
- Mixed Precision, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
- Class Weights or Focal Loss (switchable)
- Evaluation: AUC, Confusion Matrix, Classification Report
- **FastAPI** backend with:
  - `/health` health check
  - `/predict` single-image prediction
  - `/predict/batch` batch prediction
  - CORS, input validation, error handling
  - API key authentication (optional)
  - Simple in-memory rate limiting
  - **SQLite** logging of predictions (timestamp, top-3, scores, client info)
- Frontend (HTML/CSS/JS): drag-n-drop upload, preview, progress spinner, top-3 bars, dark mode toggle
- Dockerfile + docker-compose (backend + static frontend)
- Documentation + example notebook scaffolds

### Project Structure
See `REQUIRED PROJECT STRUCTURE` in the exam. This repo mirrors it.

## Setup

### 0) Dataset
Download Kaggle dataset and place as follows:
```
data/raw/chest_xray/
  train/
    NORMAL/...
    PNEUMONIA/...
  val/           # (if not provided, script will split)
  test/
    NORMAL/...
    PNEUMONIA/...
```
You can export Kaggle via CLI, then unzip into `data/raw/`.

### 1) Python env
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you have GPU and CUDA set up:
```bash
pip install 'tensorflow[cuda]==2.16.*'
```

### 2) Notebooks
Open the notebooks in `notebooks/` to explore data and run training or run the scripts directly:

```bash
python scripts/data_preprocessing.py
python scripts/train_efficientnet_b3.py
```

### 3) FastAPI backend
```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 4) Frontend
Open `frontend/index.html` (or serve statically). In Docker, `docker-compose up` will run both.

### 5) Docker
```bash
docker-compose up --build
```

## Environment Variables (Backend)
Create `backend/.env` or export in shell:
```
API_KEY=change_me_optional
RATE_LIMIT_PER_MIN=60
MODEL_PATH=../models/best_model.keras
CLASS_NAMES="NORMAL,PNEUMONIA"
DB_PATH=../models/predictions.db
```

## API
- `GET /health` -> `{"status":"healthy","model_loaded":true}`
- `POST /predict` multipart/form-data `file` -> top class, confidence, top-3 map
- `POST /predict/batch` multiple files `files` -> array of results

## Training Artifacts
- `models/best_model.keras`
- `models/training_history.json`
- `docs/screenshots/` with curves and confusion matrix

## License
Educational use.
