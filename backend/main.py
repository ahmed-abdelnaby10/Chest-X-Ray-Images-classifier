
import os
import io
import time
from typing import List, Dict
from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import numpy as np
from .model_loader import load_model
from .preprocessing import read_image_bytes_to_array, batch_stack
from .db import get_engine, init_db, save_log
import json
from collections import defaultdict

load_dotenv()

API_KEY = os.getenv("API_KEY")
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
MODEL_PATH = "../models/best_model.keras"
CLASS_NAMES = os.getenv("CLASS_NAMES", "NORMAL,PNEUMONIA").split(",")
DB_PATH = os.getenv("DB_PATH","../models/predictions.db")

app = FastAPI(title="Chest X-Ray Pneumonia - EfficientNet-B3")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple rate limiter (IP-based)
WINDOW = 60.0
buckets = defaultdict(lambda: {"count":0, "reset": time.time()+WINDOW})

def check_rate_limit(ip: str):
    b = buckets[ip]
    now = time.time()
    if now > b["reset"]:
        b["count"] = 0
        b["reset"] = now + WINDOW
    b["count"] += 1
    if b["count"] > RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

# DB
engine = get_engine(DB_PATH)
init_db(engine)

# Load model
try:
    model = load_model(MODEL_PATH)
    MODEL_LOADED = True
except Exception as e:
    print("Model load error:", e)
    MODEL_LOADED = False
    model = None

class PredictResponse(BaseModel):
    klass: str
    confidence: float
    predictions: Dict[str, float]

@app.get("/health")
def health():
    return {"status":"healthy","model_loaded": MODEL_LOADED}

def require_api_key(x_api_key: str | None):
    if API_KEY and (x_api_key != API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")

def predict_ndarray(arr: np.ndarray) -> PredictResponse:
    # Ensure shape [N,H,W,C]
    if arr.ndim == 3:
        arr = arr[None, ...]
    preds = model.predict(arr, verbose=0).ravel()
    # binary -> probability of class 1 (PNEUMONIA)
    results = []
    for p in preds:
        conf1 = float(p)
        conf0 = float(1.0 - p)
        if conf1 >= conf0:
            top = (CLASS_NAMES[1], conf1)
        else:
            top = (CLASS_NAMES[0], conf0)
        results.append((top, {"NORMAL": conf0, "PNEUMONIA": conf1}))
    return results

@app.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    x_api_key: str | None = Header(default=None)
):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    require_api_key(x_api_key)
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    content = await file.read()
    try:
        arr = read_image_bytes_to_array(content)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")
    (top, top3) = predict_ndarray(arr)[0]
    # log
    save_log(engine,
             client_ip=client_ip,
             filename=file.filename,
             top_class=top[0],
             confidence=top[1],
             top3_json=json.dumps(top3))
    return {"klass": top[0], "confidence": top[1], "predictions": top3}

@app.post("/predict/batch")
async def predict_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    x_api_key: str | None = Header(default=None)
):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    require_api_key(x_api_key)
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    arrays = []
    names = []
    for f in files:
        try:
            content = await f.read()
            arr = read_image_bytes_to_array(content)
            arrays.append(arr); names.append(f.filename)
        except Exception:
            continue
    if not arrays:
        raise HTTPException(status_code=400, detail="No valid images found")
    stacked = batch_stack(arrays)
    results = predict_ndarray(stacked)
    out = []
    for (name, (top, top3)) in zip(names, results):
        save_log(engine,
                 client_ip=client_ip,
                 filename=name,
                 top_class=top[0],
                 confidence=top[1],
                 top3_json=json.dumps(top3))
        out.append({"filename": name, "klass": top[0], "confidence": top[1], "predictions": top3})
    return {"results": out}
