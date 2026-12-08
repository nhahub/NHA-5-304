import io
import os
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from cardio_pipeline import load_bundle, predict_cardio_risk

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
FRONTEND_DIR = os.path.join(HERE, "..", "frontend")

# change this to the huggingface repo that holds the .keras files
HF_REPO = os.environ.get("HF_REPO", "JanaBialy/busi-models")

IMG_SIZE = 224
CLASSES = ["benign", "malignant", "normal"]
BREAST_FILES = {
    "resnet50": "best_resnet50_sqrt.keras",
    "densenet121": "best_densenet121.keras",
    "efficientnetb0": "best_efficientnetb0.keras",
}
# fusion weights from breast_fusion_config.json
BREAST_WEIGHTS = {
    "resnet50": 0.32616559075908635,
    "densenet121": 0.3583384526914035,
    "efficientnetb0": 0.3154959565495101,
}
CARDIO_FILE = "cardio_risk_pipeline.joblib"
BREAST_DISCLAIMER = "Screening aid only, not a medical diagnosis. Always consult a doctor."

state = {"breast_models": None, "cardio_bundle": None, "breast_error": None}


def model_path(filename):
    # use the local file if it exists, otherwise download it
    local = os.path.join(MODELS_DIR, filename)
    if os.path.exists(local):
        return local
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, filename, local_dir=MODELS_DIR)


def load_breast_models():
    import tensorflow as tf
    return {name: tf.keras.models.load_model(model_path(f), compile=False)
            for name, f in BREAST_FILES.items()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["cardio_bundle"] = load_bundle(os.path.join(MODELS_DIR, CARDIO_FILE))
    try:
        state["breast_models"] = load_breast_models()
    except Exception as e:
        # keep the cardio endpoint working even if the breast models are missing
        state["breast_error"] = repr(e)
        print("breast models not loaded:", state["breast_error"])
    yield


app = FastAPI(title="Diagnostic API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok",
            "breast_loaded": state["breast_models"] is not None,
            "cardio_loaded": state["cardio_bundle"] is not None,
            "breast_error": state["breast_error"]}


@app.post("/predict/breast/image")
async def predict_breast(file: UploadFile = File(...)):
    if state["breast_models"] is None:
        raise HTTPException(503, f"Breast models not loaded: {state['breast_error']}")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file is not a valid image (use PNG or JPG).")

    import tensorflow as tf
    # same resize as in training. the models do their own preprocessing, so pixels stay 0-255
    x = tf.image.resize(np.asarray(img, dtype="float32"), [IMG_SIZE, IMG_SIZE])
    x = tf.expand_dims(x, 0)

    probs = sum(BREAST_WEIGHTS[n] * m(x, training=False).numpy()[0]
                for n, m in state["breast_models"].items())
    i = int(np.argmax(probs))
    p = {c: float(v) for c, v in zip(CLASSES, probs)}
    return {
        # the frontend reads "probability" (chance of malignant) and "classes" in this order
        "probability": p["malignant"],
        "classes": [
            {"name": "Normal", "p": p["normal"]},
            {"name": "Benign", "p": p["benign"]},
            {"name": "Malignant", "p": p["malignant"]},
        ],
        "label": CLASSES[i],
        "confidence": float(probs[i]),
        "disclaimer": BREAST_DISCLAIMER,
    }


LEVELS = {"normal": 1, "above normal": 2, "well above normal": 3}


class HeartInput(BaseModel):
    age: float                         # required
    sex: str                           # "Female" or "Male"
    height: Optional[float] = None     # cm
    weight: Optional[float] = None     # kg
    sbp: Optional[float] = None        # systolic
    dbp: Optional[float] = None        # diastolic
    cholesterol: Optional[str] = None  # Normal / Above normal / Well above normal
    glucose: Optional[str] = None      # same options
    smoker: Optional[bool] = None
    alcohol: Optional[bool] = None
    active: Optional[bool] = None


@app.post("/predict/heart/tabular")
def predict_heart(data: HeartInput):
    sex = data.sex.strip().lower()
    if sex not in ("female", "male"):
        raise HTTPException(422, 'sex must be "Female" or "Male".')
    levels = {}
    for field in ("cholesterol", "glucose"):
        value = getattr(data, field)
        if value is not None:
            if value.strip().lower() not in LEVELS:
                raise HTTPException(422, f"{field} must be Normal, Above normal or Well above normal.")
            levels[field] = LEVELS[value.strip().lower()]

    patient = {
        "age_years": data.age,
        "gender": 1 if sex == "female" else 2,
        "height": data.height,
        "weight": data.weight,
        "ap_hi": data.sbp,
        "ap_lo": data.dbp,
        "cholesterol": levels.get("cholesterol"),
        "gluc": levels.get("glucose"),
        "smoke": None if data.smoker is None else int(data.smoker),
        "alco": None if data.alcohol is None else int(data.alcohol),
        "active": None if data.active is None else int(data.active),
    }
    patient = {k: v for k, v in patient.items() if v is not None}
    try:
        result = predict_cardio_risk(patient, state["cardio_bundle"])
    except ValueError as e:
        raise HTTPException(422, str(e))
    # the frontend reads "probability", the other fields are extra
    return {"probability": result["risk_score"], "classes": None, **result}


# Serve the web page from the same server, so one command starts everything.
# This must stay at the end: the API routes above are matched first.
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
