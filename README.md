# Multi-disease diagnostic tool

Graduation project. A web page (VitaLens) that talks to a FastAPI backend serving two
trained models: a breast ultrasound classifier (benign / malignant / normal) and a
cardiovascular risk model. It is a screening aid and not a diagnosis.

Only these two screenings exist: the breast ultrasound image and the heart risk form.
Both use real trained models.

## Folders

- `run.bat`, `run.sh` start everything
- `frontend/index.html` the web page
- `backend/` the API, the cardio pipeline code and the saved cardio model
- `ml/` training notebooks, data and results for each disease

## Run it

1. Install Python 3.12.
2. Windows: double-click `run.bat`.   Mac/Linux: `bash run.sh`
3. When you see "Application startup complete", open http://127.0.0.1:8000

The first start installs the requirements and downloads the breast models (about 410 MB), so it needs an internet connection and takes a few minutes.

The breast model is three `.keras` files, too big for GitHub. They are in the Hugging Face repo
`JanaBialy/busi-models` and download into `backend/models/` the first time the server starts.
If you already have the files, put them in that folder and nothing gets downloaded.

http://127.0.0.1:8000/docs lets you try the endpoints, and http://127.0.0.1:8000/health shows
whether both models loaded. The backend serves the web page too, so there is nothing else to start.

Use scikit-learn 1.9.1 exactly, the saved cardio model was trained with it (`requirements.txt` does this).

## API

### POST /predict/breast/image

Image as multipart form data, field name `file` (PNG or JPG, any size, it is resized to 224x224).

```
{
  "probability": 0.70,
  "classes": [
    {"name": "Normal", "p": 0.17},
    {"name": "Benign", "p": 0.13},
    {"name": "Malignant", "p": 0.70}
  ],
  "label": "malignant",
  "confidence": 0.70,
  "disclaimer": "..."
}
```

`probability` is the chance of malignant. The result is a weighted average of three
networks (ResNet-50, DenseNet-121, EfficientNet-B0).

### POST /predict/heart/tabular

JSON. `age` and `sex` are required, everything else can be left out or null.

```
{
  "age": 62, "sex": "Male", "height": 170, "weight": 95,
  "sbp": 170, "dbp": 105,
  "cholesterol": "Well above normal", "glucose": "Above normal",
  "smoker": true, "alcohol": false, "active": false
}
```

cholesterol and glucose are "Normal", "Above normal" or "Well above normal".

```
{
  "probability": 0.8801,
  "classes": null,
  "risk_score": 0.8801,
  "risk_score_pct": "88.0%",
  "threshold_used": 0.43,
  "elevated_risk_screening": true,
  "notes": [],
  "disclaimer": "..."
}
```

The score is a relative risk. The training data was 50% disease, so it is not the real
chance of having the disease.

Errors come back as `{"detail": "..."}` with status 400 (bad image), 422 (bad input)
or 503 (breast models not loaded).
