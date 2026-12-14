# Artwork Classifier Web App

The Vue frontend uploads an illustration to a FastAPI backend. The backend
returns an AI score and a binary prediction for the image.

## Start the app

Use Python 3.10 or later and Node.js 18 or later. Open two PowerShell
terminals at the repository root. In the first terminal, set up the backend
and start Uvicorn.

```powershell
python -m venv .venv-app
.\.venv-app\Scripts\Activate.ps1
python -m pip install -r APP/backend/requirements.txt
python -m uvicorn main:app --app-dir APP/backend --reload
```

The app loads the bundled logistic regression head on top of a frozen CLIP
encoder. On first use, CLIP downloads the pretrained backbone weights if
they are missing from the cache.

Start the frontend in the second terminal.

```powershell
cd APP/frontend
npm install
npm run dev
```

Open the local URL printed by Vite, usually `http://localhost:5173`.
The app accepts JPEG, PNG, WebP and AVIF images up to 10 MB each.

## Switch models

The bundled demo head differs from the frozen logistic head in the
[final report](../results/clip_replacement_seed42/README.md). To use the
report model, run the following in the backend terminal from the repository
root before starting Uvicorn. Update the run directory for a reproduced run.

```powershell
$env:MODEL_PATH = (Resolve-Path 'outputs/clip_replacement_seed42/frozen_logistic/model.json').Path
```

The current adapter accepts frozen CLIP logistic JSON files only. To change
the head, replace `backend/models/clip_logistic.json` or set `MODEL_PATH`.
Set `MODEL_DEVICE` to `auto`, `cpu` or `cuda`. Set `CLIP_CACHE_DIR` to
choose the backbone cache directory.

```powershell
$env:MODEL_PATH = "D:\path\to\model.json"
$env:CLIP_CACHE_DIR = "D:\path\to\clip-cache"
$env:MODEL_DEVICE = "cpu"
python -m uvicorn main:app --app-dir APP/backend --reload
```

## API and model adapter

The frontend sends the file in the `image` field of `POST /api/predict`.
The adapter in [backend/predictor.py](backend/predictor.py) accepts raw
image bytes through `predict(image_bytes)` and returns a response like this.

```json
{"label": 1, "class": "ai", "ai_score": 0.87}
```

To support a different model architecture, implement the same interface and
load the new predictor in the `lifespan` function in
[backend/main.py](backend/main.py). Keep the upload field and JSON response
structure unchanged. Use `GET /api/health` to check the service status.
