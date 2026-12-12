"""Small FastAPI wrapper around the repository's final CLIP logistic model."""

from contextlib import asynccontextmanager
from pathlib import Path
import os
import sys

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from predictor import ClipLogisticPredictor  # noqa: E402

MAX_IMAGE_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv(
        "MODEL_PATH",
        APP_ROOT / "backend/models/clip_logistic.json",
    ))
    existing_cache = REPO_ROOT / "outputs/t2i_replacement_20261211/cache/clip"
    cache_dir = Path(os.getenv(
        "CLIP_CACHE_DIR",
        existing_cache if existing_cache.is_dir() else REPO_ROOT / "data/cache/clip",
    ))
    device = os.getenv("MODEL_DEVICE", "auto")
    app.state.predictor = ClipLogisticPredictor(model_path, cache_dir, device)
    yield


app = FastAPI(title="Artwork Classifier", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
async def predict(image: UploadFile = File(...)):
    content = await image.read(MAX_IMAGE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Please upload an image.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image size must not exceed 10 MB.")
    try:
        return app.state.predictor.predict(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail="Could not read the image. Please try another file.") from exc
