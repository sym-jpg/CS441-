"""sklearn pipeline factory plus save / load / single-image prediction."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import SEED
from ..features.pixels import image_features

# Feature families compared in experiments/compare_features.py.
# reducer: "pca" (PCA, fit on pixels) or "scaler" (StandardScaler, fit on embeddings).
FAMILIES = {
    "pixel_baseline": {"representation": "pixel", "reducer": "pca", "components": 100, "kernel": "linear"},
    "pixel_rbf": {"representation": "pixel", "reducer": "pca", "components": 50, "kernel": "rbf"},
    "resnet_linear": {"representation": "resnet", "reducer": "scaler", "components": None, "kernel": "linear"},
    "resnet_rbf": {"representation": "resnet", "reducer": "scaler", "components": None, "kernel": "rbf"},
}


def build_pipeline(reducer="pca", components=100, kernel="linear", c=1.0, gamma="scale", seed=SEED):
    if kernel not in {"linear", "rbf"}:
        raise ValueError("kernel must be linear or rbf")
    if reducer == "pca":
        first = ("pca", PCA(n_components=components, svd_solver="randomized", random_state=seed))
    elif reducer == "scaler":
        first = ("scaler", StandardScaler())
    else:
        raise ValueError("reducer must be pca or scaler")
    return Pipeline([first, ("svm", SVC(kernel=kernel, C=c, gamma=gamma, random_state=seed))])


def make_pipeline(n_components=100, kernel="linear", c=1.0, gamma="scale", seed=SEED):
    """PCA + SVC (the original pixel baseline)."""
    return build_pipeline("pca", n_components, kernel, c, gamma, seed)


def family_pipeline(family, c, gamma="scale"):
    spec = FAMILIES[family]
    return build_pipeline(spec["reducer"], spec["components"], spec["kernel"], c, gamma)


def save_model(path: Path, pipeline: Pipeline, metadata: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, path)


def load_model(path: Path):
    """Load only trusted joblib files (pickle can execute code)."""
    return joblib.load(path)


def predict_image(model_path: Path, image_path: Path):
    bundle = load_model(model_path)
    metadata = bundle["metadata"]
    if "resnet" in str(metadata.get("representation", "")).lower():
        raise NotImplementedError("predict_image only supports pixel-feature models")
    features = image_features(image_path, metadata["image_size"])[None, :]
    label = int(bundle["pipeline"].predict(features)[0])
    return {"label": label, "category": "AI" if label else "Human",
            "decision_score": float(np.ravel(bundle["pipeline"].decision_function(features))[0])}
