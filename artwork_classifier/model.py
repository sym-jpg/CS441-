from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .preprocessing import image_features


def make_pipeline(n_components=100, kernel="linear", c=1.0, gamma="scale", seed=42):
    if kernel not in {"linear", "rbf"}:
        raise ValueError("kernel must be linear or rbf")
    return Pipeline([
        ("pca", PCA(n_components=n_components, svd_solver="randomized", random_state=seed)),
        ("svm", SVC(kernel=kernel, C=c, gamma=gamma, random_state=seed)),
    ])


def save_model(path: Path, pipeline: Pipeline, metadata: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, path)


def load_model(path: Path):
    """Load only trusted joblib files (pickle can execute code)."""
    return joblib.load(path)


def predict_image(model_path: Path, image_path: Path):
    bundle = load_model(model_path)
    features = image_features(image_path, bundle["metadata"]["image_size"])[None, :]
    label = int(bundle["pipeline"].predict(features)[0])
    return {"label": label, "category": "AI" if label else "Human",
            "decision_score": float(np.ravel(bundle["pipeline"].decision_function(features))[0])}
