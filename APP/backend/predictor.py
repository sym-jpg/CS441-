"""Model adapter. Keep this predict(bytes) -> stable result contract on model swaps."""

from pathlib import Path
import tempfile

import numpy as np
from scipy.special import expit

from clip_baseline.images import IMAGE_CONFIG, ClipEncoder, extract


class ClipLogisticPredictor:
    """Loads one frozen CLIP encoder and a logistic head for the app lifetime."""

    def __init__(self, model_path: Path, cache_dir: Path, device: str = "auto"):
        import json

        self.model_path = model_path
        with model_path.open("r", encoding="utf-8") as model_file:
            self.model = json.load(model_file)
        if self.model.get("version") != 1 or self.model.get("image_config") != IMAGE_CONFIG:
            raise ValueError(f"Model preprocessing/version does not match this CLIP baseline: {model_path}")
        self.threshold = float(self.model["classifier"]["threshold"])
        self.encoder = ClipEncoder(device, cache_dir)

    def predict(self, image_bytes: bytes) -> dict:
        # Reuse the training pipeline's format checks, EXIF handling and canonical view.
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_image = Path(temp_dir) / "upload.image"
            temp_image.write_bytes(image_bytes)
            features = extract(self.encoder, [temp_image], ("canonical",), batch_size=1)["canonical"]

        score = float(expit(features @ np.asarray(self.model["coefficients"]) + self.model["intercept"])[0])
        label = int(score >= self.threshold)
        return {"label": label, "class": "ai" if label else "human", "ai_score": score}
