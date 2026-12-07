from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def image_features(path: str | Path, size: int = 64) -> np.ndarray:
    """Orient, composite alpha on white, resize to a square, flatten RGB [0,1]."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image).convert("RGB")
        image = image.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32).reshape(-1) / 255.0


def load_features(rows: list[dict], root: Path, size: int = 64) -> np.ndarray:
    return np.stack([image_features(root / row["path"], size) for row in rows])
