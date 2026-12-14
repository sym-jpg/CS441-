"""Pixel features: orient, composite alpha on white, resize to a square, flatten RGB to [0, 1]."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..config import IMAGE_SIZE


def load_rgb(path: str | Path) -> Image.Image:
    """Decode to RGB with EXIF orientation applied and transparency composited on white."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, image).convert("RGB")


def image_features(path: str | Path, size: int = IMAGE_SIZE) -> np.ndarray:
    image = load_rgb(path).resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32).reshape(-1) / 255.0


def load_features(rows: list[dict], root: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    return np.stack([image_features(root / row["path"], size) for row in rows])
