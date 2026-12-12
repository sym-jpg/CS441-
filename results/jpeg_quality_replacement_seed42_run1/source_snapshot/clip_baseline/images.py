from io import BytesIO
import hashlib
import json

import numpy as np
from PIL import Image, ImageOps

BACKBONE = "ViT-B/32"
IMAGE_FORMATS = {
    "JPEG": (".jpg", ".jpeg"),
    "PNG": (".png",),
    "WEBP": (".webp",),
    "AVIF": (".avif",),
}
IMAGE_SUFFIXES = frozenset(suffix for suffixes in IMAGE_FORMATS.values() for suffix in suffixes)
WEIGHTS_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
SIZE = 224
PADDING = (123, 117, 104)
CROP_FRACTION = 0.8
VIEW_QUALITY = {"canonical": 90, "jpeg70": 70, "center_crop": 90, "lossless": None}
JPEG_HISTORY = {"max_long_edge": 448, "quality": 70, "subsampling": 2}
TRAIN_VIEWS = ("canonical", "jpeg70", "center_crop", "jpeg_history")
VALIDATION_VIEWS = (*VIEW_QUALITY, "jpeg_history")
IMAGE_CONFIG = {
    "backbone": BACKBONE,
    "clip_revision": CLIP_REVISION,
    "weights_sha256": WEIGHTS_SHA256,
    "image_size": SIZE,
    "padding_rgb": list(PADDING),
    "center_crop_fraction": CROP_FRACTION,
    "jpeg_subsampling": "4:4:4",
    "view_jpeg_quality": VIEW_QUALITY,
}


def resize_rgb(image, long_edge, fraction=1.0):
    width, height = image.size
    crop_width = max(1, round(width * fraction))
    crop_height = max(1, round(height * fraction))
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    box = (left, top, left + crop_width, top + crop_height)
    scale = long_edge / max(crop_width, crop_height)
    size = (max(1, round(crop_width * scale)), max(1, round(crop_height * scale)))
    resized = image.resize(size, Image.Resampling.BICUBIC, box=box, reducing_gap=2.0)
    if resized.mode == "RGBA":
        white = Image.new("RGB", size, "white")
        white.paste(resized, mask=resized.getchannel("A"))
        resized = white
    return resized


def letterbox(image, fraction=1.0):
    resized = resize_rgb(image, SIZE, fraction)
    origin = ((SIZE - resized.width) // 2, (SIZE - resized.height) // 2)
    canvas = Image.new("RGB", (SIZE, SIZE), PADDING)
    canvas.paste(resized, origin)
    return canvas


def jpeg_roundtrip(image, quality, subsampling=0):
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def jpeg_history_view(image):
    long_edge = min(max(image.size), JPEG_HISTORY["max_long_edge"])
    early = jpeg_roundtrip(resize_rgb(image, long_edge), JPEG_HISTORY["quality"], JPEG_HISTORY["subsampling"])
    return jpeg_roundtrip(letterbox(early), VIEW_QUALITY["canonical"])


def preprocessing_config(jpeg_quality=90):
    """Return an independent, serializable configuration; historical Q90 is default."""
    if type(jpeg_quality) is not int or not 1 <= jpeg_quality <= 100:
        raise ValueError("JPEG quality must be an integer from 1 to 100")
    return {**IMAGE_CONFIG, "view_jpeg_quality": {
        **VIEW_QUALITY, "canonical": jpeg_quality, "center_crop": jpeg_quality},
        "jpeg_history": {**JPEG_HISTORY, "final_quality": jpeg_quality},
        "resize": "bicubic reducing_gap=2.0", "exif_transpose": True,
        "transparency": "white", "version": 1}


def preprocessing_key(jpeg_quality=90):
    config = json.dumps(preprocessing_config(jpeg_quality), sort_keys=True)
    return f"jpeg_q{jpeg_quality}_" + hashlib.sha256(config.encode()).hexdigest()[:16]


def image_views(path, views, *, jpeg_quality=90):
    config = preprocessing_config(jpeg_quality)
    with Image.open(path) as source:
        if source.format not in IMAGE_FORMATS:
            raise ValueError(f"Expected a JPEG, PNG, WebP, or AVIF image: {path}")
        ImageOps.exif_transpose(source, in_place=True)
        alpha = "A" in source.getbands() or "transparency" in source.info
        mode = "RGBA" if alpha else "RGB"
        image = source if source.mode == mode else source.convert(mode)
        full = letterbox(image) if any(view in ("canonical", "jpeg70", "lossless") for view in views) else None
        result = {}
        for view in views:
            if view == "jpeg_history":
                if jpeg_quality == 90:
                    result[view] = jpeg_history_view(image)
                else:
                    long_edge = min(max(image.size), JPEG_HISTORY["max_long_edge"])
                    early = jpeg_roundtrip(resize_rgb(image, long_edge), JPEG_HISTORY["quality"], JPEG_HISTORY["subsampling"])
                    result[view] = jpeg_roundtrip(letterbox(early), jpeg_quality)
                continue
            pixels = letterbox(image, CROP_FRACTION) if view == "center_crop" else full
            quality = config["view_jpeg_quality"][view]
            result[view] = pixels if quality is None else jpeg_roundtrip(pixels, quality)
        return result


class ImageEncoder:
    def __init__(self, visual, transform, device):
        self.device = device
        self.visual = visual.requires_grad_(False).eval().to(device)
        self.transform = transform

    def encode(self, images):
        import torch

        pixels = torch.stack([self.transform(image) for image in images])
        with torch.inference_mode():
            features = self.visual(pixels.to(self.device)).float()
            return torch.nn.functional.normalize(features, dim=1).cpu().numpy()


class ClipEncoder(ImageEncoder):
    def __init__(self, device, cache_dir):
        import torch

        try:
            import clip
        except ImportError as exc:
            raise RuntimeError("Install clip_baseline/requirements.txt before extracting CLIP features") from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
        model, transform = clip.load(BACKBONE, device="cpu", jit=False, download_root=str(cache_dir))
        super().__init__(model.visual, transform, torch.device(device))


def extract(encoder, paths, views, batch_size):
    batches = {view: [] for view in views}
    for start in range(0, len(paths), batch_size):
        images = [image_views(path, views) for path in paths[start:start + batch_size]]
        for view in views:
            batches[view].append(encoder.encode([image[view] for image in images]))
    return {view: np.concatenate(parts) for view, parts in batches.items()}
