"""Standalone frozen ResNet50 extractor, usable from an existing torch environment."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, choices=(200, 800), default=800)
    args = parser.parse_args()
    import numpy as np
    import torch
    import torchvision
    from PIL import Image, ImageOps, __version__ as pillow_version
    from torchvision.models import ResNet50_Weights, resnet50

    start = perf_counter()
    rows = json.loads(args.index.read_text(encoding="utf-8"))["rows"]
    if len(rows) != args.expected_count:
        raise ValueError("Extractor record count differs from the approved partition size")
    if not args.checkpoint.is_file():
        raise FileNotFoundError("Checkpoint must be located/downloaded before extraction")
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if not digest.startswith("11ad3fa6"):
        raise ValueError("Unexpected IMAGENET1K_V2 checkpoint")
    weights = ResNet50_Weights.IMAGENET1K_V2
    torch.hub.set_dir(str(args.checkpoint.parent.parent))
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Frozen ResNet50 extraction device: {device}", flush=True)
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.requires_grad_(False)
    model.eval().to(device)
    if any(p.requires_grad for p in model.parameters()) or any(m.training for m in model.modules()):
        raise ValueError("Feature extractor must be frozen, including batch-normalization statistics")
    transform = weights.transforms()
    output = np.lib.format.open_memmap(str(args.cache), mode="w+", dtype=np.float32, shape=(len(rows), 2048))
    batch_size = 16
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = []
            for row in rows[offset:offset + batch_size]:
                path = (args.root / row["path"]).resolve()
                if not path.is_relative_to(args.root.resolve()):
                    raise ValueError("Path outside project")
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGBA")
                    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
                    rgb = Image.alpha_composite(background, image).convert("RGB")
                    batch.append(transform(rgb))
            tensors = torch.stack(batch).to(device)
            values = model(tensors).cpu().numpy().astype(np.float32, copy=False)
            if values.shape != (len(batch), 2048) or not np.isfinite(values).all():
                raise ValueError("Invalid feature output")
            output[offset:offset + len(batch)] = values
            if (offset // batch_size + 1) % 10 == 0 or offset + len(batch) == len(rows):
                print(f"ResNet50 features: {offset + len(batch)}/{len(rows)}", flush=True)
    output.flush(); del output
    metadata = {"weights": "ResNet50_Weights.IMAGENET1K_V2", "weights_url": weights.url,
        "checkpoint_sha256": digest, "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
        "shape": [len(rows), 2048], "dtype": "float32", "frozen": True, "batch_norm_eval": True,
        "classifier": "Identity; output after global average pooling", "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "batch_size": batch_size, "preprocessing": str(transform), "exif_orientation": True,
        "alpha_background": "white", "seed": 42, "extraction_seconds": perf_counter() - start,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "Pillow": pillow_version,
        "cache_bytes": args.cache.stat().st_size}
    args.cache.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
