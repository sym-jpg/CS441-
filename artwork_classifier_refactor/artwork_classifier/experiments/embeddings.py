"""Frozen-ResNet50 embedding cache: index file, subprocess extraction, validation."""
import json
import subprocess
from pathlib import Path

import numpy as np

from ..data.io import read_json, sha256

# The extractor must stay standalone: it runs in a (possibly different) torch environment.
EXTRACTOR = Path(__file__).resolve().parents[1] / "features" / "resnet_extract.py"
CHECKPOINT = Path("data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")
EMBEDDING_DIM = 2048
# Extractor metadata that must be identical between the train and validation caches.
EXTRACTOR_KEYS = ("weights", "checkpoint_sha256", "preprocessing", "torch", "torchvision",
                  "Pillow", "dtype", "frozen", "batch_norm_eval")


def ensure_embedding_cache(root, cache_dir, rows, manifest, extractor_python, extra_index_fields=None):
    """Write index.json, run the extractor if features.npy is missing, return (cache, index, metadata)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index = cache_dir / "index.json"
    content = json.dumps({"manifest_sha256": sha256(manifest), **(extra_index_fields or {}), "rows": rows}, indent=2) + "\n"
    if index.exists() and index.read_text() != content:
        raise ValueError(f"ResNet cache index differs: {index}")
    index.write_text(content, encoding="utf-8")
    cache = cache_dir / "features.npy"
    checkpoint = Path(root) / CHECKPOINT
    if not cache.exists():
        subprocess.run([str(extractor_python), str(EXTRACTOR), "--root", str(root), "--index", str(index),
                        "--cache", str(cache), "--checkpoint", str(checkpoint),
                        "--expected-count", str(len(rows))], check=True)
    metadata = read_json(cache.with_suffix(".json"))
    if metadata["index_sha256"] != sha256(index) or not metadata["frozen"] or not metadata["batch_norm_eval"]:
        raise ValueError("Feature cache provenance check failed")
    return cache, index, metadata


def load_embeddings(cache, count):
    embeddings = np.load(cache, mmap_mode="r")
    if embeddings.shape != (count, EMBEDDING_DIM) or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError("Unexpected embedding cache")
    return embeddings
