"""Constants shared by every module. Change them here, not in individual scripts."""
from pathlib import Path

SEED = 42
IMAGE_SIZE = 64
CV_FOLDS = 5

# category directory name -> binary label (0 = human, 1 = AI)
CATEGORIES = {"real": 0, "inpainting": 1, "text2image": 1}
AI_SUBTYPES = ("inpainting", "text2image")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

MANIFEST_FIELDS = ["sample_id", "path", "label", "category", "generator", "sha256", "source_id",
                   "group_id", "filename_id", "width", "height", "mode", "format"]
PREDICTION_FIELDS = ["sample_id", "path", "source_id", "category", "label", "prediction", "score"]

PREPROCESSING_DESCRIPTION = "EXIF orientation; alpha on white; RGB; stretch 64x64 Lanczos; float32 /255"
DEPENDENCIES = ("numpy", "Pillow", "scikit-learn", "scipy", "joblib")

# Default locations, all relative to --root
DEFAULT_MANIFEST = Path("data/manifests/dataset.csv")
DEFAULT_PROVENANCE = Path("data/manifests/provenance.csv")
DEFAULT_PROVISIONAL_SPLIT = Path("data/splits/provisional_seed42.csv")
DEFAULT_OFFICIAL_SPLIT = Path("data/splits/official_seed42.csv")
DEFAULT_MODEL = Path("outputs/pca_svm.joblib")

# Expected partition sizes of the official split (override with CLI flags on the experiment scripts)
EXPECTED_TRAIN = 800
EXPECTED_VALIDATION = 200
