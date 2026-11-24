"""CPU-only artwork (AI-generated vs. human) classification baseline.

Layout
------
config       shared constants (seed, categories, default paths)
data/        manifest, grouped split, partition loading, provenance, CSV/JSON/hash helpers
features/    image -> feature vectors (64x64 pixels, standalone frozen ResNet50 extractor)
models/      sklearn pipeline factory, save/load/predict
evaluation/  metrics, result verification, bootstrap audit, diagnostics
experiments/ baseline train/smoke, linear CV tuning, feature comparison, refit; shared helpers in common/cv/embeddings
cli          `python -m artwork_classifier prepare|smoke|train|predict`
"""
