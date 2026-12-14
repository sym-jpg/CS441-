# Independent controlled JPEG-quality experiment

This completed experiment uses the verified 500-human / 500-text-to-image replacement dataset. It creates an independent seed-42 experimental split; it does not reproduce the teammate's split or relabel it as official.

## Dataset and split

The original dataset is unchanged. Images are read from `outputs/dataset_review_20261211/replacement_dataset/`. The finalized manifest is `data/manifests/jpeg_quality_replacement_seed42/dataset.csv`; split and verification artifacts are in `data/splits/jpeg_quality_replacement_seed42/`.

The split has exactly 400 human + 400 AI training images and 100 human + 100 AI validation images. All 958 source groups remain disjoint, including the 42 linked human/text-to-image pairs. No byte-identical or decoded-RGB-identical images were found among the 1000 images. All file hashes were checked before and after training; source, file-hash and decoded-RGB overlap across partitions is zero.

Algorithm: seed-42 StratifiedGroupKFold first fold, then a deterministic integer-programming repair minimizing changed image assignments under exact class-count constraints. Initial validation membership was 101 human + 100 AI; one unlinked human image moved to training. Seeded tiny tie-breaking costs make repair deterministic; the split was generated twice in memory and matched exactly. No model scores were used to construct or select the split.

The sidecar status is `verified_experimental`, with purpose `independent_controlled_jpeg_quality`. Explicit `--split-policy verified-experimental` requires artifact checksums and rechecks source, file and decoded-pixel leakage links. The official policy remains the default and still rejects experimental metadata. Neither gate is bypassed.

## Models and controls

- Pixel linear: 64x64 RGB, float32 / 255, PCA100, linear SVC C=1.
- Pixel RBF: identical pixels, PCA50, RBF SVC C=1, gamma=0.001.
- Frozen ImageNet V2 ResNet50: official resize232/crop224/normalization after the shared canonical view, 2048D features, StandardScaler, RBF SVC C=1, gamma=scale.
- Seed 42; PCA randomized solver; scaling/PCA fitted independently on the 800 training samples only; no augmentation or sample weighting; CPU fitting under threadpool limit 1; CUDA frozen feature extraction, batch size16.
- Shared preprocessing: EXIF correction, white transparency handling, aspect-preserving bicubic resize, 224x224 letterbox RGB (123,117,104), in-memory JPEG 4:4:4. Only final JPEG quality differs: Q90 versus Q75. Pixel features then use the existing 64x64 Lanczos resize.

All three models were fitted separately under both qualities. Each fixed fitted model scored both quality views of exactly the same 200 validation images, producing six fits and twelve evaluation conditions. Validation pixels were extracted only after all six models had been fitted. Decision threshold is zero throughout. No tuning, CLIP training, new checkpoint download, or independent-test access occurred.

## Results

Full twelve-condition metrics, confusion matrices, paired prediction flips and runtime are in `results/jpeg_quality_replacement_seed42_run1/report.html` and `comparison.csv`. Predictions and metrics are saved per family/training quality. Configuration, environment, source snapshot, input copies, and post-run checks are included in the same directory. Models remain under ignored `outputs/jpeg_quality_replacement_seed42_run1/`; content-addressed feature caches remain under ignored `data/cache/jpeg_quality_replacement_seed42_run1/`.

Matched-quality accuracy / balanced accuracy: pixel linear Q90=65.5%, Q75=66.5%; pixel RBF Q90=66.5%, Q75=67.0%; ResNet RBF Q90=87.0%, Q75=88.5%. Total runner wall time was 203.93 seconds, excluding initial dataset verification and unit tests. Feature times include cache loading; the two pixel families share raw feature caches. Shared validation extraction times must not be summed twice. All 2400 prediction rows reproduce metrics exactly.

For fixed Q90-trained models, Q90-to-Q75 validation flip rates were 0% (pixel linear), 0% (pixel RBF), and 4.5% (ResNet). For fixed Q75-trained models, rates were 0%, 0.5%, and 6%, respectively. Matched-quality retraining changed 2%, 0.5%, and 5.5% of predictions, respectively. These are single-split observations, not significance claims or hyperparameter-selection evidence.

## Environment and reproduction

Use Python 3.12.10 with torch 2.5.1+cu121, torchvision 0.20.1+cu121, sklearn 1.9.1, NumPy 1.26.4, SciPy 1.14.1 and Pillow 11.3.0. Install the dependencies from `requirements-format.txt` into an isolated environment. The existing local ResNet checkpoint path is `data/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth`; no CLIP weights are needed. Exact installed versions are recorded in the results environment lock.

The full suite passed 43 tests in 24.36 seconds. From PowerShell:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'legacy')
.venv-format/Scripts/python.exe -m pytest tests clip_baseline/tests test_workflow/tests
```

To rerun the same six fits, retain the saved manifest and split; use a NEW output path. Existing paths are refused. Caches can be reused only after their identity and checksum checks pass:

```powershell
.venv-format/Scripts/python.exe -u -m experiments.jpeg_quality --root outputs/dataset_review_20261211/replacement_dataset --manifest data/manifests/jpeg_quality_replacement_seed42/dataset.csv --split data/splits/jpeg_quality_replacement_seed42/split_seed42.csv --split-policy verified-experimental --output outputs/jpeg_quality_replacement_seed42_reproduction --cache data/cache/jpeg_quality_replacement_seed42_run1 --resnet-cache data/cache/torch/hub --device cuda --batch-size 16 --execute
```

To independently rebuild the split for verification, choose NEW metadata directories; never replace the finalized inputs:

```powershell
.venv-format/Scripts/python.exe -m experiments.build_jpeg_split --root outputs/dataset_review_20261211/replacement_dataset --candidate outputs/dataset_review_20261211/replacement_dataset/metadata/dataset_candidate.csv --manifest-dir outputs/jpeg_split_reproduction/manifest --split-dir outputs/jpeg_split_reproduction/split
```

The builder verifies all image bytes and decoded pixels, links source/group/hash identities, reproduces assignments, and verifies the registered artifacts. Identical software versions and input ordering are required for split reconstruction. The original saved split is authoritative for this experiment.

## Limitations

Q90/Q75 controls final encoding, not earlier compression or dataset/generator/content differences. Full upstream filename/source mapping was verified, but upstream byte/pixel identity was checked only for the previous 15-image sample, not all1000. Near-duplicate visual similarity is not ruled out by exact hash checks. The existing 110-megapixel human image generated a Pillow size warning and was retained. Results use a different dataset and split from the original 48.5% / 58% / 71% baselines and cannot be interpreted as a direct improvement comparison. There is no independent-test result or statistical confidence claim from this run.
