# CLIP on the revised text-to-image dataset

This seed-42 experiment compares three CLIP ViT-B/32 classifiers on the same split. Real is 0 and AI is 1. The training and validation sets exclude inpainting. See the [six-model comparison](../../README.md#final-report-results) and the [pixel and ResNet50 results](../baselines_replacement_seed42/README.md).

## Results on the primary Q90 view

| Split | Model | Accuracy | AI recall | Real false positive rate | AUROC |
|---|---|---:|---:|---:|---:|
| Validation | Frozen logistic | 92.5% | 90% | 5% | 0.9780 |
| Validation | Last-block logistic | 97.5% | 97% | 2% | 0.9920 |
| Validation | Last-block SVM | 97.5% | 97% | 2% | 0.9948 |
| Independent test | Frozen logistic | 72.0% | 58% | 14% | 0.8162 |
| Independent test | Last-block logistic | 72.0% | 48% | 4% | 0.8364 |
| Independent test | Last-block SVM | 72.0% | 48% | 4% | 0.8534 |

Accuracy equals balanced accuracy because both evaluation sets have equal class counts. The two fine-tuned classifiers made identical binary decisions on both primary evaluations. Their scores ranked images differently. Relative to frozen CLIP, each fixed 11 validation errors and introduced one. On the independent test each corrected 17 errors and introduced 17, with 10 fewer false positives and 10 more missed AI images. See [paired errors](paired_errors.csv).

All 400 training AI images were PNG, compared with 102 of 400 real images. Predicting AI for PNG and real for JPEG achieves 87.5% validation accuracy. On PNG-only validation images, balanced accuracy was 93.0% for frozen CLIP and 96.5% for both fine-tuned heads.

On the independent test, frozen CLIP detected 48/82 PNG and 10/18 JPEG AI images. Both fine-tuned heads detected 43/82 PNG and 5/18 JPEG AI images. Of their 52 missed AI images, 39 were PNG. The JPEG subgroup is small, and differences in sources or content could also affect recall. Re-encoding cannot guarantee removal of previous compression artifacts.

## Data

| Folder | Training | Validation | Independent test |
|---|---:|---:|---:|
| real | 400 | 100 | 100 |
| text2image | 198 | 52 | – |
| AI_250NEW | 202 | 48 | – |
| AI | – | – | 100 |
| Total | 800 | 200 | 200 |

[Dataset](dataset.csv) uses local paths and preserves the reference sample IDs. All 1,000 files matched the JPEG experiment manifest by SHA-256. The [split](split_seed42.csv) was regenerated twice using the repository's stratified group split and minimum-change repair for exact class counts. Both runs reproduced the JPEG experiment's membership. The 958 groups keep shared sources, file hashes and decoded RGB hashes together.

The test workflow labels images from the current AI and real directories. No identical files or decoded RGB images were found within the test set or across the test and development sets. Similar images and shared upstream sources could still exist. Three current AI filenames also appeared under inpainting in the previous local test list (Fq0FF3qWYAIEj2U.png, HURkWW1aIAAT-gc.jpg and HYSkJLfbsAAyQit.jpg). The earlier list has no hashes to confirm image identity. This test measures binary AI detection.

## Training and evaluation

- Frozen logistic uses the original CLIP encoder and scikit-learn logistic regression with C=1.
- Last-block logistic jointly fine-tunes the final visual Transformer block and a linear binary head for five epochs with weighted BCE. AdamW uses learning rates of 0.00001 for the block and 0.001 for the head, weight decay 0.01 and batch size 8. The final epoch is fixed in advance.
- Last-block SVM uses a linear SVC with C=1 on normalized embeddings from the frozen epoch-5 encoder. The SVM fits only the head.

All models use the same class and aspect weights and four training views per image. The CPU run caches FP32 inputs to the final block. Replaying the block before training exactly reproduced the original normalized embeddings on all 3,200 training views. The validation features were cached separately and excluded from fitting. The independent test reloads each saved model through test_workflow.

The primary view preserves aspect ratio, pads to 224 by 224 pixels and re-encodes as JPEG Q90 with 4:4:4 chroma sampling. Other views are Q70, center crop, no added JPEG encoding and simulated JPEG history. Logistic scores use a 0.5 threshold. SVM scores are signed margins with a zero threshold.

## Files and reproduction

- [Comparison](comparison.csv) covers all models and views. AI is the positive class.
- [Predictions](predictions.csv) contains one row per sample, model and view. Join on sample_id with dataset.csv or [test verification](test_verification.csv).
- [Format breakdown](by_format.csv) reports the predicted AI rate, which equals recall on AI images and the false positive rate on real images.
- [Training configuration](config.json), [loss history](history.json), [parameters](parameters.json) and [model hashes](models.json) identify the run.
- Local models, per-model validation reports and the full test_workflow outputs with filenames are in outputs/clip_replacement_seed42/. The SVM requires the matching last_logistic/last.pt checkpoint.

Run from the repository root with Python 3.11 or later. Install the
[CLIP dependencies](../../clip_baseline/requirements.txt) in your active
environment. The recorded CPU run used Python 3.13 and Pillow 12.2 with
AVIF support. See [config.json](config.json) for package versions.

The raw images and checkpoints are excluded from Git. Restore the paths in
`dataset.csv` under `data/raw/filtered_pool/filtered_pool/`, including the
separate `AI_250NEW/` directory. Put the two independent folders under
`data/raw/independent_test/`. The run verifies the development files against
the reference manifest. To compare with the published test results, check
that the image hashes and labels match [test_verification.csv](test_verification.csv).

Choose a new name for each run. The command creates matching directories
under `outputs/` and `results/`. The default results directory already
contains the published run. The first run may download ViT-B/32 weights.

```powershell
python -m pip install -r clip_baseline/requirements.txt
python -u -m experiments.clip_replacement all --name clip_replacement_reproduction
```

The `all` command trains and evaluates the three CLIP models only.
To [evaluate saved models](../../test_workflow/README.md#evaluate-the-final-report-clip-models)
without training, use the matching model directory. The intermediate
`train.pt` and `validation.pt` feature caches are only needed for fitting.
