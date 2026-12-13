# Fine-tuning the last visual block of CLIP

The `clip_baseline.finetune` module adds a separate entry point and keeps the
original `python -m clip_baseline` interface unchanged. The [first paired
experiment](../results/clip_last_block_seed42/README.md) used the official
split with inpainting. Its defaults are starting values for future experiments.

For the final report's text-to-image dataset, follow the
[revised training instructions](../results/clip_replacement_seed42/README.md#files-and-reproduction).

## Model and comparison design

- Use OpenAI CLIP ViT-B/32 with the source revision pinned in
  [requirements.txt](requirements.txt) and the corresponding pretrained weights.
- Unfreeze `visual.transformer.resblocks[-1]`, the twelfth visual Transformer
  block. Keep the patch, position and class embeddings, the first 11 blocks,
  `ln_post` and `proj` frozen.
- L2-normalize the 512-dimensional image features and pass them to a newly
  initialized `Linear(512, 1)` head.
- Train with weighted binary cross-entropy on logits. At inference, apply
  the sigmoid function and predict AI (label 1) at scores of 0.5 or higher.
- Use AdamW with learning rates of 1e-5 for the block and 1e-3 for the head,
  weight decay of 0.01 and a gradient norm limit of 1.
- The defaults are five epochs, batch size 8, FP32, seed 42 and zero data
  loader workers for Windows compatibility.
- Keep the official 800/200 split, check for shared sources across partitions
  and verify original image hashes. Each epoch covers four views of each of
  the 800 training images. Aspect-ratio weights average 1. Each view contributes
  a quarter of the original image's weight to the mean loss. The loss is
  averaged over the batch without dividing by the sum of batch weights.
- After the fixed training schedule, encode the validation images and report
  five views, subgroup metrics and stress tests. The run uses the final epoch
  and a fixed threshold. The independent test set remains separate.
- Use `--mode frozen` for a matched control with the same PyTorch head and
  training procedure. The original scikit-learn logistic regression baseline
  uses different optimization and regularization.
- The training command initializes a fresh classifier, leaves the text
  encoder unchanged and does not support resuming an interrupted run.

## Linux setup

Configure Git authentication for the private repository on the target machine.

```bash
git clone --branch baseline/pca-svm https://github.com/sym-jpg/CS441-.git
cd CS441-
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r clip_baseline/requirements.txt
python -m pip check
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

The example uses Python 3.12. Python 3.11 or later also works. If
`torch.cuda.is_available()` returns `False`, check the GPU driver, container
GPU access and the CUDA build of PyTorch. Requesting `--device cuda` raises
an error when CUDA is unavailable. On a managed cluster, run training on
a compute node with an allocated GPU.

For an existing checkout with a clean working tree, update the branch directly.

```bash
git fetch origin
git switch baseline/pca-svm
git pull --ff-only
```

Copy the team's 1,000 original images separately. Both `filtered_pool`
directory levels are part of the manifest paths.

```text
CS441-/data/raw/filtered_pool/filtered_pool/real/...
CS441-/data/raw/filtered_pool/filtered_pool/inpainting/...
CS441-/data/raw/filtered_pool/filtered_pool/text2image/...
```

Git excludes the raw images. Their filenames and file hashes must match
the manifest. For external storage, pass `--root /path/to/data-parent` to
`preflight` and `train`. The supplied directory must contain the full
`data/raw/...` hierarchy.

Run the offline tests and the read-only data check first.

```bash
python -m unittest discover -s clip_baseline/tests -v
python -m clip_baseline.finetune preflight --device cuda
```

### Run the paired experiment

Run both training commands from the repository root.

```bash
set -o pipefail
mkdir -p outputs/logs
python -u -m clip_baseline.finetune train \
  --mode frozen --device cuda --seed 42 --epochs 5 --batch-size 8 \
  --output outputs/clip_frozen_torch_seed42 2>&1 | tee outputs/logs/frozen_seed42.log

python -u -m clip_baseline.finetune train \
  --mode last-block --device cuda --seed 42 --epochs 5 --batch-size 8 \
  --output outputs/clip_last_block_seed42 2>&1 | tee outputs/logs/last_block_seed42.log
```

Check that both processes exit with code 0 and that each `status.json`
records `complete` before comparing the two `metrics.json` files.
The trainer creates its output directory and refuses to overwrite an
existing one. Keep logs separate and use fresh directory and log names
for repeat runs. A `tmux` session can keep long jobs running over SSH.

To classify a single image, supply the saved checkpoint and image path.

```bash
python -m clip_baseline.finetune predict --device cuda \
  --model outputs/clip_last_block_seed42/last.pt --image /path/to/example.png
```

The original development checks used synthetic images on CPU. Both
five-epoch experiments also completed on Linux with CUDA on an RTX 3060
Laptop GPU.

## Windows setup for an RTX 3060 laptop

Copy the entire repository so that the shared classifier modules are
available. Transfer the original images separately to
`data/raw/filtered_pool/filtered_pool/{real,inpainting,text2image}/`.
Keep the images and the existing split unchanged. Git excludes the
original images and pretrained weights.

Use Python 3.11 or later, preferably 3.12. In a virtual environment,
install CUDA builds of PyTorch and torchvision compatible with the GPU
driver, then install the remaining dependencies.

```powershell
python -m pip install -r clip_baseline/requirements.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The CUDA check must print `True` before running the GPU commands below.
The relative paths also work on macOS and Linux with the appropriate
environment activation command and device selection.

### Check the installation and data

```powershell
python -m clip_baseline.finetune --help
python -m unittest discover -s clip_baseline/tests -p test_finetune.py -v
python -m clip_baseline.finetune preflight --device cuda
```

The tests use small randomly initialized models and temporary synthetic
images. They run without downloading CLIP or accessing the training set.
Preflight checks the actual images, hashes, official split, format counts
and sample weights. It reports missing files without downloading them.
It does not load CLIP, extract features or update any parameters.

### Train the two models

Start the last-block run after the checks pass.

```powershell
python -m clip_baseline.finetune train --mode last-block --device cuda --epochs 5 --batch-size 8 --output outputs/clip_last_block_seed42
```

Run the frozen control with the same seed, batch size, epochs, data and head.

```powershell
python -m clip_baseline.finetune train --mode frozen --device cuda --epochs 5 --batch-size 8 --output outputs/clip_frozen_torch_seed42
```

The first training or prediction command may download CLIP weights into
`data/cache/clip`. If GPU memory is limited, reduce the batch size to 4 for
both runs. Measure memory usage and speed on the target GPU. The Windows
instructions were not validated on CUDA during the original development
checks. Use a fresh output directory even after a failed run. Floating-point
differences can produce slightly different results across devices despite
a shared seed.

## Outputs and inference

| File | Contents |
| --- | --- |
| `config.json` | Settings, dataset hashes, package versions, device and checkpoint selection rule |
| `parameters.json` | Parameter counts and names of trainable parameters |
| `history.json` | Weighted training loss and elapsed time per epoch |
| `last.pt` | Current head and, in last-block mode, the final visual block, updated after each completed epoch |
| `metrics.json` and `predictions.csv` | Validation metrics and individual predictions after training |
| `status.json` | Run state, either `running`, `complete` or `failed` |

The checkpoint omits the frozen CLIP parameters and optimizer state.
Inference combines `last.pt` with the matching original CLIP weights from
the cache or a download. This command cannot load the frozen logistic
baseline's `model.json` or resume training.

```powershell
python -m clip_baseline.finetune predict --device cuda --model outputs/clip_last_block_seed42/last.pt --image path/to/example.png
```

Git ignores `outputs/`. Share model files separately and archive the
configuration, metrics and predictions in the appropriate `results/`
directory. Use the [shared test workflow](../test_workflow/README.md)
for independent batch evaluation. Keep those images outside the official
training and validation partitions.
