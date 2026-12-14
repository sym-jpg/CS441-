---
language:
- en
- zh
license: cc-by-nc-4.0
size_categories:
- 10K<n<100K
task_categories:
- image-classification
- image-to-text
pretty_name: 'AniPrO: Interpretable Anime Image Provenance Detection'
tags:
- image
- anime
- ai-generated-image-detection
- image-forensics
- image-provenance
- inpainting
- multimodal
---

# AniPrO: Interpretable Anime Image Provenance Detection via Multi-Dimensional Semantic Reasoning

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-CGI%202026-red.svg)](https://huggingface.co/papers/2609.23345)
[![GitHub](https://img.shields.io/badge/GitHub-YAN--LIU05%2FAniPrO-black.svg?logo=github)](https://github.com/YAN-LIU05/AniPrO)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Dataset-blue.svg)](https://huggingface.co/datasets/YAN-LIU05/AniPro)
[![Code License](https://img.shields.io/badge/Code%20License-MIT-green.svg)](./LICENSE)
[![Data License](https://img.shields.io/badge/Data%20License-CC%20BY--NC%204.0-yellow.svg)](./DATA_LICENSE)

<p><strong>CGI 2026</strong></p>
<p>Yan Liu, Baoxiang Huang, Zi'an Wang, Wenbo Xie</p>
<p>Tongji University</p>

</div>

AniPrO is a balanced diagnostic benchmark for interpretable anime image provenance detection. It distinguishes human-drawn illustrations, AI-inpainted images, and text-to-image generations through observable visual evidence rather than source labels alone.

This repository contains the released image archives and pre-generated five-dimensional semantic annotations. Evaluation and annotation code is maintained in the [AniPrO code repository](https://github.com/YAN-LIU05/AniPrO).

## Dataset Overview

AniPrO is constructed from AnimeDL-2M. The released benchmark contains 15,000 images, balanced across three provenance categories:

| Category | Description | Images |
| --- | --- | ---: |
| `real` | Human-drawn anime illustrations. | 5,000 |
| `inpainting` | Human-drawn images locally edited by generative models. | 5,000 |
| `text2image` | Anime-style images generated from text prompts. | 5,000 |
| **Total** |  | **15,000** |

The AI samples were generated with FLUX.1, Stable Diffusion, and Stable Diffusion XL. In the main binary provenance task, `inpainting` and `text2image` are grouped as `AI`; category-specific results are also reported because local inpainting is generally more difficult to detect than full-image generation.

AniPrO is intended as a balanced diagnostic benchmark, not as a large-scale model-training corpus.

## Repository Contents

```text
.
|-- README.md
|-- LICENSE
|-- DATA_LICENSE
|-- anime_dataset_zip/
|   |-- real_part001.zip ... real_part006.zip
|   |-- inpainting_part001.zip ... inpainting_part005.zip
|   |-- text2image_part001.zip ... text2image_part004.zip
|   |-- MANIFEST.csv
|   |-- PASSWORDS.csv
|   |-- PASSWORDS.txt
|   |-- README.txt
|   `-- _filelists/
`-- description/
    `-- benchmark_results_{MODEL}_{CATEGORY}.json
```

The release includes 15 independently extractable AES-256-encrypted ZIP archives:

| Category | Archives | Images | Compressed size |
| --- | ---: | ---: | ---: |
| `real` | 6 | 5,000 | 5.79 GiB |
| `inpainting` | 5 | 5,000 | 4.11 GiB |
| `text2image` | 4 | 5,000 | 3.42 GiB |
| **Total** | **15** | **15,000** | **13.32 GiB** |

`MANIFEST.csv` records the archive name, category, file count, and byte size. `_filelists/` provides the exact file list for every archive.

## Download and Extraction

Each ZIP is a complete archive, not one volume of a split ZIP. Archives can therefore be downloaded and extracted independently. Each archive has its own password; look it up by archive name in `PASSWORDS.csv` or `PASSWORDS.txt`.

Using 7-Zip on PowerShell:

```powershell
$password = '<password from PASSWORDS.csv>'
7z x .\anime_dataset_zip\real_part001.zip `
  "-p$password" `
  -o.\AniPrO
```

Repeat this command for every downloaded archive, using its corresponding password and the same output directory. After all archives are extracted, the image tree is:

```text
AniPrO/
|-- real/
|   |-- 1.png
|   `-- ...
|-- inpainting/
|   |-- 1/
|   |   `-- <generated-file>.png
|   `-- ...
`-- text2image/
    |-- 1/
    |   `-- <generated-file>.png
    `-- ...
```

Sample IDs run from `1` to `5000`. The same ID links the human-drawn source in `real/` to its selected AI-edited sample in `inpainting/` and selected generated sample in `text2image/`. Image extensions and generated filenames are not uniform, so consumers should use the manifest/file lists or enumerate files rather than assume a fixed extension.

## Five-Dimensional Semantic Annotations

The `description/` directory contains pre-generated annotations from seven vision-language models for each provenance category. Filenames follow:

```text
benchmark_results_{MODEL}_{CATEGORY}.json
```

The included model families are Doubao 1.5 Vision Pro, Gemini 2.5 Pro, GPT-5.2, Llama 4 Maverick, Llama 4 Scout, Qwen3-VL 235B, and Qwen3-VL 30B.

Each JSON file is an object keyed by the image path relative to its category directory. Every image is analyzed along five dimensions:

| Field | Visual evidence analyzed |
| --- | --- |
| `lighting_and_material` | Lighting hierarchy, shadows, highlights, textures, and material appearance. |
| `micro_details` | Local consistency, repeated structures, fingers, patterns, and edge transitions. |
| `3d_structure_and_space` | Part connectivity, object relationships, occlusion, perspective, and depth. |
| `outline_and_lineart` | Contour continuity, edge stability, line adhesion, breaks, and width variation. |
| `drawing_process_and_control` | Visual hierarchy, intentional simplification, detail selection, and consistency of finish. |

Example record:

```json
{
  "1/example.png": {
    "lighting_and_material": {
      "description": "A short description of directly observable visual evidence.",
      "score": 8.5
    },
    "micro_details": {
      "description": "...",
      "score": 8.0
    },
    "3d_structure_and_space": {
      "description": "...",
      "score": 8.5
    },
    "outline_and_lineart": {
      "description": "...",
      "score": 9.0
    },
    "drawing_process_and_control": {
      "description": "...",
      "score": 8.5
    },
    "_meta": {
      "total_tokens_used": 1234
    }
  }
}
```

Scores range from `0.0` to `10.0`; higher values indicate stronger visual coherence in that dimension. They are not direct provenance predictions. Descriptions are model-generated and may contain failed records marked with `"Error"` and a score of `0.0`.

Most annotation files contain 5,000 records. The current GPT-5.2 release is partially complete: 4,416 `inpainting` records, 2,881 `real` records, and 5,000 `text2image` records. Consumers should inspect record availability instead of assuming full coverage for every model-category pair.

## Using AniPrO with the Evaluation Code

Clone the [AniPrO code repository](https://github.com/YAN-LIU05/AniPrO), then configure its modules as follows:

- Set `IMAGE_FOLDER` in `llm_annotation_generator/description_generation` to the extracted dataset root when generating new descriptions.
- Set `IMAGE_BASE_DIR` to the extracted dataset root and `JSON_DIR` to this repository's `description/` directory when running multimodal provenance evaluation.

The code repository documents two complementary benchmark tracks:

- **AniPrO-SFD-Bench:** statistical feature discrimination based on the five-dimensional score distributions.
- **AniPrO-MFR-Bench:** multimodal fusion reasoning with an LLM-as-a-Judge.

## Citation

If you use AniPrO in your research, please cite:

```bibtex
@inproceedings{liu2026anipro,
  title     = {AniPrO: Interpretable Anime Image Provenance Detection via Multi-Dimensional Semantic Reasoning},
  author    = {Liu, Yan and Huang, Baoxiang and Wang, Zi'an and Xie, Wenbo},
  booktitle = {Computer Graphics International},
  year      = {2026}
}
```

## License

This repository uses separate licenses for code and data:

- **Code, scripts, and repository documentation:** [MIT License](./LICENSE).
- **Dataset images, archives, annotations, scores, metadata, prompts, evaluation data, and dataset-derived visual assets:** [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](./DATA_LICENSE).

The dataset and benchmark data assets are provided for academic and non-commercial research use. Commercial use requires separate permission from the rights holders. Users are also responsible for complying with the terms of the source data and applicable model licenses.

## Acknowledgements

AniPrO is constructed from AnimeDL-2M. We thank the authors and maintainers of the public datasets, generative models, and multimodal models that made this benchmark possible.