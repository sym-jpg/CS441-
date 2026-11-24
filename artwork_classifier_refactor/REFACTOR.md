# artwork_classifier 重构说明

这次只做**结构重构**，没有改任何算法、特征或超参数（优化之后再做）。
把整个 `artwork_classifier/` 目录替换进你的项目根目录即可（`tests/` 可选）。需要 Python ≥ 3.11（`hashlib.file_digest`）。

## 1. 新结构

```
artwork_classifier/
  config.py            常量：SEED、IMAGE_SIZE、CATEGORIES、默认路径、预期样本数
  cli.py / __main__.py python -m artwork_classifier prepare|smoke|train|predict
  data/
    io.py              sha256、CSV、JSON 读写
    manifest.py        扫描 data/raw → manifest
    split.py           按 source/group/hash 连通分量分组的划分
    partition.py       官方划分审批门 + load_partition 完整性检查 + 泄漏检查
    prepare.py         `prepare` 命令的实现
    provenance.py      AniPro 文件名 → source_id 映射
  features/
    pixels.py          EXIF → 白底合成 → RGB → 64×64 → /255
    resnet_extract.py  独立的冻结 ResNet50 提取器（不依赖本包，可在 torch 环境单独运行）
  models/
    pipeline.py        PCA/StandardScaler + SVC 工厂、FAMILIES 注册表、save/load/predict
  evaluation/
    metrics.py         evaluate()
    verify.py          重算并核对已保存的指标（原 report.py）
    bootstrap_audit.py 按 source 分组的 bootstrap 区间（原 prediction_audit.py）
    diagnostics.py     PCA 重建 / SVM 分数 SVG（原 model_diagnostics.py）
  experiments/
    common.py          共享：覆盖保护、受保护文件哈希、fit 审计、CV 循环、结果文件写出
    cv.py              折叠的构造 / 校验 / 从归档重载
    embeddings.py      ResNet 嵌入缓存（index.json、调用提取器、校验）
    baseline.py        `smoke` / `train`
    tune_linear.py     9 组线性 PCA/SVM 网格 CV
    compare_features.py 像素/RBF vs ResNet50 的固定折叠对比
    refit_selected.py  重拟合 CV 选出的两个模型，验证集各评估一次
tests/test_smoke.py    合成数据端到端冒烟测试
```

## 2. 旧 → 新对照

| 旧文件 | 新位置 |
|---|---|
| `__main__.py` | `cli.py` + `data/prepare.py` + `experiments/baseline.py`（`__main__.py` 只剩入口） |
| `dataset.py` | `config.py`（常量）+ `data/io.py` + `data/manifest.py` + `data/split.py` + `data/partition.py` |
| `preprocessing.py` | `features/pixels.py` |
| `model.py` | `models/pipeline.py` |
| `evaluation.py` | `evaluation/metrics.py` |
| `report.py` | `evaluation/verify.py` |
| `prediction_audit.py` | `evaluation/bootstrap_audit.py` |
| `model_diagnostics.py` | `evaluation/diagnostics.py` |
| `provenance.py` | `data/provenance.py` |
| `extract_resnet.py` | `features/resnet_extract.py`（内容未改） |
| `tune_linear.py` / `compare_features.py` / `refit_selected_rbf.py` | `experiments/` 下同名（refit 改名为 `refit_selected.py`） |

命令变化（`python -m ...`）：

| 旧 | 新 |
|---|---|
| `artwork_classifier prepare/smoke/train/predict` | 不变 |
| `artwork_classifier.tune_linear` | `artwork_classifier.experiments.tune_linear` |
| `artwork_classifier.compare_features` | `artwork_classifier.experiments.compare_features` |
| `artwork_classifier.refit_selected_rbf` | `artwork_classifier.experiments.refit_selected` |
| `artwork_classifier.report` | `artwork_classifier.evaluation.verify` |
| `artwork_classifier.prediction_audit` | `artwork_classifier.evaluation.bootstrap_audit` |
| `artwork_classifier.model_diagnostics` | `artwork_classifier.evaluation.diagnostics` |
| `artwork_classifier.provenance` | `artwork_classifier.data.provenance` |

已保存的 `.joblib` 模型只包含 sklearn 对象，可直接加载，不受包结构影响。

## 3. 去掉了哪些重复

原来四个脚本各自拷贝了一遍：审批检查、受保护文件哈希、折叠构造与泄漏检查、"fit 只见过训练数据"的审计、
折叠循环、config/runtime/verification/metrics/predictions 的写出。现在都在 `experiments/common.py`、`cv.py`、`embeddings.py` 里只写一次；
`feature_pipeline` 里靠 `family.startswith("pixel")` 的分支换成了 `models/pipeline.FAMILIES` 注册表。

## 4. 行为上有变化的地方（其余与原代码一致）

1. 硬编码的 800 / 200 / 640 / 160 改成 `--expected-train`、`--expected-validation`（默认 800 / 200）。
   折叠大小不再断言，改由泄漏检查和"每张图恰好被留出一次"保证。
2. `refit_selected` 的 C/gamma 直接读 CV 的 `selection.json`，不再断言写死的 `C=1, gamma=0.001/scale`。当前结果下取值相同。
3. `compare_features` 现在也要求 `provenance_confirmed == True`（与其他脚本同一个审批门）。
4. `assert` 换成显式异常；受保护文件被改动时会列出具体文件名。
5. fit 审计的字段名统一为 `fit_sample_count`、`transform_mean_matches_fit_features`、`transform_mean_max_absolute_error`；
   `*.metrics.json` 在有 verification 时会带上它。下游脚本读取的字段（`selection.json`、`cv_results.csv`、
   `cv_assignments.csv`、`verification.json["embedding_cache_sha256"]` 等）未变。
6. `compare_features` 的 `cv_results.csv` 里 `runtime_seconds` 现在是五折耗时之和（原来是含少量开销的墙钟时间）。
7. `tune_linear` 的 baseline 对比变成可选：找不到 `results/baseline_linear_seed42` 时跳过而不是报错。
8. `predict_image` 遇到 ResNet 模型会明确报错（原来会静默用像素特征，结果无意义）。
9. 预测 CSV 的列顺序统一（读取按列名，不受影响）。
10. 提取器现在按包内相对路径定位，并总是传 `--expected-count`。

## 5. 后面做优化时往哪放

* 新特征 → `features/` 加一个模块，返回 `(N, D)` 数组；
* 新模型族 → `models/pipeline.FAMILIES` 加一行；
* 新实验 → `experiments/` 下新脚本，复用 `common.cross_validate`、`cv.load_folds`、`write_run_files`。

## 6. 验证情况

在 450 张合成图（150 个 source × real/inpainting/text2image，真实图 JPEG、AI 图 PNG）上，
把**原始代码**和**重构后的代码**用同一份数据各跑一遍并逐项对比：

* `prepare`：manifest、provisional split 字节级一致；
* `train`：指标、预测、verification、metadata 完全一致；`predict` 输出一致；
* `tune_linear`：`cv_results.csv`（9 行）、`cv_fold_results.csv`（45 行）、折叠分配、验证集预测与指标、`baseline_comparison.json` 一致；
* `compare_features`：`cv_results.csv`（22 行）、`cv_fold_scores.csv`（110 行）、四个 `*_selected_oof.csv`、`selection.json` 一致；
* `refit_selected`：两个模型的验证指标、预测、解析后的 gamma 一致（config 只在上面第 4 节说明的字段上不同）；
* `verify` / `bootstrap_audit` / `diagnostics` 能正常读取重构后的输出；
* `tests/test_smoke.py` 3 个测试通过。

**没有验证到的部分**：我的环境没有 torch，也没有你们的真实数据。ResNet 提取这一步用的是替身脚本
（只检验了缓存文件、index、元数据校验这条链路），`features/resnet_extract.py` 本身内容与原文件完全相同，
但真实的提取流程请你在自己的环境里跑一遍确认。另外，请先在你们的真实数据上跑一次 `smoke` 和
`tune_linear`，对比旧结果（比如 `results/preliminary_linear_cv_seed42`）确认一致，再删旧文件。
