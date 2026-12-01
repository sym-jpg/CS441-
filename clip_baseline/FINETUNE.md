# CLIP 最后一个 block 微调

本功能在原冻结 CLIP 实验上新增独立入口；原 `python -m clip_baseline` 不变。
首轮两组真实实验已完成，见 [英文结果总结](../results/clip_last_block_seed42/README.md)。
默认超参数是初始配置，不是已验证的最优值。

## 方法与比较范围

- OpenAI CLIP ViT-B/32（沿用 requirements.txt 中固定的源码提交和预训练权重）。
- 只解冻 `visual.transformer.resblocks[-1]`，即第 12 个视觉 Transformer block。
- patch embedding、位置/类别 embedding、前 11 个 block、最终 `ln_post` 和 `proj` 全部冻结。
- 512 维图像特征 L2 归一化后，接新初始化的 `Linear(512, 1)`。
- BCEWithLogitsLoss；预测时 sigmoid，AI=1，阈值固定为 0.5。
- AdamW：block 学习率 1e-5、head 学习率 1e-3、weight decay 0.01；梯度范数上限 1。
- 默认 5 个固定 epoch，batch size 8，FP32，seed 42，Windows 兼容的 workers=0。
- 沿用官方 800/200 划分、来源隔离检查、原图哈希检查、四视图与长宽比权重。
  每个 epoch 遍历 800×4 个视图。权重均值为 1；四次等量重复在平均损失中
  对应每个原图权重均分到四视图，不按 mini-batch 权重和重新归一化。
- 验证图片只在固定训练轮数结束后编码，报告五种视图的指标、分组和压力测试。
  不按验证集选 epoch，不搜索阈值；这里的 validation 不是独立 test。
- `--mode frozen` 使用完全相同的 PyTorch 分类头/训练流程，但冻结整个编码器。
  这是直接对照；原 sklearn 逻辑回归使用不同优化/正则化方式，不能视作等价对照。
- 本实现不加载原逻辑回归系数、不做文本编码器微调、不实现断点续训。

## Linux 快速开始

在具有仓库访问权限的 Linux 机器上执行。此仓库为私有仓库，Git 身份验证需提前配置。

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

如果没有 Python 3.12，可用已安装的 Python 3.11+ 创建虚拟环境。
若 `torch.cuda.is_available()` 为 False，先解决 GPU 驱动、容器 GPU 映射或
PyTorch CUDA 安装问题；使用 `--device cuda` 会明确报错，不会静默切到 CPU。
在受调度系统管理的集群上，训练命令应在分配到 GPU 的计算节点中执行。

已有仓库时无需重新 clone，在没有未提交修改的情况下执行：

```bash
git fetch origin
git switch baseline/pca-svm
git pull --ff-only
```

另行复制团队现有的 1,000 张原始图片，最终路径必须如下（注意两层 filtered_pool）：

```text
CS441-/data/raw/filtered_pool/filtered_pool/real/...
CS441-/data/raw/filtered_pool/filtered_pool/inpainting/...
CS441-/data/raw/filtered_pool/filtered_pool/text2image/...
```

文件名和字节内容须与 manifest 相符。原图不在 Git 中，clone 不会自动取得数据。
若数据在外部位置，可给 preflight/train 传 `--root /path/to/data-parent`，
该目录下必须包含 `data/raw/...` 这一完整相对路径。

先运行离线测试和只读数据检查：

```bash
python -m unittest discover -s clip_baseline/tests -v
python -m clip_baseline.finetune preflight --device cuda
```

在项目根目录运行两组配对实验（这些命令会启动真实训练）：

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

分别确认进程退出码为 0，且对应 `status.json` 为 `complete`，再比较两组的
`metrics.json`。输出目录不能预先创建；日志单独存储，不会触发输出覆盖保护。
重复实验应同时换输出目录和日志名；SSH 长任务可在 tmux 会话中运行。
`--epochs 5` 等设置是起点，不是已调优结论。

单张图片预测：

```bash
python -m clip_baseline.finetune predict --device cuda \
  --model outputs/clip_last_block_seed42/last.pt --image /path/to/example.png
```

合成 CPU 测试已在开发机验证；两组五轮实验也已在 Linux/CUDA 的 RTX 3060 Laptop GPU 上完成。

## 转移到 Windows / RTX 3060 笔记本

复制完整仓库，不要只复制本文件夹：代码复用 `artwork_classifier` 和
`artwork_classifier_refactor`。另行转移原始图片到 manifest 的相对路径下：
`data/raw/filtered_pool/filtered_pool/{real,inpainting,text2image}/`。
Git 中没有这些原图和预训练权重。无需重新划分数据，也不要改原图。

使用 Python 3.11+（建议 3.12）。在目标电脑的虚拟环境中先安装适合其驱动的
CUDA 版 torch/torchvision（采用 PyTorch 官方安装页面的命令），再安装：

```powershell
python -m pip install -r clip_baseline/requirements.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

第二行必须显示 CUDA 可用，才能使用下面的 `--device cuda`。
命令行路径在 macOS/Linux 同样适用，激活虚拟环境的方式不同。

### 不训练的检查

```powershell
python -m clip_baseline.finetune --help
python -m unittest discover -s clip_baseline/tests -p test_finetune.py -v
python -m clip_baseline.finetune preflight --device cuda
```

测试使用随机小模型和临时合成图，不下载 CLIP、不访问真实训练图片。
preflight 检查真实图片是否齐全、哈希、官方划分、格式与权重统计；不加载 CLIP、
不提取特征、不做梯度更新。当前代码对数据缺失会报错，不会自动下载原图。

### 之后明确决定训练时再运行

```powershell
python -m clip_baseline.finetune train --mode last-block --device cuda --epochs 5 --batch-size 8 --output outputs/clip_last_block_seed42
```

冻结编码器的配对对照（相同 seed、batch size、epoch、数据和分类头）：

```powershell
python -m clip_baseline.finetune train --mode frozen --device cuda --epochs 5 --batch-size 8 --output outputs/clip_frozen_torch_seed42
```

第一次 train/predict 可能下载 CLIP 预训练权重，默认缓存 `data/cache/clip`。
若显存不足降低 batch size（例如 4），并让两组保持相同 batch size。
实际显存和速度需在目标 GPU 上测量，本机没有执行 CUDA 验证。
每次实验须使用新的输出目录；已有目录会被拒绝，失败目录也不会自动覆盖。
不同设备的浮点运算可能产生细微差异，相同 seed 不保证跨平台逐位一致。

## 结果与推理

输出目录包含：

- `config.json`：设置、数据哈希、版本、设备、checkpoint 选择规则。
- `parameters.json`：可训练参数名和参数量，便于核对解冻范围。
- `history.json`：每个 epoch 的加权训练损失与耗时。
- `last.pt`：每个完成 epoch 后覆盖保存的最后一个 block 和分类头参数。
- `metrics.json` / `predictions.csv`：训练完成后生成的验证指标和逐图预测。
- `status.json`：running / complete / failed。

`last.pt` 是轻量增量权重，不包含冻结的 CLIP 参数，也不是可续训的 optimizer checkpoint。
推理需同时取得同一版本的原始 CLIP 权重（可自动从缓存/网络加载）。
两者结合才能恢复完整模型，不能拿旧 `model.json` 调用这个入口。

```powershell
python -m clip_baseline.finetune predict --device cuda --model outputs/clip_last_block_seed42/last.pt --image path/to/example.png
```

训练产物在被 Git 忽略的 outputs 下；完成实验后需另行共享模型，
并将需要归档的轻量 config/metrics/predictions 复制到团队约定的 results 目录。
当前命令不提供 final-test 批量评估；自采 test 需要独立评估入口，不能混进官方 train/validation。
