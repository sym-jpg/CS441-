# Artwork Classifier Web App

一个简单的 Vue + FastAPI 图片识别网页。前端上传图片，后端返回 AI 分数和二分类判断。

## 启动

需要 Python 3.10+、Node.js 18+。在仓库根目录打开两个终端：

```powershell
python -m venv .venv-app
\.venv-app\Scripts\Activate.ps1
python -m pip install -r APP/backend/requirements.txt
python -m uvicorn main:app --app-dir APP/backend --reload
```

应用自带最终冻结版 CLIP logistic 分类头参数。首次运行时，如果 CLIP 主干权重还没有缓存，CLIP 会下载预训练权重。然后在另一个终端启动前端：

```powershell
cd APP/frontend
npm install
npm run dev
```

打开 Vite 显示的本地地址（通常是 `http://localhost:5173`）。接受 JPEG、PNG、WebP、AVIF，单张图片最多 10 MB。

## 更换模型

后端模型适配器位于 `backend/predictor.py`。服务通过 `predict(image_bytes)` 接收图片字节，并返回固定结构：

```json
{"label": 1, "class": "ai", "ai_score": 0.87}
```

更换模型时可实现同样接口，然后在 `backend/main.py` 的 lifespan 中替换预测器。更新 logistic 参数时，可替换 `backend/models/clip_logistic.json`，也可设置 `MODEL_PATH` 指向另一个模型 JSON；设备和 CLIP 权重缓存目录分别由 `MODEL_DEVICE`（`auto`、`cpu` 或 `cuda`）和 `CLIP_CACHE_DIR` 设置。

```powershell
$env:MODEL_PATH = "D:\path\to\model.json"
$env:CLIP_CACHE_DIR = "D:\path\to\clip-cache"
$env:MODEL_DEVICE = "cpu"
python -m uvicorn main:app --app-dir APP/backend --reload
```

前端只依赖 `POST /api/predict` 的固定图片上传字段 `image` 和上述 JSON 返回结构。`GET /api/health` 用于检查服务状态。
