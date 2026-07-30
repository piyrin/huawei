# 数据目录

此目录只保存本地数据和可再生成的中间产物，不直接提交大型文件到 GitHub。

## 获取原始数据

在项目根目录运行：

```powershell
python tools/download_datasets.py omnifall-of-syn `
  --root data/raw/omnifall

python tools/download_datasets.py kaggle-fall-video `
  --root data/raw/kaggle_fall_video
```

## 生成本机数据清单

```powershell
python tools/prepare_omnifall.py `
  --config of-syn `
  --video-root data/raw/omnifall/videos `
  --require-video `
  --output data/manifests/omnifall_of_syn.csv

python tools/prepare_kaggle.py `
  --input-dir data/raw/kaggle_fall_video `
  --output data/manifests/kaggle_fall_video.csv
```

正式清单包含本机绝对路径，因此每位成员应在自己的电脑上重新生成。

## 目录用途

- `raw/`：下载的原始视频，约 25GB。
- `manifests/`：本机生成的数据索引。
- `pose_cache/`：姿态提取缓存，可从原始视频重新生成。
- `features/`：TCN 训练序列，可从姿态缓存重新生成。

为了节省姿态提取时间，可以把 `pose_cache/` 和 `features/` 分别压缩后通过团队网盘或对象存储共享，并解压回原目录。
