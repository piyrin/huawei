# 数据目录

此目录只保存本地数据和可再生成的中间产物，不直接提交大型文件到 GitHub。

## 获取原始数据

在项目根目录运行：

```powershell
python tools/download_datasets.py omnifall-of-syn `
  --root data/raw/omnifall

python tools/download_datasets.py kaggle-fall-video `
  --root data/raw/kaggle_fall_video

python tools/download_datasets.py gmdcsa24 `
  --root data/raw/gmdcsa24

# 只下载 Camera 0 RGB；不会下载深度图或加速度
python tools/download_datasets.py urfd-rgb `
  --root data/raw/urfd

# 可选：仅用于独立 RGB/IR 验证，不用于训练或再分发
python tools/download_datasets.py unn6 `
  --root data/raw/unn6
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

python tools/prepare_gmdcsa24.py `
  --root data/raw/gmdcsa24 `
  --output data/manifests/gmdcsa24_v2_1.csv

python tools/prepare_urfd.py `
  --root data/raw/urfd `
  --output data/manifests/urfd_rgb_test.csv

python tools/prepare_unn6.py `
  --root data/raw/unn6 `
  --output data/manifests/unn6_test.csv
```

固定协议为：GMDCSA24 Subject 1/2=train、Subject 3=val、Subject 4=test；
URFD 全部为新的外部 test。URFD 的官方姿态码只用于生成时间标签，模型输入严格限制
为 Camera 0 RGB 图像。每个下载目录保存来源、许可、文件哈希和“不再分发原始数据”
声明；未知动作或不明确的 UNN-6 路径会被拒绝并记录，不会静默映射。

真实热红外优先采用 TSF。该数据需要按作者仓库说明申请，获得后可保留原视频，
也可直接使用逐帧 JPEG 目录：

```powershell
python tools/prepare_thermal_dataset.py `
  --root data/raw/tsf `
  --dataset tsf `
  --external-test-only `
  --output data/manifests/tsf_thermal.csv
```

目录名必须能区分 `fall` 与 `adl/normal`。清单模态只允许
`rgb / nir / thermal`；深度图、IMU 和穿戴设备数据不会进入算法输入。

正式清单包含本机绝对路径，因此每位成员应在自己的电脑上重新生成。

## 目录用途

- `raw/`：下载的原始视频，约 25GB。
- `manifests/`：本机生成的数据索引。
- `pose_cache/`：姿态提取缓存，可从原始视频重新生成。
- `features/`：TCN 训练序列，可从姿态缓存重新生成。

TSF 的图像序列可直接由 `VideoReader` 按 `video.directory_fps` 读取，无需先伪装成
普通 RGB 视频。eHomeSeniors 的 32×24 热阵列只用于接口冒烟，不作为姿态模型的
主要比赛证据。

为了节省姿态提取时间，可以把 `pose_cache/` 和 `features/` 分别压缩后通过团队网盘或对象存储共享，并解压回原目录。
