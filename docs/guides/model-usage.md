# 模型使用说明

本项目实现“YOLOv8n-pose 姿态提取 + 60 维姿态/运动特征 + 均值/峰值联合聚合的轻量 TCN + 多阶段报警状态机”的纯视觉跌倒检测。姿态网络冻结，只训练 TCN。默认实时配置见 `configs/competition.yaml`。

## 1. 环境

建议使用 Windows 11、Python 3.12、NVIDIA 驱动 610 或更新版本。RTX 50 系显卡应安装 PyTorch 官方 CUDA 版本：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 2. 数据准备

OmniFall OF-Syn 是主训练集，Kaggle Fall Video Dataset 只作为外部测试集。清单字段固定为：

`dataset, video_path, subject_id, camera_id, modality, start_time, end_time, raw_label, label, split`

```powershell
python tools/download_datasets.py omnifall-of-syn `
  --root data/raw/omnifall

python tools/download_datasets.py kaggle-fall-video `
  --root data/raw/kaggle_fall_video

python tools/prepare_omnifall.py `
  --config of-syn `
  --video-root data/raw/omnifall/videos `
  --require-video `
  --output data/manifests/omnifall_of_syn.csv

python tools/prepare_kaggle.py `
  --input-dir data/raw/kaggle_fall_video `
  --output data/manifests/kaggle_fall_video.csv
```

数据清单必须按官方视频或人物划分，禁止把同一原始视频的窗口随机拆到不同集合。OmniFall
OF-Syn 当前官方元数据的 `subject_id` 统一为 `-1`，本项目因此沿用其视频级随机划分并执行
视频泄漏检测，不宣称已获得人物身份互斥证据。

## 3. 姿态缓存与时序窗口

按 12 FPS 抽帧，短缺失最多插值 4 帧，有效覆盖率低于 70% 的视频单独记录并排除。每个训练视频从灰度、低照、对比度、噪声、运动模糊、遮挡中确定性抽取一个视觉增强副本，并在窗口层继续加入关键点抖动/丢失和时间采样扰动；验证/测试变体只用于单独的鲁棒性统计，不参与模型选择。

```powershell
python tools/extract_pose.py `
  --manifest data/manifests/omnifall_of_syn.csv `
  --output-dir data/pose_cache/omnifall `
  --config configs/competition.yaml `
  --rejection-log outputs/formal/omnifall_pose_rejections.jsonl `
  --max-interpolation-gap 4 `
  --minimum-coverage 0.70 `
  --augment-train-copies 1 `
  --eval-variants grayscale,low_light,noise,occlusion `
  --resume

# Kaggle 仅做真实原图外测，不重复生成模拟退化版本。
python tools/launch_pose_shards.py `
  --manifest data/manifests/kaggle_fall_video.csv `
  --output-dir data/pose_cache/kaggle `
  --log-dir outputs/formal/kaggle_pose_shards12 `
  --shards 12 `
  --pose-batch-size 4 `
  --augment-train-copies 0 `
  --eval-variants ""

# 单卡长任务可按全局视频索引并行分片；输出文件名无冲突且支持断点恢复。
python tools/launch_pose_shards.py `
  --manifest data/manifests/omnifall_of_syn.csv `
  --output-dir data/pose_cache/omnifall `
  --shards 12 `
  --pose-batch-size 4

python tools/extract_pose.py `
  --manifest data/manifests/kaggle_fall_video.csv `
  --output-dir data/pose_cache/kaggle `
  --config configs/competition.yaml `
  --rejection-log outputs/formal/kaggle_pose_rejections.jsonl `
  --eval-variants grayscale,low_light,noise,occlusion `
  --resume

python tools/build_sequences.py `
  --input-dir data/pose_cache/omnifall `
  --input-dir data/pose_cache/kaggle `
  --output data/features/omnifall_sequences.npz `
  --window-size 32 `
  --stride 8 `
  --augment-train-copies 1

# 二次优化使用独立序列文件，不改写正式基线数据。
python tools/build_sequences.py `
  --input-dir data/pose_cache/omnifall `
  --input-dir data/pose_cache/kaggle `
  --output data/features/omnifall_sequences_robust.npz `
  --summary outputs/model_optimization_v2/dataset_summary.json `
  --window-size 32 `
  --stride 8 `
  --augment-train-copies 1 `
  --augmentation-profile robust

python tools/summarize_pose_cache.py `
  --input-dir data/pose_cache/omnifall `
  --input-dir data/pose_cache/kaggle `
  --rejection-glob "outputs/formal/omnifall_pose_shards12final/*.rejections.jsonl" `
  --rejection-glob "outputs/formal/kaggle_pose_shards12/*.rejections.jsonl"
```

## 4. 训练、评测和消融

正式基线使用 AdamW、类别加权交叉熵、最多 80 轮、早停和三个随机种子。二次优化额外支持类别平衡 Focal Loss、跌倒类别权重倍率、F2 选择和结构化姿态增强；所有候选只在验证集排序，固定测试集和 Kaggle 外部弱标签域在选定候选后才使用。

```powershell
python tools/train_tcn.py `
  --dataset data/features/omnifall_sequences.npz `
  --output models/temporal/tcn.pt `
  --history outputs/formal/training_summary.json `
  --epochs 80 `
  --seeds 42,52,62 `
  --pooling mean_max

python tools/train_tcn.py `
  --dataset data/features/omnifall_sequences.npz `
  --output models/temporal/tcn_no_aug.pt `
  --history outputs/formal/training_no_aug_summary.json `
  --epochs 80 `
  --seeds 42,52,62 `
  --original-only

python tools/evaluate.py `
  --dataset data/features/omnifall_sequences.npz `
  --checkpoint models/temporal/tcn.pt `
  --baseline-checkpoint models/temporal/tcn_no_aug.pt `
  --output outputs/formal/metrics.json

# 两阶段验证集搜索：单种子筛选六组配置，前三名使用42/52/62复训。
python tools/run_tcn_optimization.py `
  --dataset data/features/omnifall_sequences_robust.npz `
  --baseline-summary outputs/formal/training_summary.json `
  --output-dir outputs/model_optimization_v2/search `
  --device cuda:0 `
  --stage all `
  --top-k 3

# 对唯一选定候选执行固定测试，并应用无回退门槛。
python tools/accept_tcn_candidate.py `
  --baseline-metrics outputs/formal/metrics.json `
  --candidate-metrics outputs/model_optimization_v2/candidate_metrics.json `
  --baseline-checkpoint models/temporal/tcn.pt `
  --candidate-checkpoint outputs/model_optimization_v2/search/final/focal_inverse_c64/model.pt `
  --output outputs/model_optimization_v2/acceptance_report.json
```

评测 JSON 包含六类混淆矩阵、逐类 Precision/Recall/F1、宏平均 F1、事件级 TP/FP/FN、每小时误报和报警延迟，并按数据集、模态和图像变体分层。均值+峰值聚合同时保留完整动作背景和短时运动峰值；旧检查点未记录 `pooling` 时仍按原来的均值聚合加载。

正式验证集联合校准得到 `suspect=0.10、confirm=0.10、reset=0.05、confirm_frames=1、lying_seconds=0`，已写入 `configs/competition.yaml`。这里的一个确认窗口包含 32 帧、约 2.67 秒姿态序列，不是单帧触发；部署到新摄像头位置后仍应使用连续居家录像复校。二次优化候选虽然提高 Recall，但事件 F1、误报频率和遮挡 F1 未同时通过门槛，因此正式权重保持不变。

## 5. 实时演示

```powershell
python demo.py `
  --config configs/competition.yaml `
  --source path/to/input.mp4 `
  --output outputs/demo_result.mp4 `
  --events outputs/demo_events.jsonl
```

输入视频可以是 1080P；姿态网络内部按配置缩放到 512 像素推理。`--display` 可打开本地实时窗口。

## 6. ONNX 导出与一致性验证

```powershell
python tools/export_onnx.py `
  --model models/pose/yolov8n-pose.pt `
  --image-size 512

python tools/export_tcn_onnx.py `
  --checkpoint models/temporal/tcn.pt `
  --output models/temporal/tcn.onnx `
  --verify

python tools/validate_pose_onnx.py `
  --pytorch models/pose/yolov8n-pose.pt `
  --onnx models/pose/yolov8n-pose.onnx `
  --image deploy/rknn/calibration_images/0000_original.jpg `
  --output outputs/formal/pose_onnx_validation.json
```

端到端电脑侧延迟：

```powershell
python tools/create_benchmark_video.py `
  --source data/raw/pilot/fall_detection_9.mp4 `
  --output outputs/formal/benchmark_1080p.mp4 `
  --width 1920 `
  --height 1080 `
  --max-frames 360

python tools/benchmark_pipeline.py `
  --source outputs/formal/benchmark_1080p.mp4 `
  --devices cpu,cuda:0 `
  --source-note "720P回归视频上采样到1080P，仅用于输入分辨率性能测试" `
  --output outputs/formal/pipeline_benchmark.json
```

基准计时范围为“已解码 BGR 帧 → 姿态 → 跟踪 → 60维特征 → TCN → 状态机”，不包含视频解码、画面显示和日志 I/O；输入文件分辨率仍会被记录，用于证明 1080P 输入链路可用。

`pose.half` 可用于测试 CUDA FP16，但应以目标设备 A/B 基准为准。本轮重新验证中，RTX 5060 Laptop GPU 的预解码 1080P 链路 P95 为 FP32 15.03 ms、FP16 19.48 ms，因此正式配置保持 FP32；这些数据不是 NPU 实测。

## 7. RKNN 准备

RKNN 转换应在与目标开发板匹配的 Ubuntu/RKNN-Toolkit2 环境执行：

```text
python tools/convert_rknn.py \
  --onnx models/pose/yolov8n-pose.onnx \
  --output models/pose/yolov8n-pose-int8.rknn \
  --target rk3588 \
  --calibration-list deploy/rknn/calibration.txt
```

校准清单应混合可见光、灰度、低照、噪声和遮挡样本。当前没有 RK3588 开发板，因此电脑端数据不能视为 NPU 实测；板端延迟不超过 100 ms 与 NPU 内存不超过 20 MB 必须在实机上复核。

```powershell
python tools/prepare_rknn_calibration.py `
  --manifest data/manifests/omnifall_of_syn.csv `
  --output-dir deploy/rknn/calibration_images `
  --list deploy/rknn/calibration.txt `
  --max-images 256
```

## 8. 主要产物

```text
models/pose/yolov8n-pose.pt
models/pose/yolov8n-pose.onnx
models/temporal/tcn.pt
models/temporal/tcn.onnx
outputs/formal/training_summary.json
outputs/formal/metrics.json
outputs/formal/pipeline_benchmark.json
outputs/model_optimization_v2/acceptance_report.json
outputs/model_optimization_v2/model_profile.json
outputs/model_optimization_v2/benchmark_fp32.json
docs/端侧实时跌倒检测_端到端算法解决方案.docx
```

所有正式步骤也可在数据下载完成后一次执行：

```powershell
python tools/run_formal_pipeline.py
```

`--max-videos` 只用于有限规模集成验证；正式提交必须省略该参数。

## 9. 红外热成像外部测试

使用 [Thermal Mannequin Fall Image Dataset](https://www.kaggle.com/datasets/ivannikolov/thermal-mannequin-fall-image-dataset)，22 段真实 Hikvision 热成像仪（384×288）拍摄的室外港口场景跌倒视频。该数据集不参与训练，仅作为独立的外部红外测试集，用于验证模型在真实热成像上的跨模态泛化能力。

```powershell
python tools/download_datasets.py thermal-mannequin `
  --root data/raw/thermal_mannequin

python tools/prepare_thermal.py `
  --input-dir data/raw/thermal_mannequin `
  --output data/manifests/thermal_mannequin.csv
```

姿态提取时只生成原始版本（不生成模拟退化变体），因为视频本身就是真实热成像：

```powershell
python tools/extract_pose.py `
  --manifest data/manifests/thermal_mannequin.csv `
  --output-dir data/pose_cache/thermal_mannequin `
  --config configs/competition.yaml `
  --eval-variants original `
  --resume
```

构建序列并评测：

```powershell
python tools/build_sequences.py `
  --input-dir data/pose_cache/thermal_mannequin `
  --output data/features/thermal_mannequin_sequences.npz `
  --window-size 32 --stride 8

python tools/evaluate.py `
  --dataset data/features/thermal_mannequin_sequences.npz `
  --checkpoint models/temporal/tcn.pt `
  --split test `
  --output outputs/formal/thermal_metrics.json
```

评测结果的 `stratified.modality` 下会出现 `"thermal"` 分组，可以对比：
- 红外 vs RGB 的关键点检出率
- 红外 vs RGB 的事件级召回率、误报频率
- 现有 TCN（未在热成像上训练）的跨模态泛化表现

若后续需要在热成像上提升效果，可在训练 `build_sequences.py` 时把 `--input-dir data/pose_cache/thermal_mannequin` 和 OmniFall 姿态缓存一起输入，并在对应视频的训练窗口上启用增强。当前权重仅供评测，不建议在数据不充分时强行混入训练。
