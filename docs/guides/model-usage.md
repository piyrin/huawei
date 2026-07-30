# 模型使用说明

本项目实现“模态预处理 + YOLOv8n-pose + 60维姿态特征（可选8维灰度运动分支）+ 均值/峰值轻量TCN + 多阶段状态机 + 本地告警短片”的纯视觉跌倒检测。姿态网络默认冻结，只训练 TCN。默认实时配置见 `configs/competition.yaml`。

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

新训练协议以 OmniFall 与 GMDCSA24 为主，URFD Camera 0 RGB 只作为新的外部测试集。清单字段固定为：

`dataset, video_path, subject_id, camera_id, modality, start_time, end_time, raw_label, label, split`

```powershell
python tools/download_datasets.py omnifall-of-syn `
  --root data/raw/omnifall

python tools/download_datasets.py kaggle-fall-video `
  --root data/raw/kaggle_fall_video

python tools/download_datasets.py gmdcsa24 --root data/raw/gmdcsa24
python tools/download_datasets.py urfd-rgb --root data/raw/urfd
python tools/download_datasets.py unn6 --root data/raw/unn6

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

数据清单必须按官方视频或人物划分，禁止把同一原始视频的窗口随机拆到不同集合。OmniFall
OF-Syn 当前官方元数据的 `subject_id` 统一为 `-1`，本项目因此沿用其视频级随机划分并执行
视频泄漏检测，不宣称已获得人物身份互斥证据。

### 2.1 真实红外

模态字段只接受 `rgb / nir / thermal`。UNN-6 可直接验证 36 个 RGB 与 36 个 NIR
视频的同链路跨模态能力；原始数据不用于训练、不随项目提交：

```powershell
python tools/download_datasets.py unn6 --root data/raw/unn6
python tools/prepare_unn6.py `
  --root data/raw/unn6 `
  --output data/manifests/unn6_test.csv
python tools/extract_pose.py `
  --manifest data/manifests/unn6_test.csv `
  --output-dir data/pose_cache/unn6 `
  --config configs/competition.yaml `
  --minimum-coverage 0.0 `
  --eval-variants "" `
  --resume
python tools/summarize_pose_cache.py `
  --input-dir data/pose_cache/unn6 `
  --output outputs/unn6/pose_cache_summary.json
python tools/build_sequences.py `
  --input-dir data/pose_cache/unn6 `
  --output data/features/unn6_sequences.npz `
  --summary outputs/unn6/dataset_summary.json `
  --minimum-coverage 0.2 `
  --augment-train-copies 0
python tools/evaluate.py `
  --dataset data/features/unn6_sequences.npz `
  --checkpoint models/temporal/tcn.pt `
  --split test `
  --frozen-tuning-from outputs/formal/metrics.json `
  --output outputs/unn6/metrics.json
```

`--frozen-tuning-from` 强制复用既有验证集阈值，避免用外部测试标签重新校准。当前
UNN-6 NIR 姿态覆盖率均值 0.690，事件 Precision/Recall/F1=
0.636/0.389/0.483；因此代码链证据为已验证，性能仍未通过目标门槛。

TSF 是640×480热红外补强来源，需要按
[作者仓库](https://github.com/ivineetm007/Fall-detection)说明邮件申请。取得数据后：

```powershell
python tools/prepare_thermal_dataset.py `
  --root data/raw/tsf `
  --dataset tsf `
  --external-test-only `
  --output data/manifests/tsf_thermal.csv

python tools/extract_pose.py `
  --manifest data/manifests/tsf_thermal.csv `
  --data-root data/raw/tsf `
  --output-dir data/pose_cache/tsf `
  --config configs/competition.yaml `
  --minimum-coverage 0.0 `
  --eval-variants "" `
  --resume
```

将 `video.modality` 设为 `thermal`，并只在红外验证集比较
`percentile / clahe / inverted_clahe`。若姿态覆盖率低于80%，不得直接把模拟灰度结果
当成红外成绩，应先复核伪关键点或补充人工标注。eHomeSeniors 的32×24热阵列只用于
数据接口冒烟。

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

正式基线使用 AdamW、类别加权交叉熵、最多 80 轮、早停和三个随机种子。新的多任务模型共享 TCN 编码器，并分别输出六类动作、跌落事件和躺卧概率；损失固定为六类 CE 1.0、事件 Asymmetric Focal 1.5、躺卧 BCE 0.5。所有候选只在验证集排序，冻结测试集只允许在超参数和阈值锁定后运行一次。

```powershell
# 候选选择产物在物理上只包含train/val，不携带任何test窗口。
python tools/build_sequences.py `
  --input-dir data/pose_cache/omnifall `
  --input-dir data/pose_cache/gmdcsa24 `
  --include-split train `
  --include-split val `
  --output data/features/cross_domain_dev_60.npz `
  --summary outputs/multitask_optimization/dev_dataset_summary.json `
  --augmentation-profile robust `
  --augment-train-copies 1

python tools/run_multitask_optimization.py `
  --dataset-60 data/features/cross_domain_dev_60.npz `
  --dataset-68 data/features/cross_domain_sequences_68.npz `
  --output-dir outputs/multitask_optimization `
  --hard-negative-checkpoint models/temporal/tcn.pt `
  --device cuda:0 `
  --stage all `
  --top-k 2

# 也可单独训练一个三头候选
python tools/train_multitask_tcn.py `
  --dataset data/features/cross_domain_dev_60.npz `
  --output outputs/candidates/multitask/model.pt `
  --history outputs/candidates/multitask/history.json `
  --channels 64 `
  --dropout 0.15 `
  --seeds 42,52,62

# 以下为可复现的旧单任务基线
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

# 困难负样本只从训练切分挖掘；基线检查点只负责打分，不读取验证或测试样本。
python tools/train_tcn.py `
  --dataset data/features/omnifall_sequences_robust.npz `
  --output outputs/candidates/hard_negative/model.pt `
  --history outputs/candidates/hard_negative/history.json `
  --hard-negative-checkpoint models/temporal/tcn.pt `
  --hard-negative-threshold 0.15 `
  --hard-negative-copies 1 `
  --hard-negative-max-samples 15000
```

评测 JSON 包含六类混淆矩阵、逐类 Precision/Recall/F1、宏平均 F1、事件级 TP/FP/FN、每小时误报和报警延迟，并按数据集、模态和图像变体分层。均值+峰值聚合同时保留完整动作背景和短时运动峰值；旧检查点未记录 `pooling` 时仍按原来的均值聚合加载。

本轮 GMDCSA24 v2.1 已实际完成：159 个视频、4 名受试者，140 个源视频达到
70% 姿态覆盖门槛，覆盖率均值0.968；44个低覆盖源视频写入拒绝日志。
OmniFall + GMDCSA 的开发产物只含 train/val，共174,864个窗口。训练器在启用
“源×类别均衡采样”时改用普通六类 CE，避免再叠加逆频率类别权重；困难负样本只从
训练切分按冻结旧模型分数提升采样概率。

修正后的四个60维跨域候选仍未过门槛。按最差数据域排序的首选验证集
Precision/Recall/F1=0.292/0.804/0.429，bend/sit/lie F1=
0.242/0.787/0.689，因此没有执行正式多种子重训，也没有覆盖正式模型。
68维候选在生成对应灰度运动特征缓存前保持未运行。

候选与阈值冻结后，GMDCSA Subject 4 仅评测一次：

```powershell
python tools/build_sequences.py `
  --input-dir data/pose_cache/gmdcsa24 `
  --include-split test `
  --output data/features/gmdcsa24_subject4_test_60.npz `
  --summary outputs/gmdcsa24/subject4_test_dataset_summary.json `
  --augment-train-copies 0

python tools/evaluate.py `
  --dataset data/features/gmdcsa24_subject4_test_60.npz `
  --checkpoint models/temporal/tcn.pt `
  --split test `
  --frozen-tuning-from outputs/formal/metrics.json `
  --output outputs/gmdcsa24/subject4_formal_metrics.json
```

一次性结果为事件 Precision/Recall/F1=0.857/0.500/0.632，动作 Macro-F1=0.351。
约0.039小时短片出现1次误报，折算25.8次/小时；样本时长过短，不能冒充1小时
连续居家或合成连续压力流证据。

正式验证集联合校准得到 `suspect=0.10、confirm=0.10、reset=0.05、confirm_frames=1、lying_seconds=0`，已写入 `configs/competition.yaml`。这里的一个确认窗口包含 32 帧、约 2.67 秒姿态序列，不是单帧触发；部署到新摄像头位置后仍应使用连续居家录像复校。

第三轮验证筛选的最优候选达到事件 F1=0.688、Recall=0.815、误报45.8次/小时；冻结候选后的唯一正式测试为 F1=0.565、Recall=0.696、误报65.8次/小时。它未通过 Recall≥0.804 和误报至少下降50%的联合门槛，故正式权重仍保持不变。`outputs/model_optimization_v3/formal_decision.json` 是本轮机器可读决策；该正式测试集不得再用于阈值或新模型选择。

## 5. 实时演示

```powershell
python demo.py `
  --config configs/competition.yaml `
  --source path/to/input.mp4 `
  --output outputs/demo_result.mp4 `
  --events outputs/demo_events.jsonl `
  --alarm-events outputs/alarm_events.jsonl `
  --event-dir outputs/event_clips `
  --pre-seconds 5 `
  --post-seconds 10 `
  --cooldown-seconds 30 `
  --alarm-sinks jsonl,sound
```

输入视频可以是1080P；姿态网络内部按配置缩放。真实热红外增加
`--modality thermal --infrared-strategy clahe`。`--display` 可打开本地实时窗口。
确认事件会写独立 JSONL 并保存5秒事前、10秒事后短片。同一轨迹冷却期内只报警一次。
可选 HTTP 回调使用 `--alarm-sinks jsonl,http --webhook-url http://...`；回调或蜂鸣器
异常会被记录，不会中断检测。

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

## 7. RKNN 准备与真机验收

RKNN 后端只接受 Rockchip 优化版 YOLOv8n-pose 的三个检测头＋一个关键点张量，
不会猜测普通 Ultralytics 单输出 ONNX。先下载官方优化模型：

```powershell
python tools/download_rockchip_pose_onnx.py `
  --output deploy/rknn/yolov8n-pose-rockchip.onnx
```

当前已下载文件的 SHA256 为
`308495ebe4416b40adf376485252a7b8ba7933a169368b31e74e0f977ded8663`，
并验证包含三个检测头和一个关键点张量。若重新下载，转换清单应记录新的实际哈希。

RKNN 转换应在与目标开发板匹配的 Ubuntu/RKNN-Toolkit2 2.3.2 环境执行：

无 Toolkit 和真机时，先完成不虚构板测数字的静态验收：

```powershell
python tools/convert_rknn.py `
  --onnx deploy/rknn/yolov8n-pose-rockchip.onnx `
  --validate-only `
  --manifest outputs/formal/rknn_static_validation.json
```

```text
python tools/convert_rknn.py \
  --onnx deploy/rknn/yolov8n-pose-rockchip.onnx \
  --output deploy/rknn/yolov8n-pose-int8.rknn \
  --target rk3588 \
  --calibration-list deploy/rknn/calibration.txt \
  --hybrid-quant
```

转换会拒绝输出数不为4的 ONNX，并生成包含工具版本、ONNX/校准/RKNN哈希的
`.conversion.json`。校准清单应混合可见光、真实红外和困难退化样本。

```powershell
python tools/prepare_rknn_calibration.py `
  --manifest data/manifests/omnifall_of_syn.csv `
  --output-dir deploy/rknn/calibration_images `
  --list deploy/rknn/calibration.txt `
  --max-images 256
```

板端使用真实1080P视频，50帧预热后测1000帧。`--npu-memory-json` 接受由目标板
`RKNN_QUERY_MEM_SIZE` 导出的权重、内部工作区和DMA分配；缺该文件时内存门禁保持未知，
不会用进程RSS替代：

```text
python tools/benchmark_rknn.py \
  --model deploy/rknn/yolov8n-pose-int8.rknn \
  --video data/board/native_1080p.mp4 \
  --config configs/competition.yaml \
  --warmup-frames 50 \
  --measure-frames 1000 \
  --npu-memory-json outputs/board/rknn_mem_size.json \
  --output outputs/formal/rknn_benchmark.json
```

验收读取算法总耗时P95、RKNN文件大小和NPU总分配。Rockchip官方55.9 FPS只作为
可行性参考，不写入本项目已验证成绩。

同一批100帧分别导出三种后端快照；PyTorch/ONNX可在主机执行，RKNN快照在板端执行：

```text
python tools/export_backend_predictions.py --config configs/competition.yaml \
  --input data/board/native_1080p.mp4 --backend ultralytics \
  --model models/pose/yolov8n-pose.pt --device cpu --frames 100 \
  --output outputs/consistency/pytorch.jsonl

python tools/export_backend_predictions.py --config configs/competition.yaml \
  --input data/board/native_1080p.mp4 --backend onnx \
  --model models/pose/yolov8n-pose.onnx --device cpu --frames 100 \
  --output outputs/consistency/onnx.jsonl

python tools/export_backend_predictions.py --config configs/competition.yaml \
  --input data/board/native_1080p.mp4 --backend rknn \
  --model models/pose/yolov8n-pose-int8.rknn --device cpu --frames 100 \
  --output outputs/consistency/rknn.jsonl

python tools/compare_backend_predictions.py \
  --reference outputs/consistency/pytorch.jsonl \
  --onnx outputs/consistency/onnx.jsonl \
  --rknn outputs/consistency/rknn.jsonl \
  --output outputs/formal/backend_consistency.json
```

比较门槛为六类预测一致率≥95%、可见关键点中位误差≤画面对角线2%、姿态有效帧
比例差异≤5个百分点。

## 8. 红外指标与合规矩阵

对独立 UNN-6 指标提取真实 NIR 子集（也可将参数替换为 TSF/thermal）：

```powershell
python tools/extract_infrared_metrics.py `
  --metrics outputs/unn6/metrics.json `
  --dataset unn6 `
  --modality nir `
  --pose-cache-summary outputs/unn6/pose_cache_summary.json `
  --output outputs/formal/infrared_metrics.json

python tools/generate_compliance_matrix.py

# 当前缺外部证据时仍生成完整门禁报告
python tools/check_competition_gate.py --allow-incomplete

# 正式提交前使用严格模式：任何缺失或不达标项都会返回非零
python tools/check_competition_gate.py
```

`compliance_status.json` 将代码成熟度与实测证据拆为 `code_status` 和
`evidence_status`。只有真实
`nir/thermal` 独立测试可把红外项升级为 `verified`；只有本项目RK3588报告可以升级
时延和内存项。`final_gate.json` 同时检查模型规模、事件效果、ONNX/RKNN一致性、
真红外、RK3588 P95/NPU内存、连续ADL和单元测试。

连续无跌倒生活视频需累计不少于1小时：

```powershell
python tools/evaluate_continuous_adl.py `
  --source data/adl/living_room_01.mp4 `
  --source data/adl/bedroom_01.mp4 `
  --config configs/competition.yaml `
  --minimum-hours 1 `
  --output outputs/formal/continuous_adl_metrics.json
```

目标为不超过1次确认告警/小时；时长不足时工具默认拒绝生成可通过的门禁。

## 9. 主要产物

```text
models/pose/yolov8n-pose.pt
models/pose/yolov8n-pose.onnx
models/temporal/tcn.pt
models/temporal/tcn.onnx
outputs/formal/training_summary.json
outputs/formal/metrics.json
outputs/formal/pipeline_benchmark.json
outputs/formal/infrared_metrics.json
outputs/formal/rknn_benchmark.json
outputs/formal/compliance_status.json
outputs/formal/continuous_adl_metrics.json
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
