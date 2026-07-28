# 端侧实时跌倒检测项目

本项目面向“校企协同数字技术大赛——华为专项赛道”，目标是在低算力端侧平台上实现纯视觉、可见光与红外兼容的实时跌倒检测方案。

当前阶段仍以 PPT 方案提交为第一优先级，但仓库已经具备可运行的电脑端 MVP、时序训练工具和端侧转换入口。后续应先用真实视频生成演示结果，再根据误报情况调整规则或训练 TCN。

## 当前状态

- 已实现 Ultralytics/ONNX 姿态推理适配、IoU 人体跟踪和视频流水线。
- 已实现 60 维姿态特征、规则判别和五阶段报警状态机。
- 已实现轻量 TCN、特征缓存、序列构建、训练和分类评测工具。
- 已实现结果视频、状态切换事件日志和基础单元测试。
- 已提供 ONNX 导出和 RKNN 转换入口。
- RKNN 输出解码尚未实现，必须根据最终导出的张量布局在开发板上完成。
- 尚未下载数据集和模型权重。
- 尚未产生实验指标。
- README 中的性能目标来自赛题要求，不代表已经完成实测。

## 快速开始

推荐使用 Python 3.10 或 3.11 创建独立虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

将 YOLOv8n-pose 权重放到 `models/pose/yolov8n-pose.pt`，然后先检查配置：

```powershell
python demo.py --source sample.mp4 --dry-run
```

运行视频演示：

```powershell
python demo.py `
  --source sample.mp4 `
  --output outputs/demo_result.mp4 `
  --events outputs/events.jsonl
```

添加 `--display` 可以显示实时窗口。按 `Q` 或 `Esc` 退出。

当前运行环境没有安装 Ultralytics，仓库只完成了不依赖模型权重的自动测试；首次运行真实视频前需要安装依赖并准备权重。

## 自动测试

```powershell
python -m unittest discover -s tests -v
python -m compileall -q demo.py src tools tests
```

## 方案主线

系统计划采用以下处理流程：

1. 读取 1080P 可见光或红外视频。
2. 将图像缩放到端侧模型所需的固定尺寸。
3. 使用轻量人体姿态模型提取人体框和关键点。
4. 对视频中的人员进行身份跟踪。
5. 为每个人维护固定长度的姿态特征序列。
6. 使用规则基线或轻量 TCN 判断动作类别和跌倒概率。
7. 通过多阶段状态机确认跌倒事件。
8. 在本地输出报警、事件记录和可视化视频。

计划中的总体数据流为：

`视频输入 → 姿态估计 → 人体跟踪 → 姿态特征 → 时序判别 → 状态机 → 本地报警`

## 项目结构

```text
huawei/
├─ README.md
├─ requirements.txt
├─ demo.py
├─ configs/
│  └─ mvp.yaml
├─ data/
│  ├─ raw/
│  ├─ manifests/
│  ├─ pose_cache/
│  └─ features/
├─ models/
│  ├─ pose/
│  └─ temporal/
├─ src/
│  └─ fall_detector/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ factory.py
│     ├─ schemas.py
│     ├─ pipeline.py
│     ├─ video_io.py
│     ├─ visualization.py
│     ├─ pose/
│     │  ├─ __init__.py
│     │  ├─ base.py
│     │  ├─ ultralytics_backend.py
│     │  ├─ onnx_backend.py
│     │  └─ rknn_backend.py
│     ├─ tracking/
│     │  ├─ __init__.py
│     │  └─ iou_tracker.py
│     ├─ features/
│     │  ├─ __init__.py
│     │  └─ pose_features.py
│     ├─ temporal/
│     │  ├─ __init__.py
│     │  ├─ base.py
│     │  ├─ rule_model.py
│     │  └─ tcn.py
│     └─ alarm/
│        ├─ __init__.py
│        └─ state_machine.py
├─ tools/
│  ├─ prepare_dataset.py
│  ├─ extract_pose.py
│  ├─ build_sequences.py
│  ├─ train_tcn.py
│  ├─ evaluate.py
│  ├─ export_onnx.py
│  └─ convert_rknn.py
├─ deploy/
│  └─ rknn/
├─ tests/
│  ├─ __init__.py
│  ├─ test_features.py
│  ├─ test_pipeline.py
│  ├─ test_rule_model.py
│  ├─ test_state_machine.py
│  └─ test_tracker.py
├─ docs/
│  ├─ ppt/
│  ├─ figures/
│  └─ references/
└─ outputs/
```

## 目录职责

### `configs`

保存运行参数和实验配置。计划管理模型路径、输入尺寸、采样帧率、时序窗口、报警阈值和推理后端等配置。

### `data`

- `raw`：原始视频，只保存本地数据，不提交大文件到代码仓库。
- `manifests`：数据索引及训练、验证、测试划分。
- `pose_cache`：预先提取的人体框和关键点结果。
- `features`：供规则模型或 TCN 使用的时序特征。

数据划分必须以人物、场景或原始视频为单位，禁止将同一视频的不同帧同时放入训练集和测试集。

### `models`

- `pose`：姿态模型权重、ONNX 模型或 RKNN 模型。
- `temporal`：规则参数、TCN 权重及相关模型信息。

模型大文件应通过下载说明、Release 或独立存储提供，不建议直接提交到 Git。

### `src/fall_detector`

项目的核心运行模块。

- `schemas.py`：统一人体框、关键点、跟踪结果、跌倒判断和报警事件的数据格式。
- `config.py`：加载、合并和校验 YAML 配置。
- `factory.py`：根据配置创建姿态后端、时序模型和完整流水线。
- `pipeline.py`：组织完整的视频处理流水线。
- `video_io.py`：负责视频读取、帧采样、时间戳和结果视频写出。
- `visualization.py`：绘制人体框、骨架、跟踪编号、状态、概率和延迟。

### `src/fall_detector/pose`

封装姿态推理后端。

- `base.py`：定义统一的姿态推理接口。
- `ultralytics_backend.py`：计划用于电脑端 PyTorch 基线。
- `onnx_backend.py`：计划用于 ONNX 正确性和跨平台验证。
- `rknn_backend.py`：计划用于 RK3588 等 Rockchip NPU 平台。

不同后端应返回一致的数据结构，使主流水线不依赖具体推理框架。

### `src/fall_detector/tracking`

负责跨帧保持人员身份。第一阶段计划使用轻量 IoU 跟踪，后续再根据多人和遮挡场景决定是否升级。

### `src/fall_detector/features`

负责将人体框和关键点转换为时序特征，包括归一化关键点、身体宽高比、躯干角度、身体中心位置、下降速度、关键点置信度和低位状态等。

### `src/fall_detector/temporal`

- `base.py`：定义统一的时序判别接口。
- `rule_model.py`：第一阶段的可解释规则基线。
- `tcn.py`：后续的轻量时序卷积模型。

规则模型和 TCN 应输出统一的动作类别与跌倒概率，方便在不修改主流程的情况下切换方案。

### `src/fall_detector/alarm`

负责报警状态管理。计划包含正常、疑似跌倒、跌倒中、确认跌倒和恢复等状态，避免因单帧异常直接报警。

### `tools`

保存离线工具：

- 数据清洗和索引生成；
- 姿态结果预提取；
- 时序样本构建；
- TCN 训练；
- 指标评测；
- ONNX 导出；
- RKNN 转换。

离线训练和在线演示必须分开，避免训练逻辑进入端侧运行程序。

### `tests`

优先验证不依赖模型权重的核心逻辑，包括特征归一化、缺失关键点处理、时序窗口和报警状态切换。

### `docs`

- `ppt`：比赛 PPT 及其导出版本。
- `figures`：架构图、流程图、实验图表和演示截图。
- `references`：论文笔记、数据集说明和参考资料索引。

### `outputs`

保存演示视频、事件记录、评测结果、混淆矩阵和性能测试日志。生成物默认不提交到 Git。

## 计划中的数据索引

数据清单建议至少包含以下字段：

| 字段 | 说明 |
|---|---|
| `video_path` | 视频文件路径 |
| `subject_id` | 人物编号 |
| `scene_id` | 场景编号 |
| `camera_id` | 摄像机或视角编号 |
| `modality` | 可见光或红外 |
| `action` | 动作类别 |
| `start_time` | 动作开始时间 |
| `end_time` | 动作结束时间 |
| `split` | 训练、验证或测试 |

## 开发阶段

### 第一阶段：PPT所需最小演示

优先完成：

- 视频读取和结果写出；
- 预训练人体姿态模型推理；
- 人体框与关键点可视化；
- 简单姿态特征；
- 规则基线；
- 报警状态机；
- 一段真实演示视频。

这一阶段的成果用于生成 PPT 中的系统截图、流程说明和初步结果。

当前代码已经覆盖该阶段的软件链路，但仍需要安装 Ultralytics、准备模型权重并使用真实跌倒视频验证阈值。

### 第二阶段：时序模型与可信评测

计划完成：

- 数据清单及防泄漏划分；
- 姿态结果缓存；
- 固定长度时序样本；
- 轻量 TCN；
- Precision、Recall、F1、误报次数和报警延迟；
- 单帧、时序模型和状态机的消融实验。

### 第三阶段：端侧转换

计划完成：

- 固定输入尺寸的 ONNX 模型；
- PyTorch 与 ONNX 输出一致性检查；
- RGB、低照和红外混合的 INT8 校准集；
- RKNN 模型转换；
- RK3588 实机延迟、内存和稳定性测试。

在没有实机测试结果前，不应在 PPT 中将端侧目标描述为已经达成。

## 数据与TCN工具链

生成待人工检查的数据清单：

```powershell
python tools/prepare_dataset.py `
  --input-dir data/raw `
  --output data/manifests/all.csv
```

人工补全人物、场景和数据划分后，提取每个跟踪对象的姿态特征：

```powershell
python tools/extract_pose.py `
  --manifest data/manifests/all.csv `
  --data-root data/raw
```

构建固定长度序列并训练 TCN：

```powershell
python tools/build_sequences.py
python tools/train_tcn.py
python tools/evaluate.py --split val
```

必须按人物或场景完成数据划分后再训练，工具不会自动替代人工审核。

## 导出与端侧转换

导出固定尺寸 ONNX：

```powershell
python tools/export_onnx.py `
  --model models/pose/yolov8n-pose.pt `
  --image-size 512
```

RKNN 转换工具需要在与目标板 SDK 匹配的 Ubuntu/RKNN-Toolkit2 环境运行：

```text
python tools/convert_rknn.py \
  --onnx path/to/model.onnx \
  --output models/pose/yolov8n-pose.rknn \
  --target rk3588 \
  --calibration-list calibration.txt
```

目前 `RknnPoseBackend` 只负责加载运行时。最终模型的输出张量布局验证完成前，项目不会猜测关键点解码方式。

## 提交优先级

截止日前按以下顺序保证交付：

1. 完整且逻辑清晰的比赛 PPT。
2. 总体架构图、状态机图和端侧部署图。
3. 能展示人体骨架和跌倒状态的结果视频。
4. 本项目代码框架和 README。
5. 最小可运行基线。
6. 初步实验指标。
7. ONNX、RKNN 和实机性能结果。

## 开发约定

- 不在代码中写死模型路径、数据路径和报警阈值。
- 所有实验参数由配置文件管理。
- PyTorch、ONNX 和 RKNN 后端返回统一结果。
- 原始视频、模型权重、缓存和输出视频不提交到 Git。
- 所有指标必须来自真实运行结果，禁止使用估算值冒充实测值。
- 数据集划分和评测脚本应可重复执行。
- 每次重要实验保留配置、日志和结果表。

## 参考资料

- [比赛方案](./校企协同数字技术大赛方案--华为专项赛道.docx)
- [OmniFall 数据集](https://huggingface.co/datasets/simplexsigil2/omnifall)
- [Fall Video Dataset](https://www.kaggle.com/datasets/payutch/fall-video-dataset)
- [Ultralytics Pose 文档](https://docs.ultralytics.com/tasks/pose/)
- [Rockchip RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo)
- [RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2)
- [MMPose](https://github.com/open-mmlab/mmpose)
- [LFD-YOLO](https://pubmed.ncbi.nlm.nih.gov/39934394/)
- [BMR-YOLO](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0335992)
