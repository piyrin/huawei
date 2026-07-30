# 端侧实时跌倒检测

面向“校企协同数字技术大赛—华为专项赛道”的纯视觉跌倒检测方案。

`1080P RGB/红外视频 → YOLOv8n-pose → 主人体跟踪 → 60 维姿态/运动特征 → 均值+峰值轻量 TCN → 多阶段报警状态机 → 本地报警`

系统不依赖深度图、雷达或穿戴设备。训练阶段冻结姿态模型，仅训练小型 TCN；运行阶段支持本地报警、事件日志和结果视频。

## 功能

- Ultralytics、ONNX 和 RKNN 姿态推理后端
- IoU 人体跟踪与 60 维姿态/运动特征
- 规则基线和轻量 TCN 时序分类
- 多阶段报警状态机
- RGB/红外双模态评测管线
- 数据准备、训练、评测、模型导出和报告生成工具
- 26 项不依赖外部数据的自动化测试

## 环境

推荐 Python 3.10—3.12。Windows PowerShell 示例：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

原始数据、姿态缓存和生成结果不会提交到 Git；最终运行模型通过 Git LFS 共享。完整的数据准备、训练、评测、ONNX 和 RKNN 命令见[模型使用说明](docs/guides/model-usage.md)。

## 团队协作

仓库只保存代码、配置、文档和最终运行模型。原始数据约 25GB，姿态缓存包含数万个文件，不适合直接提交到 GitHub。新成员按下面的流程准备环境：

```powershell
git lfs install
git clone https://github.com/piyrin/huawei.git
cd huawei
git lfs pull

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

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

# 可选：真实热成像外部测试集
python tools/download_datasets.py thermal-mannequin `
  --root data/raw/thermal_mannequin

python tools/prepare_thermal.py `
  --input-dir data/raw/thermal_mannequin `
  --output data/manifests/thermal_mannequin.csv
```

数据清单必须在各自电脑上生成，因为其中包含本机绝对路径。若不想让每位成员重复进行耗时的姿态提取，可将 `data/pose_cache/` 和 `data/features/` 压缩后放到团队网盘或对象存储，再解压到相同目录；不要把这些缓存提交到 Git。

## 快速验证

```powershell
python -m compileall -q demo.py src tools tests
python -m unittest discover -s tests -v
```

不下载数据也可以运行冒烟流程：

```powershell
python tools/create_smoke_pose_cache.py --output-dir outputs/smoke/features

python tools/build_sequences.py `
  --input-dir outputs/smoke/features `
  --output outputs/smoke/sequences.npz `
  --summary outputs/smoke/dataset_summary.json
```

冒烟结果仅用于验证工具链，不能作为比赛效果引用。

## 实时演示

先将姿态模型放到 `models/pose/yolov8n-pose.pt`，再运行：

```powershell
python demo.py `
  --config configs/competition.yaml `
  --source path/to/input.mp4 `
  --output outputs/demo_result.mp4 `
  --events outputs/demo_events.jsonl
```

输入可以是 1080P 视频；姿态模型会按配置缩放后推理。添加 `--display` 可显示实时窗口，按 `Q` 或 `Esc` 退出。

## 项目结构

```text
huawei/
├─ configs/               训练与实时配置
├─ data/
│  ├─ raw/                本地原始视频
│  ├─ manifests/          可重新生成的数据清单
│  ├─ pose_cache/         可恢复的姿态缓存
│  └─ features/           TCN 序列特征
├─ deploy/rknn/           INT8 校准和 RKNN 部署材料
├─ docs/
│  ├─ figures/            正式图表与演示截图
│  ├─ guides/             使用和复现说明
│  ├─ ppt/                比赛演示文稿
│  ├─ project/            计划、提纲和待办记录
│  └─ references/         赛题与参考资料
├─ models/
│  ├─ pose/               姿态权重、ONNX、RKNN
│  └─ temporal/           TCN 权重与 ONNX
├─ outputs/               本地实验、日志和演示结果
├─ src/fall_detector/     核心运行模块
├─ tests/                 自动化测试
├─ tools/                 数据、训练、评测、导出和文档工具
├─ demo.py                实时演示入口
└─ requirements.txt       Python 依赖
```

`data/raw/`、生成的数据清单、姿态缓存和特征文件默认忽略；最终的姿态模型与 TCN 模型由 Git LFS 管理，其他检查点、部署产物和 `outputs/` 仍默认忽略。

## 核心设计

- 数据：OmniFall OF-Syn 用于训练、验证和测试；Kaggle Fall Video Dataset 用于外部测试。
- 标签：`normal / sit / bend / lie / fall / fallen` 六类。
- 采样：12 FPS，短缺失最多插值 4 帧，姿态覆盖率低于 70% 的片段排除并记录。
- 窗口：32 帧、步长 8，以窗口末帧所在官方动作段作为实时标签。
- 增强：灰度、低照、对比度、噪声、运动模糊、遮挡，以及可选的结构化关节遮挡、置信度衰减、短帧缺失、时间伸缩和轨迹漂移。
- 训练：AdamW、类别加权交叉熵或 Focal Loss、均值+峰值聚合、最多 80 轮、早停、随机种子 42/52/62。
- 评测：六类指标、混淆矩阵、事件级 TP/FP/FN、误报/小时、平均/P95 报警延迟、鲁棒性分层与消融。

## 二次优化结论

`tools/run_tcn_optimization.py` 实现“单种子筛选 → 前三名三种子复训”的验证集搜索，`tools/accept_tcn_candidate.py` 再使用固定测试门槛决定是否替换正式权重。本轮 Recall 候选将事件召回从 0.804 提升到 0.857，Kaggle 弱标签域召回从 0.310 提升到 0.583，但事件 F1 降至 0.447、误报升至 169.9 次/小时、遮挡事件 F1 降至 0.404，因此未覆盖正式模型。完整证据位于 `outputs/model_optimization_v2/`。

## 合规边界

- 灰度、Gamma 低照、噪声和遮挡只是红外外观的基础模拟，不能替代真实红外测试。
- 仓库提供 ONNX 导出、INT8 校准清单和 RKNN-Toolkit2 转换入口。
- 未经 RK3588 实机验证，不把 CPU/GPU 延迟表述为 NPU 结果。
- 正式基线读取 `outputs/formal/`，二次优化读取 `outputs/model_optimization_v2/`；候选未通过全部门槛时不得覆盖正式权重。

## 文档与交付

- [模型使用说明](docs/guides/model-usage.md)
- [项目计划](docs/project/plan.md)
- [提交前待办](docs/project/backlog.md)
- [比赛 PPT](docs/ppt/华为专项赛道_参赛版.pptx)
- [端到端算法方案](docs/端侧实时跌倒检测_端到端算法解决方案.docx)
- [赛题原文](docs/references/校企协同数字技术大赛方案--华为专项赛道.docx)
