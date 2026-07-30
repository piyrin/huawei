# 端侧实时跌倒检测

面向“校企协同数字技术大赛—华为专项赛道”的纯视觉跌倒检测方案。

`1080P RGB/NIR/热红外视频 → 模态预处理 → YOLOv8n-pose → 人体跟踪 → 60维姿态特征（可选8维灰度运动分支）→ 多任务轻量TCN → 跌落+落地联合状态机 → 本地报警与事件短片`

系统不依赖深度图、雷达或穿戴设备。训练阶段冻结姿态模型，仅训练小型 TCN；运行阶段支持本地报警、事件日志和结果视频。

## 功能

- Ultralytics、ONNX 和可实际推理的 RKNN 姿态后端
- RGB/NIR/thermal 严格数据治理与真实红外独立评测入口
- 百分位、CLAHE、反相 CLAHE 红外预处理
- IoU 人体跟踪、60维姿态特征和可选8维灰度运动分支
- 兼容旧检查点的六类动作、跌落事件和躺卧辅助三头 TCN
- 按“数据源×动作类别”均衡采样及训练集困难负样本挖掘
- 多阶段报警状态机、告警去重、蜂鸣器/JSONL/HTTP 和事前事后短片
- 数据准备、训练、评测、模型导出和报告生成工具
- 48 项不依赖外部数据或开发板的自动化测试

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

python tools/download_datasets.py gmdcsa24 `
  --root data/raw/gmdcsa24

python tools/download_datasets.py urfd-rgb `
  --root data/raw/urfd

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
  --events outputs/demo_events.jsonl `
  --alarm-events outputs/alarm_events.jsonl `
  --event-dir outputs/event_clips `
  --alarm-sinks jsonl,sound
```

输入可以是 1080P 视频；姿态模型会按配置缩放后推理。热红外输入增加
`--modality thermal --infrared-strategy clahe`。添加 `--display` 可显示实时窗口，
按 `Q` 或 `Esc` 退出。HTTP 告警是可选项，只有显式传入
`--alarm-sinks jsonl,http --webhook-url http://...` 才会启用；网络失败不会中断检测。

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

- 数据：旧 OmniFall test 只保留历史结果；新协议采用 OmniFall train/val、GMDCSA24 Subject 1/2 训练、Subject 3 验证、Subject 4 新测试，URFD Camera 0 RGB 为外部独立测试。UNN-6/TSF 仅作真实红外独立验证。
- 模态：清单只允许 `rgb / nir / thermal`；灰度增强仍属于 RGB 模拟，不能登记为真实红外。
- 标签：`normal / sit / bend / lie / fall / fallen` 六类。
- 采样：12 FPS，短缺失最多插值 4 帧，姿态覆盖率低于 70% 的片段排除并记录。
- 窗口：32 帧、步长 8，以窗口末帧所在官方动作段作为实时标签。
- 增强：低照、压缩、降采样、运动模糊、人体遮挡、出入画面、摄像机抖动，以及结构化关节缺失、置信度衰减、短时跟踪冻结、速度变化和轨迹漂移。
- 训练：三头多任务 TCN；六类 CE、事件 Asymmetric Focal、躺卧 BCE 的损失权重固定为 1.0/1.5/0.5；按数据源与动作类别均衡采样。
- 评测：六类指标、混淆矩阵、事件级 TP/FP/FN、误报/小时、平均/P95 报警延迟、鲁棒性分层与消融。

## 二次优化结论

`tools/run_tcn_optimization.py` 实现“单种子筛选 → 前三名三种子复训”的验证集搜索，`tools/accept_tcn_candidate.py` 再使用固定测试门槛决定是否替换正式权重。本轮 Recall 候选将事件召回从 0.804 提升到 0.857，Kaggle 弱标签域召回从 0.310 提升到 0.583，但事件 F1 降至 0.447、误报升至 169.9 次/小时、遮挡事件 F1 降至 0.404，因此未覆盖正式模型。完整证据位于 `outputs/model_optimization_v2/`。

## 三次优化结论

`tools/train_tcn.py` 已增加只读取训练集的困难负样本挖掘，并冻结正式测试集后完成验证筛选。最优候选在增强验证集达到事件 F1=0.688、Recall=0.815、误报45.8次/小时；唯一一次正式测试达到 F1=0.565、Recall=0.696、误报65.8次/小时、平均延迟0.385秒。由于 Recall 低于0.804且误报未严格减半，自动决策为拒绝，`models/temporal/tcn.pt` 未改变。选择清单、哈希和拒绝原因位于 `outputs/model_optimization_v3/`，该测试集不得继续用于新候选调参。

## 合规边界

- 灰度、Gamma 低照、噪声和遮挡只是红外外观模拟，不能替代真实 NIR/thermal 测试。
- UNN-6 已完成 36 个 RGB + 36 个 NIR 视频的同链路独立验证；阈值从正式验证集冻结，
  没有使用 UNN-6 标签调参。NIR 姿态覆盖率均值 0.690，事件
  Precision/Recall/F1=0.636/0.389/0.483，说明代码链已验证但性能尚未达标。
- 仓库同时保留 TSF 类视频/图像序列导入、独立红外指标提取和严格证据状态。
- RKNN 后端实现 Rockchip 官方四输出 YOLOv8n-pose 的 DFL、NMS 和17点反映射；普通 Ultralytics 单输出 ONNX 会被明确拒绝。
- 官方四输出 ONNX 已保存为 `deploy/rknn/yolov8n-pose-rockchip.onnx`，下载器会验证输出数量并记录文件哈希。
- 转换固定记录 RKNN-Toolkit2 版本、模型/校准哈希和 INT8 配置；官方模型下载、转换和真机板测命令见使用说明。
- PyTorch、ONNX、RKNN 可分别导出同一批100帧快照，再自动检查六类预测、关键点误差和姿态覆盖率。
- 未经 RK3588 实机验证，不把 CPU/GPU 延迟表述为 NPU 结果。
- `outputs/formal/compliance_status.json` 分开记录 `code_status` 与 `evidence_status`；当前
  RK3588 为 `deployment_code_ready / board_unverified`，真实 NIR 为独立验证已完成但
  效果门槛未通过。
- `python tools/check_competition_gate.py --allow-incomplete` 生成统一门禁报告；正式提交时去掉该参数，任何缺失或不达标项都会返回非零。
- 正式基线读取 `outputs/formal/`，二次优化读取 `outputs/model_optimization_v2/`；候选未通过全部门槛时不得覆盖正式权重。

## 四次优化：数据泛化与多任务识别

本轮新增 GMDCSA24、URFD Camera 0 RGB 和 UNN-6 RGB/IR 的下载、许可记录与严格清单转换；未知动作必须写入拒绝日志。`MultiTaskTCN` 在共享时序编码器上增加六类动作、跌落事件和躺卧辅助三个头，运行接口继续兼容旧 TCN。模型搜索只读取训练/验证切分，目标门槛为事件 Recall≥0.80、Precision≥0.50、F1≥0.60，bend/sit/lie F1 分别≥0.50/0.80/0.70。候选没有全部通过前，不覆盖 `models/temporal/tcn.pt`，也不再次读取已冻结的旧测试集。

GMDCSA24 v2.1 已完成下载与清单转换：159 个视频、4 名受试者，无跨人物/视频泄漏；
140 个源视频通过 70% 姿态覆盖门槛，覆盖率均值 0.968，44 个低覆盖视频进入拒绝日志。
OmniFall + GMDCSA 的开发集物理只包含 train/val，共 174,864 个窗口。

修正“均衡采样后再次使用类别加权 CE”的重复加权，并加入困难负样本后，60 维四个
跨域候选仍全部被自动拒绝。按最差数据域排序的首选验证集事件
Precision/Recall/F1=0.292/0.804/0.429，bend/sit/lie F1=
0.242/0.787/0.689；追加的负样本损失校准也未过门槛。正式模型未覆盖。

候选与阈值冻结后，GMDCSA Subject 4 只运行一次：事件
Precision/Recall/F1=0.857/0.500/0.632，动作 Macro-F1=0.351。
该结果证明外部真实 RGB 链路可运行，但 Recall 和动作跨域效果未达标；约 0.039 小时
短片中的 1 次误报折算为 25.8 次/小时，不能替代 1 小时连续居家录像。
68 维候选仍等待对应灰度运动特征缓存；URFD 官方下载超时，保持代码就绪/数据未验证。

## 文档与交付

- [模型使用说明](docs/guides/model-usage.md)
- [TSF 数据申请模板](docs/guides/tsf-access-request-template.md)
- [项目计划](docs/project/plan.md)
- [提交前待办](docs/project/backlog.md)
- [比赛 PPT（完整证据链版）](docs/ppt/fall_detection_evidence_complete.pptx)
- [端到端算法方案](docs/端侧实时跌倒检测_端到端算法解决方案.docx)
- [赛题原文](docs/references/校企协同数字技术大赛方案--华为专项赛道.docx)
