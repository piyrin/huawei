# 跌倒检测协议 v2 与 MultiTaskTCN v3

本流程把“动作分类”和“真实跌倒事件”分开，所有候选选择只允许读取
train/val。旧正式基线及已消费测试集只保留为诊断证据，不回写历史报告。

## 关键产物

- `data/features/cross_domain_dev_v2_60.npz`：仅 train/val 的 schema v2
  开发集。
- `data/features/omnifall_v2_holdout_60.npz`：冻结内部 holdout；候选冻结前
  禁止评测。
- `outputs/protocol_v2/omnifall_split_freeze.json`：人物分组、manifest
  路径及 SHA-256。
- `outputs/protocol_v2/label_audit.json`：标签冲突审计，不修改原标注。
- `outputs/protocol_v2/nir_preprocessing_search/search_report.json`：已消费
  UNN-6 的三折分组开发搜索计划。

schema v2 的 `labels` 仍是窗口末端六类动作；`event_targets` 表示窗口覆盖
真实跌落过渡；`landing_targets` 只表示同一窗口内跌落后的落地。文件同时
保存事件区间、完整源视频时长、事件可观测性、窗口和源级姿态覆盖率。旧
NPZ 只能通过显式 `--allow-legacy-endpoint-events` 做历史诊断。

## 60/68 维开发数据

60 维开发序列由冻结 manifest 构建。68 维必须重新读取原视频提取真实帧差
和轮廓特征，禁止给 60 维向量补零：

```powershell
python tools/extract_pose.py --manifest data/manifests/omnifall_v2_development.csv `
  --output-dir data/pose_cache_v3_68/omnifall --config configs/competition.yaml `
  --motion-enabled --motion-roi-size 32 --augment-train-copies 1

python tools/build_sequences.py `
  --input-dir data/pose_cache_v3_68/omnifall `
  --input-dir data/pose_cache_v3_68/gmdcsa24 `
  --input-dir data/pose_cache_v3_68/kaggle `
  --split-manifest data/manifests/omnifall_v2_development.csv `
  --split-manifest data/manifests/omnifall_v2_holdout.csv `
  --include-split train --include-split val `
  --output data/features/cross_domain_dev_v2_68.npz `
  --minimum-frames 8 --augmentation-profile robust
```

候选搜索按单种子筛选、前三名三种子复训执行：

```powershell
python tools/run_multitask_optimization.py `
  --dataset-60 data/features/cross_domain_dev_v2_60.npz `
  --dataset-68 data/features/cross_domain_dev_v2_68.npz `
  --output-dir outputs/multitask_v3 --top-k 3
```

训练器会拒绝任何物理上含 `test` 的 NPZ，也拒绝直接写
`models/temporal/tcn.pt`。

## 报警校准与模态配置

v3 同时输出六类动作、跌落过渡、跌落后落地和弯腰辅助概率。状态机使用
主路径、规则补漏和低姿态可靠度路径，并以 bend/sit/主动 lie 作为否决证据。

```powershell
python tools/calibrate_detector.py `
  --dataset data/features/cross_domain_dev_v2_60.npz `
  --checkpoint outputs/multitask_v3/final/model.pt `
  --config configs/competition.yaml `
  --output outputs/multitask_v3/calibration.json
```

校准文件按 `rgb/nir/thermal` 保存姿态预处理、红外预处理和报警参数。外部
评测必须传入冻结校准文件；校准未通过时默认拒绝：

```powershell
python tools/evaluate.py --dataset data/features/urfd_v2_60.npz `
  --checkpoint outputs/multitask_v3/final/model.pt --split test `
  --frozen-tuning-from outputs/multitask_v3/calibration.json `
  --output outputs/urfd/formal_metrics.json
```

## NIR 开发与独立门槛

UNN-6 已消费，只能按采集编号做开发交叉验证：

```powershell
python tools/prepare_unn6.py --root data/raw/unn6 `
  --output data/manifests/unn6_consumed_dev.csv --role consumed-dev

python tools/run_nir_preprocessing_search.py `
  --manifest data/manifests/unn6_consumed_dev.csv `
  --output-dir outputs/nir_preprocessing_search --execute
```

搜索按最差折姿态覆盖率、再按平均覆盖率排序。独立 NIR 留出集不得进入该
过程；缺少独立留出集时，NIR 正式门槛必须保持失败。

当前实际搜索的最佳配置是 `inverted_clahe`、`confidence=0.20`、
`image_size=512`，三折全量平均覆盖率约为 0.647/0.738/0.675，最差折
0.647，仍低于 0.80。因此配置可作为后续开发起点，但必须先建立低覆盖帧
COCO-17 校准集并微调姿态模型，不能据此宣称 NIR 达标。

## 连续 ADL 与正式晋级

连续 ADL 正式报告要求不少于一小时、真实视频、冻结独立留出，并提供每个
源的 `person_id`、`scene_id`、`contains_fall=false` 元数据。工具会记录
视频和配置 SHA-256；短片或拼接流只能作为开发诊断。

```powershell
python tools/evaluate_continuous_adl.py `
  --source D:/data/adl/person7_room3.mp4 `
  --metadata data/manifests/continuous_adl_holdout.json `
  --evaluation-role frozen-independent-holdout --real-video `
  --config configs/competition.yaml `
  --output outputs/formal/continuous_adl_metrics.json
```

只有 `check_competition_gate.py` 的全部门槛通过后，才允许原子晋级并备份
旧正式权重：

```powershell
python tools/promote_tcn_candidate.py `
  --candidate outputs/multitask_v3/final/model.pt `
  --final-gate outputs/formal/final_gate.json
```

## 当前开发验证

仓库内 `v3_smoke.pt` 只训练一轮，用于验证端到端代码，不是正式候选。其
冻结开发校准事件指标为 Precision 0.599、Recall 0.809、F1 0.688，
FP/h 68.76、平均延迟 1.55 秒；bend、sit 和延迟门槛未通过。完整 URFD、
独立 NIR、真实连续 ADL 和 RK3588 证据仍缺失，因此正式权重保持不变。
