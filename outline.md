从今天 7 月 25 日到 31 日，目标应定为：

**完成一个能运行、能评测、能演示、能说明端侧部署可行性的 MVP**，而不是七天内重做一套复杂网络。主线固定为：

`YOLOv8n-pose → 人体跟踪 → 32帧时序特征 → 轻量TCN → 报警状态机`

选择 YOLOv8n-pose 是因为 Rockchip 官方 Model Zoo 已提供人体关键点 INT8 和 RK3588 示例，比追最新模型更稳。[RKNN Model Zoo 中文说明](https://github.com/airockchip/rknn_model_zoo/blob/main/README_CN.md)

以下按 2～4 人团队、有一台 NVIDIA GPU、最好有 RK3588 开发板规划。硬指标以赛题文档为准。:codex-file-citation{path="D:\code\huawei\校企协同数字技术大赛方案--华为专项赛道.docx" purpose="source"}

## 7天倒排计划

| 日期 | 当天目标 | 主要工作 | 当天必须产出 |
|---|---|---|---|
| 7月25日 | 跑通最小链路 | 建环境、下载模型、读取视频、姿态推理、画骨架 | 输入视频→输出带骨架视频 |
| 7月26日 | 完成数据管线 | 下载数据、统一标签、按人物/场景拆分、生成清单 | `train/val/test.csv` 和数据统计 |
| 7月27日 | 完成规则基线 | 跟踪、时序队列、姿态特征、跌倒规则、状态机 | 可区分跌倒/坐下/躺下的 baseline |
| 7月28日 | 训练时序模型 | 提取骨架序列、训练轻量 TCN、实现评测 | `best_tcn.pt`、F1、误报和延迟 |
| 7月29日 | 处理复杂场景 | 困难负样本、遮挡、低照、红外增强、阈值调优 | 分场景指标和消融实验 |
| 7月30日 | 端侧转换部署 | 导出 ONNX、INT8 RKNN、开发板推理与测速 | `.onnx`、`.rknn`、延迟/内存记录 |
| 7月31日 | 固化交付成果 | 全流程回归、演示视频、PPT、方案文档、README | 可复现代码包和答辩材料 |

## 7月25日：今天先跑起来

今天不要训练模型，先验证路线是否能运行。

### 工作内容

1. 建立项目结构：

```text
fall-detection/
├─ configs/
├─ data/
│  ├─ raw/
│  ├─ manifests/
│  └─ features/
├─ src/
│  ├─ pose.py
│  ├─ tracker.py
│  ├─ features.py
│  ├─ temporal.py
│  └─ state_machine.py
├─ tools/
│  ├─ prepare_dataset.py
│  ├─ extract_features.py
│  ├─ evaluate.py
│  └─ export_onnx.py
├─ deploy/rknn/
├─ demo.py
└─ README.md
```

2. 使用预训练 `yolov8n-pose`，先不微调。
3. 输入一段跌倒视频，输出：

- 人体框；
- 17个人体关键点；
- 每帧耗时；
- 带骨架的结果视频。

4. 准备至少：

- 10段跌倒；
- 10段坐下/躺下；
- 10段弯腰/行走。

### 今天的停止条件

下面命令对应的功能能够运行即可：

```text
python demo.py --source test.mp4 --save
```

输出视频里能稳定看到人体框和骨架。今天不要花时间做漂亮界面。

## 7月26日：整理数据

优先使用赛题给出的两个数据源：

- [OmniFall 数据集](https://huggingface.co/datasets/simplexsigil2/omnifall)
- [Fall Video Dataset](https://www.kaggle.com/datasets/payutch/fall-video-dataset)

OmniFall 已提供人物、摄像机、动作起止时间和跨人物/跨视角划分，而且包含跌倒前、跌倒中、倒地后、坐下、躺卧等细粒度标签，很适合本题。[OmniFall 论文](https://arxiv.org/abs/2505.19889)

统一成如下标签：

```text
walk
stand
sit_down
sitting
bend_or_squat
lie_down
lying
falling
fallen
other
```

训练时可以合并为六类：

```text
normal / sit / bend / lie / fall / fallen
```

最重要的是：

- 同一个人不能同时出现在训练集和测试集。
- 同一段视频不能拆帧后随机分到不同集合。
- 正常动作数量至少是跌倒动作的 2 倍。
- 保留独立的红外、低照度、遮挡测试集。

当天至少准备一个小版本：150段跌倒、300段困难负样本。数据来不及下载时，先用更小集合跑通，晚上继续下载。

## 7月27日：完成规则基线

对每个人维护最近 32 帧数据，建议以 10～15 FPS 采样，即覆盖约 2～3 秒。

每帧提取：

- 17个关键点的归一化坐标和置信度；
- 人体框宽高比；
- 人体中心纵向速度；
- 头、肩、髋部下降速度；
- 躯干倾斜角；
- 人体框面积变化；
- 关键点可见比例；
- 低位姿态持续时间。

先写规则：

```text
快速下降
+ 躯干角度明显变化
+ 身体由竖直变为接近水平
+ 低位状态持续一定时间
= 跌倒候选
```

状态机使用：

```text
NORMAL → SUSPECT → FALLING → CONFIRMED → RECOVERED
```

不要检测到一帧横躺就报警。必须观察“快速下降过程”和“倒地后持续状态”。

## 7月28日：训练轻量 TCN

输入形状可以设计为：

```text
batch × 32帧 × 60维左右的姿态特征
```

模型控制得非常小：

- 3个 TCN Block；
- 通道数 64；
- 深度可分离 Conv1D；
- Dropout 0.2；
- 参数量目标小于 0.2M。

输出六类动作概率，然后由状态机决定是否报警。

当天必须统计：

- Precision；
- Recall；
- F1；
- 每小时误报次数；
- 平均报警延迟；
- 混淆矩阵。

其中 Recall 和每小时误报次数比单纯 Accuracy 更重要。

## 7月29日：优化红外和误报

优先处理验证集中最常见的错误：

- 快速坐到沙发；
- 主动躺床；
- 弯腰捡东西；
- 跌倒后被家具遮挡；
- 夜间灰度/红外；
- 摄像头俯视或侧视；
- 多人互相遮挡。

训练增强包括：

- 随机灰度；
- Gamma 变化；
- 高斯/泊松噪声；
- 运动模糊；
- 随机遮挡；
- 透视变化；
- 降低对比度；
- 局部过曝。

同时做三组消融实验：

1. 只有单帧姿态；
2. 姿态 + TCN；
3. 姿态 + TCN + 状态机。

这三组结果可以直接成为 PPT 的核心技术证明。

## 7月30日：RK3588部署

建议使用单独的 Ubuntu 环境进行 RKNN 转换：

```text
PyTorch → 固定尺寸 ONNX → INT8 RKNN → RK3588
```

关键注意事项：

- 输入固定为 `1×3×512×512`；
- 不使用动态尺寸；
- NMS、跟踪、TCN、状态机放在 CPU 侧；
- INT8 校准集同时包含 RGB、低照和红外；
- 先验证 ONNX 输出与 PyTorch 一致；
- 再验证 RKNN 输出与 ONNX 一致。

Rockchip 当前官方工具链支持 RK3588，并提供 Python和C/C++板端推理接口。[RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2)

实机记录：

```text
模型参数量
FP32权重大小
RKNN文件大小
首次推理耗时
预热后P50/P95耗时
峰值内存
视频整体处理帧率
```

如果没有开发板，只能完成 ONNX、RKNN 转换和模拟器验证，答辩中不要声称已经达到实机 100ms。

## 7月31日：整理交付

最终代码应当做到：

```text
python demo.py \
  --source demo.mp4 \
  --pose-model models/yolov8n_pose.rknn \
  --temporal-model models/tcn.pt \
  --output outputs/result.mp4
```

演示画面至少显示：

- 人体框和骨架；
- Track ID；
- 当前动作；
- 跌倒概率；
- 状态机状态；
- 单帧耗时；
- 报警时间戳。

最终交付包：

- 源代码；
- 模型权重；
- 运行说明；
- 环境配置；
- 测试视频；
- 输出演示视频；
- 指标表；
- 消融实验；
- ONNX/RKNN转换脚本；
- 方案 PPT；
- 端侧测试截图或日志。

## 资料阅读优先级

### 今天必须看

1. [Rockchip YOLOv8 Pose部署示例](https://github.com/airockchip/rknn_model_zoo/blob/main/README_CN.md)  
   重点看模型转换、INT8、RK3588支持情况。

2. [Ultralytics Pose文档](https://docs.ultralytics.com/tasks/pose/)  
   重点看推理结果中的关键点坐标、置信度和 ONNX 导出。虽然当前官方文档已更新到 YOLO26，但本周实现仍建议沿用 Rockchip 已验证的 YOLOv8n-pose。

3. [OmniFall Dataset Card](https://huggingface.co/datasets/simplexsigil2/omnifall)  
   重点看标签、人物编号、摄像机编号、动作起止时间和数据拆分。

### 方案设计时看

4. [LFD-YOLO论文](https://pubmed.ncbi.nlm.nih.gov/39934394/)  
   参考轻量卷积、特征融合、参数量和计算量对比，不建议七天内复现整个网络。

5. [BMR-YOLO论文](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0335992)  
   重点参考遮挡、低照度和复杂环境实验设计。

6. [MMPose / RTMPose](https://github.com/open-mmlab/mmpose)  
   当 YOLOv8n-pose 精度不够时，作为两阶段备选方案。

## 团队分工建议

如果有4个人：

- A：数据下载、清洗、划分和增强；
- B：姿态、跟踪、TCN和状态机；
- C：ONNX、RKNN、开发板和性能测试；
- D：评测、演示视频、PPT和文档。

如果只有1个人，应主动缩减范围：

- 不重新训练姿态模型；
- 不做自定义复杂骨干网络；
- 只训练小型 TCN；
- 先用 Python 完成部署演示；
- 优先保证“运行成功、指标可信、文档完整”。