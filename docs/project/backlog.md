# 提交前剩余事项

代码侧已完成 GMDCSA24 真实 RGB 跨域接入与一次性 Subject 4 测试、UNN-6 真实
NIR 独立验证、Rockchip 四输出姿态解码、INT8 转换证据清单、板测工具、本地告警
去重和事件短片。下列事项依赖外部数据、硬件或参赛团队信息，在取得证据前不得标为
“已验证”。

## 必须由团队补充

1. 填写封面和结尾页的团队名称、学院、成员顺序和指导老师。
2. 提供 RK3588 开发板、匹配的 RKNPU2 2.3.2 运行时和真实1080P输入视频。
3. 拍摄不少于1小时的连续无跌倒居家视频，用于落地误报/小时评测。
4. 如需进一步提高红外说服力，申请 TSF 640×480 热红外或补充连续自采红外视频。

TSF 申请邮件可直接使用
[`docs/guides/tsf-access-request-template.md`](../guides/tsf-access-request-template.md)。

## 真红外验收

UNN-6 已完成36个 RGB + 36个 NIR 视频的独立测试：NIR姿态覆盖率均值0.690，
事件 Precision/Recall/F1=0.636/0.389/0.483。该结果证明代码链可运行，但未达到
事件效果门槛；弯腰和主动躺卧仍是主要短板。TSF 属于后续热红外补强：

```powershell
python tools/prepare_thermal_dataset.py `
  --root data/raw/tsf `
  --dataset tsf `
  --external-test-only `
  --output data/manifests/tsf_thermal.csv
```

- 灰度、低照和噪声属于 RGB 模拟，不进入真红外指标。
- 红外报告必须包含姿态覆盖率、事件 Recall/F1、误报/小时和延迟。
- 姿态覆盖率低于80%时，先复核300～500帧伪关键点，再决定是否微调姿态模型。

## RK3588 验收

1. 下载或导出 Rockchip 优化版四输出 YOLOv8n-pose ONNX。
2. 用真实 RGB＋红外校准图执行 INT8 转换，保存 `.conversion.json`。
3. 运行50帧预热＋1000帧正式板测。
4. 从 `RKNN_QUERY_MEM_SIZE` 保存权重、内部工作区和DMA分配；不能用电脑RSS替代。
5. 只有算法总P95≤100ms、RKNN文件≤20MiB且NPU总分配≤20MiB时才标记通过。

## 效果优化门槛

- RGB 事件 Recall≥0.80、Precision≥0.50、F1≥0.60。
- bend/sit/lie F1 分别≥0.50/0.80/0.70。
- 困难ADL片段误报较基线下降≥50%；公开合成连续流≤5次/小时。
- 连续无跌倒生活视频目标≤1次误报/小时。
- 平均报警延迟≤1秒。

候选仍按“验证集搜索→固定候选→测试一次→自动门禁”处理，不因单项 Recall 上升覆盖
正式权重。

2026-07-29 的第三轮优化已完成一次正式测试：候选 F1=0.565、Recall=0.696、
误报65.8次/小时，因此拒绝并保留正式模型。后续不得围绕该正式测试结果继续调阈值；
应先补充跨数据集真实 RGB 与连续居家困难负样本，再建立新的独立留出集。

第四轮 GMDCSA 跨域筛选中，修正重复类别加权并加入困难负样本后，首选验证候选
Precision/Recall/F1=0.292/0.804/0.429，bend/sit/lie F1=
0.242/0.787/0.689，仍被拒绝。冻结正式模型在 GMDCSA Subject 4 的一次性外测为
事件 Precision/Recall/F1=0.857/0.500/0.632、动作 Macro-F1=0.351；
Recall与动作指标未达标。URFD 官方下载仍超时，需网络恢复后只运行一次外测。

## 文档交付检查

- `outputs/formal/compliance_status.json` 不存在非法状态。
- README、使用说明、Word 和 PPT 的参数量、F1、Recall、时延及验证状态一致。
- Word 逐页渲染；PPT 逐页检查字体、溢出、来源备注和团队占位符。
- 真NIR代码链标为已验证但性能未达标；板端证据缺失时继续显示“board_unverified”。
