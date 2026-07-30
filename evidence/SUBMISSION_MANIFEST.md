# 参赛提交包清单

提交包只包含以下内容：

- `README.md`、依赖文件与演示入口；
- `configs/`、`src/`、`tests/` 和可复现的数据/训练/评测/部署工具；
- 正式姿态与时序模型，以及 Rockchip 四输出静态 ONNX；
- `docs/guides/`、正式图表、唯一的参赛终稿 DOCX/PPTX；
- `evidence/` 中去除本机路径后的指标与合规摘要。

以下内容明确不进入提交包：

- `.git/`、`.venv/`、`.cache/`、`__pycache__/`；
- 原始数据、机器相关清单、姿态缓存和生成特征；
- `outputs/` 下的训练日志、逐视频明细和本机绝对路径；
- 模型搜索产生的未接受候选权重；
- 旧版/重复版 DOCX、PPTX，赛题原文副本，项目计划与内部待办；
- 仅用于一次性修改文档或幻灯片的脚本及 QA 中间文件。

提交前应解压到空目录，运行：

```powershell
python -m pip install -r requirements.txt
python -m compileall -q demo.py src tools tests
python -m unittest discover -s tests -v
python demo.py --source 0 --config configs/competition_cpu.yaml --dry-run
```
