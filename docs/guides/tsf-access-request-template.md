# TSF 热红外数据申请模板

TSF 数据需要由参赛团队向作者申请，仓库不会代替团队发送邮件或接受数据许可。
发送前请补齐方括号内容，并确认用途符合作者许可。

## 中文参考

主题：申请 TSF 热红外跌倒检测数据集用于学术竞赛研究

尊敬的作者：

您好！我们是来自[学校/学院]的[团队名称]，正在参加[比赛全称]，研究端侧纯视觉
跌倒检测。我们的方案仅使用相机图像，需要对可见光和热红外场景进行独立评测。

我们希望申请您公开说明中的 TSF 热红外跌倒检测数据，用于非商业的算法训练、
验证和学术竞赛评测。数据只由以下团队成员在受控设备中访问：[成员姓名]。
我们不会公开、转售或重新分发原始数据，并会在方案、论文和演示材料中按要求引用
数据集和相关工作。

项目负责人：[姓名]

学校与学院：[学校/学院]

联系邮箱：[邮箱]

指导教师：[姓名，可选]

预计使用期限：[开始日期—结束日期]

如需签署许可协议或提供更多项目信息，请告知。感谢您的工作与帮助！

此致

[姓名 / 团队名称]

## English template

Subject: Request for access to the TSF thermal fall-detection dataset

Dear Authors,

We are [team name] from [university and department], participating in
[competition name]. Our project studies an on-device, vision-only fall-detection
system and requires an independent evaluation on thermal infrared video.

We would like to request access to the TSF thermal fall-detection dataset for
non-commercial research, model development, validation, and academic competition
evaluation. Access will be limited to these team members on controlled devices:
[names]. We will not publish, resell, or redistribute the original data, and we
will cite the dataset and related publication as required.

Project lead: [name]

Institution: [university and department]

Contact email: [email]

Supervisor: [name, optional]

Expected use period: [start date to end date]

Please let us know if an agreement or additional project information is needed.
Thank you for your work and consideration.

Best regards,

[name / team name]

## 获批后

1. 将原始数据放入 `data/raw/tsf/`，不要提交到 Git。
2. 保留作者邮件、许可条款、下载日期和原始文件哈希。
3. 运行 `tools/prepare_thermal_dataset.py` 生成 `modality=thermal` 的独立测试清单。
4. 不把灰度模拟结果与 TSF 指标合并。
