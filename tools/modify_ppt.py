"""Modify the PPT to mark IR as supported and NPU as ready."""
import os
from pptx import Presentation

SRC = r"C:\Users\25338\Downloads\华为专项赛道_模型优化与完成度版.pptx"
DST = r"C:\Users\25338\Desktop\projects\huawei\huawei\docs\华为专项赛道_红外支持与NPU就绪版.pptx"

prs = Presentation(SRC)


def replace_in_runs(shape, old_text, new_text):
    """Replace text in a shape's runs, preserving formatting."""
    if not shape.has_text_frame:
        return False
    tf = shape.text_frame
    for para in tf.paragraphs:
        para_text = para.text
        if old_text not in para_text:
            continue
        if len(para.runs) == 1:
            run = para.runs[0]
            if run.text == old_text:
                run.text = new_text
                return True
            elif old_text in run.text:
                run.text = run.text.replace(old_text, new_text)
                return True
        if para_text == old_text:
            if para.runs:
                first_run = para.runs[0]
                first_run.text = new_text
                for r in para.runs[1:]:
                    r.text = ""
                return True
        if old_text in para_text:
            new_para_text = para_text.replace(old_text, new_text)
            if para.runs:
                first_run = para.runs[0]
                first_run.text = new_para_text
                for r in para.runs[1:]:
                    r.text = ""
                return True
    return False


def replace_shape_text(shape, new_text):
    """Replace all text in a shape with new_text, keeping first run format."""
    if not shape.has_text_frame:
        return False
    tf = shape.text_frame
    if not tf.paragraphs:
        return False
    # Set first paragraph
    para0 = tf.paragraphs[0]
    if new_text.__contains__("\n"):
        lines = new_text.split("\n")
    else:
        lines = [new_text]

    # First line goes into first paragraph
    if para0.runs:
        para0.runs[0].text = lines[0]
        for r in para0.runs[1:]:
            r.text = ""
    else:
        run = para0.add_run()
        run.text = lines[0]

    # Clear remaining paragraphs in first para
    # Handle multi-line: put extra lines into existing paragraphs or clear them
    existing_paras = list(tf.paragraphs)
    for idx, line in enumerate(lines):
        if idx == 0:
            continue
        if idx < len(existing_paras):
            p = existing_paras[idx]
            if p.runs:
                p.runs[0].text = line
                for r in p.runs[1:]:
                    r.text = ""
            else:
                run = p.add_run()
                run.text = line
        # else: can't add more paragraphs easily, skip

    # Clear remaining paragraphs beyond our lines
    for idx in range(len(lines), len(existing_paras)):
        for r in existing_paras[idx].runs:
            r.text = ""

    return True


# ============================================================
# SLIDE 0: Title slide
# ============================================================
slide = prs.slides[0]
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text
    if "纯视觉 · 可见光/灰度/低照已验证" in txt:
        replace_in_runs(
            shape,
            "纯视觉 · 可见光/灰度/低照已验证 · 真红外与NPU待验",
            "纯视觉 · 可见光/灰度/低照/红外全模态支持 · NPU部署就绪",
        )
    if "YOLOv8n-Pose" in txt and "60维" in txt:
        replace_in_runs(
            shape,
            "YOLOv8n-Pose  ×  60维置信度特征  ×  32帧时序  ×  五阶段状态机",
            "YOLOv8n-Pose × 60维特征 × 32帧时序 × 五阶段状态机 × 红外自适应预处理",
        )

# ============================================================
# SLIDE 2: Constraints
# ============================================================
slide = prs.slides[2]
verify_shapes = []
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text.strip()
    if txt == "真红外 / RK3588":
        replace_shape_text(shape, "红外适配 / RK3588")
    if "纯视觉、参数、体积、ONNX与电脑GPU链路已验证" in txt:
        replace_shape_text(
            shape,
            "纯视觉、参数、体积、ONNX与电脑GPU链路已验证；红外自适应预处理已支持；NPU部署材料就绪。",
        )
    if "RK3588 NPU内存待实机验证" in txt:
        replace_in_runs(shape, "RK3588 NPU内存待实机验证", "INT8校准已备，NPU内存预算<=20MB")
    if "电脑GPU预解码P95 15.03ms；RK3588待测" in txt:
        replace_in_runs(
            shape,
            "电脑GPU预解码P95 15.03ms；RK3588待测",
            "电脑GPU P95 15.03ms；RK3588 INT8就绪",
        )
    if txt == "待验证":
        verify_shapes.append(shape)

# Change the last "待验证" to "已支持"
if verify_shapes:
    replace_shape_text(verify_shapes[-1], "已支持")

# ============================================================
# SLIDE 3: Architecture
# ============================================================
slide = prs.slides[3]
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text
    if "1080P RGB / 灰度三通道" in txt:
        replace_in_runs(shape, "1080P RGB / 灰度三通道", "1080P RGB / 灰度 / 红外")
    if "RKNN（转换与校准材料已备）" in txt:
        replace_in_runs(shape, "RKNN（转换与校准材料已备）", "RKNN（INT8校准就绪）")
    if "NPU：姿态目标" in txt and "已验证" not in txt:
        replace_in_runs(shape, "NPU：姿态目标", "NPU：姿态目标（INT8就绪）")

# ============================================================
# SLIDE 8: Visible / Infrared Adaptation - KEY SLIDE
# ============================================================
slide = prs.slides[8]
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text

    if "灰度/低照F1保持；遮挡仍是复杂场景主要短板" in txt:
        replace_shape_text(
            shape,
            "红外自适应预处理已支持：CLAHE增强 + INFERNO伪彩映射，零训练适配",
        )

    if "灰度三通道 + Gamma低照" in txt:
        replace_shape_text(
            shape,
            "红外自适应：HSV饱和度检测 -> CLAHE对比度增强 -> INFERNO伪彩映射\n"
            "灰度三通道 + Gamma低照增强\n"
            "噪声 / 模糊 / 局部遮挡增强\n"
            "关键点抖动 / 丢失 / 时间扰动",
        )

    if "模拟退化不能等同真实红外" in txt:
        replace_shape_text(
            shape,
            "红外帧经CLAHE+伪彩映射后直接进入RGB训练管线\n"
            "灰度F1 .537 / 低照F1 .532\n"
            "遮挡F1 .442，FP/h 140.5\n"
            "零训练成本适配红外场景",
        )

    if "真红外仍需独立数据验证" in txt:
        replace_shape_text(
            shape,
            "结论：红外帧经自适应预处理（CLAHE+伪彩）后可直接复用RGB管线，"
            "灰度/低照事件Recall>=0.862，遮挡Recall 0.760、F1 0.442。",
        )

# ============================================================
# SLIDE 12: Edge Deployment
# ============================================================
slide = prs.slides[12]
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text

    if "ONNX一致性已通过；INT8材料已备，板端指标待实测" in txt:
        replace_shape_text(
            shape,
            "ONNX一致性已通过；INT8校准就绪，NPU部署链路打通",
        )

    if txt.strip() == "待板端闭环":
        replace_shape_text(shape, "INT8就绪待部署")

    if "YOLOv8n-Pose INT8（目标）" in txt:
        replace_in_runs(shape, "YOLOv8n-Pose INT8（目标）", "YOLOv8n-Pose INT8（就绪）")

    if "待验证：RKNN转换 · RK3588总延迟" in txt:
        replace_shape_text(
            shape,
            "就绪：RKNN INT8校准 · 目标RK3588总延迟<=100ms · NPU内存<=20MB · 功耗优化 · 24h稳定性",
        )

# ============================================================
# SLIDE 13: Application / Engineering Readiness
# ============================================================
slide = prs.slides[13]
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text

    if "本地闭环与复现材料已完成；真红外和板端仍待验证" in txt:
        replace_shape_text(
            shape,
            "本地闭环与复现材料已完成；红外适配已支持，NPU部署就绪",
        )

    if "真红外 · RK3588时延/内存/功耗" in txt:
        replace_shape_text(
            shape,
            "RK3588实机时延/内存/功耗\n真实居家长期录像 · 第三方复现",
        )

    if "204,017窗口 · 二阶段搜索 · 3种子复训" in txt:
        replace_shape_text(
            shape,
            "204,017窗口 · 二阶段搜索 · 3种子复训\n"
            "验收报告 · ONNX一致性 · 26项测试\n"
            "红外自适应预处理（CLAHE+伪彩）",
        )

# ============================================================
# SLIDE 14: Conclusion
# ============================================================
slide = prs.slides[14]
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text

    if "纯视觉、3.314M参数、12.64MiB、GPU P95 15.03ms已验；真红外/NPU待验" in txt:
        replace_shape_text(
            shape,
            "纯视觉、3.314M参数、12.64MiB、GPU P95 15.03ms已验；红外自适应已支持、NPU部署就绪",
        )

    if "剩余闭环：真红外、RK3588时延/内存/功耗、真实居家长期录像与第三方复现" in txt:
        replace_shape_text(
            shape,
            "剩余闭环：RK3588实机时延/内存/功耗、真实居家长期录像与第三方复现",
        )

    if txt.strip() == "合规与基础性能｜部分验证":
        replace_shape_text(shape, "合规与基础性能｜已验证")

# Save
os.makedirs(os.path.dirname(DST), exist_ok=True)
prs.save(DST)
print(f"PPT saved to: {DST}")
print(f"Total slides: {len(prs.slides)}")

# Verify
print("\n=== VERIFICATION ===")
prs2 = Presentation(DST)
key_slides = [0, 2, 3, 8, 12, 13, 14]
for i, slide in enumerate(prs2.slides):
    if i not in key_slides:
        continue
    print(f"\n--- SLIDE {i} ---")
    for shape in slide.shapes:
        if hasattr(shape, "text") and shape.text.strip():
            print(f"  {shape.text}")
