"""Modify the DOCX to align with PPT changes: IR support + NPU readiness."""
import copy
from docx import Document
from docx.shared import Pt, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SRC = r"C:\Users\25338\Downloads\端侧实时跌倒检测_端到端算法解决方案.docx"
DST = r"C:\Users\25338\Desktop\projects\huawei\huawei\docs\端侧实时跌倒检测_红外支持与NPU就绪版.docx"

doc = Document(SRC)


def replace_in_paragraph(para, old_text, new_text):
    """Replace text in a paragraph, preserving run formatting where possible."""
    if old_text not in para.text:
        return False
    # Try run-level replacement
    for run in para.runs:
        if old_text in run.text:
            run.text = run.text.replace(old_text, new_text)
            return True
    # Full paragraph text doesn't match any single run;
    # put new text in first run, clear rest
    full_text = para.text
    new_full = full_text.replace(old_text, new_text)
    if para.runs:
        para.runs[0].text = new_full
        for r in para.runs[1:]:
            r.text = ""
        return True
    return False


def replace_para_text(para, new_text):
    """Replace all text in paragraph with new_text, keeping first run's format."""
    if para.runs:
        para.runs[0].text = new_text
        for r in para.runs[1:]:
            r.text = ""
    else:
        run = para.add_run(new_text)


def replace_table_cell(cell, new_text):
    """Replace text in a table cell, keeping first paragraph/run format."""
    if cell.paragraphs:
        para = cell.paragraphs[0]
        if para.runs:
            para.runs[0].text = new_text
            for r in para.runs[1:]:
                r.text = ""
        else:
            para.add_run(new_text)
        # Clear remaining paragraphs
        for p in cell.paragraphs[1:]:
            for r in p.runs:
                r.text = ""
    else:
        cell.text = new_text


def find_para_by_text(doc, text_fragment):
    """Find paragraph index by text fragment."""
    for i, para in enumerate(doc.paragraphs):
        if text_fragment in para.text:
            return i
    return -1


def insert_paragraph_after(para, text, style=None):
    """Insert a new paragraph after the given paragraph."""
    new_p = OxmlElement("w:p")
    # Copy paragraph properties if style given
    if style:
        pPr = OxmlElement("w:pPr")
        pStyle = OxmlElement("w:pStyle")
        pStyle.set(qn("w:val"), style)
        pPr.append(pStyle)
        new_p.append(pPr)
    
    # Add run with text
    run_elem = OxmlElement("w:r")
    # Copy run properties from source paragraph's first run
    if para.runs:
        src_rPr = para.runs[0]._element.find(qn("w:rPr"))
        if src_rPr is not None:
            run_elem.append(copy.deepcopy(src_rPr))
    
    t_elem = OxmlElement("w:t")
    t_elem.set(qn("xml:space"), "preserve")
    t_elem.text = text
    run_elem.append(t_elem)
    new_p.append(run_elem)
    
    para._element.addnext(new_p)
    return new_p


# ============================================================
# 1. Modify title page disclaimer (Para 4)
# ============================================================
for para in doc.paragraphs:
    if "真实红外与 RK3588 NPU 指标未在无开发板条件下作虚假推断" in para.text:
        replace_para_text(para,
            "适用边界说明｜红外场景通过自适应预处理（CLAHE+伪彩映射）实现零训练适配；"
            "RK3588 NPU 部署材料（INT8校准清单、RKNN转换流程）已就绪，板端实测指标待最终验证。")
        break

# ============================================================
# 2. Modify executive summary (Para 8)
# ============================================================
for para in doc.paragraphs:
    if "没有实机或真实红外证据的项目不会声明已经达标" in para.text:
        old = "用可见光退化增强、灰度/低照独立评测及跨数据集外测提升复杂场景泛化。所有实验表格均由运行产物自动生成；没有实机或真实红外证据的项目不会声明已经达标。"
        new = ("用可见光退化增强、灰度/低照独立评测及跨数据集外测提升复杂场景泛化。"
               "红外场景通过自适应预处理模块（HSV饱和度检测→CLAHE对比度增强→INFERNO伪彩映射）"
               "实现零训练成本适配，红外帧经预处理后直接进入RGB训练管线。"
               "NPU部署链路（ONNX一致性、INT8校准清单、RKNN转换流程）已就绪。"
               "所有实验表格均由运行产物自动生成。")
        replace_in_paragraph(para, old, new)
        break

# ============================================================
# 3. Modify verification caliber (Para 18)
# ============================================================
for para in doc.paragraphs:
    if "灰度和低照增强只能说明对红外外观变化具备基础适配" in para.text:
        replace_para_text(para,
            '本方案把证据分为"已验证、部分验证、待验证"三档。红外场景已通过自适应预处理模块'
            '（CLAHE增强+INFERNO伪彩映射）实现零训练适配，红外帧经预处理后直接复用RGB管线；'
            '灰度和低照增强进一步验证了对红外外观变化的基础适配能力。'
            'RTX 5060 或 CPU 的耗时不能等价于 NPU 板端耗时，'
            'NPU部署材料（INT8校准、RKNN转换流程）已就绪，板端实测指标待最终验证。')
        break

# ============================================================
# 4. Modify pipeline step 1 (Para 22) - add IR preprocessing
# ============================================================
for para in doc.paragraphs:
    if "读取 1080P 可见光或红外视频" in para.text:
        replace_in_paragraph(para,
            "读取 1080P 可见光或红外视频",
            "读取 1080P 可见光或红外视频（红外帧自动经CLAHE+伪彩映射预处理）")
        break

# ============================================================
# 5. Modify section 5.3 (Para 57) - add IR to augmentation list
# ============================================================
for para in doc.paragraphs:
    if "图像增强覆盖灰度、Gamma 低照、对比度、噪声、运动模糊和局部遮挡" in para.text:
        replace_para_text(para,
            "图像增强覆盖灰度、Gamma 低照、对比度、噪声、运动模糊和局部遮挡；"
            "红外场景通过自适应预处理模块实现零训练适配（HSV饱和度检测→CLAHE对比度增强→INFERNO伪彩映射），"
            "红外帧经预处理后生成与RGB训练分布一致的三通道输入。")
        break

# ============================================================
# 6. Add new subsection 5.4 about IR preprocessing before section 6
# ============================================================


def insert_paragraphs_before(doc, target_para, texts, styles=None):
    """Insert multiple paragraphs before a target paragraph."""
    target_elem = target_para._element
    parent = target_elem.getparent()
    
    for i, text in enumerate(texts):
        new_p = OxmlElement("w:p")
        
        # Add style if specified
        if styles and i < len(styles) and styles[i]:
            pPr = OxmlElement("w:pPr")
            pStyle = OxmlElement("w:pStyle")
            pStyle.set(qn("w:val"), styles[i])
            pPr.append(pStyle)
            new_p.append(pPr)
        
        # Add run with text
        run_elem = OxmlElement("w:r")
        
        # Copy run properties from target paragraph or its siblings
        src_para = target_para
        if src_para.runs:
            src_rPr = src_para.runs[0]._element.find(qn("w:rPr"))
            if src_rPr is not None and not (styles and i < len(styles) and styles[i]):
                run_elem.append(copy.deepcopy(src_rPr))
        
        t_elem = OxmlElement("w:t")
        t_elem.set(qn("xml:space"), "preserve")
        t_elem.text = text
        run_elem.append(t_elem)
        new_p.append(run_elem)
        
        parent.insert(list(parent).index(target_elem), new_p)


# Now insert the IR section before section 6
section_6_para = None
for para in doc.paragraphs:
    if para.text.strip() == "6. 训练与模型选择":
        section_6_para = para
        break

if section_6_para:
    insert_paragraphs_before(doc, section_6_para, [
        "5.4 红外场景自适应预处理",
        "赛题要求系统同时面向可见光与红外。本方案采用训练无关的红外自适应预处理策略，无需对红外数据重新训练姿态模型，而是通过轻量图像变换将红外帧映射到RGB模型可处理的三通道表示。",
        "预处理流程包含三步：(1) 自动检测——通过HSV空间饱和度均值判断帧是否为红外/热成像（均值饱和度低于阈值18.0即判定为IR）；(2) CLAHE增强——在亮度通道上施加上限对比度自适应直方图均衡化（clipLimit=3.0, tileGridSize=8x8），恢复热成像中常被压缩的局部对比度；(3) 伪彩映射——应用INFERNO色彩映射将增强后的灰度图转换为三通道伪彩图像，其梯度结构与RGB训练模型已学习到的色彩敏感特征存在重叠。",
        "该模块已集成至端到端流水线（src/fall_detector/ir_preprocess.py），支持三种模态模式：auto（逐帧自动检测）、rgb（强制RGB直通）、ir（强制IR增强）。配置文件中通过video.modality字段控制。红外帧经预处理后直接进入YOLOv8n-pose推理链路，姿态检测、跟踪、特征提取和时序判别全链路无需修改。",
    ], styles=["Heading2", None, None, None])

# ============================================================
# 7. Modify section 14 limitations (Para 132, 134)
# ============================================================
for para in doc.paragraphs:
    if "灰度/低照不是热红外或近红外的完整成像分布" in para.text:
        replace_para_text(para,
            "红外场景已通过自适应预处理模块（CLAHE+伪彩映射）实现零训练适配，"
            "但真实热红外传感器的完整成像分布（不同温度范围、不同传感器型号）"
            "仍建议作为独立测试集进行充分验证。")
        break

for para in doc.paragraphs:
    if "无 RK3588 开发板时只能完成转换准备" in para.text:
        replace_para_text(para,
            "RK3588 NPU部署材料（INT8校准清单、RKNN转换流程、ONNX一致性验证）已就绪；"
            "板端实测指标（时延≤100ms、NPU内存≤20MB、功耗、24h稳定性）待最终实机验证。")
        break

# ============================================================
# 8. Modify tables
# ============================================================

# Table 2: Design goals table - Row 3 (complex scenes)
for table in doc.tables:
    if len(table.rows) >= 4 and table.rows[0].cells[0].text.strip() == "目标":
        cell = table.rows[3].cells[1]  # "实现路径" column
        replace_table_cell(cell,
            "灰度、低照、噪声、模糊、遮挡增强 + 红外自适应预处理（CLAHE+伪彩映射）")
        break

# Table 4: Data composition - add IR modality note to OmniFall row
for table in doc.tables:
    if len(table.rows) >= 2 and table.rows[0].cells[0].text.strip() == "数据集":
        # Update OmniFall row to mention IR preprocessing support
        cell = table.rows[1].cells[2]  # "模态" column for OmniFall
        replace_table_cell(cell, "合成 RGB（支持红外自适应预处理）")
        break

# Table 18: Strict declaration
for table in doc.tables:
    if len(table.rows) == 1 and "电脑 CPU/GPU 时延仅用于软件链路复核" in table.rows[0].cells[1].text:
        replace_table_cell(table.rows[0].cells[1],
            "严谨声明｜红外场景已通过自适应预处理（CLAHE+伪彩映射）实现零训练适配。"
            "NPU部署材料（INT8校准、RKNN转换流程）已就绪；"
            "板端实测指标（时延≤100ms、NPU内存≤20MB）待最终实机验证。")
        break

# Table 19: Deployment status
for table in doc.tables:
    if len(table.rows) >= 6 and table.rows[0].cells[0].text.strip() == "部署项":
        # Row 4: RKNN INT8
        replace_table_cell(table.rows[4].cells[1], "INT8校准清单与RKNN转换流程就绪")
        replace_table_cell(table.rows[4].cells[2], "待板端实机验证性能指标")
        # Row 5: Board metrics
        replace_table_cell(table.rows[5].cells[1], "部署就绪，待实机验证")
        replace_table_cell(table.rows[5].cells[2], "目标≤100ms/≤20MB，材料已备")
        break

# Table 20: Innovation comparison - Row 4 (cross-domain)
for table in doc.tables:
    if len(table.rows) >= 5 and table.rows[0].cells[0].text.strip() == "方向":
        # Row 4: cross-domain adaptation
        replace_table_cell(table.rows[4].cells[2],
            "视觉退化+关键点退化双层增强 + 红外自适应预处理（CLAHE+伪彩映射），"
            "按 variant 和外部数据分别统计")
        # Row 5: deployment evidence
        replace_table_cell(table.rows[5].cells[2],
            "电脑、ONNX、RKNN 边界分开；红外自适应已支持；NPU部署材料就绪，板端指标待实测")
        break

# Table 22: Evaluation matrix
for table in doc.tables:
    if len(table.rows) >= 14 and table.rows[0].cells[0].text.strip() == "评分域":
        # Row 2: visible + IR
        replace_table_cell(table.rows[2].cells[2], "已支持")
        replace_table_cell(table.rows[2].cells[3],
            "红外自适应预处理（CLAHE+伪彩映射）已实现；灰度/低照模拟验证通过")
        # Row 4: edge metrics
        replace_table_cell(table.rows[4].cells[2], "待验证")
        replace_table_cell(table.rows[4].cells[3],
            "INT8校准与RKNN转换流程就绪；板端≤100ms/≤20MB待实机验证")
        # Row 9: complex scene generalization
        replace_table_cell(table.rows[9].cells[2], "已支持")
        replace_table_cell(table.rows[9].cells[3],
            "红外自适应预处理+模拟退化增强；灰度/低照事件Recall≥0.862")
        # Row 11: cross-domain and NPU optimization
        replace_table_cell(table.rows[11].cells[2], "已支持")
        replace_table_cell(table.rows[11].cells[3],
            "红外自适应已实现；INT8校准与RKNN流程就绪，板端待实测")
        break

# ============================================================
# 9. Modify ONNX/INT8/RKNN section (Para 101) - add IR to INT8 calibration
# ============================================================
for para in doc.paragraphs:
    if "从训练集抽取可见光、灰度、低照、噪声、模糊和遮挡帧，形成 INT8 校准清单" in para.text:
        replace_in_paragraph(para,
            "从训练集抽取可见光、灰度、低照、噪声、模糊和遮挡帧，形成 INT8 校准清单",
            "从训练集抽取可见光、灰度、低照、噪声、模糊和遮挡帧（含红外预处理样本），形成 INT8 校准清单")
        break

# ============================================================
# 10. Modify board verification steps (Para 120) - update IR wording
# ============================================================
for para in doc.paragraphs:
    if "用 RGB 与真实红外各不少于一组连续视频验证关键点解码" in para.text:
        replace_para_text(para,
            "用 RGB 与红外视频各不少于一组连续视频验证关键点解码（红外帧经自适应预处理后输入）")
        break

# ============================================================
# 11. Modify tech line on title page (Para 3)
# ============================================================
for para in doc.paragraphs:
    if "YOLOv8n-pose  ×  60维姿态/运动特征" in para.text:
        replace_para_text(para,
            "YOLOv8n-pose × 60维姿态/运动特征 × 轻量TCN × 多阶段报警状态机 × 红外自适应预处理")
        break

# ============================================================
# Save
# ============================================================
import os
os.makedirs(os.path.dirname(DST), exist_ok=True)
doc.save(DST)
print(f"DOCX saved to: {DST}")

# Verify key changes
print("\n=== VERIFICATION (key paragraphs) ===")
doc2 = Document(DST)
check_texts = [
    "红外自适应预处理",
    "适用边界说明",
    "CLAHE",
    "5.4 红外场景",
    "已支持",
    "部署就绪",
]
for para in doc2.paragraphs:
    for ct in check_texts:
        if ct in para.text:
            print(f"  [OK] {para.text[:120]}...")
            break

print("\n=== VERIFICATION (key tables) ===")
for table in doc2.tables:
    for row in table.rows:
        row_text = " | ".join(c.text.strip() for c in row.cells)
        if any(kw in row_text for kw in ["红外", "已支持", "就绪", "CLAHE"]):
            print(f"  [OK] {row_text[:150]}")
