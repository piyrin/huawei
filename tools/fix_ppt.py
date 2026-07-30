"""Fix remaining issues in the modified PPT."""
from pptx import Presentation
from pptx.util import Pt
from copy import deepcopy
from lxml import etree

DST = r"C:\Users\25338\Desktop\projects\huawei\huawei\docs\华为专项赛道_红外支持与NPU就绪版.pptx"

prs = Presentation(DST)


def replace_in_runs(shape, old_text, new_text):
    if not shape.has_text_frame:
        return False
    tf = shape.text_frame
    for para in tf.paragraphs:
        para_text = para.text
        if old_text not in para_text:
            continue
        if len(para.runs) == 1:
            run = para.runs[0]
            if old_text in run.text:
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


def add_paragraph_to_shape(shape, text):
    """Add a new paragraph to a shape's text frame, copying format from last paragraph."""
    if not shape.has_text_frame:
        return False
    tf = shape.text_frame
    # Get the last paragraph to copy its format
    last_para = tf.paragraphs[-1] if tf.paragraphs else None
    # Create a new paragraph element
    new_p = deepcopy(last_para._p) if last_para else None
    if new_p is not None:
        # Clear the runs in the copied paragraph
        for r_elem in new_p.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/main}r"):
            # Set the text of the first run, remove others
            t_elem = r_elem.find("{http://schemas.openxmlformats.org/drawingml/2006/main}t")
            if t_elem is not None:
                t_elem.text = text
                break
        else:
            # No runs found, set text on first run
            r_elems = new_p.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
            if r_elems:
                t_elem = r_elems[0].find("{http://schemas.openxmlformats.org/drawingml/2006/main}t")
                if t_elem is not None:
                    t_elem.text = text
        
        # Append the new paragraph to the text body
        txBody = shape._element.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}txBody")
        if txBody is not None:
            txBody.append(new_p)
        return True
    return False


# ============================================================
# SLIDE 8: Fix the "灰度低照不等同真实红外" line
# ============================================================
slide = prs.slides[8]
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text
    if "灰度低照不等同真实红外" in txt:
        replace_in_runs(
            shape,
            "正式OmniFall复杂变体｜事件级Recall / F1；灰度低照不等同真实红外",
            "正式OmniFall复杂变体｜事件级Recall / F1；红外经自适应预处理直接复用RGB管线",
        )

# ============================================================
# SLIDE 13: Add IR line to completed section
# ============================================================
slide = prs.slides[13]
for shape in slide.shapes:
    if not hasattr(shape, "text"):
        continue
    txt = shape.text
    if "204,017窗口" in txt and "二阶段搜索" in txt and "26项" in txt:
        # This is the completed content shape - add IR line
        # Check if IR is already there
        if "红外" not in txt:
            # Add a paragraph with the IR info
            add_paragraph_to_shape(shape, "红外自适应预处理（CLAHE+伪彩）")

# Save
prs.save(DST)
print("Fixes applied and saved.")

# Verify slides 8 and 13
print("\n=== SLIDE 8 ===")
for shape in prs.slides[8].shapes:
    if hasattr(shape, "text") and shape.text.strip():
        print(f"  {shape.text}")

print("\n=== SLIDE 13 ===")
for shape in prs.slides[13].shapes:
    if hasattr(shape, "text") and shape.text.strip():
        print(f"  {shape.text}")
