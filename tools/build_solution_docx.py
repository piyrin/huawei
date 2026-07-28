from __future__ import annotations

import argparse
import json
from numbers import Integral
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLUE = "123A63"
DARK_BLUE = "0B2948"
TEAL = "159A9C"
ORANGE = "F28E2B"
RED = "C84545"
GREEN = "2E7D59"
GRAY = "667085"
LIGHT = "F4F6F9"
WHITE = "FFFFFF"
LABEL_CN = {
    "normal": "正常活动",
    "sit": "坐下/坐姿",
    "bend": "弯腰/蹲跪",
    "lie": "主动躺卧",
    "fall": "跌倒过程",
    "fallen": "跌倒后倒地",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the formal Chinese end-to-end solution document."
    )
    parser.add_argument(
        "--metrics",
        default="outputs/formal/metrics.json",
    )
    parser.add_argument(
        "--training",
        default="outputs/formal/training_summary.json",
    )
    parser.add_argument(
        "--benchmark",
        default="outputs/formal/pipeline_benchmark.json",
    )
    parser.add_argument(
        "--profile",
        default="outputs/formal/model_profile.json",
    )
    parser.add_argument(
        "--dataset-summary",
        default="outputs/formal/dataset_summary.json",
    )
    parser.add_argument(
        "--pose-cache-summary",
        default="outputs/formal/pose_cache_summary.json",
    )
    parser.add_argument(
        "--reproducibility",
        default="outputs/formal/reproducibility_report.json",
    )
    parser.add_argument(
        "--figures",
        default="docs/figures/formal",
    )
    parser.add_argument(
        "--output",
        default="docs/端侧实时跌倒检测_端到端算法解决方案.docx",
    )
    return parser


def _load(path: str | Path) -> dict[str, Any] | None:
    value = Path(path)
    if not value.is_file():
        return None
    return json.loads(value.read_text(encoding="utf-8"))


def _set_cell_fill(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = properties.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        properties.append(shading)
    shading.set(qn("w:fill"), fill)


def _set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    properties = cell._tc.get_or_add_tcPr()
    margins = properties.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        properties.append(margins)
    for tag, value in (
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ):
        node = margins.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def _set_cell_text(cell, value: str, *, bold: bool = False, color=GRAY) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(value)
    run.bold = bold
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor.from_string(color)
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def _set_table_geometry(
    table: Any,
    widths: list[float],
    *,
    header_row: bool = False,
    indent_twips: int = 120,
) -> None:
    twips = [max(1, round(width * 1440)) for width in widths]
    table_width = sum(twips)
    table.autofit = False

    properties = table._tbl.tblPr
    width_node = properties.first_child_found_in("w:tblW")
    if width_node is None:
        width_node = OxmlElement("w:tblW")
        properties.append(width_node)
    width_node.set(qn("w:w"), str(table_width))
    width_node.set(qn("w:type"), "dxa")
    indent_node = properties.first_child_found_in("w:tblInd")
    if indent_node is None:
        indent_node = OxmlElement("w:tblInd")
        properties.append(indent_node)
    indent_node.set(qn("w:w"), str(indent_twips))
    indent_node.set(qn("w:type"), "dxa")

    grid_columns = table._tbl.tblGrid.gridCol_lst
    for index, value in enumerate(twips):
        grid_columns[index].set(qn("w:w"), str(value))
    for row in table.rows:
        for index, value in enumerate(twips):
            cell = row.cells[index]
            cell.width = Inches(widths[index])
            cell_width = cell._tc.get_or_add_tcPr().first_child_found_in(
                "w:tcW"
            )
            if cell_width is None:
                cell_width = OxmlElement("w:tcW")
                cell._tc.get_or_add_tcPr().append(cell_width)
            cell_width.set(qn("w:w"), str(value))
            cell_width.set(qn("w:type"), "dxa")

    if header_row:
        row_properties = table.rows[0]._tr.get_or_add_trPr()
        marker = row_properties.find(qn("w:tblHeader"))
        if marker is None:
            marker = OxmlElement("w:tblHeader")
            row_properties.append(marker)
        marker.set(qn("w:val"), "true")


def _table(
    document: Document,
    headers: Iterable[str],
    rows: Iterable[Iterable[str]],
    *,
    widths: list[float] | None = None,
) -> Any:
    header_values = list(headers)
    data = [list(row) for row in rows]
    table = document.add_table(rows=1, cols=len(header_values))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    for index, value in enumerate(header_values):
        _set_cell_text(table.rows[0].cells[index], value, bold=True, color=WHITE)
        _set_cell_fill(table.rows[0].cells[index], BLUE)
    for row_index, row in enumerate(data):
        cells = table.add_row().cells
        for index, value in enumerate(row):
            _set_cell_text(cells[index], str(value), color=DARK_BLUE)
            if row_index % 2:
                _set_cell_fill(cells[index], LIGHT)
    if widths:
        _set_table_geometry(table, widths, header_row=True)
    for row in table.rows:
        for cell in row.cells:
            _set_cell_margins(cell)
    document.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def _set_run_font(run, size: float, *, bold=False, color=DARK_BLUE) -> None:
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def _configure_styles(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.different_first_page_header_footer = True

    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(DARK_BLUE)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.333

    heading_specs = {
        "Title": (29, BLUE, 0, 16),
        "Subtitle": (12, GRAY, 0, 8),
        "Heading 1": (16, BLUE, 18, 10),
        "Heading 2": (13, BLUE, 12, 6),
        "Heading 3": (12, DARK_BLUE, 8, 4),
    }
    for name, (size, color, before, after) in heading_specs.items():
        style = document.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = document.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(10.5)
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.194)
        style.paragraph_format.space_after = Pt(4)


def _field(paragraph, instruction: str) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    text = OxmlElement("w:instrText")
    text.set(qn("xml:space"), "preserve")
    text.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, text, separate, end])


def _header_footer(document: Document) -> None:
    for section in document.sections:
        header = section.header
        paragraph = header.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = paragraph.add_run("华为专项赛道｜端侧实时跌倒检测")
        _set_run_font(run, 8.5, color=GRAY)
        footer = section.footer
        paragraph = footer.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run("纯视觉端到端算法解决方案  ·  ")
        _set_run_font(run, 8, color=GRAY)
        _field(paragraph, "PAGE")


def _cover(document: Document, metrics: dict[str, Any] | None) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(22)
    run = paragraph.add_run("SOLUTION  /  2026")
    _set_run_font(run, 9, bold=True, color=TEAL)
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(54)
    paragraph.paragraph_format.space_after = Pt(12)
    run = paragraph.add_run("端侧实时跌倒检测")
    _set_run_font(run, 30, bold=True, color=BLUE)
    paragraph = document.add_paragraph()
    run = paragraph.add_run("端到端算法解决方案")
    _set_run_font(run, 22, bold=True, color=DARK_BLUE)
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(16)
    paragraph.paragraph_format.space_after = Pt(26)
    run = paragraph.add_run(
        "YOLOv8n-pose  ×  60维姿态/运动特征  ×  轻量TCN  ×  多阶段报警状态机"
    )
    _set_run_font(run, 11, color=GRAY)

    table = document.add_table(rows=1, cols=2)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    _set_table_geometry(
        table,
        [2.05, 4.1],
        header_row=True,
        indent_twips=180,
    )
    left, right = table.rows[0].cells
    _set_cell_fill(left, BLUE)
    _set_cell_fill(right, LIGHT)
    left.width = Inches(2.05)
    right.width = Inches(4.1)
    left.text = ""
    p = left.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for value, size in (
        ("纯视觉", 16),
        ("本地实时", 16),
        ("可复现", 16),
    ):
        run = p.add_run(value + "\n")
        _set_run_font(run, size, bold=True, color=WHITE)
    right.text = ""
    p = right.paragraphs[0]
    status = "正式实验结果已载入" if metrics else "正式实验结果待补充"
    lines = [
        "赛道：校企协同数字技术大赛·华为专项赛道",
        "队伍名称：________________________",
        "参赛成员：________________________",
        "指导教师：________________________",
        f"文档状态：{status}",
        f"生成日期：{date.today().isoformat()}",
    ]
    for line in lines:
        run = p.add_run(line + "\n")
        _set_run_font(run, 9.5, color=DARK_BLUE)
    for cell in (left, right):
        _set_cell_margins(cell, top=180, bottom=180, start=180, end=180)

    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(44)
    run = paragraph.add_run(
        "适用边界说明｜真实红外与 RK3588 NPU 指标未在无开发板条件下作虚假推断；"
        "电脑端实测与模拟灰度/低照验证均单独标识。"
    )
    _set_run_font(run, 9, color=GRAY)
    document.add_page_break()


def _title(document: Document, value: str) -> None:
    document.add_heading(value, level=1)


def _subtitle(document: Document, value: str) -> None:
    document.add_heading(value, level=2)


def _body(document: Document, value: str) -> None:
    document.add_paragraph(value)


def _bullets(document: Document, values: Iterable[str]) -> None:
    for value in values:
        document.add_paragraph(value, style="List Bullet")


def _numbered(document: Document, values: Iterable[str]) -> None:
    for value in values:
        document.add_paragraph(value, style="List Number")


def _callout(document: Document, title: str, value: str, color=TEAL) -> None:
    table = document.add_table(rows=1, cols=2)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_geometry(
        table,
        [0.12, 6.15],
        header_row=True,
        indent_twips=160,
    )
    _set_cell_fill(table.cell(0, 0), color)
    _set_cell_fill(table.cell(0, 1), LIGHT)
    _set_cell_text(table.cell(0, 1), f"{title}\n{value}", bold=False, color=DARK_BLUE)
    _set_cell_margins(table.cell(0, 1), top=120, bottom=120, start=160, end=160)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def _figure(
    document: Document,
    path: Path,
    caption: str,
    *,
    width: float = 6.3,
) -> None:
    if not path.is_file():
        return
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    picture = paragraph.add_run().add_picture(str(path), width=Inches(width))
    picture._inline.docPr.set("title", caption)
    picture._inline.docPr.set("descr", caption)
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(9)
    run = paragraph.add_run(caption)
    _set_run_font(run, 8.5, color=GRAY)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, Integral):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _percent(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.1f}%"


def _result_status(metrics: dict[str, Any] | None) -> str:
    return "已验证" if metrics else "未验证"


def _add_results(
    document: Document,
    metrics: dict[str, Any] | None,
    training: dict[str, Any] | None,
    benchmark: dict[str, Any] | None,
    profile: dict[str, Any] | None,
    figures: Path,
) -> None:
    _title(document, "8. 实验结果与证据")
    if not metrics:
        _callout(
            document,
            "结果边界",
            "当前文件未载入正式 metrics.json，因此本节不展示冒烟数据，"
            "也不把示例结果写成竞赛效果。完成正式训练后重新运行文档生成命令即可自动填表。",
            RED,
        )
        return

    classification = metrics["classification"]
    fall = classification["per_class"].get("fall", {})
    events = metrics["events"]["tcn_state_machine"]
    _callout(
        document,
        "核心结果",
        (
            f"正式 {metrics.get('evaluated_split', 'test')} 集共 "
            f"{classification['samples']} 个窗口；Macro-F1="
            f"{float(classification['macro_f1']):.3f}，跌倒类 Recall="
            f"{float(fall.get('recall', 0)):.3f}，状态机事件级 F1="
            f"{float(events['f1']):.3f}。"
        ),
        GREEN,
    )
    rows = []
    for label in classification["labels"]:
        values = classification["per_class"][label]
        rows.append(
            [
                LABEL_CN.get(label, label),
                _percent(values["precision"]),
                _percent(values["recall"]),
                _percent(values["f1"]),
                str(values["support"]),
            ]
        )
    _subtitle(document, "8.1 六类动作分类")
    _table(
        document,
        ["类别", "Precision", "Recall", "F1", "样本数"],
        rows,
        widths=[1.7, 1.15, 1.15, 1.15, 0.8],
    )
    _body(
        document,
        f"总体 Accuracy={float(classification['accuracy']):.3f}，"
        f"Macro-F1={float(classification['macro_f1']):.3f}。模型选择使用验证集约束，"
        "本表只报告独立测试集（若测试集不可用，评测程序会明确回退并记录 evaluated_split）。",
    )
    _figure(
        document,
        figures / "confusion_matrix.png",
        "图 8-1　六类动作混淆矩阵（真实运行结果）",
        width=5.6,
    )

    _subtitle(document, "8.2 事件级报警效果")
    event_rows = []
    for key, name in (
        ("rule", "规则模型"),
        ("tcn", "TCN"),
        ("tcn_state_machine", "TCN + 状态机"),
    ):
        values = metrics["events"][key]
        event_rows.append(
            [
                name,
                _percent(values["precision"]),
                _percent(values["recall"]),
                _percent(values["f1"]),
                str(values["false_positive"]),
                _fmt(values["false_alarms_per_hour"], 2),
                _fmt(values["p95_alarm_delay_s"], 2),
            ]
        )
    _table(
        document,
        ["方法", "P", "R", "F1", "FP", "误报/小时", "P95延迟(s)"],
        event_rows,
        widths=[1.4, 0.6, 0.6, 0.6, 0.55, 1.0, 1.0],
    )
    _figure(
        document,
        figures / "ablation.png",
        "图 8-2　规则、TCN 与状态机消融（真实运行结果）",
        width=6.1,
    )

    _subtitle(document, "8.3 训练稳定性与鲁棒性")
    if training:
        _body(
            document,
            f"训练设备：{training.get('device', 'unknown')}；PyTorch："
            f"{training.get('torch_version', 'unknown')}；选中随机种子："
            f"{training.get('selected_seed', 'unknown')}。三个固定随机种子的完整曲线和"
            "最佳轮次均保存于训练摘要 JSON。",
        )
    dataset_rows = []
    for name, values in metrics.get("stratified", {}).get("dataset", {}).items():
        dataset_rows.append(
            [
                name,
                str(values["samples"]),
                _percent(values["accuracy"]),
                _percent(values["macro_f1"]),
                _percent(
                    values.get("per_class", {}).get("fall", {}).get("recall")
                ),
            ]
        )
    if dataset_rows:
        _table(
            document,
            ["数据域", "窗口数", "Accuracy", "Macro-F1", "跌倒Recall"],
            dataset_rows,
            widths=[2.25, 0.75, 1.0, 1.0, 1.1],
        )
    variant_rows = []
    for name, values in metrics.get("stratified", {}).get("variant", {}).items():
        variant_rows.append(
            [
                name,
                str(values["samples"]),
                _percent(values["macro_f1"]),
                _percent(
                    values.get("per_class", {}).get("fall", {}).get("recall")
                ),
            ]
        )
    if variant_rows:
        _table(
            document,
            ["图像条件", "窗口数", "Macro-F1", "跌倒Recall"],
            variant_rows,
            widths=[2.4, 1.0, 1.35, 1.35],
        )
    event_domain_rows = []
    for name, values in (
        metrics.get("event_stratified", {}).get("dataset", {}).items()
    ):
        state = values.get("tcn_state_machine", {})
        event_domain_rows.append(
            [
                name,
                _percent(state.get("precision")),
                _percent(state.get("recall")),
                _percent(state.get("f1")),
                _fmt(state.get("false_alarms_per_hour"), 2),
                _fmt(state.get("p95_alarm_delay_s"), 2),
            ]
        )
    if event_domain_rows:
        _table(
            document,
            ["事件数据域", "P", "R", "F1", "误报/小时", "P95延迟(s)"],
            event_domain_rows,
            widths=[2.1, 0.7, 0.7, 0.7, 1.0, 1.0],
        )
    event_variant_rows = []
    for name, values in (
        metrics.get("event_stratified", {}).get("variant", {}).items()
    ):
        state = values.get("tcn_state_machine", {})
        event_variant_rows.append(
            [
                name,
                _percent(state.get("recall")),
                _percent(state.get("f1")),
                _fmt(state.get("false_alarms_per_hour"), 2),
                _fmt(state.get("mean_alarm_delay_s"), 2),
                _fmt(state.get("p95_alarm_delay_s"), 2),
            ]
        )
    if event_variant_rows:
        _table(
            document,
            ["事件图像条件", "R", "F1", "误报/小时", "平均延迟", "P95延迟"],
            event_variant_rows,
            widths=[1.55, 0.7, 0.7, 1.0, 1.0, 1.0],
        )
        _body(
            document,
            "误报次数/小时由大量 1–7 秒短视频折算，数值会被显著放大；实际部署仍需使用"
            "连续居家录像复核。Kaggle 为整段弱标签外测，其时间定位指标只作跨域压力测试。",
        )
    _figure(
        document,
        figures / "training_curves.png",
        "图 8-3　固定随机种子的验证曲线",
        width=6.25,
    )
    _figure(
        document,
        figures / "robustness.png",
        "图 8-4　原图、灰度、低照、噪声和遮挡分层结果",
        width=6.25,
    )

    _subtitle(document, "8.4 模型规模与电脑侧时延")
    profile_rows: list[list[str]] = []
    if profile:
        for key, name in (
            ("pose", "YOLOv8n-pose"),
            ("temporal", "轻量 TCN"),
            ("combined", "合计"),
        ):
            values = profile.get(key, {})
            profile_rows.append(
                [
                    name,
                    f"{int(values.get('parameters', 0)):,}",
                    f"{float(values.get('fp32_mib', 0)):.2f}",
                    f"{float(values.get('artifact_mib', 0)):.2f}",
                ]
            )
    if profile_rows:
        _table(
            document,
            ["模型", "参数量", "理论FP32(MiB)", "实际文件(MiB)"],
            profile_rows,
            widths=[2.1, 1.4, 1.5, 1.5],
        )
    if benchmark:
        rows = []
        for device, values in benchmark.get("devices", {}).items():
            if values.get("status") != "measured":
                rows.append([device, "不可用", "—", "—", values.get("reason", "")])
                continue
            end_to_end = values["end_to_end"]
            rows.append(
                [
                    device,
                    str(values["frames"]),
                    _fmt(end_to_end["p50_ms"], 2),
                    _fmt(end_to_end["p95_ms"], 2),
                    "电脑侧实测",
                ]
            )
        _table(
            document,
            ["设备", "帧数", "P50(ms)", "P95(ms)", "说明"],
            rows,
            widths=[1.3, 0.8, 1.1, 1.1, 2.0],
        )
        _body(
            document,
            "计时口径："
            + str(
                benchmark.get(
                    "timing_scope",
                    "已解码帧到报警状态输出；不含视频解码、显示和 I/O",
                )
            ),
        )
    _figure(
        document,
        figures / "benchmark.png",
        "图 8-5　1080P 视频输入的电脑侧端到端时延",
        width=5.9,
    )
    _callout(
        document,
        "严谨声明",
        "电脑 CPU/GPU 时延仅用于软件链路复核，不能替代 RK3588 NPU 实测。"
        "NPU 内存≤20MB、板端≤100ms 在无开发板条件下均标为待验证。",
        ORANGE,
    )


def main() -> int:
    args = build_parser().parse_args()
    metrics = _load(args.metrics)
    training = _load(args.training)
    benchmark = _load(args.benchmark)
    profile = _load(args.profile)
    dataset_summary = _load(args.dataset_summary)
    pose_cache_summary = _load(args.pose_cache_summary)
    reproducibility = _load(args.reproducibility)
    figures = Path(args.figures)

    document = Document()
    _configure_styles(document)
    _header_footer(document)
    _cover(document, metrics)

    _title(document, "执行摘要")
    _body(
        document,
        "本方案面向居家养老与本地看护，采用纯视觉输入，不依赖深度图、毫米波雷达或穿戴设备。"
        "系统先用冻结的 YOLOv8n-pose 提取人体框和 17 个关键点，再将空间姿态、身体形态与"
        "短时运动组合为 60 维特征，最后由轻量 TCN 完成六类动作判别，并通过多阶段状态机"
        "把窗口级预测转换为稳定的事件级报警。",
    )
    _body(
        document,
        "设计重点对应赛题三大痛点：用六类细粒度动作与时序证据降低跌倒、弯腰、坐下、躺卧"
        "之间的混淆；用冻结姿态网络和小型 TCN 控制端侧计算；用可见光退化增强、灰度/低照"
        "独立评测及跨数据集外测提升复杂场景泛化。所有实验表格均由运行产物自动生成；没有"
        "实机或真实红外证据的项目不会声明已经达标。",
    )
    _callout(
        document,
        "方案主张",
        "“结构化姿态表征 + 轻量时序判别 + 风险状态机”将模型容量集中在动作变化，"
        "保留端侧实时性，同时让报警逻辑可解释、可校准、可复现。",
    )
    _table(
        document,
        ["目标", "实现路径", "验收证据"],
        [
            ["纯视觉", "RGB/红外视频输入；无深度图与穿戴依赖", "代码配置与端到端演示"],
            ["动作区分", "normal/sit/bend/lie/fall/fallen 六类", "逐类指标与混淆矩阵"],
            ["复杂场景", "灰度、低照、噪声、模糊、遮挡增强", "按 variant 分层指标"],
            ["端侧约束", "YOLOv8n-pose + 17.9K TCN", "参数、文件大小、电脑实测"],
            ["报警实用性", "阈值联合校准 + 多阶段状态机", "事件级误报/小时与延迟"],
        ],
        widths=[1.2, 3.0, 2.1],
    )

    _title(document, "1. 赛题理解与硬性约束")
    _subtitle(document, "1.1 任务边界")
    _bullets(
        document,
        [
            "输入只能是普通可见光或红外视频；整个判别链不依赖深度图、雷达和穿戴传感器。",
            "不仅识别“是否跌倒”，还要区分弯腰、坐下、蹲跪、主动躺卧和跌倒后倒地。",
            "系统应面向本地实时报警，所有隐私敏感视频可留在端侧处理。",
            "参数量、权重大小、推理耗时和 NPU 内存必须用可核验产物说明。",
        ],
    )
    _subtitle(document, "1.2 验证口径")
    _body(
        document,
        "本方案把证据分为“已验证、部分验证、未验证”三档。灰度和低照增强只能说明对红外外观"
        "变化具备基础适配，不等价于真实红外验证；RTX 5060 或 CPU 的耗时不能等价于 NPU 板端"
        "耗时。此口径用于防止把目标值、理论值或冒烟结果误写为正式成绩。",
    )

    _title(document, "2. 总体架构与端到端流程")
    _figure(
        document,
        figures / "architecture.png",
        "图 2-1　纯视觉端到端处理链",
        width=6.35,
    )
    _numbered(
        document,
        [
            "读取 1080P 可见光或红外视频，按 12 FPS 送入识别链。",
            "YOLOv8n-pose 在 512 像素尺度提取人体框和关键点；主训练阶段保持冻结。",
            "IoU 跟踪维持人物身份，短时缺失最多插值 4 帧。",
            "每帧生成 60 维姿态/运动特征，按 32 帧窗口、8 帧步长形成时序输入。",
            "轻量 TCN 输出六类概率，验证集联合校准跌倒阈值。",
            "状态机累计连续证据，确认跌倒、抑制瞬时误报并管理恢复。",
            "本地输出报警事件、JSONL 日志和叠加可视化视频。",
        ],
    )
    _callout(
        document,
        "隐私与可用性",
        "实时链路不需要上传原始图像；断网时仍能识别和记录报警，适合居家看护。",
    )

    _title(document, "3. 数据治理与六类标注")
    _subtitle(document, "3.1 数据组成")
    _table(
        document,
        ["数据集", "角色", "模态", "使用原则"],
        [
            [
                "OmniFall OF-Syn",
                "主训练/验证/测试",
                "合成 RGB",
                "遵循官方视频级随机划分；保留时间段标注",
            ],
            [
                "Kaggle Fall Video Dataset",
                "外部测试",
                "真实 RGB",
                "不参与训练和阈值选择；仅有整段弱标签",
            ],
            [
                "本地试验视频",
                "端到端回归",
                "真实 RGB",
                "仅验证软件链路和可视化",
            ],
        ],
        widths=[1.8, 1.3, 1.0, 2.3],
    )
    if dataset_summary:
        _body(
            document,
            "实际序列数据摘要："
            + json.dumps(dataset_summary, ensure_ascii=False, separators=(",", ":")),
        )
    if pose_cache_summary:
        rejection = pose_cache_summary.get("rejections", {})
        coverage = pose_cache_summary.get("coverage", {})
        _table(
            document,
            ["质量审计项", "实测值", "解释"],
            [
                [
                    "通过片段缓存",
                    f"{int(pose_cache_summary.get('cache_files', 0)):,}",
                    f"覆盖 {int(pose_cache_summary.get('source_videos_accepted', 0)):,} 个源视频",
                ],
                [
                    "姿态覆盖率",
                    f"均值 {_fmt(coverage.get('mean'), 3)}；P05 {_fmt(coverage.get('p05'), 3)}",
                    "仅统计达到 70% 门槛的片段",
                ],
                [
                    "被拒视频-变体",
                    f"{int(rejection.get('unique_video_variants', 0)):,}",
                    "原因与数量来自逐片段 JSONL 审计日志",
                ],
            ],
            widths=[1.5, 2.2, 2.7],
        )
    _subtitle(document, "3.2 统一数据清单")
    _body(
        document,
        "清单字段固定为 dataset、video_path、subject_id、camera_id、modality、"
        "start_time、end_time、raw_label、label、split。校验程序拒绝同一原始视频跨集合；"
        "需要时还可开启人物级互斥校验。OF-Syn 官方元数据中的 subject_id 统一为 -1，"
        "因此本实验能够证明视频级无泄漏，但不能把该字段当作人物身份互斥证据。",
    )
    _subtitle(document, "3.3 OmniFall 16 类到六类映射")
    _table(
        document,
        ["目标类", "来源动作", "设计意图"],
        [
            ["normal", "走路、站立、起身、跳跃、非弯腰 other", "建立非风险活动基线"],
            ["sit", "坐下、坐姿", "分离快速重心下降但安全的动作"],
            ["bend", "跪、蹲、爬、路径可确认的捡物/弯腰", "覆盖高频误报源"],
            ["lie", "主动躺下、躺卧", "区分可控躺卧与失控跌倒"],
            ["fall", "跌倒过程", "报警核心动态阶段"],
            ["fallen", "跌倒后倒地", "提供持续倒地证据"],
        ],
        widths=[0.9, 3.0, 2.4],
    )
    _body(
        document,
        "窗口标签取窗口末帧所在动作段，满足实时系统在当前时刻作出判断的因果约束；不会把包含"
        "跌倒片段但末帧属于其他动作的窗口强行标成跌倒。姿态覆盖率低于 70% 的片段进入拒绝"
        "日志，避免大量零特征污染训练。Kaggle 数据只有 Fall/No_Fall 目录级标签而无动作起止"
        "时间，因此其窗口指标属于整段弱标签外测，不能与 OmniFall 的时间段精标指标等价比较。",
    )

    _title(document, "4. 模型设计与轻量化")
    _subtitle(document, "4.1 冻结姿态骨干")
    _body(
        document,
        "YOLOv8n-pose 提供成熟的人体检测和 17 点姿态先验。冻结骨干有三点收益：减少训练数据"
        "规模要求；避免竞赛数据过拟合破坏通用姿态能力；把迭代成本集中在极小的时序模型和"
        "报警逻辑。部署时姿态模型可以独立量化，TCN 亦可单独导出 ONNX。",
    )
    _subtitle(document, "4.2 60 维姿态/运动特征")
    _table(
        document,
        ["特征组", "维度/内容", "作用"],
        [
            ["归一化关键点", "17×(x,y,confidence)=51", "弱化距离、分辨率与画面尺寸影响"],
            ["身体形态", "宽高比、躯干角度、中心高度", "识别横卧、弯腰和低位姿态"],
            ["短时运动", "下降速度、高度变化率、角速度", "区分跌倒和静态躺卧"],
            ["质量/状态", "可见率、is_lying、low_position", "处理遮挡并为状态机提供证据"],
        ],
        widths=[1.25, 2.55, 2.5],
    )
    _subtitle(document, "4.3 轻量 TCN")
    _body(
        document,
        "TCN 输入形状为 32×60，使用一维时序卷积和残差式局部感受野学习下降、旋转、触地及"
        "倒地持续模式。模型仅数万参数，相比直接视频 Transformer 或 3D CNN 更适合端侧，"
        "也能复用离线姿态缓存快速进行三随机种子训练和消融。",
    )

    _title(document, "5. 针对三大痛点的专属优化")
    _subtitle(document, "5.1 动作混淆")
    _bullets(
        document,
        [
            "六类标签显式建模 sit、bend、lie、fall、fallen，不把所有非跌倒动作压成一个负类。",
            "32 帧时序窗口同时看到姿态变化速度和最终形态，弥补单帧宽高比规则的不足。",
            "状态机要求概率、连续帧和倒地持续共同满足，降低弯腰或快速坐下的一过性误报。",
        ],
    )
    _subtitle(document, "5.2 端侧算力不足")
    _bullets(
        document,
        [
            "选择 nano 级姿态网络，推理输入缩放到 512 像素，但保留 1080P 视频接入。",
            "只训练 TCN；姿态网络和 TCN 可分别导出、量化和部署。",
            "姿态结果可以缓存，训练和评测不重复执行最耗时的空间模型。",
        ],
    )
    _subtitle(document, "5.3 复杂场景泛化")
    _bullets(
        document,
        [
            "图像增强覆盖灰度、Gamma 低照、对比度、噪声、运动模糊和局部遮挡。",
            "关键点增强覆盖坐标抖动、关节丢失和时间采样扰动，模拟姿态检测不稳定。",
            "验证/测试变体单独统计，不参与模型选择；Kaggle 真实视频作为跨域外部测试。",
        ],
    )

    _title(document, "6. 训练与模型选择")
    _figure(
        document,
        figures / "training_flow.png",
        "图 6-1　可复现训练流程",
        width=6.3,
    )
    _table(
        document,
        ["项目", "设置"],
        [
            ["采样/窗口", "12 FPS；32 帧；步长 8"],
            ["优化器", "AdamW，初始学习率 1e-3，权重衰减 1e-4"],
            ["损失", "类别加权交叉熵"],
            ["训练轮次", "最多 80 轮；patience=10 早停"],
            ["随机种子", "42、52、62"],
            ["模型选择", "先满足跌倒 Recall≥0.90，再按 Macro-F1、跌倒 F1、验证损失排序"],
            ["归一化", "仅用训练集计算 60 维均值和标准差，写入检查点"],
        ],
        widths=[1.5, 4.8],
    )
    _body(
        document,
        "检查点同时保存标签顺序、模型配置、数据样本/来源数量、类别权重、最佳轮次、验证指标"
        "和选择分数。评测阶段只读取检查点中的归一化参数，避免测试信息泄漏。",
    )

    _title(document, "7. 阈值校准与报警状态机")
    _figure(
        document,
        figures / "state_machine.png",
        "图 7-1　多阶段报警状态机",
        width=6.2,
    )
    _body(
        document,
        "验证集先在 0.10–0.90 范围内校准窗口级跌倒阈值；随后联合搜索状态机确认阈值"
        "（0.10–0.85）、连续确认窗口数（1/2/3）和倒地持续时间（0/0.4/0.8秒）。每个确认"
        "窗口本身聚合 32 帧、约 2.67 秒姿态序列，因此“1 个确认窗口”并非单帧触发。联合选择"
        "优先满足事件级跌倒召回约束，再降低每小时误报并优化事件 F1 与延迟。状态机使用"
        " suspect、confirm、reset 三阈值及恢复计数管理事件生命周期，可合并相邻预测、"
        "过滤孤立高分窗口，并输出可解释的确认与恢复事件。",
    )

    _add_results(document, metrics, training, benchmark, profile, figures)

    _title(document, "9. ONNX、INT8 与 RKNN 部署路径")
    _numbered(
        document,
        [
            "导出固定 512 输入的 YOLOv8n-pose ONNX 与固定 32×60 输入的 TCN ONNX。",
            "使用相同样本检查 PyTorch 与 ONNX Runtime 输出最大绝对误差和分类一致性。",
            "从训练集抽取可见光、灰度、低照、噪声、模糊和遮挡帧，形成 INT8 校准清单。",
            "在匹配目标固件的 RKNN-Toolkit2 环境把姿态模型转换为 RK3588 RKNN。",
            "TCN 仅约 17.9K 参数，默认在板端 CPU/ONNX Runtime 执行，避免占用额外 NPU 图调度。",
            "在开发板测量端到端 P50/P95、NPU 内存峰值、温升和持续运行稳定性。",
        ],
    )
    _table(
        document,
        ["部署项", "当前状态", "边界"],
        [
            ["PyTorch 训练权重", "由正式训练生成", "包含归一化与标签映射"],
            ["TCN ONNX", "支持导出与一致性检查", "电脑端 ONNX Runtime"],
            ["姿态 ONNX", "支持 Ultralytics 固定尺寸导出", "需核验关键点输出布局"],
            ["RKNN INT8", "已准备命令和校准清单格式", "无板条件下不声明性能"],
            ["板端≤100ms / NPU≤20MB", "待验证", "必须使用目标开发板实测"],
        ],
        widths=[1.65, 2.1, 2.55],
    )

    _title(document, "10. 创新性与业界优化点")
    _table(
        document,
        ["方向", "常见公开方案", "本方案差异化"],
        [
            [
                "动作建模",
                "二分类或单帧框宽高比",
                "六类细粒度标签 + 32帧运动证据，显式覆盖高频混淆动作",
            ],
            [
                "模型结构",
                "端到端 3D CNN/视频 Transformer",
                "冻结 nano 姿态模型 + 17.9K 级 TCN，特征可缓存且易量化",
            ],
            [
                "报警逻辑",
                "概率阈值直接报警",
                "多阶段风险状态机，联合倒地持续与恢复，报告事件级误报和延迟",
            ],
            [
                "跨域适配",
                "训练时混合增强后只报总体指标",
                "视觉退化 + 关键点退化双层增强，按 variant 和外部数据分别统计",
            ],
            [
                "部署证据",
                "理论 FLOPs 或电脑耗时替代板测",
                "电脑、ONNX、RKNN 边界分开，未测 NPU 指标明确标为待验证",
            ],
        ],
        widths=[1.0, 2.3, 3.0],
    )
    _callout(
        document,
        "先进性不是堆叠大模型",
        "本方案的创新聚焦于“信息分层”：空间姿态由成熟骨干处理，动态判别由小模型处理，"
        "告警可靠性由可审计状态机处理，从而在算力、泛化和可解释性之间取得可落地平衡。",
    )

    _title(document, "11. 评分项证据矩阵（30 + 35 + 20 + 15）")
    effect_status = _result_status(metrics)
    profile_status = "已验证" if profile else "未验证"
    benchmark_status = "已验证" if benchmark else "未验证"
    matrix = [
        ["基础性能30", "纯视觉、无深度/穿戴", "已验证", "输入与代码链路"],
        ["基础性能30", "可见光 + 红外", "部分验证", "灰度/低照模拟；缺真实红外"],
        ["基础性能30", "参数 <20M、权重 <80MB", profile_status, "model_profile.json"],
        ["基础性能30", "端侧≤100ms、NPU≤20MB", "未验证", "缺 RK3588 开发板"],
        ["基础性能30", "跌倒与日常动作区分", effect_status, "六类指标与混淆矩阵"],
        ["技术方案35", "端到端流程完整", "已验证", "代码、配置、使用说明"],
        ["技术方案35", "动作混淆专属优化", "已验证", "六类+TCN+状态机"],
        ["技术方案35", "轻量化与端侧路径", "已验证", "参数/ONNX/RKNN说明"],
        ["技术方案35", "复杂场景泛化", "部分验证", "模拟退化；缺真实红外"],
        ["创新性20", "架构与时序逻辑创新", "已实现", "结构化姿态+小TCN+状态机"],
        ["创新性20", "跨域与NPU优化", "部分实现", "增强已实现；板端待测"],
        ["落地文档15", "本地实时报警", benchmark_status, "演示、日志、电脑实测"],
        ["落地文档15", "复现材料完整", "已验证", "命令、配置、测试、产物清单"],
    ]
    _table(
        document,
        ["评分域", "检查项", "状态", "证据/边界"],
        matrix,
        widths=[1.1, 2.25, 0.9, 2.2],
    )
    _body(
        document,
        "本矩阵不预测专家得分。“已验证”表示存在当前运行证据；“部分验证”表示方案和模拟证据"
        "已具备但缺少目标域实测；“未验证”表示必须由后续硬件或数据补齐。",
    )

    _title(document, "12. 落地实用性")
    _bullets(
        document,
        [
            "本地实时：摄像头视频不上传，检测、报警、日志均可在边缘设备完成。",
            "面向居家：状态机适合卧室、客厅等连续看护；可接本地蜂鸣器、弹窗或局域网消息。",
            "隐私最小化：可只保存事件时间和短视频证据，日常画面按策略不落盘。",
            "故障可诊断：姿态覆盖率、跟踪结果、动作概率和状态切换均有日志。",
            "可维护：姿态、TCN、状态机彼此解耦，可单独升级或回退。",
        ],
    )
    _subtitle(document, "12.1 建议的开发板验收步骤")
    _numbered(
        document,
        [
            "使用最终固件和 RKNN Runtime 版本重新转换模型。",
            "用 RGB 与真实红外各不少于一组连续视频验证关键点解码。",
            "在 1080P 输入下测至少 500 帧，报告 P50/P95 而非单次最优值。",
            "记录 NPU、CPU 与总内存峰值，确认 NPU 内存口径与赛题一致。",
            "连续运行至少 2 小时，记录温升、掉帧、误报和恢复行为。",
        ],
    )

    _title(document, "13. 可复现步骤与交付物")
    _body(
        document,
        "完整命令见 docs/guides/model-usage.md。建议严格按“数据清单 → 姿态缓存 → 序列构建 →"
        "无增强基线 → 增强模型 → 评测 → ONNX → 电脑侧基准 → 图表与文档”的顺序执行。",
    )
    _table(
        document,
        ["产物", "路径", "用途"],
        [
            ["姿态权重", "models/pose/yolov8n-pose.pt", "空间姿态提取"],
            ["TCN 权重", "models/temporal/tcn.pt", "正式六类时序模型"],
            ["ONNX", "models/pose/*.onnx；models/temporal/tcn.onnx", "一致性与部署"],
            ["实验记录", "outputs/formal/*.json", "训练、指标、基准、规模"],
            ["使用说明", "docs/guides/model-usage.md", "环境与全流程命令"],
            ["方案文档", "docs/端侧实时跌倒检测_端到端算法解决方案.docx", "专家评审"],
        ],
        widths=[1.2, 3.3, 1.8],
    )
    _subtitle(document, "13.1 自动化验收")
    _body(
        document,
        "单元测试覆盖标签映射、时间段边界、视频/人物泄漏、窗口末端标签、增强稳定性、指标计算、"
        "TCN 前向与检查点重载。正式交付前还要检查 PyTorch/ONNX 分类一致、实时管线可加载训练"
        "权重、1080P 视频可输入，并核对所有图表均可追溯到正式 JSON。",
    )
    if reproducibility:
        comparisons = reproducibility.get("comparisons", [])
        _table(
            document,
            ["随机种子", "重复训练权重", "最大绝对差", "选择元数据"],
            [
                [
                    str(item.get("seed")),
                    "逐元素一致" if item.get("state_dict_exact") else "不一致",
                    f"{float(item.get('maximum_absolute_difference', 0.0)):.3e}",
                    "一致" if item.get("selection_metadata_equal") else "不一致",
                ]
                for item in comparisons
            ],
            widths=[1.0, 1.8, 1.7, 1.7],
        )

    _title(document, "14. 局限与后续工作")
    _bullets(
        document,
        [
            "OF-Syn 是合成数据，即使加入 Kaggle 外测也不能完全覆盖真实居家人群、衣着和家具遮挡。",
            "灰度/低照不是热红外或近红外的完整成像分布，真实红外必须作为完全独立测试集补充。",
            "主人体轨迹适用于单人看护；多人交互和严重交叉遮挡需要更强的身份关联策略。",
            "无 RK3588 开发板时只能完成转换准备，不能确认 NPU 内存与板端耗时硬指标。",
            "告警阈值需要结合真实部署场景的摄像头位置和误报成本再次校准。",
        ],
    )

    _title(document, "参考资料")
    _numbered(
        document,
        [
            "OmniFall Dataset. https://huggingface.co/datasets/simplexsigil2/omnifall",
            "Kaggle Fall Video Dataset. https://www.kaggle.com/datasets/payutch/fall-video-dataset",
            "Ultralytics YOLO Pose Documentation. https://docs.ultralytics.com/tasks/pose/",
            "Rockchip RKNN Model Zoo. https://github.com/airockchip/rknn_model_zoo",
            "Bai, Kolter, Koltun. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.",
        ],
    )

    _title(document, "附录 A｜复现命令速查")
    commands = (
        "python -m unittest discover -s tests -v\n"
        "python tools/prepare_omnifall.py --config of-syn --with-video "
        "--require-video --output data/manifests/omnifall_of_syn.csv\n"
        "python tools/extract_pose.py --manifest data/manifests/omnifall_of_syn.csv "
        "--config configs/competition.yaml --output-dir data/pose_cache/omnifall "
        "--augment-train-copies 1 --eval-variants grayscale,low_light,noise,occlusion --resume\n"
        "python tools/build_sequences.py --input-dir data/pose_cache/omnifall "
        "--output data/features/omnifall_sequences.npz --window-size 32 --stride 8\n"
        "python tools/train_tcn.py --dataset data/features/omnifall_sequences.npz "
        "--output models/temporal/tcn.pt --epochs 80 --seeds 42,52,62\n"
        "python tools/evaluate.py --dataset data/features/omnifall_sequences.npz "
        "--checkpoint models/temporal/tcn.pt --output outputs/formal/metrics.json\n"
        "python tools/export_tcn_onnx.py --checkpoint models/temporal/tcn.pt "
        "--output models/temporal/tcn.onnx --verify"
    )
    paragraph = document.add_paragraph()
    paragraph.style = document.styles["Normal"]
    paragraph.paragraph_format.left_indent = Inches(0.2)
    paragraph.paragraph_format.right_indent = Inches(0.2)
    paragraph.paragraph_format.space_after = Pt(0)
    for line in commands.splitlines():
        run = paragraph.add_run(line + "\n")
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string(DARK_BLUE)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    print(
        json.dumps(
            {
                "output": str(output.resolve()),
                "formal_metrics_loaded": bool(metrics),
                "benchmark_loaded": bool(benchmark),
                "profile_loaded": bool(profile),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
