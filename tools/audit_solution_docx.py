from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from docx import Document


REQUIRED_HEADINGS = (
    "1. 赛题理解与硬性约束",
    "2. 总体架构与端到端流程",
    "3. 数据治理与六类标注",
    "4. 模型设计与轻量化",
    "5. 针对三大痛点的专属优化",
    "6. 训练与模型选择",
    "7. 阈值校准与报警状态机",
    "8. 实验结果与证据",
    "9. ONNX、INT8 与 RKNN 部署路径",
    "10. 创新性与业界优化点",
    "11. 评分项证据矩阵（30 + 35 + 20 + 15）",
    "12. 落地实用性",
    "13. 可复现步骤与交付物",
    "14. 局限与后续工作",
)

REQUIRED_TEXT = (
    "OmniFall OF-Syn",
    "Kaggle Fall Video Dataset",
    "YOLOv8n-pose",
    "轻量 TCN",
    "真实红外",
    "NPU",
    "队伍名称：",
    "参赛成员：",
    "指导教师：",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Perform a non-rendering structural audit of the solution DOCX."
    )
    parser.add_argument("docx")
    parser.add_argument(
        "--output",
        default="outputs/formal/doc_structure_audit.json",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    path = Path(args.docx)
    with zipfile.ZipFile(path) as archive:
        corrupt_member = archive.testzip()
        members = archive.namelist()
        media = [name for name in members if name.startswith("word/media/")]

    document = Document(path)
    text_parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                text_parts.extend(paragraph.text for paragraph in cell.paragraphs)
    text = "\n".join(text_parts)
    headings = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.style.name.startswith("Heading")
    ]
    missing_headings = [
        heading for heading in REQUIRED_HEADINGS if heading not in headings
    ]
    missing_text = [value for value in REQUIRED_TEXT if value not in text]
    report = {
        "docx": str(path.resolve()),
        "bytes": path.stat().st_size,
        "zip_integrity": corrupt_member is None,
        "corrupt_member": corrupt_member,
        "paragraphs": len(document.paragraphs),
        "tables": len(document.tables),
        "inline_shapes": len(document.inline_shapes),
        "embedded_media": len(media),
        "heading_1": sum(
            paragraph.style.name == "Heading 1"
            for paragraph in document.paragraphs
        ),
        "heading_2": sum(
            paragraph.style.name == "Heading 2"
            for paragraph in document.paragraphs
        ),
        "missing_required_headings": missing_headings,
        "missing_required_text": missing_text,
        "has_editable_team_placeholders": all(
            marker in text
            for marker in ("队伍名称：", "参赛成员：", "指导教师：")
        ),
    }
    report["passed"] = (
        report["zip_integrity"]
        and not missing_headings
        and not missing_text
        and report["inline_shapes"] == report["embedded_media"] == 8
        and report["tables"] >= 20
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise RuntimeError("DOCX structural audit failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
