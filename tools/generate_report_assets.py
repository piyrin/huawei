from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPL_CACHE = PROJECT_ROOT / "outputs" / ".matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


BLUE = "#123A63"
TEAL = "#159A9C"
ORANGE = "#F28E2B"
RED = "#D9534F"
GREEN = "#2E8B57"
GRAY = "#667085"
LIGHT = "#F4F6F9"
CHINESE_FONT = Path("C:/Windows/Fonts/msyh.ttc")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate truthful report figures from experiment JSON."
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
        "--output-dir",
        default="docs/figures/formal",
    )
    return parser


def _font() -> Any:
    if CHINESE_FONT.is_file():
        from matplotlib.font_manager import FontProperties

        return FontProperties(fname=str(CHINESE_FONT))
    return None


def _text(ax, x: float, y: float, value: str, **kwargs: Any) -> None:
    kwargs.setdefault("fontproperties", _font())
    ax.text(x, y, value, **kwargs)


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    *,
    color: str = BLUE,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.6,
        edgecolor=color,
        facecolor="white",
    )
    ax.add_patch(patch)
    _text(
        ax,
        x + w / 2,
        y + h * 0.62,
        title,
        ha="center",
        va="center",
        color=color,
        fontsize=12,
        fontweight="bold",
    )
    _text(
        ax,
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        color=GRAY,
        fontsize=8.5,
    )


def _arrow(ax, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color=TEAL,
        )
    )


def architecture(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.2, 4.2))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    stages = [
        ("视频输入", "1080P RGB / 红外", BLUE),
        ("姿态提取", "YOLOv8n-pose\n冻结参数", TEAL),
        ("主人体跟踪", "IoU + 缺失补齐", BLUE),
        ("时序特征", "60维 × 32帧", TEAL),
        ("轻量 TCN", "六类动作判别", BLUE),
        ("报警状态机", "确认 / 恢复 / 抑误报", ORANGE),
        ("本地输出", "报警 + 日志 + 视频", GREEN),
    ]
    width = 0.115
    gap = 0.025
    start = 0.025
    for index, (title, subtitle, color) in enumerate(stages):
        x = start + index * (width + gap)
        _box(ax, x, 0.34, width, 0.32, title, subtitle, color=color)
        if index:
            previous = start + (index - 1) * (width + gap)
            _arrow(ax, (previous + width, 0.50), (x, 0.50))
    _text(
        ax,
        0.5,
        0.84,
        "端到端纯视觉跌倒检测架构",
        ha="center",
        fontsize=18,
        color=BLUE,
        fontweight="bold",
    )
    _text(
        ax,
        0.5,
        0.13,
        "姿态模型仅做空间感知，TCN 与状态机共同解决动作混淆和单帧误报",
        ha="center",
        fontsize=10,
        color=GRAY,
    )
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training_flow(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    stages = [
        (0.04, 0.62, "官方数据", "OF-Syn 主训练\nKaggle 外部测试"),
        (0.27, 0.62, "数据治理", "人物/视频级划分\n16类映射6类"),
        (0.50, 0.62, "姿态缓存", "12 FPS\n覆盖率 ≥ 70%"),
        (0.73, 0.62, "窗口构建", "32帧窗口/8帧步长\n末帧标签"),
        (0.50, 0.17, "TCN 训练", "AdamW + 类别权重\n3种子 + 早停"),
        (0.73, 0.17, "联合校准", "跌倒阈值\n状态机参数"),
        (0.04, 0.17, "交付", "权重 / ONNX\n图表 / 文档"),
        (0.27, 0.17, "完整评测", "六类 + 事件级\n鲁棒性 + 消融"),
    ]
    for x, y, title, subtitle in stages:
        _box(ax, x, y, 0.18, 0.22, title, subtitle)
    for start, end in [
        ((0.22, 0.73), (0.27, 0.73)),
        ((0.45, 0.73), (0.50, 0.73)),
        ((0.68, 0.73), (0.73, 0.73)),
        ((0.82, 0.62), (0.65, 0.39)),
        ((0.68, 0.28), (0.73, 0.28)),
        ((0.50, 0.28), (0.45, 0.28)),
        ((0.27, 0.28), (0.22, 0.28)),
    ]:
        _arrow(ax, start, end)
    _text(
        ax,
        0.5,
        0.93,
        "可复现训练与验证流程",
        ha="center",
        fontsize=18,
        color=BLUE,
        fontweight="bold",
    )
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def state_machine(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    states = [
        (0.04, "正常", "低风险"),
        (0.24, "疑似跌倒", "概率越过初阈值"),
        (0.44, "跌倒中", "连续证据"),
        (0.64, "确认跌倒", "倒地持续"),
        (0.84, "恢复", "起身/风险下降"),
    ]
    for x, title, subtitle in states:
        color = RED if title == "确认跌倒" else BLUE
        _box(ax, x, 0.42, 0.13, 0.22, title, subtitle, color=color)
    for index in range(len(states) - 1):
        _arrow(
            ax,
            (states[index][0] + 0.13, 0.53),
            (states[index + 1][0], 0.53),
        )
    _arrow(ax, (0.90, 0.42), (0.11, 0.30))
    _text(
        ax,
        0.51,
        0.23,
        "恢复计数满足后回到正常；概率下降或姿态不符时可提前复位",
        ha="center",
        fontsize=9.5,
        color=GRAY,
    )
    _text(
        ax,
        0.5,
        0.84,
        "多阶段报警状态机",
        ha="center",
        fontsize=18,
        color=BLUE,
        fontweight="bold",
    )
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def confusion(metrics: dict[str, Any], output: Path) -> None:
    report = metrics["classification"]
    matrix = np.asarray(report["confusion_matrix"], dtype=float)
    labels = report["labels"]
    row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    normalized = matrix / row_sums
    fig, ax = plt.subplots(figsize=(7.4, 6.5))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if normalized[row, column] > 0.55 else BLUE
            ax.text(
                column,
                row,
                f"{int(matrix[row, column])}\n{normalized[row, column]:.0%}",
                ha="center",
                va="center",
                color=color,
                fontsize=8.5,
            )
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("预测类别", fontproperties=_font())
    ax.set_ylabel("真实类别", fontproperties=_font())
    ax.set_title(
        "六类动作混淆矩阵（按行归一化）",
        color=BLUE,
        fontsize=15,
        fontproperties=_font(),
        fontweight="bold",
    )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def training_curves(training: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for run in training.get("runs", []):
        rows = run.get("history", [])
        if not rows:
            continue
        epochs = [row["epoch"] for row in rows]
        label = f"seed={run['seed']}"
        axes[0].plot(
            epochs,
            [row["validation_loss"] for row in rows],
            label=label,
            linewidth=1.7,
        )
        axes[1].plot(
            epochs,
            [row["macro_f1"] for row in rows],
            label=label,
            linewidth=1.7,
        )
    axes[0].set_title("验证损失", fontproperties=_font())
    axes[1].set_title("验证集 Macro-F1", fontproperties=_font())
    for ax in axes:
        ax.set_xlabel("轮次", fontproperties=_font())
        ax.grid(alpha=0.22)
        ax.legend()
    axes[0].set_ylabel("Loss")
    axes[1].set_ylabel("Macro-F1")
    fig.suptitle(
        "三个固定随机种子的训练曲线",
        color=BLUE,
        fontsize=16,
        fontproperties=_font(),
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def ablation(metrics: dict[str, Any], output: Path) -> None:
    events = metrics["events"]
    if "ablation" in metrics:
        ablation_report = metrics["ablation"]
        names = [
            "规则模型",
            "TCN",
            "TCN + 状态机",
            "TCN + 增强 + 状态机",
        ]
        values = [
            float(ablation_report["rule"]["f1"]),
            float(ablation_report["tcn_without_augmentation_events"]["f1"]),
            float(
                ablation_report[
                    "tcn_state_machine_without_augmentation_events"
                ]["f1"]
            ),
            float(
                ablation_report[
                    "tcn_with_augmentation_state_machine_events"
                ]["f1"]
            ),
        ]
    else:
        names = ["规则模型", "TCN", "TCN + 状态机"]
        values = [
            float(events["rule"]["f1"]),
            float(events["tcn"]["f1"]),
            float(events["tcn_state_machine"]["f1"]),
        ]
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    bars = ax.bar(
        range(len(names)),
        values,
        color=[GRAY, TEAL, BLUE, ORANGE][: len(names)],
        width=0.62,
    )
    ax.set_xticks(range(len(names)), names, fontproperties=_font())
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("事件级 F1", fontproperties=_font())
    ax.set_title(
        "关键模块消融",
        color=BLUE,
        fontsize=16,
        fontproperties=_font(),
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.22)
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.3f}",
            ha="center",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def robustness(metrics: dict[str, Any], output: Path) -> None:
    variants = metrics.get("stratified", {}).get("variant", {})
    if not variants:
        return
    names = list(variants)
    values = [float(variants[name]["macro_f1"]) for name in names]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    colors = [BLUE if name == "original" else TEAL for name in names]
    bars = ax.bar(range(len(names)), values, color=colors, width=0.62)
    ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro-F1")
    ax.set_title(
        "复杂场景分层鲁棒性",
        color=BLUE,
        fontsize=16,
        fontproperties=_font(),
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.22)
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.3f}",
            ha="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def benchmark_chart(benchmark: dict[str, Any], output: Path) -> None:
    devices = {
        name: values
        for name, values in benchmark.get("devices", {}).items()
        if values.get("status") == "measured"
    }
    if not devices:
        return
    names = list(devices)
    p50 = [float(devices[name]["end_to_end"]["p50_ms"]) for name in names]
    p95 = [float(devices[name]["end_to_end"]["p95_ms"]) for name in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    width = 0.34
    ax.bar(x - width / 2, p50, width, label="P50", color=TEAL)
    ax.bar(x + width / 2, p95, width, label="P95", color=ORANGE)
    ax.set_xticks(x, names)
    ax.set_ylabel("端到端耗时（ms）", fontproperties=_font())
    ax.set_title(
        "1080P 视频输入的电脑侧实测",
        color=BLUE,
        fontsize=16,
        fontproperties=_font(),
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = build_parser().parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    architecture(output / "architecture.png")
    training_flow(output / "training_flow.png")
    state_machine(output / "state_machine.png")

    metrics = _read_json(Path(args.metrics))
    if metrics:
        confusion(metrics, output / "confusion_matrix.png")
        ablation(metrics, output / "ablation.png")
        robustness(metrics, output / "robustness.png")
    training = _read_json(Path(args.training))
    if training:
        training_curves(training, output / "training_curves.png")
    benchmark = _read_json(Path(args.benchmark))
    if benchmark:
        benchmark_chart(benchmark, output / "benchmark.png")
    produced = sorted(path.name for path in output.glob("*.png"))
    print(json.dumps({"output": str(output.resolve()), "files": produced}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
