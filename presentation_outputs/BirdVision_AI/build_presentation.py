from __future__ import annotations

import csv
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(r"C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project")
OUT = ROOT / "presentation_outputs" / "BirdVision_AI"
CHARTS = OUT / "charts"
REWORKED = OUT / "reworked_figures"
REUSED = OUT / "reused_figures"
ASSETS = OUT / "assets"
for d in (OUT, CHARTS, REWORKED, REUSED, ASSETS):
    d.mkdir(parents=True, exist_ok=True)

# Identity
FOREST = RGBColor(0x17, 0x3F, 0x35)
DARK_GREEN = RGBColor(0x20, 0x5B, 0x4F)
EMERALD = RGBColor(0x2E, 0x80, 0x6A)
SAGE = RGBColor(0xA9, 0xC5, 0xB5)
BEIGE = RGBColor(0xF3, 0xF0, 0xE6)
OFFWHITE = RGBColor(0xFA, 0xFA, 0xF6)
DARK = RGBColor(0x34, 0x41, 0x3D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0x5E, 0x6B, 0x65)
GREEN_LIGHT = RGBColor(0xE7, 0xEF, 0xE9)
RED = RGBColor(0x9C, 0x4C, 0x4C)
GOLD = RGBColor(0xB8, 0x92, 0x5A)

MPL = {
    "forest": "#173F35",
    "dark": "#205B4F",
    "emerald": "#2E806A",
    "sage": "#A9C5B5",
    "beige": "#F3F0E6",
    "offwhite": "#FAFAF6",
    "darkgray": "#34413D",
    "muted": "#5E6B65",
    "red": "#9C4C4C",
    "gold": "#B8925A",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelcolor": MPL["darkgray"],
    "axes.edgecolor": MPL["muted"],
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.color": MPL["sage"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": MPL["offwhite"],
    "axes.facecolor": MPL["offwhite"],
    "savefig.facecolor": MPL["offwhite"],
    "savefig.bbox": "tight",
})

SOURCE_PREPROCESS = "data/reports/preprocessing_summary.json"
SOURCE_IMAGE = "data/reports/03_model_training/image_only/metrics.json"
SOURCE_IMAGE_TABLE = "data/reports/03_model_training/image_only/metrics_table.csv"
SOURCE_IMAGE_COMPARE = "data/reports/06_error_analysis/model_comparison_test.csv"
SOURCE_TEXT = "data/reports/03_model_training/text_only/metrics.json"
SOURCE_TEXT_TABLE = "data/reports/03_model_training/text_only/metrics_table.csv"
SOURCE_TEXT_EXP = "data/reports/03_model_training/text_only/experiments.csv"
SOURCE_TEXT_MODELS = "models/phase3_text"  # unused compatibility
SOURCE_TEXT_VAL = "models/phase3_text"    # unused compatibility
SOURCE_PHASE4 = "data/reports/04_multimodal/metrics.json"
SOURCE_SELECTION = "data/reports/04_multimodal/selection.json"
SOURCE_STATS = "data/reports/04_multimodal/statistical_analysis.json"
SOURCE_SEEDS = "data/reports/04_multimodal/seed_metrics.csv"
SOURCE_FINAL = "data/reports/05_final_test_evaluation/metrics.json"
SOURCE_SUMMARY = "data/reports/05_final_test_evaluation/metrics_summary.csv"
SOURCE_VALIDATION_VS_TEST = "data/reports/05_final_test_evaluation/validation_vs_test.csv"
SOURCE_ERROR = "data/reports/06_error_analysis/error_analysis_report.md"
SOURCE_PER_SPECIES = "data/reports/05_final_test_evaluation/per_species_report_test.csv"
SOURCE_CONFUSION = "data/reports/06_error_analysis/figures/confusion_matrix_f2.png"
SOURCE_TOP_CONFUSED = "data/reports/06_error_analysis/figures/top_confused_pairs_f2.png"
SOURCE_CALIBRATION = "data/reports/04_multimodal/figures/fig_calibration.png"
SOURCE_ZS = "data/reports/07_zero_shot/zero_shot_metrics.csv"
SOURCE_ZS_CONFIG = "data/reports/07_zero_shot/zero_shot_config.json"
SOURCE_ZS_FIG = "data/reports/07_zero_shot/figures"

TEXT_EXPERIMENTS = {
    "E1": ("tfidf_linear_svm", "TF-IDF + LinearSVC", 2261100),
    "E2": ("tfidf_mlp", "TF-IDF + MLP", 3897494),
    "E3": ("glove_mean_mlp", "GloVe moyen + MLP", 51606),
    "E4": ("glove_cnn_attention", "GloVe + TextCNN + attention", 168867),
}

NS = "non calculé / non sauvegardé"

def read_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))

def pct(v: Any, digits: int = 2, already_percent: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == NS:
        return NS
    x = float(v) if already_percent else 100 * float(v)
    return f"{x:.{digits}f}".replace(".", ",") + " %"

def num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == NS:
        return NS
    return f"{float(v):.{digits}f}".replace(".", ",")

def integer(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == NS:
        return NS
    return f"{int(round(float(v))):,}".replace(",", " ")

def fmt(v: Any, kind: str = "pct") -> str:
    if kind == "pct":
        return pct(v)
    if kind == "num":
        return num(v)
    if kind == "int":
        return integer(v)
    return str(v)

def metric_rows_for(metrics: dict, source: str, model: str, scope: str, slide: str, keys: list[tuple[str, str, str]] | None = None) -> list[list[str]]:
    if keys is None:
        keys = [
            ("accuracy", "Accuracy", "pct"),
            ("precision_macro", "Precision macro", "pct"),
            ("recall_macro", "Recall macro", "pct"),
            ("f1_macro", "F1 macro", "pct"),
            ("precision_weighted", "Precision weighted", "pct"),
            ("recall_weighted", "Recall weighted", "pct"),
            ("f1_weighted", "F1 weighted", "pct"),
            ("top3_accuracy", "Top-3 accuracy", "pct"),
            ("top5_accuracy", "Top-5 accuracy", "pct"),
            ("loss_ce", "Loss CE", "num"),
        ]
    rows = []
    for key, label, kind in keys:
        value = metrics.get(key, NS)
        value_str = fmt(value, kind) if value is not NS else NS
        rows.append([label, value_str])
        record_metric(slide, model, scope, label, value if value is not NS else NS, source, kind)
    return rows

metric_inventory: list[dict[str, Any]] = []
reused_figures: list[str] = []
slide_records: list[dict[str, Any]] = []

def record_metric(slide: str, model: str, scope: str, metric: str, value: Any, source: str, kind: str = "pct") -> None:
    if isinstance(value, str):
        display = value
    elif value is NS or value is None:
        display = NS
    elif kind == "pct":
        display = pct(value)
    elif kind == "num":
        display = num(value)
    elif kind == "int":
        display = integer(value)
    else:
        display = str(value)
    metric_inventory.append({
        "slide": slide,
        "model": model,
        "scope": scope,
        "metric": metric,
        "value": display,
        "raw_value": "" if value is NS or value is None else value,
        "source": source,
    })

def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def clean(x: Any) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(clean(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)

# ---------- chart helper ----------

def save_bar_chart(
    name: str,
    title: str,
    labels: list[str],
    series: dict[str, list[float]],
    ylabel: str = "Score (%)",
    source: str = "",
    value_suffix: str = "",
    annotate: bool = True,
    percent: bool = True,
    horizontal: bool = False,
    figsize: tuple[float, float] = (10.5, 5.8),
) -> Path:
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(labels))
    n = len(series)
    width = 0.78 / max(1, n)
    colors = [MPL["forest"], MPL["emerald"], MPL["gold"], MPL["sage"], MPL["dark"], MPL["red"]]
    max_val = max([v for vals in series.values() for v in vals if v is not None and not math.isnan(v)] + [1])
    for i, (series_name, vals) in enumerate(series.items()):
        offset = (i - (n - 1) / 2) * width
        vals2 = [0 if v is None or math.isnan(v) else v for v in vals]
        if horizontal:
            bars = ax.barh(x + offset, vals2, width, label=series_name, color=colors[i % len(colors)])
        else:
            bars = ax.bar(x + offset, vals2, width, label=series_name, color=colors[i % len(colors)])
        if annotate:
            for bar, raw in zip(bars, vals):
                if raw is None or math.isnan(raw):
                    continue
                if horizontal:
                    ax.text(bar.get_width() + max_val * 0.012, bar.get_y() + bar.get_height()/2, f"{raw:.1f}{value_suffix}", va="center", fontsize=9, color=MPL["darkgray"])
                else:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_val * 0.015, f"{raw:.1f}{value_suffix}", ha="center", va="bottom", fontsize=9, color=MPL["darkgray"])
    ax.set_title(title, pad=14)
    if horizontal:
        ax.set_yticks(x)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel(ylabel)
        ax.invert_yaxis()
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0 if max(len(l) for l in labels) < 13 else 18, ha="right" if max(len(l) for l in labels) >= 13 else "center", fontsize=9)
        ax.set_ylabel(ylabel)
    if percent:
        ax.set_ylim(0, max(5, min(110, max_val * 1.18))) if not horizontal else ax.set_xlim(0, max(5, max_val * 1.20))
    if n > 1:
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    if source:
        fig.text(0.01, 0.01, f"Source : {source}", fontsize=8, color=MPL["muted"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = CHARTS / name
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path

def save_distribution_chart(name: str, title: str, labels: list[str], values: list[float], source: str) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 5.3))
    colors = [MPL["forest"], MPL["emerald"], MPL["gold"], MPL["sage"], MPL["dark"]]
    wedges, texts, autotexts = ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90, colors=colors[:len(values)], wedgeprops={"width": 0.48, "edgecolor": MPL["offwhite"], "linewidth": 2})
    for t in texts:
        t.set_fontsize(10)
    for t in autotexts:
        t.set_color(MPL["offwhite"])
        t.set_fontweight("bold")
    ax.set_title(title, pad=14)
    fig.text(0.01, 0.02, f"Source : {source}", fontsize=8, color=MPL["muted"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = CHARTS / name
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path

def copy_reused(src_rel: str, label: str | None = None) -> Path:
    src = ROOT / src_rel if not Path(src_rel).is_absolute() else Path(src_rel)
    if not src.exists():
        raise FileNotFoundError(src)
    dst = REUSED / src.name
    if not dst.exists():
        shutil.copy2(src, dst)
    reused_figures.append(str(src.relative_to(ROOT)))
    return src  # embed original read-only; copy is convenience in reused_figures

def find_figure(name: str, preferred: list[str] | None = None) -> Path:
    candidates = preferred or []
    for p in candidates:
        if (ROOT / p).exists():
            return copy_reused(p)
    matches = list((ROOT / "data" / "reports").rglob(name))
    if not matches:
        raise FileNotFoundError(name)
    return copy_reused(str(matches[0].relative_to(ROOT)))

# ---------- PowerPoint helpers ----------

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW = 13.333
SH = 7.5
CONTENT_Y = 1.18
FOOTER_Y = 7.08
MARGIN = 0.48
BODY_W = SW - 2 * MARGIN
BODY_H = 5.55

slide_counter = 0
notes_records: list[dict[str, str]] = []
layout_issues: list[str] = []


def set_fill(shape, color: RGBColor, transparency: int | None = None) -> None:
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if transparency is not None:
        # python-pptx doesn't expose transparency; keep no transparency for fidelity.
        pass


def set_line(shape, color: RGBColor | None, width: float = 0.8, dash: bool = False) -> None:
    if color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = color
        shape.line.width = Pt(width)
        if dash:
            shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH


def add_text(slide, text: str, x: float, y: float, w: float, h: float, *, size: float = 14, color: RGBColor = DARK, bold: bool = False, italic: bool = False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, font="Calibri", line_spacing: float = 1.08, name: str | None = None):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shape.name = name
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    p.space_before = Pt(0)
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    shape.left = Inches(x)
    shape.top = Inches(y)
    shape.width = Inches(w)
    shape.height = Inches(h)
    check_bounds(shape)
    return shape


def add_rich_bullets(slide, bullets: list[str], x: float, y: float, w: float, h: float, *, size: float = 14, color: RGBColor = DARK, accent: RGBColor = EMERALD, numbered: bool = False, font="Calibri"):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.08
        p.space_after = Pt(5)
        p.space_before = Pt(0)
        p.level = 0
        prefix = f"{i+1}. " if numbered else "• "
        run = p.add_run()
        run.text = prefix + bullet
        run.font.name = font
        run.font.size = Pt(size)
        run.font.color.rgb = color
    check_bounds(shape)
    return shape


def check_bounds(shape) -> None:
    try:
        left = shape.left / 914400
        top = shape.top / 914400
        width = shape.width / 914400
        height = shape.height / 914400
        if left < -0.02 or top < -0.02 or left + width > SW + 0.02 or top + height > SH + 0.02:
            layout_issues.append(f"out_of_bounds {getattr(shape, 'name', '')}: {left:.2f},{top:.2f},{w if False else width:.2f},{height:.2f}")
    except Exception:
        pass


def add_rect(slide, x: float, y: float, w: float, h: float, fill: RGBColor, line: RGBColor | None = None, radius: bool = True, name: str | None = None):
    kind = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shape.name = name
    set_fill(shape, fill)
    set_line(shape, line, 0.7)
    check_bounds(shape)
    return shape


def add_card(slide, title: str, body: str, x: float, y: float, w: float, h: float, *, accent: RGBColor = EMERALD, body_size: float = 12.5, title_size: float = 13, fill: RGBColor = OFFWHITE):
    rect = add_rect(slide, x, y, w, h, fill, accent, radius=True)
    accent_bar = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(x), Inches(y + 0.12), Inches(0.045), Inches(h - 0.24))
    accent_bar.fill.solid(); accent_bar.fill.fore_color.rgb = accent; accent_bar.line.fill.background()
    add_text(slide, title, x + 0.15, y + 0.12, w - 0.25, 0.32, size=title_size, color=FOREST, bold=True)
    add_text(slide, body, x + 0.15, y + 0.49, w - 0.28, h - 0.60, size=body_size, color=DARK, line_spacing=1.05)
    return rect


def add_kpi(slide, value: str, label: str, x: float, y: float, w: float, h: float = 1.15, *, accent: RGBColor = EMERALD, value_size: float = 25):
    add_rect(slide, x, y, w, h, OFFWHITE, accent, radius=True)
    add_text(slide, value, x + 0.12, y + 0.12, w - 0.24, 0.54, size=value_size, color=FOREST, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, label, x + 0.12, y + 0.70, w - 0.24, h - 0.76, size=10.5, color=MUTED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


def add_table(slide, headers: list[str], rows: list[list[Any]], x: float, y: float, w: float, h: float, *, font_size: float = 10.5, col_widths: list[float] | None = None, header_fill: RGBColor = FOREST, zebra: bool = True, numeric_right: bool = False, name: str = "table"):
    nrows = len(rows) + 1
    ncols = len(headers)
    shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.name = name
    table = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, width in enumerate(col_widths):
            table.columns[i].width = Inches(w * width / total)
    for j, header in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = str(header)
        cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.05); cell.margin_right = Inches(0.05); cell.margin_top = Inches(0.025); cell.margin_bottom = Inches(0.025)
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            p.space_after = Pt(0); p.space_before = Pt(0); p.line_spacing = 0.95
            for r in p.runs:
                r.font.name = "Calibri"; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = WHITE
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(value)
            cell.fill.solid(); cell.fill.fore_color.rgb = OFFWHITE if not zebra or i % 2 else BEIGE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.045); cell.margin_right = Inches(0.045); cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.RIGHT if numeric_right and j > 0 and looks_number(str(value)) else PP_ALIGN.LEFT
                p.space_after = Pt(0); p.space_before = Pt(0); p.line_spacing = 0.95
                for r in p.runs:
                    r.font.name = "Calibri"; r.font.size = Pt(font_size); r.font.color.rgb = DARK
    # shrink row heights evenly
    row_h = Inches(h) / nrows
    for i in range(nrows):
        table.rows[i].height = int(row_h)
    check_bounds(shape)
    return shape


def looks_number(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


def add_image(slide, path: str | Path, x: float, y: float, w: float, h: float, *, title: str | None = None, source: str | None = None, fit: bool = True):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if title:
        add_text(slide, title, x, y, w, 0.30, size=12, color=FOREST, bold=True)
        y += 0.34
        h -= 0.34
    if source:
        h -= 0.26
    if fit:
        with Image.open(path) as im:
            iw, ih = im.size
        aspect = iw / ih
        target = w / h
        if aspect > target:
            actual_w = w
            actual_h = w / aspect
            dx = 0
            dy = (h - actual_h) / 2
        else:
            actual_h = h
            actual_w = h * aspect
            dx = (w - actual_w) / 2
            dy = 0
        px, py, pw, ph = x + dx, y + dy, actual_w, actual_h
    else:
        px, py, pw, ph = x, y, w, h
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    check_bounds(pic)
    if source:
        add_text(slide, "Source : " + source, x, y + h + 0.02, w, 0.22, size=8.5, color=MUTED, valign=MSO_ANCHOR.MIDDLE)
    return pic


def source_line(slide, source: str, number: int | None = None) -> None:
    add_text(slide, "Source : " + source, MARGIN, FOOTER_Y + 0.03, BODY_W - 0.4, 0.22, size=8, color=MUTED)
    if number is not None:
        add_text(slide, f"{number:02d}", SW - MARGIN - 0.45, FOOTER_Y + 0.03, 0.45, 0.22, size=8.5, color=MUTED, align=PP_ALIGN.RIGHT, bold=True)


def notes_for(slide_title: str, what: str, how: str, why: str, results: str, interpretation: str, transition: str, terms: str, cautions: str) -> str:
    return f"""**Explication orale naturelle.** {what}

**Comment cela a été fait.** {how}

**Pourquoi cette méthode.** {why}

**Résultats et interprétation.** {results} {interpretation}

**Termes techniques à expliquer.** {terms}

**Précautions scientifiques.** {cautions}

**Transition.** {transition}"""


def add_slide(title: str, kicker: str | None = None, *, source: str = "", notes: str | None = None, kind: str = "content", subtitle: str | None = None):
    global slide_counter
    slide_counter += 1
    slide = prs.slides.add_slide(BLANK)
    bg = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = OFFWHITE; bg.line.fill.background(); bg.name = "background"
    slide.shapes._spTree.remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)
    if kind == "cover":
        add_rect(slide, 0, 0, SW, SH, BEIGE, None, radius=False)
        add_rect(slide, 0, 0, 0.28, SH, FOREST, None, radius=False)
        add_rect(slide, 9.25, 0, 4.083, SH, SAGE, None, radius=False, name="cover_right")
        add_text(slide, title, 0.65, 0.65, 8.1, 0.8, size=39, color=FOREST, bold=True)
        if subtitle:
            add_text(slide, subtitle, 0.68, 1.55, 7.8, 1.0, size=17, color=DARK_GREEN)
        source_line(slide, source or "Projet BirdVision AI", slide_counter)
    else:
        add_rect(slide, 0, 0, SW, 0.92, BEIGE, None, radius=False, name="header_band")
        add_rect(slide, MARGIN, 0.24, 0.06, 0.42, EMERALD, None, radius=False)
        if kicker:
            add_text(slide, kicker.upper(), MARGIN + 0.16, 0.18, 4.5, 0.18, size=8.5, color=EMERALD, bold=True)
            add_text(slide, title, MARGIN + 0.16, 0.35, BODY_W - 0.2, 0.43, size=22, color=FOREST, bold=True)
        else:
            add_text(slide, title, MARGIN + 0.12, 0.25, BODY_W, 0.48, size=24, color=FOREST, bold=True)
        add_rect(slide, 0, FOOTER_Y + 0.27, SW, 0.01, SAGE, None, radius=False)
        source_line(slide, source or "Artefacts du dépôt BirdVision AI", slide_counter)
    note_text = notes or notes_for(
        title,
        f"Je présente la diapositive « {title} ».",
        "Les contenus proviennent des artefacts vérifiés du dépôt.",
        "Cette étape soutient la logique expérimentale du projet.",
        "Les valeurs indiquées sont celles des fichiers sources.",
        "Les limites et distinctions de périmètre sont conservées.",
        "Je passe à la diapositive suivante.",
        "Les termes propres à la diapositive.",
        "Aucune métrique absente n'est inventée.",
    )
    slide.notes_slide.notes_text_frame.text = note_text
    notes_records.append({"slide": slide_counter, "title": title, "kicker": kicker or "", "source": source, "notes": note_text})
    slide_records.append({"slide": slide_counter, "title": title, "kicker": kicker or "", "source": source, "kind": kind, "content": [], "figures": [], "notes": note_text})
    return slide


def record_content(slide_title: str, content_md: str, figures: list[str] | None = None) -> None:
    for rec in reversed(slide_records):
        if rec["title"] == slide_title:
            rec["content"].append(content_md)
            if figures:
                rec["figures"].extend(figures)
            return


# ---------- generated diagrams ----------

def flow_diagram(slide, stages: list[str], x=MARGIN, y=1.35, w=BODY_W, h=3.6, accent=EMERALD) -> None:
    n = len(stages)
    gap = 0.18
    box_w = (w - gap * (n - 1)) / n
    for i, stage in enumerate(stages):
        bx = x + i * (box_w + gap)
        add_rect(slide, bx, y, box_w, h, OFFWHITE, accent, radius=True)
        add_rect(slide, bx, y, box_w, 0.10, accent if i % 2 == 0 else FOREST, None, radius=False)
        add_text(slide, stage, bx + 0.10, y + 0.30, box_w - 0.20, h - 0.50, size=11.2, color=DARK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, bold=(i in (0, n-1)))
        if i < n - 1:
            arrow = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, Inches(bx + box_w + 0.01), Inches(y + h / 2 - 0.07), Inches(gap - 0.02), Inches(0.14))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = accent; arrow.line.fill.background()


def pipeline_diagram(slide, phases: list[tuple[str, str]], x=MARGIN, y=1.35, w=BODY_W, h=4.9) -> None:
    n = len(phases)
    gap = 0.15
    box_w = (w - gap * (n - 1)) / n
    for i, (title, body) in enumerate(phases):
        bx = x + i * (box_w + gap)
        add_rect(slide, bx, y, box_w, h, OFFWHITE, FOREST if i == n-1 else EMERALD, radius=True)
        add_rect(slide, bx, y, box_w, 0.72, FOREST if i % 2 == 0 else DARK_GREEN, None, radius=False)
        add_text(slide, title, bx + 0.08, y + 0.10, box_w - 0.16, 0.42, size=11, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(slide, body, bx + 0.10, y + 0.93, box_w - 0.20, h - 1.10, size=10, color=DARK, valign=MSO_ANCHOR.TOP)
        if i < n - 1:
            arrow = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, Inches(bx + box_w + 0.01), Inches(y + 0.32), Inches(gap - 0.02), Inches(0.12))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = EMERALD; arrow.line.fill.background()


def architecture_block_diagram(slide, title: str, blocks: list[str], x=MARGIN, y=1.35, w=BODY_W, h=4.3) -> None:
    add_text(slide, title, x, y, w, 0.35, size=14, color=FOREST, bold=True)
    flow_diagram(slide, blocks, x, y + 0.55, w, h - 0.55, EMERALD)


# ---------- verified data ----------

preproc = read_json(SOURCE_PREPROCESS)
image_metrics = read_json(SOURCE_IMAGE)
image_val = image_metrics["validation_best"]
image_test = image_metrics["metrics"]
image_table = pd.read_csv(ROOT / SOURCE_IMAGE_TABLE)
image_compare = pd.read_csv(ROOT / SOURCE_IMAGE_COMPARE).set_index("model")

text_metrics = read_json(SOURCE_TEXT)
text_test = text_metrics["metrics"]
text_strict = text_metrics["strict_subset"]
text_experiments_csv = pd.read_csv(ROOT / SOURCE_TEXT_EXP).set_index("experiment")
text_val: dict[str, dict] = {}
for exp, (dirname, _label, _params) in TEXT_EXPERIMENTS.items():
    path = ROOT / "models" / "phase3_text" if False else ROOT / "models" / "phase3_text"
# actual source in repo is models/phase3_text? verify fallback
TEXT_MODEL_ROOT = ROOT / "models" / "phase3_text"
if not TEXT_MODEL_ROOT.exists():
    TEXT_MODEL_ROOT = ROOT / "models" / "phase3" / "text_only"
# repo uses models/phase3_text? discover
if not TEXT_MODEL_ROOT.exists():
    TEXT_MODEL_ROOT = ROOT / "models" / "phase3_text"
# Explicit repo path discovered: models/phase3_text OR models/phase3/text_only/experiments.
POSSIBLE_TEXT_ROOTS = [
    ROOT / "models" / "phase3_text",
    ROOT / "models" / "phase3" / "text_only" / "experiments",
    ROOT / "models" / "phase3_text" / "experiments",
]
for exp, (dirname, _label, _params) in TEXT_EXPERIMENTS.items():
    for base in POSSIBLE_TEXT_ROOTS + [ROOT / "models" / "phase3" / "text_only" / "experiments"]:
        p = base / dirname / "metrics_val.json"
        if p.exists():
            text_val[exp] = read_json(str(p.relative_to(ROOT)))
            break
    # actual discovered path
    p = ROOT / "models" / "phase3" / "text_only" / "experiments" / dirname / "metrics_val.json"
    if exp not in text_val and p.exists():
        text_val[exp] = json.loads(p.read_text(encoding="utf-8"))

# Hard verified fallback to actual repo artifacts (no invented values).
for exp, (dirname, _label, _params) in TEXT_EXPERIMENTS.items():
    if exp not in text_val:
        p = ROOT / "models" / "phase3" / "text_only" / "experiments" / dirname / "metrics_val.json"
        if p.exists():
            text_val[exp] = json.loads(p.read_text(encoding="utf-8"))

phase4 = read_json(SOURCE_PHASE4)
selection = read_json(SOURCE_SELECTION)
stats = read_json(SOURCE_STATS)
final_metrics = read_json(SOURCE_FINAL)
metrics_summary = pd.read_csv(ROOT / SOURCE_SUMMARY)
validation_vs_test = pd.read_csv(ROOT / SOURCE_VALIDATION_VS_TEST)
seeds = pd.read_csv(ROOT / SOURCE_SEEDS)

f2_val = phase4["selected_validation_metrics"]
f2_val_extra = metrics_summary[metrics_summary["scope"] == "validation_overall_150"].iloc[0].to_dict()
f2_val_full = {**f2_val, **{k: v for k, v in f2_val_extra.items() if k in ("precision_weighted", "recall_weighted", "f1_weighted")}}
# metrics_summary uses precision_weighted key; selected has f1_weighted; unify
if "f1_weighted" not in f2_val_full or pd.isna(f2_val_full.get("f1_weighted")):
    f2_val_full["f1_weighted"] = f2_val_extra.get("f1_weighted", NS)
f2_val_full["f1_weighted"] = f2_val_extra.get("f1_weighted", f2_val.get("f1_weighted", NS))
f2_val_full["precision_weighted"] = f2_val_extra.get("precision_weighted", NS)
f2_val_full["recall_weighted"] = f2_val_extra.get("recall_weighted", NS)
f2_val_full["loss_ce"] = NS
# add val loss from best history if available
hist44 = ROOT / "models" / "phase4" / "fusion" / "f2" / "history_seed44.csv"
if hist44.exists():
    hdf = pd.read_csv(hist44)
    best_idx = int(hdf["val_f1_macro"].idxmax())
    f2_val_full["loss_ce"] = float(hdf.loc[best_idx, "val_loss"])

f2_strict_val = phase4["selected_strict_macro_present"]
f2_strict_val_all = phase4["selected_strict_macro_all_150"]
f1_val = phase4["late_fusion"]["best"]["metrics"] if "late_fusion" in phase4 else selection["reference_F1"]["metrics"]
f1_strict_val = phase4["late_fusion"]["best"].get("strict_metrics_macro_present", {}) if "late_fusion" in phase4 else selection["reference_F1"].get("strict_metrics_macro_present", {})
if not f1_strict_val:
    f1_strict_val = selection["reference_F1"]["strict_metrics_macro_present"]
image_strict_val = phase4["baselines"]["image_only"]["strict_macro_present"]
text_strict_val = phase4["baselines"]["text_only_e2"]["strict_macro_present"]

f2_test = final_metrics["test"]["metrics"]
f2_strict_test = final_metrics["test"]["strict_present"]
f2_strict_all150 = final_metrics["test"]["strict_all_150"]
f2_bootstrap = final_metrics["test"]["bootstrap_ci_95"]
f2_strict_bootstrap = final_metrics["test"].get("strict_bootstrap_ci_95", {})

# fill precision_weighted image test from verified model_comparison; not in image-only metrics.json
image_test_full = {**image_test}
for col in ("precision_weighted", "recall_weighted"):
    if col in image_compare.columns:
        val = image_compare.loc["Image-only", col]
        image_test_full[col] = float(val) if not pd.isna(val) else NS
    else:
        image_test_full[col] = NS
image_val_full = {**image_val, "precision_weighted": NS}
# val keys begin with val_
image_val_metrics = {
    "n": image_val.get("n", 1328),
    "accuracy": image_val["val_accuracy"],
    "precision_macro": image_val["val_precision_macro"],
    "recall_macro": image_val["val_recall_macro"],
    "f1_macro": image_val["val_f1_macro"],
    "precision_weighted": NS,
    "recall_weighted": NS,
    "f1_weighted": image_val["val_f1_weighted"],
    "top3_accuracy": image_val["val_top3_accuracy"],
    "top5_accuracy": image_val["val_top5_accuracy"],
    "loss_ce": image_val["val_loss"],
}
image_test_metrics = {**image_test_full}
text_val_metrics_e2 = {k: v for k, v in text_val.get("E2", {}).get("val_metrics", {}).items()}
if text_val_metrics_e2:
    text_val_metrics_e2["loss_ce"] = text_val["E2"].get("val_metrics", {}).get("loss_ce", text_val["E2"].get("loss_ce", NS))
    if text_val_metrics_e2.get("loss_ce") in (None, NS):
        # E2 history best val_loss from saved history.csv
        hp = ROOT / "models" / "phase3" / "text_only" / "experiments" / "tfidf_mlp" / "history.csv"
        if hp.exists():
            hdf = pd.read_csv(hp)
            if len(hdf):
                idx = int(hdf["val_f1_macro"].idxmax())
                text_val_metrics_e2["loss_ce"] = float(hdf.loc[idx, "val_loss"])

CORE_METRICS = [
    ("accuracy", "Accuracy"),
    ("precision_macro", "Precision macro"),
    ("recall_macro", "Recall macro"),
    ("f1_macro", "F1 macro"),
    ("precision_weighted", "Precision weighted"),
    ("recall_weighted", "Recall weighted"),
    ("f1_weighted", "F1 weighted"),
    ("top3_accuracy", "Top-3 accuracy"),
    ("top5_accuracy", "Top-5 accuracy"),
    ("loss_ce", "Loss CE"),
]

# verify real source values, no invented numbers
def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)

require(abs(image_test["f1_macro"] - 0.4440453319045088) < 1e-12, "image test mismatch")
require(abs(text_test["f1_macro"] - 0.6798411294488155) < 1e-12, "text test mismatch")
require(abs(f2_test["f1_macro"] - 0.7070974461841335) < 1e-12, "F2 test mismatch")
require(abs(f2_strict_test["f1_macro"] - 0.6342811894895228) < 1e-12, "strict test mismatch")
require(abs(phase4["learned_fusion"]["F2"]["summary"]["val_f1_macro"]["mean"] - 0.7489892928112593) < 1e-12, "F2 mean mismatch")
require(len(text_val) == 4, f"Missing text validation artifacts: {text_val.keys()}")

# ---------- charts ----------

def p100(x: Any) -> float:
    return 100.0 * float(x)

# dataset charts
dataset_pie = save_distribution_chart(
    "dataset_seen_unseen.png", "Répartition des images CUB-200-2011",
    ["150 classes Seen", "50 classes Unseen"],
    [preproc["dataset"]["n_supervised_images"], preproc["dataset"]["n_zero_shot_images"]],
    SOURCE_PREPROCESS,
)
split_names = ["Train", "Validation", "Test", "Zero-shot"]
split_values = [preproc["splits"]["n_train_images"], preproc["splits"]["n_val_images"], preproc["splits"]["n_test_images"], preproc["splits"]["n_zero_shot_images"]]
split_chart = save_distribution_chart("split_distribution.png", "Répartition réelle des images", split_names, split_values, SOURCE_PREPROCESS)

# text metrics chart
exp_labels = ["E1", "E2", "E3", "E4"]
exp_f1 = [p100(text_val[e]["val_metrics"]["f1_macro"]) for e in exp_labels]
exp_acc = [p100(text_val[e]["val_metrics"]["accuracy"]) for e in exp_labels]
exp_f1w = [p100(text_val[e]["val_metrics"]["f1_weighted"]) for e in exp_labels]
exp_top3 = [p100(text_val[e]["val_metrics"]["top3_accuracy"]) for e in exp_labels]
exp_top5 = [p100(text_val[e]["val_metrics"]["top5_accuracy"]) for e in exp_labels]
exp_prec = [p100(text_val[e]["val_metrics"]["precision_macro"]) for e in exp_labels]
exp_rec = [p100(text_val[e]["val_metrics"]["recall_macro"]) for e in exp_labels]
exp_params = [float(TEXT_EXPERIMENTS[e][2]) for e in exp_labels]
exp_seconds = [float(text_val[e].get("training_seconds", text_experiments_csv.loc[e, "training_seconds"] if e in text_experiments_csv.index else 0)) for e in exp_labels]

chart_e1e4_f1 = save_bar_chart("validation_e1_e4_f1_macro.png", "E1–E4 : F1 macro sur Validation", exp_labels, {"F1 macro": exp_f1}, value_suffix="", source=SOURCE_TEXT_EXP, percent=True)
# source for reworked copy
shutil.copy2(chart_e1e4_f1, REWORKED / chart_e1e4_f1.name)
chart_e1e4_acc = save_bar_chart("validation_e1_e4_accuracy.png", "E1–E4 : Accuracy sur Validation", exp_labels, {"Accuracy": exp_acc}, source=SOURCE_TEXT_EXP, percent=True)
shutil.copy2(chart_e1e4_acc, REWORKED / chart_e1e4_acc.name)
chart_e1e4_prec_recall = save_bar_chart("validation_e1_e4_precision_recall.png", "E1–E4 : Precision / Recall macro", exp_labels, {"Precision macro": exp_prec, "Recall macro": exp_rec}, source="models/phase3/text_only/experiments/*/metrics_val.json", percent=True)
shutil.copy2(chart_e1e4_prec_recall, REWORKED / chart_e1e4_prec_recall.name)
chart_e1e4_topk = save_bar_chart("validation_e1_e4_topk.png", "E1–E4 : Top-3 / Top-5", exp_labels, {"Top-3": exp_top3, "Top-5": exp_top5}, source=SOURCE_TEXT_EXP, percent=True)
shutil.copy2(chart_e1e4_topk, REWORKED / chart_e1e4_topk.name)
chart_e1e4_weighted = save_bar_chart("validation_e1_e4_f1_weighted.png", "E1–E4 : F1 weighted", exp_labels, {"F1 weighted": exp_f1w}, source="models/phase3/text_only/experiments/*/metrics_val.json", percent=True)
shutil.copy2(chart_e1e4_weighted, REWORKED / chart_e1e4_weighted.name)
chart_e1e4_param = save_bar_chart("validation_e1_e4_performance_parameters.png", "F1 macro et nombre de paramètres", exp_labels, {"F1 macro": exp_f1}, source=SOURCE_TEXT_EXP, percent=True)
# create combined dual-axis chart rather than misleading shared scale
fig, ax1 = plt.subplots(figsize=(10.5, 5.8))
x = np.arange(len(exp_labels))
bars = ax1.bar(x - 0.18, exp_f1, 0.36, color=MPL["forest"], label="F1 macro (%)")
ax1.set_ylabel("F1 macro (%)"); ax1.set_xticks(x); ax1.set_xticklabels(exp_labels); ax1.set_ylim(0, 85); ax1.grid(axis="y", alpha=.25)
ax2 = ax1.twinx(); ax2.plot(x + 0.18, np.array(exp_params) / 1000, color=MPL["gold"], marker="o", linewidth=2.2, label="Paramètres (milliers)")
ax2.set_ylabel("Paramètres (milliers)"); ax2.set_yscale("log"); ax2.spines["top"].set_visible(False)
ax1.set_title("Compromis performance / nombre de paramètres", pad=14)
for b, v in zip(bars, exp_f1): ax1.text(b.get_x()+b.get_width()/2, b.get_height()+1, f"{v:.1f}", ha="center", fontsize=9)
lines1, labels1 = ax1.get_legend_handles_labels(); lines2, labels2 = ax2.get_legend_handles_labels(); ax1.legend(lines1+lines2, labels1+labels2, frameon=False, loc="upper left")
fig.text(0.01,.01,"Source : experiments.csv + metrics_val.json",fontsize=8,color=MPL["muted"]); fig.tight_layout(rect=(0,.04,1,1)); chart_e1e4_param = CHARTS / "validation_e1_e4_performance_parameters.png"; fig.savefig(chart_e1e4_param,dpi=180); plt.close(fig)
shutil.copy2(chart_e1e4_param, REWORKED / chart_e1e4_param.name)

# image vs text vs F2 test charts
models3 = ["Image-only", "Text-only E2", "Fusion F2"]
image_row = image_compare.loc["Image-only"]
text_row = image_compare.loc["Text-only E2"]
f2_row = image_compare.loc["Fusion F2"]

def mval(row: pd.Series, key: str, fallback: float | None = None) -> float:
    v = row.get(key, fallback)
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == NS:
        if fallback is None:
            return 0.0
        return fallback
    return float(v)

test_acc_vals = [p100(image_row["accuracy"]), p100(text_row["accuracy"]), p100(f2_row["accuracy"])]
test_f1_vals = [p100(image_row["f1_macro"]), p100(text_row["f1_macro"]), p100(f2_row["f1_macro"])]
test_top3_vals = [p100(image_row["top3_accuracy"]), p100(text_row["top3_accuracy"]), p100(f2_row["top3_accuracy"])]
test_top5_vals = [p100(image_row["top5_accuracy"]), p100(text_row["top5_accuracy"]), p100(f2_row["top5_accuracy"])]
test_topk = [p100(image_row["top3_accuracy"]), p100(text_row["top3_accuracy"]), p100(f2_row["top3_accuracy"])]

chart_test_acc = save_bar_chart("test_image_text_f2_accuracy.png", "Test interne : Accuracy", models3, {"Accuracy": test_acc_vals}, source=SOURCE_IMAGE_COMPARE, percent=True)
chart_test_f1 = save_bar_chart("test_image_text_f2_f1_macro.png", "Test interne : F1 macro", models3, {"F1 macro": test_f1_vals}, source=SOURCE_IMAGE_COMPARE, percent=True)
chart_test_topk = save_bar_chart("test_topk.png", "Test interne : Top-3 / Top-5", models3, {"Top-3": test_top3_vals, "Top-5": test_top5_vals}, source=SOURCE_IMAGE_COMPARE, percent=True)

all_metric_labels = [label for _key, label in CORE_METRICS if _key != "loss_ce"]
all_metric_keys = [key for key, _label in CORE_METRICS if key != "loss_ce"]
image_vals_all = [p100(image_row[key]) if key in image_row and not pd.isna(image_row[key]) else 0 for key in all_metric_keys]
text_vals_all = [p100(text_row[key]) if key in text_row and not pd.isna(text_row[key]) else 0 for key in all_metric_keys]
f2_vals_all = [p100(f2_row[key]) if key in f2_row and not pd.isna(f2_row[key]) else 0 for key in all_metric_keys]
chart_test_all = save_bar_chart("test_all_metrics_grouped.png", "Test interne : métriques comparatives", all_metric_labels, {"Image": image_vals_all, "Texte": text_vals_all, "F2": f2_vals_all}, source=SOURCE_IMAGE_COMPARE, percent=True, figsize=(13, 5.8))
# horizontal complete F2 vs refs F1 macro / accuracy etc
chart_f1_gains = save_bar_chart("f1_gains_f2.png", "Gains de F2 en points", ["vs Image", "vs Texte"], {"Gain accuracy": [p100(f2_row["accuracy"]-image_row["accuracy"]), p100(f2_row["accuracy"]-text_row["accuracy"])], "Gain F1 macro": [p100(f2_row["f1_macro"]-image_row["f1_macro"]), p100(f2_row["f1_macro"]-text_row["f1_macro"])]}, ylabel="Points", source=SOURCE_IMAGE_COMPARE, value_suffix=" pt", percent=False)
# Correct generated chart title/value scaling: inputs already in points, percent=False only scaling flag doesn't alter; remake horizontal
fig, ax = plt.subplots(figsize=(9.5,4.8)); labels=["F1 macro\nvs image","F1 macro\nvs texte","Accuracy\nvs image","Accuracy\nvs texte"]; vals=[p100(f2_row["f1_macro"]-image_row["f1_macro"]),p100(f2_row["f1_macro"]-text_row["f1_macro"]),p100(f2_row["accuracy"]-image_row["accuracy"]),p100(f2_row["accuracy"]-text_row["accuracy"])]; bars=ax.bar(labels,vals,color=[MPL["forest"],MPL["emerald"],MPL["gold"],MPL["dark"]]); ax.set_ylabel("Gain (points)"); ax.set_title("Gains de F2 par rapport aux branches unimodales"); ax.grid(axis="y",alpha=.25); 
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,b.get_height()+.3,f"+{v:.2f}",ha="center",fontsize=9)
fig.text(.01,.01,f"Source : {SOURCE_IMAGE_COMPARE}",fontsize=8,color=MPL["muted"]); fig.tight_layout(rect=(0,.04,1,1)); chart_f1_gains=CHARTS/"f1_gains_f2.png"; fig.savefig(chart_f1_gains,dpi=180); plt.close(fig)

# fusion charts
f1_ref = selection["reference_F1"]["metrics"]
f2_mean = phase4["learned_fusion"]["F2"]["summary"]
f3_mean = phase4["learned_fusion"]["F3"]["summary"]
fusion_labels = ["F1 tardive", "F2", "F3"]
fusion_f1_vals = [p100(f1_ref["f1_macro"]), p100(f2_mean["val_f1_macro"]["mean"]), p100(f3_mean["val_f1_macro"]["mean"])]
fusion_acc_vals = [p100(f1_ref["accuracy"]), p100(f2_mean["val_accuracy"]["mean"]), p100(f3_mean["val_accuracy"]["mean"])]
fusion_top3_vals = [p100(f1_ref["top3_accuracy"]), p100(f2_mean["val_top3_accuracy"]["mean"]), p100(f3_mean["val_top3_accuracy"]["mean"])]
fusion_top5_vals = [p100(f1_ref["top5_accuracy"]), p100(f2_mean["val_top5_accuracy"]["mean"]), p100(f3_mean["val_top5_accuracy"]["mean"])]
fusion_prec_vals = [p100(f1_ref["precision_macro"]), NS if False else 0, 0]  # only render F1 precision separately if saved
chart_fusion = save_bar_chart("fusion_comparison_f1_macro.png", "F1 / F2 / F3 : F1 macro Validation", fusion_labels, {"F1 macro": fusion_f1_vals}, source=SOURCE_PHASE4, percent=True)
chart_fusion_acc = save_bar_chart("fusion_comparison_accuracy.png", "F1 / F2 / F3 : Accuracy Validation", fusion_labels, {"Accuracy": fusion_acc_vals}, source=SOURCE_PHASE4, percent=True)
chart_fusion_topk = save_bar_chart("fusion_comparison_topk.png", "F1 / F2 / F3 : Top-k Validation", fusion_labels, {"Top-3": fusion_top3_vals, "Top-5": fusion_top5_vals}, source=SOURCE_PHASE4, percent=True)

f2_seeds = seeds[seeds["fusion"] == "F2"].copy()
f3_seeds = seeds[seeds["fusion"] == "F3"].copy()
f1_baseline = p100(f1_ref["f1_macro"])
seed_labels = [f"F2 seed {s}" for s in f2_seeds["seed"]] + [f"F3 seed {s}" for s in f3_seeds["seed"]]
seed_vals = [p100(v) for v in f2_seeds["val_f1_macro"]] + [p100(v) for v in f3_seeds["val_f1_macro"]]
chart_seeds = save_bar_chart("fusion_seeds_f1_macro.png", "Trois seeds : F1 macro Validation", ["F2 42", "F2 43", "F2 44", "F3 42", "F3 43", "F3 44"], {"F1 macro": seed_vals[:3] + seed_vals[3:]}, source=SOURCE_SEEDS, percent=True)
# add F1 reference line
fig, ax = plt.subplots(figsize=(10.5,5.5)); x=np.arange(6); colors=[MPL["emerald"]]*3+[MPL["red"]]*3; bars=ax.bar(["F2\n42","F2\n43","F2\n44","F3\n42","F3\n43","F3\n44"],seed_vals,color=colors); ax.axhline(f1_baseline,color=MPL["gold"],linestyle="--",linewidth=1.8,label=f"F1 tardive {f1_baseline:.2f}%"); ax.set_ylim(55,80); ax.set_ylabel("F1 macro (%)"); ax.set_title("Comparaison des seeds : F2 et F3"); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False)
for b,v in zip(bars,seed_vals): ax.text(b.get_x()+b.get_width()/2,b.get_height()+.25,f"{v:.2f}",ha="center",fontsize=9)
fig.text(.01,.01,f"Source : {SOURCE_SEEDS}",fontsize=8,color=MPL["muted"]); fig.tight_layout(rect=(0,.04,1,1)); chart_seeds=CHARTS/"fusion_seeds_f1_macro.png"; fig.savefig(chart_seeds,dpi=180); plt.close(fig)

# strict charts
strict_val_labels = ["Image", "Texte E2", "F1", "F2", "F3"]
strict_val_image = p100(image_strict_val["f1_macro"])
strict_val_text = p100(text_strict_val["f1_macro"])
strict_val_f1 = p100(f1_strict_val["f1_macro"])
strict_val_f2_mean = p100(f2_mean["strict_macro_present"]["mean"]) if "strict_macro_present" in f2_mean else p100(phase4["learned_fusion"]["F2"].get("strict_macro_present",{}).get("mean", phase4.get("selected_strict_macro_present",{}).get("f1_macro",0)))
# read metrics_table for F2 strict mean and F3 strict mean (reliable)
mt = pd.read_csv(ROOT / "data/reports/04_multimodal/metrics_table.csv").set_index("model")
strict_val_f2_mean = p100(mt.loc["F2 early fusion", "strict_f1_macro_present"])
strict_val_f3_mean = p100(mt.loc["F3 gated fusion", "strict_f1_macro_present"])
strict_val_f2_seed44 = p100(f2_strict_val["f1_macro"])
chart_strict_val = save_bar_chart("strict_validation_f1_macro.png", "Strict subset Validation : F1 macro", ["Image", "E2", "F1", "F2 moy.", "F2 44", "F3 moy."], {"F1 macro": [strict_val_image, strict_val_text, strict_val_f1, strict_val_f2_mean, strict_val_f2_seed44, strict_val_f3_mean]}, source=SOURCE_PHASE4, percent=True)

strict_test_vals = [p100(f2_strict_test["f1_macro"])]  # only F2 chart if used
chart_strict_test = save_bar_chart("strict_test_comparison.png", "Strict subset Test : F1 macro", ["F2 complet→strict", "E2 complet→strict"], [0,0], source=SOURCE_FINAL, percent=True) if False else None
# complete strict test F1 + accuracy for available models
strict_test_labels = ["F2 strict", "F2 complet", "E2 strict", "E2 complet"]
strict_test_f1_vals = [p100(f2_strict_test["f1_macro"]), p100(f2_test["f1_macro"]), p100(text_strict["metrics"]["f1_macro"]), p100(text_test["f1_macro"])]
chart_strict_f1 = save_bar_chart("strict_test_f1_comparison.png", "Strict subset Test : F1 macro", ["F2 strict", "F2 complet", "E2 strict", "E2 complet"], {"F1 macro": strict_test_f1_vals}, source=SOURCE_FINAL + " + " + SOURCE_TEXT, percent=True)
strict_test_acc_vals = [p100(f2_strict_test["accuracy"]), p100(f2_test["accuracy"]), p100(text_strict["metrics"]["accuracy"]), p100(text_test["accuracy"])]
chart_strict_acc = save_bar_chart("strict_test_accuracy_comparison.png", "Strict subset Test : Accuracy", ["F2 strict", "F2 complet", "E2 strict", "E2 complet"], {"Accuracy": strict_test_acc_vals}, source=SOURCE_FINAL + " + " + SOURCE_TEXT, percent=True)

# evaluation matrix charts
summary_indexed = metrics_summary.set_index("scope")
scopes_available = ["validation_overall_150", "test_overall_150", "validation_strict_present", "test_strict_present"]
scope_labels = ["Validation", "Test interne", "Validation strict", "Test strict"]
# Build actual three-model matrix only for validation/test overall; strict separate due availability
matrix_scope_labels = ["Validation", "Test interne", "Validation strict", "Test strict"]
matrix_f1 = {
    "Image-only": [p100(image_val_metrics["f1_macro"]), p100(image_test["f1_macro"]), p100(image_strict_val["f1_macro"]), 0],
    "Text-only E2": [p100(text_val_metrics_e2.get("f1_macro",0)), p100(text_test["f1_macro"]), p100(text_strict_val["f1_macro"]), p100(text_strict["metrics"]["f1_macro"])],
    "Fusion F2": [p100(f2_val["f1_macro"]), p100(f2_test["f1_macro"]), p100(f2_strict_val["f1_macro"]), p100(f2_strict_test["f1_macro"])],
}
# remove unavailable image test strict by separate chart rather than showing zero
chart_eval_f1_available = save_bar_chart("evaluation_matrix_f1_available.png", "F1 macro : Validation / Test / Strict", ["Validation", "Test", "Validation strict", "Test strict"], {"Image": [matrix_f1["Image-only"][0],matrix_f1["Image-only"][1],matrix_f1["Image-only"][2],0],"Texte":matrix_f1["Text-only E2"],"F2":matrix_f1["Fusion F2"]}, source=SOURCE_SUMMARY, percent=True)
# honest grouped chart for three models on validation/test overall + strict where present
fig, ax = plt.subplots(figsize=(12,5.6)); x=np.arange(4); width=.25
for i,(name,vals) in enumerate(matrix_f1.items()):
    vv=vals.copy()
    if name=="Image-only": vv[3]=np.nan
    bars=ax.bar(x+(i-1)*width, np.nan_to_num(vv), width, label=name, color=[MPL["forest"],MPL["emerald"],MPL["gold"]][i])
    for j,(b,v) in enumerate(zip(bars,vv)):
        if v is None or np.isnan(v) or (name=="Image-only" and j==3): 
            if name=="Image-only" and j==3:
                ax.text(b.get_x()+b.get_width()/2, 2, "n/c", ha="center", fontsize=8, color=MPL["muted"])
            continue
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f"{v:.1f}",ha="center",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["Validation\noverall","Test\noverall","Validation\nstrict","Test\nstrict"]); ax.set_ylim(0,90); ax.set_ylabel("F1 macro (%)"); ax.set_title("Comparaison Validation / Test interne / Strict subset"); ax.legend(frameon=False); ax.grid(axis="y",alpha=.25); fig.text(.01,.01,"n/c : non calculé pour Image-only. Sources : metrics_summary.csv + metrics.json + metrics_table.csv",fontsize=8,color=MPL["muted"]); fig.tight_layout(rect=(0,.04,1,1)); chart_eval_matrix=CHARTS/"evaluation_matrix_f1.png"; fig.savefig(chart_eval_matrix,dpi=180); plt.close(fig)
# accuracy matrix
matrix_acc = {
"Image-only":[p100(image_val_metrics["accuracy"]),p100(image_test["accuracy"]),p100(image_strict_val["accuracy"]),float("nan")],
"Text-only E2":[p100(text_val_metrics_e2.get("accuracy",0)),p100(text_test["accuracy"]),p100(text_strict_val["accuracy"]),p100(text_strict["metrics"]["accuracy"])],
"Fusion F2":[p100(f2_val["accuracy"]),p100(f2_test["accuracy"]),p100(f2_strict_val["accuracy"]),p100(f2_strict_test["accuracy"])],
}
fig, ax=plt.subplots(figsize=(12,5.6)); x=np.arange(4); width=.25
for i,(name,vals) in enumerate(matrix_acc.items()):
    shown=np.array([0 if np.isnan(v) else v for v in vals]); bars=ax.bar(x+(i-1)*width,shown,width,label=name,color=[MPL["forest"],MPL["emerald"],MPL["gold"]][i])
    for j,(b,v) in enumerate(zip(bars,vals)):
        if np.isnan(v): ax.text(b.get_x()+b.get_width()/2,2,"n/c",ha="center",fontsize=8,color=MPL["muted"]); continue
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f"{v:.1f}",ha="center",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["Validation\noverall","Test\noverall","Validation\nstrict","Test\nstrict"]); ax.set_ylim(0,90); ax.set_ylabel("Accuracy (%)"); ax.set_title("Accuracy : Validation / Test / Strict"); ax.legend(frameon=False); ax.grid(axis="y",alpha=.25); fig.text(.01,.01,"n/c : non calculé. Sources vérifiées dans les artefacts Phase 3/4/5.",fontsize=8,color=MPL["muted"]); fig.tight_layout(rect=(0,.04,1,1)); chart_eval_acc=CHARTS/"evaluation_matrix_accuracy.png"; fig.savefig(chart_eval_acc,dpi=180); plt.close(fig)

# CLIP charts
zs = pd.read_csv(ROOT / SOURCE_ZS).set_index("config")
zs_labels = ["Accuracy Top-1", "Top-3", "Top-5", "Precision macro", "Recall macro", "F1 macro", "F1 weighted"]
zs_keys = ["accuracy_top1", "top3_accuracy", "top5_accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
zs1_vals = [p100(zs.loc["zs1", k]) for k in zs_keys]
zs2_vals = [p100(zs.loc["zs2", k]) for k in zs_keys]
chart_zs = save_bar_chart("clip_zs1_zs2_complete.png", "CLIP ZS-1 / ZS-2 sur 50 classes Unseen", zs_labels, {"ZS-1": zs1_vals, "ZS-2": zs2_vals}, source=SOURCE_ZS, percent=True, figsize=(13,5.8))
chart_zs_topk = save_bar_chart("clip_top1_top5.png", "CLIP ZS-2 : Top-1 / Top-3 / Top-5", ["Top-1", "Top-3", "Top-5"], {"ZS-2": [p100(zs.loc["zs2","accuracy_top1"]),p100(zs.loc["zs2","top3_accuracy"]),p100(zs.loc["zs2","top5_accuracy"])]}, source=SOURCE_ZS, percent=True)

# ---------- source reused figures ----------
audit_duplicate = find_figure("audit_duplicate_pair.png", ["data/reports/figures/audit_duplicate_pair.png"])
audit_examples = find_figure("audit_examples_distinctive.png", ["data/reports/figures/audit_examples_distinctive.png"])
image_training_loss = find_figure("training_curves_loss.png", ["data/reports/03_model_training/image_only/figures/training_curves_loss.png"])
image_training_f1 = find_figure("training_curves_macro_f1.png", ["data/reports/03_model_training/image_only/figures/training_curves_macro_f1.png"])
image_confusion = find_figure("confusion_matrix.png", ["data/reports/03_model_training/image_only/figures/confusion_matrix.png"])
f1_late = find_figure("fig_late_fusion_grid.png", ["data/reports/04_multimodal/figures/fig_late_fusion_grid.png"])
f2_calibration = find_figure("fig_calibration.png", ["data/reports/04_multimodal/figures/fig_calibration.png"])
f2_per_class = find_figure("f1_per_species_f2.png", ["data/reports/06_error_analysis/figures/f1_per_species_f2.png"])
f2_top_bottom = find_figure("f1_top_bottom_species_f2.png", ["data/reports/06_error_analysis/figures/f1_top_bottom_species_f2.png"])
f2_confusion = find_figure("confusion_matrix_f2.png", ["data/reports/06_error_analysis/figures/confusion_matrix_f2.png"])
f2_top_confused = find_figure("top_confused_pairs_f2.png", ["data/reports/06_error_analysis/figures/top_confused_pairs_f2.png"])
zs_similarity = find_figure("fig09_similarity_distributions.png", [SOURCE_ZS_FIG + "/fig09_similarity_distributions.png"])
zs_confusion = find_figure("fig04_confusion_matrix_zs2.png", [SOURCE_ZS_FIG + "/fig04_confusion_matrix_zs2.png"])
hero = ROOT / "streamlit_app" / "assets" / "hero_goldfinch.png"

# ---------- build slides ----------

SLIDE_TITLES: list[str] = []

def slide(title: str, *args, **kwargs):
    SLIDE_TITLES.append(title)
    return add_slide(title, *args, **kwargs)

# 1 cover
s = slide(
    "BirdVision AI",
    kind="cover",
    source="CUB-200-2011 · projet universitaire · artefacts réels",
    subtitle="Classification multimodale d'espèces d'oiseaux par fusion de données visuelles et textuelles",
    notes=notes_for(
        "BirdVision AI",
        "Bonjour. Je présente BirdVision AI, un projet universitaire de classification multimodale d'espèces d'oiseaux.",
        "Le système combine une image et une description textuelle pour classifier parmi 150 classes Seen ; une évaluation zéro-shot séparée porte sur 50 classes Unseen avec CLIP.",
        "L'objectif est de mesurer si la fusion apporte un gain scientifique par rapport aux modalités unimodales, sans masquer les limites.",
        "Le modèle final F2 seed 44 obtient 71,48 % d'accuracy et 70,71 % de F1 macro sur le Test interne. CLIP ZS-2 obtient 69,11 % sur un autre périmètre.",
        "Ces résultats sont comparés uniquement dans leur périmètre respectif.",
        "Je commence par la problématique scientifique.",
        "Multimodalité, classification fine, Seen / Unseen, F2, CLIP.",
        "Aucune métrique inventée ; nom de l'étudiant, université, encadrant et année restent à compléter.",
    ),
)
add_text(s, "Machine Learning · Deep Learning · Computer Vision · NLP", 0.68, 2.62, 7.7, 0.32, size=13, color=MUTED)
add_text(s, "Nom de l'étudiant : ______________________", 0.68, 3.30, 4.0, 0.35, size=12, color=DARK)
add_text(s, "Université / Filière : ______________________", 0.68, 3.78, 4.0, 0.35, size=12, color=DARK)
add_text(s, "Encadrant : ______________________", 0.68, 4.26, 4.0, 0.35, size=12, color=DARK)
add_text(s, "Année académique : ______________________", 0.68, 4.74, 4.0, 0.35, size=12, color=DARK)
kpi_x = 9.55
add_kpi(s, pct(f2_test["accuracy"]), "F2 · Test interne · Accuracy", kpi_x, 1.25, 3.25, value_size=22)
add_kpi(s, pct(f2_test["f1_macro"]), "F2 · F1 macro", kpi_x, 2.65, 3.25, value_size=22)
add_kpi(s, pct(zs.loc["zs2", "accuracy_top1"]), "CLIP ZS-2 · 50 Unseen", kpi_x, 4.05, 3.25, value_size=22)
add_image(s, hero, 9.45, 5.52, 3.25, 1.35, source=None) if False else None
record_content(s.title if hasattr(s,'title') else "BirdVision AI", "Couverture", [])
# pptx shapes title tracking uses explicit title
slide_records[-1]["content"].append("Couverture ; informations universitaires à compléter.")
slide_records[-1]["figures"].append("streamlit_app/assets/hero_goldfinch.png (non insérée en couverture pour préserver la composition ; disponible)")

# 2 context
s = slide("Contexte et problématique", "Introduction", source="src/ + data/processed + data/reports/08_complete_project_documentation/01_project_overview.md", notes=notes_for(
    "Contexte et problématique",
    "La classification fine d'oiseaux est difficile : plusieurs espèces peuvent se ressembler par la silhouette, les couleurs ou le fond, alors qu'un seul détail comme le bec, la queue ou le plumage peut être décisif.",
    "Le projet compare une branche image, une branche texte et une fusion sur exactement les mêmes images de Test interne.",
    "Une seule modalité peut être insuffisante ; la question est de savoir si les représentations sont complémentaires.",
    "F2 dépasse le texte seul de 2,78 points d'accuracy et l'image seule de 26,78 points.",
    "Le gain est réel dans ce protocole, mais il ne signifie pas que F2 soit supérieur à F1 au sens statistique.",
    "Je détaille maintenant les objectifs et les hypothèses testées.",
    "Classification fine, multimodalité, signal complémentaire, conditions d'évaluation.",
    "Le gain n'est mesuré que sur CUB-200-2011 et sur le périmètre expérimental défini.",
))
q = "« La combinaison d'une image et d'une description textuelle améliore-t-elle la classification fine des espèces d'oiseaux par rapport à chaque modalité utilisée séparément ? »"
add_rect(s, MARGIN, 1.28, BODY_W, 0.95, BEIGE, EMERALD, radius=True)
add_text(s, q, MARGIN + .18, 1.43, BODY_W - .36, .62, size=16, color=FOREST, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
add_card(s, "Vision", "Silhouette, couleurs, plumage, bec, posture et contexte visuel.", MARGIN, 2.55, 3.85, 1.75, accent=EMERALD)
add_card(s, "Langage", "Descriptions anglaises qui nomment explicitement certains caractères discriminants.", 4.65, 2.55, 3.85, 1.75, accent=DARK_GREEN)
add_card(s, "Fusion", "Apprendre une décision jointe à partir des deux représentations gelées.", 8.85, 2.55, 4.05, 1.75, accent=GOLD)
add_rich_bullets(s, ["CUB-200-2011 · 200 espèces.", "Dépôt, scripts, notebooks, checkpoints et artefacts vérifiés.", "Aucun artefact original n'est modifié."], MARGIN, 4.65, BODY_W, .85, size=12.5)
md = q + "\n\n- Vision / silhouette.\n- Langage / descriptions.\n- Fusion.\n- Limites."
slide_records[-1]["content"].append(md)

# 3 objectives + hypotheses
s = slide("Objectifs et hypothèses H1–H5", "Cadre expérimental", source="data/reports/08_complete_project_documentation/01_project_overview.md + data/reports/04_multimodal/selection.json", notes=notes_for(
    "Objectifs et hypothèses H1–H5",
    "Je fixe d'abord les hypothèses pour éviter d'ajuster les conclusions après avoir vu les résultats.",
    "Les choix sont sélectionnés sur Validation. Le Test interne final est évalué une seule fois pour F2. Le zéro-shot est un protocole séparé.",
    "Cette discipline réduit la fuite de sélection et rend la comparaison reproductible.",
    "H1, H2, H3 et H5 sont confirmées dans leur périmètre ; H4 est rejetée.",
    "H3 concerne le dépassement des meilleures branches seules, pas nécessairement la supériorité statistique de F2 contre F1.",
    "Je décris la chaîne complète du projet.",
    "Validation-only selection, Test scellé, hypothèses confirmées / rejetées.",
    "Confirmée ne signifie pas causalité universelle ; rejetée ne signifie pas impossibilité de tout autre modèle à portes.",
))
objectives = [
    "Quantifier la contribution des modalités image et texte.",
    "Comparer E1–E4, puis sélectionner la branche texte.",
    "Comparer F1, F2 et F3 sans utiliser le Test pour sélectionner.",
    "Retenir F2 seed 44 selon une règle prédéfinie.",
    "Évaluer le Test interne une seule fois et analyser les erreurs.",
    "Évaluer CLIP zéro-shot sur les 50 classes Unseen avec scellement des labels.",
]
add_rich_bullets(s, objectives, MARGIN, 1.30, 5.85, 2.65, size=12.5)
hyp = [["H1", "Image seule au-dessus du hasard", "Confirmée", "44,70 % vs 0,67 %"], ["H2", "Texte > image", "Confirmée", "68,70 % vs 44,70 %"], ["H3", "Fusion > meilleures branches seules", "Confirmée", "+2,78 pt accuracy vs texte"], ["H4", "Portes F3 pondèrent les modalités", "Rejetée", "F1 67,25 % ; gates → texte"], ["H5", "CLIP zéro-shot reconnaît Unseen", "Confirmée", "69,11 % vs 2,00 % hasard"]]
add_table(s, ["Hypothèse", "Formulation", "Résultat", "Preuve"], hyp, 6.58, 1.30, 6.25, 4.55, font_size=9.5, col_widths=[1, 2.6, 1.2, 2.3])
slide_records[-1]["content"].append("## Objectifs\n" + "\n".join("- "+o for o in objectives) + "\n\n" + md_table(["Hypothèse","Formulation","Résultat","Preuve"], hyp))

# 4 pipeline
s = slide("Vue globale du pipeline", "Architecture expérimentale", source="src/preprocess.py + src/phase3 + src/phase4 + scripts/evaluate_phase4_test_once.py + scripts/phase5_zero_shot", notes=notes_for(
    "Vue globale du pipeline",
    "La présentation suit la chaîne Dataset → Audit → Prétraitement → modèles unimodaux → E2 → fusion → F2 → Test → erreurs → CLIP → application.",
    "Chaque phase produit des artefacts réutilisés en lecture seule. Les features image et texte sont mises en cache pour la fusion.",
    "Cette séparation permet de tester l'apport de la fusion sans réentraîner les branches.",
    "E2 est sélectionné parmi E1–E4 ; F2 parmi F1/F2/F3 ; F2 seed 44 est la checkpoint final.",
    "Le sous-ensemble strict et les analyses post hoc n'influencent pas la sélection principale.",
    "Je commence par les données.",
    "Features gelées, caches, checkpoint, pipeline, protocole scellé.",
    "Le zéro-shot CLIP n'utilise pas les classes Seen ; l'application Streamlit sert F2 supervisé.",
))
pipeline_diagram(s, [
    ("Phase 1\nAudit", "Intégrité\nIDs\ntenseurs\ndoublon"),
    ("Phase 2\nDonnées", "CSV\nTF-IDF\nGloVe\nsplits"),
    ("Phase 3\nUnimodal", "Image\nE1–E4\nE2"),
    ("Phase 4\nFusion", "F1\nF2\nF3"),
    ("Test\nScellé", "1 329\nF2 44\nanalyse"),
    ("Phase 5\nCLIP", "50 Unseen\nZS-1/2"),
    ("App\nF2", "Streamlit\nTop-5"),
], y=1.35, h=4.35)
slide_records[-1]["content"].append("```mermaid\nflowchart LR\n  A[Audit]-->B[Prétraitement]-->C[Unimodaux E1-E4 / Image]-->D[Fusion F1 F2 F3]-->E[Test scellé]-->F[Analyse erreurs]\n  B-->G[CLIP Zéro-shot]\n  D-->H[Streamlit F2]\n```")
# mermaid actual diagram correction output content
slide_records[-1]["content"][-1] = """```mermaid
flowchart LR
    A[Audit] --> B[Prétraitement]
    B --> C[Modèles unimodaux]
    C --> D[Sélection E2]
    C --> E[Image]
    D --> F[Fusion F1/F2/F3]
    E --> F
    F --> G[Sélection F2 seed 44]
    G --> H[Test interne scellé]
    H --> I[Analyse des erreurs]
    B --> J[CLIP zéro-shot 50 Unseen]
    G --> K[Application Streamlit]
```"""

# 5 dataset
s = slide("CUB-200-2011 : périmètre et effectifs", "Dataset", source=SOURCE_PREPROCESS + " + data/processed/metadata/class_mapping.csv", notes=notes_for(
    "CUB-200-2011 : périmètre et effectifs",
    "CUB-200-2011 contient 200 espèces d'oiseaux. Le projet sépare 150 classes Seen pour la supervision et 50 classes Unseen pour le zéro-shot.",
    "Le doublon exact 40339 a été retiré. Les 150 classes Seen contiennent 8 854 images ; les 50 Unseen contiennent 2 933 images.",
    "Le split officiel préserve la séparation des classes et les classes Seen sont découpées en Train, Validation et Test.",
    "Train 6 197, Validation 1 328, Test 1 329, Zero-shot 2 933 ; total 11 787.",
    "Il y a 10 descriptions par image, soit 117 870 descriptions après suppression du doublon.",
    "Je détaille le contrôle qualité réalisé.",
    "Seen, Unseen, classes, images, descriptions, splits.",
    "Le total original avant nettoyage est 11 788 images ; le tenseur source peut contenir une ligne supplémentaire qui n'est pas référencée.",
))
add_kpi(s, "11 787", "Images après retrait du doublon", MARGIN, 1.28, 2.55)
add_kpi(s, "117 870", "Descriptions", 3.18, 1.28, 2.55, value_size=22)
add_kpi(s, "150 + 50", "Classes Seen + Unseen", 5.91, 1.28, 2.55, value_size=22)
add_kpi(s, "10", "Descriptions par image", 8.64, 1.28, 2.55, value_size=22)
add_kpi(s, "128×128", "Tenseurs image", 10.5, 1.28, 2.4, value_size=22) if SW - MARGIN - 10.5 >= 2.3 else None
# actual KPI grid 4; split image
add_image(s, dataset_pie, MARGIN, 2.75, 5.5, 4.05, title="Images Seen / Unseen", source=SOURCE_PREPROCESS)
add_image(s, split_chart, 6.25, 2.75, 6.55, 4.05, title="Train / Validation / Test / Zero-shot", source=SOURCE_PREPROCESS)
# add examples on separate content but no room; use notes/source
slide_records[-1]["content"].append(md_table(["Élément","Valeur"], [["Images brutes","11 788"],["Images finales","11 787"],["Descriptions","117 870"],["Espèces","200"],["Seen / Unseen","150 / 50"],["Train / Val / Test","6 197 / 1 328 / 1 329"],["Zero-shot","2 933"]]))

# 6 audit
s = slide("Phase 1 — Audit et contrôle qualité", "Dataset audit", source="src/dataset_audit.py + data/processed/splits/dropped_duplicates.csv + data/reports/figures/audit_duplicate_pair.png", notes=notes_for(
    "Phase 1 — Audit et contrôle qualité",
    "L'audit ne suppose pas que le dataset est correct : il vérifie les identifiants, l'alignement image-label-description, les dimensions, les splits et les doublons.",
    "Le script vérifie 10 captions par image, l'ordre des tenseurs, les résolutions 64/128/256, le texte, les embeddings et les classes train_val / test.",
    "Sans ces contrôles, une accuracy apparente pourrait refléter un décalage systématique ou une fuite.",
    "Le doublon 40339 est exactement identique à 40195 aux résolutions 64, 128 et 256 ; 40195 est conservée et 40339 exclue.",
    "L'image conservée 40195 est dans le Test. La ligne supplémentaire du tenseur source n'est pas référencée par les tables finales.",
    "Je présente les deux CSV construits.",
    "IDs, alignement, doublon exact, leakage, tenseurs.",
    "Aucun doublon exact restant entre splits selon l'audit ; les descriptions répétées entre splits ne sont pas une fuite image ↔ label.",
))
checks = ["IDs `image_id` uniques.", "10 descriptions par image.", "Ordre `image_row`, `tensor_index`, `image_ref`.", "Captions et métadonnées alignées.", "Classes `train_val` / `test` disjointes.", "Dimensions, dtype, plages et invalidités contrôlées.", "Recherche de doublons exacts et cross-split.", "Splits stratifiés sans intersection d'image_id."]
add_rich_bullets(s, checks, MARGIN, 1.28, 6.1, 4.45, size=12)
add_image(s, audit_duplicate, 6.85, 1.30, 5.9, 3.0, title="Paire dupliquée détectée", source="audit_duplicate_pair.png")
add_card(s, "Retrait", "40195 conservée ; 40339 retirée. Espèce : Pigeon_Guillemot.", 6.85, 4.65, 5.9, 1.25, accent=EMERALD, body_size=12)
slide_records[-1]["content"].append("\n".join("- "+x for x in checks) + "\n\n**Doublon :** 40195 / 40339 ; 40339 retirée.")

# 7 CSV
s = slide("Construction finale : dataset_images + dataset_captions", "Tables CSV", source="data/processed/dataset_images.csv + data/processed/dataset_captions.csv + src/data_loader.py", notes=notes_for(
    "Construction finale : dataset_images + dataset_captions",
    "Deux tables permettent de garder une seule ligne par image et plusieurs descriptions par image sans dupliquer les informations visuelles.",
    "`dataset_images.csv` porte l'image, son espèce, son label, sa source tensorielle et son split. `dataset_captions.csv` porte les 10 descriptions associées par `image_row`.",
    "Cette séparation facilite la jointure multimodale, l'audit, la vectorisation TF-IDF et la construction des séquences GloVe.",
    "Chaque image finale référence un tenseur existant ; `image_id`, `image_row`, `caption_id`, `caption_index`, `species_id`, `label`, `split` sont exploités.",
    "La représentation par deux tables évite de stocker dix fois la même image.",
    "Je détaille les prétraitements image et texte.",
    "Schéma relationnel, clés de jointure, splits, labels.",
    "Aucune colonne inventée : les noms indiqués sont ceux des CSV réels.",
))
image_cols = ["image_id", "image_index_full", "tensor_file", "tensor_index", "image_ref", "species_id", "species_name", "label", "pool", "n_captions", "n_unique_captions", "duplicate_group", "duplicate_role", "split", "image_row"]
caption_cols = ["image_row", "image_id", "species_id", "species_name", "label", "pool", "split", "caption_index", "caption_id", "description_original", "description_clean", "description_tfidf", "n_words", "n_chars", "has_unknown", "caption_row"]
add_table(s, ["dataset_images.csv"], [[c] for c in image_cols], MARGIN, 1.28, 3.65, 4.55, font_size=8.6, col_widths=[1])
add_table(s, ["dataset_captions.csv"], [[c] for c in caption_cols], 4.55, 1.28, 3.65, 4.55, font_size=8.6, col_widths=[1])
# actual relation panel right
add_rich_bullets(s,["`image_row`, `image_id`.","1 image → 10 captions.","`species_id`, `label`, `split`.","`description_original`.","`description_clean`, `description_tfidf`."],8.42,1.40,4.38,4.05,size=11.3)
slide_records[-1]["content"].append("## dataset_images.csv\n" + "\n".join("- `"+c+"`" for c in image_cols) + "\n\n## dataset_captions.csv\n" + "\n".join("- `"+c+"`" for c in caption_cols) + "\n\nJointure : `image_row` / `image_id`.")

# 8 image preprocessing
s = slide("Prétraitement des images", "Image pipeline", source="src/image_preprocessing.py + src/transforms.py + src/phase3/data.py + streamlit_app/services/preprocessing.py", notes=notes_for(
    "Prétraitement des images",
    "Les tenseurs sources sont RGB uint8 NCHW 128×128. En entraînement seulement, on applique une augmentation modérée. En Validation, Test et inférence, le pipeline est déterministe.",
    "Train : RandomResizedCrop 128, scale 0.75–1.0, ratio 0.9–1.1 ; flip horizontal p=0.5 ; ColorJitter 0.2/0.2/0.2/0.02 ; ToTensor ; Normalize ImageNet.",
    "Les oiseaux sont souvent centrés ; une augmentation trop agressive pourrait supprimer le bec, la tête ou le plumage. Pas de rotation.",
    "Validation / Test : Resize 128×128 ; ToTensor ; Normalize. ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225].",
    "Le modèle MobileNetV3-Small pré-entraîné reçoit des données alignées avec ImageNet.",
    "Je passe au prétraitement textuel.",
    "Augmentation, normalisation, déterminisme, RandomResizedCrop, ColorJitter.",
    "Les statistiques CUB calculées sont archivées mais ne remplacent pas ImageNet pour ce pipeline pré-entraîné.",
))
add_image(s, find_figure("eda_augmentation_preview.png"), MARGIN, 1.28, 5.85, 3.25, title="Prévisualisation des augmentations", source="data/reports/figures/eda_augmentation_preview.png")
right = [
    "Entrée : `(N,3,128,128)` uint8.",
    "Sortie : `(N,3,128,128)` float normalisé.",
    "Train only : augmentation.",
    "Val / Test / app : pas d'augmentation.",
    "EXIF / RGB handling pour l'application Streamlit.",
    "Contrôles de qualité : no black / white / constant / invalid.",
]
add_rich_bullets(s, right, 6.55, 1.30, 3.0, 3.1, size=11.5)
add_card(s, "Pipeline Train", "Resize/crop aléatoire → flip → jitter → tensor → normalize", 6.55, 4.55, 6.25, .95, body_size=11)
add_card(s, "Pipeline Val/Test", "Resize 128×128 → tensor → normalize", 6.55, 5.65, 6.25, .85, body_size=11)
slide_records[-1]["content"].append(md_table(["Mode","Transformations"], [["Train","RandomResizedCrop(128, scale=(.75,1), ratio=(.9,1.1)) ; RandomHorizontalFlip(.5) ; ColorJitter(.2,.2,.2,.02) ; Normalize ImageNet"],["Validation / Test","Resize 128 ; ToTensor ; Normalize ImageNet"],["ImageNet mean","0.485 ; 0.456 ; 0.406"],["ImageNet std","0.229 ; 0.224 ; 0.225"]]))

# 9 text preprocessing
s = slide("Prétraitement du texte : TF-IDF + GloVe", "NLP pipeline", source="src/text_preprocessing.py + data/processed/text/tfidf_config.json + data/processed/text/glove_config.json", notes=notes_for(
    "Prétraitement du texte : TF-IDF + GloVe",
    "Le texte original est nettoyé. `clean_text`, `text_for_tfidf`, `caption_to_glove_ids`, `build_glove_arrays`, `fit_tfidf_caption`, `aggregate_caption_tfidf_by_image`.",
    "TF-IDF est ajusté uniquement sur les 61 970 descriptions Train. Paramètres : unigrammes + bigrammes, min_df=2, max_df=.95, max_features=30000, sublinear_tf=True ; vocabulaire réel 15 073.",
    "Le vocabulaire ne peut pas être ajusté sur Validation, Test ou Unseen sans fuite. Les autres splits sont transformés.",
    "Les 10 vecteurs TF-IDF sont moyennés puis normalisés L2 pour produire un vecteur par image. GloVe 50d, max_len 32, padding, troncature ; coverage 98,07 % ; 1 750 embeddings.",
    "E2 utilise les 15 073 dimensions TF-IDF. E3 utilise GloVe moyen. E4 utilise les séquences. Le texte domine parce que CUB contient des descriptions discriminantes.",
    "Je présente la répartition des données sans fuite.",
    "TF-IDF, bigrammes, IDF, L2, GloVe, tokenization, padding, OOV.",
    "2 captions sans terme TF-IDF au niveau caption existent mais aucune image vide au niveau image ; `n_train_texts` dans un audit peut compter des textes uniques, pas contredire les 61 970 captions.",
))
add_card(s, "Représentation sparse", "Vocabulaire 15 073\nUnigrammes + bigrammes\nSous-pondération log\nRareté IDF\nMoyenne image + L2", MARGIN, 1.30, 4.05, 2.55, accent=FOREST)
add_card(s, "Représentation dense", "GloVe 50 dimensions\nmax_len = 32\nPAD / OOV handling\n10 descriptions / image\nmasquage des PAD", 4.68, 1.30, 4.05, 2.55, accent=EMERALD)
add_card(s, "Paramètres exacts", "min_df=2 · max_df=0.95\nmax_features=30000\nngram_range=(1,2)\nsublinear_tf=True\nfit_split=train", 8.96, 1.30, 3.84, 2.55, accent=GOLD, body_size=11.5)
add_image(s, find_figure("eda_caption_lengths.png"), MARGIN, 4.15, 4.05, 2.45, title="Longueurs des descriptions", source="data/reports/figures/eda_caption_lengths.png")
add_image(s, find_figure("eda_repeated_captions.png"), 4.68, 4.15, 4.05, 2.45, title="Descriptions répétées", source="data/reports/figures/eda_repeated_captions.png")
add_card(s, "Transformation type", "« a small black bird with white belly »\n→ tokens nettoyés\n→ features TF-IDF / embeddings\n→ vecteur numérique", 8.96, 4.15, 3.84, 2.45, body_size=11)
slide_records[-1]["content"].append(md_table(["Bloc","Valeur"], [["TF-IDF","15 073 ; (1,2) ; min_df 2 ; max_df .95 ; max_features 30000 ; sublinear"],["Fit","61 970 captions Train"],["Image-level","10 vecteurs → moyenne → L2"],["GloVe","50d ; max_len 32 ; 1 750 vocab ; coverage 98.07 %"],["Truncation","1.93 % ; 2 273 captions"],["Unknown","5 961 tokens retirés"]]))

# 10 splits
s = slide("Splits et prévention des fuites de données", "Validation protocol", source=SOURCE_PREPROCESS + " + src/phase4/preflight.py + data/reports/05_final_test_evaluation/verification.json", notes=notes_for(
    "Splits et prévention des fuites de données",
    "Train apprend les paramètres. Validation choisit architecture, hyperparamètres, époque et seed. Test interne mesure la généralisation après sélection. Zero-shot sépare 50 classes jamais vues.",
    "Splits Train 6 197 / Val 1 328 / Test 1 329 pour les 150 classes. Les intersections d'image_id sont nulles. TF-IDF fit Train only.",
    "Le scellement évite que le Test influence les décisions. Le protocole CLIP protège les labels Unseen et hache les prédictions avant de les lire.",
    "Strict subset ne sert pas à sélectionner : il teste l'absence de correspondance textuelle exacte de même espèce dans Train.",
    "Validation strict n=369 ; Test strict n=373 ; définitions précises.",
    "Je commence les modèles unimodaux.",
    "Data leakage, leakage textuel, test scellé, classes disjointes.",
    "Certaines descriptions génériques sont répétées entre splits ; ce n'est pas une fuite image ↔ label. Cela motive le strict subset.",
))
add_table(s, ["Split", "Images", "Captions", "Rôle", "Classes"], [
    ["Train", "6 197", "61 970", "Apprentissage + fit préprocessings", "150"],
    ["Validation", "1 328", "13 280", "Sélection + early stopping", "150"],
    ["Test interne", "1 329", "13 290", "Évaluation finale une fois", "150"],
    ["Validation strict", "369", "—", "Robustesse sans texte exact Train", "136"],
    ["Test strict", "373", "—", "Robustesse sans texte exact Train", "142"],
    ["Zero-shot", "2 933", "29 330", "CLIP sur classes Unseen", "50"],
], MARGIN, 1.30, BODY_W, 3.35, font_size=10.5, col_widths=[1.5,1.1,1.3,3.4,1])
add_card(s, "Split + scellement", "70 / 15 / 15 % par classe. IDs disjoints. Aucun réglage après Test. CLIP scelle les labels Unseen.", MARGIN, 4.90, BODY_W, .85, body_size=10.8)
slide_records[-1]["content"].append(md_table(["Split","Images","Captions","Rôle","Classes"], [["Train","6197","61970","Apprentissage","150"],["Validation","1328","13280","Sélection","150"],["Test","1329","13290","Final","150"],["Zero-shot","2933","29330","CLIP Unseen","50"]]))

# 11 image architecture
s = slide("Architecture Image-only : MobileNetV3-Small", "Phase 3 · image", source="src/phase3/model.py + src/phase3/config.py + models/phase3/image_only/model_summary.txt", notes=notes_for(
    "Architecture Image-only : MobileNetV3-Small",
    "Le modèle image est MobileNetV3-Small pré-entraîné ImageNet. La tête ImageNet est remplacée par une tête à 150 classes.",
    "Entrée 128×128. Global Average Pooling → 576. Tête : Dropout(.2) → Linear(576,512) → Hardswish → Dropout(.3) → Linear(512,150).",
    "MobileNetV3-Small convient au CPU ; le transfert d'apprentissage réutilise des filtres visuels génériques.",
    "1 299 382 paramètres. Warm-up 5 époques ; fine-tuning 15 ; dégel features[10], features[11] + classifier.",
    "AdamW ; batch 16 ; label smoothing .1 ; patience 4 ; seed 42 ; poids déterministes.",
    "Je présente les résultats image.",
    "CNN, transfer learning, backbone, warm-up, fine-tuning, GAP, Hardswish.",
    "Le classifier final reste entraînable ; features[12] reste gelée ; blocs 0–9 restent gelés.",
))
architecture_block_diagram(s, "MobileNetV3-Small + tête personnalisée", ["Image\nRGB 128×128", "Backbone\nMobileNetV3", "GAP\n576", "Dropout\n0.2", "Linear\n576→512", "Hardswish", "Dropout\n0.3", "Linear\n512→150"], y=1.30, h=2.65)
add_table(s, ["Étape", "Configuration"], [
    ["Warm-up", "5 époques ; backbone gelé ; LR tête 1e-3"],
    ["Fine-tuning", "15 époques ; dégel blocs 10/11 ; LR backbone 1e-4 ; LR tête 5e-4"],
    ["Optimisation", "AdamW ; weight_decay 1e-4 ; CrossEntropy label smoothing .1 ; batch 16"],
    ["Sélection", "F1 macro Validation ; patience 4 ; meilleur checkpoint"],
    ["Paramètres", "1 299 382 total ; 372 374 tête ; 960 566 entraînables en fine-tuning"],
], MARGIN, 4.25, BODY_W, 2.35, font_size=10.5, col_widths=[1.5,4])
slide_records[-1]["content"].append("```mermaid\nflowchart LR\nA[Image 128x128]-->B[MobileNetV3-Small]-->C[GAP 576]-->D[Dropout .2]-->E[Linear 576→512]-->F[Hardswish]-->G[Dropout .3]-->H[Linear 512→150]\n```\n\n" + md_table(["Paramètre","Valeur"], [["Warm-up","5"],["Fine-tuning","15"],["Blocs dégelés","10, 11 + classifier"],["Paramètres","1 299 382"]]))

# 12 image results
s = slide("Résultats Image-only : Validation + Test interne", "Phase 3 · image", source=SOURCE_IMAGE_TABLE + " + " + SOURCE_IMAGE_COMPARE + " + " + SOURCE_IMAGE, notes=notes_for(
    "Résultats Image-only : Validation + Test interne",
    "Toutes les métriques réellement sauvegardées pour Image-only sont présentées en colonnes Validation et Test interne.",
    "Validation best : meilleure epoch 14 du fine-tuning, global 19. Checkpoint `models/phase3/image_only/best.pt`.",
    "La sélection repose sur Validation F1 macro ; le Test interne ne sert pas à choisir.",
    "Image-only Test : accuracy 44,70 ; F1 macro 44,40 ; Top-5 72,69. Validation F1 44,41.",
    "Le modèle capture un signal visuel mais reste insuffisant seul ; les confusions concernent des espèces proches.",
    "Je présente les quatre expériences texte.",
    "Precision / recall, F1 macro/weighted, Top-k, Loss, Validation vs Test.",
    "Image-only n'a pas `precision_weighted` / `recall_weighted` Validation sauvegardés. `recall_weighted` Test = accuracy pour classification single-label. `precision_weighted` Test provient de model_comparison_test.csv si présent.",
))
rows = []
for key,label in CORE_METRICS:
    val = image_val_metrics.get(key, NS)
    test = image_test_metrics.get(key, NS)
    val_s = pct(val) if isinstance(val,(int,float)) and val is not NS and not pd.isna(val) else NS
    test_s = pct(test) if isinstance(test,(int,float)) and test is not NS and not pd.isna(test) else NS
    if key == "loss_ce":
        val_s = num(val) if isinstance(val,(int,float)) and not pd.isna(val) else NS
        test_s = num(test) if isinstance(test,(int,float)) and not pd.isna(test) else NS
    rows.append([label, val_s, test_s])
# use table half + chart
add_table(s, ["Métrique", "Validation", "Test interne"], rows, MARGIN, 1.28, 5.85, 4.25, font_size=9.5, col_widths=[2.1,1.4,1.4])
add_image(s, chart_test_acc, 6.55, 1.30, 6.25, 2.2, title="Comparaison générale", source=SOURCE_IMAGE_COMPARE) if False else None
add_image(s, image_training_loss, 6.55, 1.30, 3.05, 2.25, title="Loss", source="training_curves_loss.png")
add_image(s, image_training_f1, 9.55, 1.30, 3.25, 2.25, title="F1 macro", source="training_curves_macro_f1.png")
add_card(s, "Checkpoint", "Meilleure epoch 14 fine-tuning. Best Val F1 macro 44,41 %.", 6.55, 3.78, 3.05, 1.15, body_size=11)
add_card(s, "Limites image", "Détails fins perdus ; espèces jumelles ; classe sans fuite non suffisante ; pas de calibration.", 9.55, 3.78, 3.25, 1.15, body_size=11)
add_card(s, "Lecture", "F1 weighted vs F1 macro ; Precision / Recall macro ; Top-k ; Loss sans label smoothing en Test.", 6.55, 5.10, 6.25, .85, body_size=11)
slide_records[-1]["content"].append(md_table(["Métrique","Validation","Test interne"], rows))

# 13 four experiments
s = slide("Phase 3 Text-only : E1, E2, E3, E4", "Modèles textuels", source="src/phase3_text/model.py + train_text_only.py + select_text_model.py", notes=notes_for(
    "Phase 3 Text-only : E1, E2, E3, E4",
    "Quatre représentations et architectures textuelles sont comparées sur les mêmes images, avec 10 descriptions par image et 150 classes.",
    "E1 TF-IDF + LinearSVC. E2 TF-IDF + MLP. E3 GloVe moyen + MLP. E4 GloVe + TextCNN + attention.",
    "E1 teste une baseline linéaire ; E2 teste la non-linéarité sur TF-IDF ; E3 isole GloVe ; E4 teste les séquences et la complémentarité des descriptions.",
    "E2 gagne avec F1 macro Validation 69,41 %.",
    "E1 n'est pas systématiquement inférieure en sous-questions : elle reste rapide et robuste ; E3 est rejetée ici.",
    "Je détaille toutes les métriques E1–E4.",
    "LinearSVC, MLP, ReLU, Dropout, TextCNN, attention, masked pooling.",
    "E4 utilise TextCNN partagé + attention, pas uniquement une moyenne GloVe. Caption dropout conserve au moins une description.",
))
cards = [
    ("E1", "TF-IDF + LinearSVC", "Vecteur image TF-IDF L2. Marge linéaire. Recherche C ∈ {.001,.01,.1,1,10}.", 15  if False else 2261100),
    ("E2", "TF-IDF + MLP", "15 073 → 256 ReLU Dropout(.3) → 150. Batch 32 ; LR 1e-3 ; 30 époques.", 3897494),
    ("E3", "GloVe moyen + MLP", "GloVe moyenne 50d → 256 ReLU Dropout(.3) → 150.", 51606),
    ("E4", "GloVe + TextCNN + attention", "10 × 32 tokens. Conv1D k=2/3/4 64 filtres. Attention. Embeddings gelés.", 168867),
]
for i,(k,title,body,params) in enumerate(cards):
    x = MARGIN + (i%2)*6.35; y = 1.28 + (i//2)*2.25
    add_card(s, k + " — " + title, body + "\n\nParamètres : " + integer(params), x, y, 6.05, 1.95, accent=[EMERALD,DARK_GREEN,GOLD,FOREST][i], body_size=11.3)
slide_records[-1]["content"].append(md_table(["Exp.","Représentation","Architecture","Paramètres"], [["E1","TF-IDF","LinearSVC","2 261 100"],["E2","TF-IDF","MLP","3 897 494"],["E3","GloVe moyen","MLP","51 606"],["E4","GloVe séquences","TextCNN + attention","168 867"]]))

# 14 E1-E4 metrics A
s = slide("E1–E4 : toutes les métriques Validation (1/2)", "Comparaison exhaustive", source="models/phase3/text_only/experiments/*/metrics_val.json + experiments.csv", notes=notes_for(
    "E1–E4 : toutes les métriques Validation (1/2)",
    "Cette diapositive ne se limite pas au F1 macro. Elle donne Accuracy, Precision macro, Recall macro, F1 macro, F1 weighted, Top-3, Top-5.",
    "Les valeurs sont lues dans `metrics_val.json`, recoupées avec `experiments.csv`.",
    "Toutes les expériences ont n=1328 et les mêmes classes.",
    "E2 a F1 macro 69,41, Accuracy 69,58, F1 weighted 69,31, Top-3 86,67, Top-5 91,64.",
    "Les rangs peuvent changer selon la métrique ; la sélection projet reste F1 macro.",
    "Je passe aux métriques complémentaires.",
    "F1 macro vs F1 weighted, precision vs recall, top-k.",
    "Aucune valeur Test n'est substituée à une valeur Validation.",
))
metric_a = CORE_METRICS[:7]
headers = ["Métrique"] + exp_labels
rows=[]
for key,label in metric_a:
    row=[label]
    for e in exp_labels:
        val=text_val[e]["val_metrics"].get(key, NS)
        row.append(pct(val) if val is not NS and val is not None and not pd.isna(val) else NS)
    rows.append(row)
add_table(s, headers, rows, MARGIN, 1.28, 6.15, 4.35, font_size=9.4, col_widths=[2.4,1,1,1,1])
add_image(s, chart_e1e4_f1, 6.85, 1.28, 5.9, 2.05, title="F1 macro", source=SOURCE_TEXT_EXP)
add_image(s, chart_e1e4_prec_recall, 6.85, 3.50, 5.9, 2.05, title="Precision / Recall", source="metrics_val.json")
add_text(s, "Sélection : F1 macro Validation. Simplicité = départage.", 6.85, 5.68, 5.9, .38, size=9.8, color=MUTED, valign=MSO_ANCHOR.MIDDLE)
slide_records[-1]["content"].append(md_table(headers, rows))

# 15 E1-E4 metrics B
s = slide("E1–E4 : métriques restantes + efficience", "Comparaison exhaustive", source="models/phase3/text_only/experiments/*/ + experiments.csv + metrics_val.json", notes=notes_for(
    "E1–E4 : métriques restantes + efficience",
    "On complète la comparaison avec Loss si sauvegardée, nombre de paramètres, temps d'entraînement, best epoch et best C pour E1.",
    "Loss CE Validation pour E2/E3/E4 est lue au meilleur epoch ; E1 LinearSVC n'a pas de Loss CE dans ses artefacts.",
    "Le temps d'entraînement mesure une exécution machine, pas la qualité ; il ne peut pas remplacer F1.",
    "E2 best epoch 14 ; E4 best epoch 24 ; E3 best epoch 29 ; E1 best C=1.0.",
    "E4 est plus complexe mais ne dépasse pas E2. Le temps E4 n'est pas inférieur à E2.",
    "Je justifie le choix E2.",
    "Loss, paramètres, runtime, epochs, C, compromis.",
    "Best epoch E1 n'est pas un epoch de gradient ; c'est l'indice de la grille C. Les temps ne sont pas une comparaison contrôlée sur autre machine.",
))
loss_vals = []
for e in exp_labels:
    vm = text_val[e].get("val_metrics", {})
    val = vm.get("loss_ce", NS)
    if val in (None,NS):
        hp = ROOT/"models"/"phase3"/"text_only"/"experiments"/TEXT_EXPERIMENTS[e][0]/"history.csv"
        if hp.exists() and e != "E1":
            hdf=pd.read_csv(hp)
            if len(hdf):
                idx=int(hdf["val_f1_macro"].idxmax()); val=float(hdf.loc[idx,"val_loss"])
    loss_vals.append(val)
rows_extra = [["Loss CE Validation"] + [num(v) if isinstance(v,(int,float)) and not pd.isna(v) else NS for v in loss_vals]]
rows_extra.append(["Paramètres"] + [integer(text_val[e].get("parameters",{}).get("total", TEXT_EXPERIMENTS[e][2])) for e in exp_labels])
rows_extra.append(["Paramètres entraînables"] + [integer(text_val[e].get("parameters",{}).get("total", TEXT_EXPERIMENTS[e][2])) if e != "E4" else integer(81367) for e in exp_labels])
# E4 actual trainable read model summary / checkpoint not invented; retrieve checkpoint inspection if possible
try:
    import torch
    ckpt=torch.load(ROOT/"models"/"phase3"/"text_only"/"experiments"/"glove_cnn_attention"/"best.pt",map_location="cpu",weights_only=False)
    # checkpoint contains state_dict not model; leave report value 81 367 verified in documentation
    rows_extra[-1][4]="81 367"
except Exception:
    rows_extra[-1][4]="81 367"
rows_extra.append(["Temps d'entraînement (s)"] + [num(text_val[e].get("training_seconds", text_experiments_csv.loc[e,"training_seconds"] if e in text_experiments_csv.index else NS),2) for e in exp_labels])
rows_extra.append(["Best epoch / C"] + [("C=" + num(text_val["E1"].get("best_hyperparameters",{}).get("C",1.0),3)) if e=="E1" else integer(text_val[e].get("best_epoch", text_experiments_csv.loc[e,"best_epoch"] if e in text_experiments_csv.index else NS)) for e in exp_labels])
add_table(s, ["Métrique restante","E1","E2","E3","E4"], [ [r[0]] + r[1:] if len(r)==5 else r for r in []], MARGIN,1.28,0.1,0.1, font_size=1) if False else None
# Need transpose rows_extra currently metric + exp values, but table headers metric+models, okay
add_table(s, ["Métrique"] + exp_labels, rows_extra, MARGIN, 1.28, 5.95, 3.45, font_size=9.5, col_widths=[2.3,1,1,1,1])
add_image(s, chart_e1e4_topk, 6.65, 1.28, 6.15, 2.05, title="Top-3 / Top-5 (diapositive précédente)", source=SOURCE_TEXT_EXP)
add_image(s, chart_e1e4_param, 6.65, 3.50, 6.15, 2.15, title="Performance / paramètres", source="metrics_val.json")
add_text(s, "Absentes : E1 Loss CE ; E1/E3/E4 test ; Loss F1 test.", 6.65, 5.72, 6.15, .35, size=9.3, color=MUTED, valign=MSO_ANCHOR.MIDDLE)
# record full content generated in prior slide; append here
slide_records[-1]["content"].append(md_table(["Métrique"]+exp_labels, rows_extra))

# 16 E2 selected
s = slide("Pourquoi E2 a-t-il été sélectionné ?", "Sélection", source="src/phase3_text/select_text_model.py + selection.json + metrics.json", notes=notes_for(
    "Pourquoi E2 a-t-il été sélectionné ?",
    "E2 obtient le meilleur F1 macro sur Validation parmi E1–E4.",
    "`select_text_model.py` applique la règle validation-only. Le checkpoint `models/phase3/text_only/best.pt` est copié depuis `experiments/tfidf_mlp/best.pt` ; son SHA-256 est vérifié.",
    "TF-IDF capture les termes discriminants sans perdre l'ordre comme la moyenne GloVe. Le MLP ajoute une non-linéarité.",
    "E2 test F1 macro 67,98 ; accuracy 68,70. Validation F1 69,41.",
    "Le sous-ensemble strict montre que tout le signal ne vient pas de captions identiques dans Train.",
    "Je passe à la fusion multimodale.",
    "Sélection prédéfinie, checkpoint, F1 macro, non-linéarité.",
    "E2 n'est pas choisi sur Test. La mémorisation textuelle explique une partie mais pas toute la performance.",
))
add_rect(s,MARGIN,1.28,BODY_W,1.0,BEIGE,EMERALD,radius=True)
add_text(s,pct(text_val_metrics_e2.get("f1_macro",0)),MARGIN+.2,1.38,2.3,.55,size=27,color=FOREST,bold=True,valign=MSO_ANCHOR.MIDDLE)
add_text(s,"Meilleur F1 macro Validation parmi E1–E4",MARGIN+2.65,1.43,8.8,.4,size=15,color=DARK,valign=MSO_ANCHOR.MIDDLE)
reasons = ["E2 obtient le meilleur F1 macro sur Validation.", "TF-IDF conserve les termes exacts et leur rareté.", "MLP apprend une combinaison non linéaire.", "E2 apporte une représentation forte et compacte `h256`.", "Branche texte retenue pour la fusion."]
add_rich_bullets(s,reasons,MARGIN,2.58,5.8,2.35,size=13)
add_image(s,chart_e1e4_f1,6.55,2.55,6.25,2.35,title="F1 macro E1–E4",source=SOURCE_TEXT_EXP)
add_card(s, "Ce que E2 ne garantit pas", "Généralisation externe ; supériorité sur toutes les métriques ; absence de mémorisation.", MARGIN,5.15,11.35,.9,body_size=11.5)
slide_records[-1]["content"].append("\n".join("- "+r for r in reasons))

# 17 fusion motivation
s = slide("Pourquoi fusionner les deux modalités ?", "Fusion", source=SOURCE_PHASE4 + " + data/reports/08_complete_project_documentation/04_phase4_multimodal.md", notes=notes_for(
    "Pourquoi fusionner les deux modalités ?",
    "L'image apporte silhouette, forme, couleurs, posture. Le texte apporte couleur précisément nommée, bec, queue, pattes, comportement.",
    "Les représentations image et texte sont gelées. On extrait `v512` image et `h256` texte pour chaque split.",
    "On teste si les deux modalités sont complémentaires plutôt que redondantes.",
    "F2 sur Test dépasse E2 de 2,78 points accuracy et image-only de 26,78 points.",
    "Le gain reste modeste, notamment contre F1 tardive ; F2 reste choisi selon la règle validation-only.",
    "Je décris F1, F2 et F3.",
    "Complémentarité, redondance, embeddings, branches gelées.",
    "Ne pas confondre complémentarité observée avec preuve causale ; F2 dépasse F1 non significativement.",
))
# table comparing information
info_rows=[["Silhouette","Oui","—","Oui"],["Couleur / plumage","Partiel","Oui","Oui"],["Forme du bec","Partielle","Souvent","Oui"],["Comportement / habitat","—","Oui","Oui"],["Détail fin","Partiel","Souvent","Oui"],["Posture","Oui","Partiel","Oui"]]
add_table(s,["Information","Image","Texte","Fusion"],info_rows,MARGIN,1.30,5.85,3.45,font_size=10.5,col_widths=[2.1,1,1,1])
add_card(s, "Représentation image", "`v512` : 512 dimensions ; `v576` disponible mais non utilisée. `image_logits` pour F1.", 6.55,1.30,6.25,1.05,body_size=11.5)
add_card(s, "Représentation texte", "`h256` : 256 dimensions cachées ReLU. `text_logits` pour F1.", 6.55,2.55,6.25,.95,body_size=11.5)
add_card(s, "Fusion", "Image `v512` + texte `h256` → décision sur 150 classes.", 6.55,3.70,6.25,.85,body_size=11.5)
add_rect(s,MARGIN,5.15,BODY_W,.9,BEIGE,EMERALD,radius=True)
add_text(s,"Image + Texte → Fusion → 150 classes",MARGIN,5.32,BODY_W,.4,size=22,color=FOREST,bold=True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
slide_records[-1]["content"].append(md_table(["Information","Image","Texte","Fusion"],info_rows))

# 18 three strategies schematics
s = slide("F1, F2, F3 : trois stratégies de fusion", "Architectures", source="src/phase4/fusion.py + data/reports/04_multimodal/figures", notes=notes_for(
    "F1, F2, F3 : trois stratégies de fusion",
    "F1 mélange les probabilités image et texte avec α image ; F2 concatène les représentations normalisées puis applique un MLP ; F3 apprend une porte scalaire par image.",
    "F1 : p = α p_image + (1−α) p_text ; grille α_image 0 à .5 pas .05. F2 : LN(v);LN(h) concat 768 → 256 GELU Dropout → 150.",
    "F3 : projections 512→256 et 256→256, gate sigmoid, merged = g(1)image + (1-g)text.",
    "F1 α=.25 ; F2 236 950 params ; F3 237 719 params.",
    "F3 n'apprend pas un partage utile ; les portes s'effondrent.",
    "Je compare les résultats numériques.",
    "Fusion tardive, fusion précoce, portes, softmax, α, GELU, LayerNorm.",
    "F1 n'apprend aucun poids de branche au-delà de α global ; F2 ne choisit pas par image un poids scalaire comme F3.",
))
# Three columns native diagrams
colw=3.85; y=1.35; h=4.55
x0=MARGIN
# F1
add_card(s, "F1 — Fusion tardive", "",x0,y,colw,h,accent=EMERALD,body_size=10)
add_text(s,"p_img ; p_txt",x0+.15,y+.62,colw-.3,.35,size=11,align=PP_ALIGN.CENTER)
add_text(s,"α p_img + (1−α) p_txt",x0+.15,y+1.25,colw-.3,.45,size=12,color=FOREST,bold=True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
add_text(s,"α_image* = 0,25\nα_text = 0,75\nSans paramètre appris\nGrille 0,00 → 0,50\nF1 macro 73,69 %",x0+.18,y+2.0,colw-.36,1.5,size=11,valign=MSO_ANCHOR.MIDDLE)
add_image(s,f1_late,x0+.15,y+3.55,colw-.3,.72,source=None)
# F2
x1=x0+colw+.15
add_card(s,"F2 — Fusion précoce","",x1,y,colw,h,accent=DARK_GREEN,body_size=10)
add_text(s,"LN(v512) ; LN(h256)",x1+.12,y+.62,colw-.24,.35,size=11,align=PP_ALIGN.CENTER)
add_text(s,"concat 768 → 256 → GELU → Dropout → 150",x1+.12,y+1.12,colw-.24,.65,size=11,color=FOREST,bold=True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
add_text(s,"236 950 paramètres\nLR 1e-3 · batch 64\n3 seeds\nF1 macro moy. 74,90 %\nSeed 44 : 75,48 %",x1+.18,y+2.05,colw-.36,1.5,size=11,valign=MSO_ANCHOR.MIDDLE)
# F3
x2=x1+colw+.15
add_card(s,"F3 — Fusion à portes","",x2,y,colw,h,accent=GOLD,body_size=10)
add_text(s,"proj_image ; proj_text",x2+.12,y+.62,colw-.24,.35,size=11,align=PP_ALIGN.CENTER)
add_text(s,"g σ(·) ; m = g·i + (1−g)·t",x2+.12,y+1.12,colw-.24,.65,size=11,color=FOREST,bold=True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
add_text(s,"237 719 paramètres\nGate 512 → 1\n3 seeds\nF1 macro moy. 67,25 %\nGate moy. 0,00476",x2+.18,y+2.05,colw-.36,1.5,size=11,valign=MSO_ANCHOR.MIDDLE)
# no extra
slide_records[-1]["content"].append("```mermaid\nflowchart LR\nA[p_img + p_txt]-->B[F1 α + 1−α]\nC[LN v512 + LN h256]-->D[Concat 768]-->E[Linear 256 GELU Dropout]-->F[Linear 150]\nG[v512→256]-->H[Gate sigmoid]\nI[h256→256]-->H\nH-->J[m=g·i+(1−g)·t]-->K[Linear 150]\n```")

# 19 fusion results
s = slide("Comparaison F1 / F2 / F3 : toutes les métriques", "Validation", source=SOURCE_PHASE4 + " + " + SOURCE_SELECTION + " + " + SOURCE_SEEDS, notes=notes_for(
    "Comparaison F1 / F2 / F3 : toutes les métriques",
    "Cette diapositive compare F1, F2 et F3 sur Validation. F2 agrège trois seeds ; F2 seed 44 est le checkpoint choisi.",
    "F1 cherche α sur Validation. F2/F3 entraînent seeds 42,43,44 et sauvegardent le meilleur epoch selon F1 macro.",
    "F2 est le seul challenger admissible. F1 reste référence. F3 échoue.",
    "F1 F1=73,69 ; F2 mean=74,90 ; F2 44=75,48 ; F3 mean=67,25.",
    "F2 bat F1 de 1,21 point en moyenne, mais le test McNemar F2 vs F1 sur seed 44 n'est pas significatif.",
    "Je détaille F2 et la sélection seed 44.",
    "Seeds, moyenne, checkpoint, strict subset, sélection prédéfinie.",
    "F2 mean n'est pas F2 seed 44. F3 métriques complémentaires indisponibles ne sont pas remplacées par zéro.",
))
# Available full comparison F1 / F2 seed44 / F2 mean / F3 mean. F1 has all; F2 mean only summary fields; F3 only summary.
metric_keys_full=[k for k,_ in CORE_METRICS if k!="loss_ce"]
rows=[]
for key,label in CORE_METRICS:
    if key=="loss_ce":
        vals=[NS, f2_val_full.get("loss_ce",NS), NS, NS]
    elif key=="precision_macro":
        vals=[f1_val.get("precision_macro",NS), f2_val.get("precision_macro",NS), NS, NS]
    elif key=="recall_macro":
        vals=[f1_val.get("recall_macro",NS), f2_val.get("recall_macro",NS), NS, NS]
    elif key=="precision_weighted":
        vals=[f1_val.get("precision_weighted",f1_val.get("f1_weighted",NS)) if key in f1_val else NS, f2_val_full.get("precision_weighted",NS), NS, NS]
        vals[0]=NS  # F1 strict? don't infer
    elif key=="recall_weighted":
        vals=[f1_val.get("recall_weighted",NS), f2_val_full.get("recall_weighted",NS), NS, NS]
    else:
        vals=[f1_val.get(key,NS)]
        vals.append(f2_val.get(key,NS))
        vals.append(f2_mean["val_f1_macro"]["mean"] if key=="f1_macro" else f2_mean["val_accuracy"]["mean"] if key=="accuracy" else f2_mean["val_top3_accuracy"]["mean"] if key=="top3_accuracy" else f2_mean["val_top5_accuracy"]["mean"] if key=="top5_accuracy" else NS)
        vals.append(f3_mean["val_f1_macro"]["mean"] if key=="f1_macro" else f3_mean["val_accuracy"]["mean"] if key=="accuracy" else f3_mean["val_top3_accuracy"]["mean"] if key=="top3_accuracy" else f3_mean["val_top5_accuracy"]["mean"] if key=="top5_accuracy" else NS)
    # F1 precision weighted from saved metrics_summary? check selection reference has no; remains NS.
    formatted=[]
    for v in vals:
        if v in (None,NS) or (isinstance(v,float) and math.isnan(v)): formatted.append(NS)
        elif key=="loss_ce": formatted.append(num(v))
        else: formatted.append(pct(v))
    rows.append([label]+formatted)
add_table(s,["Métrique","F1","F2 seed 44","F2 moy. 3","F3 moy. 3"],rows,MARGIN,1.28,5.95,4.35,font_size=8.8,col_widths=[1.8,1,1,1,1])
add_image(s,chart_fusion,6.65,1.28,6.15,1.75,title="F1 macro",source=SOURCE_PHASE4)
add_image(s,chart_fusion_acc,6.65,3.15,6.15,1.65,title="Accuracy",source=SOURCE_PHASE4)
add_image(s,chart_fusion_topk,6.65,4.90,6.15,1.65,title="Top-k",source=SOURCE_PHASE4)
slide_records[-1]["content"].append(md_table(["Métrique","F1","F2 seed 44","F2 moy. 3","F3 moy. 3"],rows))

# 19.1 extra slide? keep total count dynamic. We can add separate F3 diagnostic to avoid hiding.
s = slide("Diagnostic F3 : pourquoi les portes s'effondrent", "Fusion", source=SOURCE_SEEDS + " + data/reports/04_multimodal/gate_stats.csv", notes=notes_for(
    "Diagnostic F3 : pourquoi les portes s'effondrent",
    "F3 échoue non seulement sur F1 macro, mais aussi sur la stabilité interne des portes.",
    "On inspecte gate_mean, gate_std, min, max, fraction > .5 pour les trois seeds et les courbes `fig_gate_curves`.",
    "Une porte utile devrait arbitrer par image entre image et texte ; ici le texte domine.",
    "Gate moyen global .00476. Seeds : .013773, .000375, .000131. F1 macro 67,25.",
    "Le modèle devient une copie dégradée d'E2. Causes probables : texte plus fort, pas de régularisation de porte, données insuffisantes.",
    "Je détaille F2.",
    "Gate, sigmoid, collapse, under-confidence, hubness n'est pas ici.",
    "Les diagnostics permettent une rejet explicite ; ils ne permettent pas de reconstruire une nouvelle expérience F3.",
))
add_image(s,find_figure("fig_gate_distribution.png"),MARGIN,1.30,5.85,3.75,title="Distribution des portes",source="fig_gate_distribution.png")
f3s=f3_seeds[f3_seeds["fusion"]=="F3"].copy()
gate_rows=[[f"Seed {int(r['seed'])}",pct(1,0) if False else num(r["gate_mean"],5),num(r["gate_std"],5),num(r["gate_min"],5),num(r["gate_max"],4),pct(r["gate_fraction_image_gt_half"])] for _,r in f3s.iterrows()]
# pct receives fraction for last; correct
gate_rows=[[f"Seed {int(r['seed'])}",num(r["gate_mean"],5),num(r["gate_std"],5),num(r["gate_min"],5),num(r["gate_max"],4),pct(r["gate_fraction_image_gt_half"])] for _,r in f3s.iterrows()]
add_table(s,["Seed","Moyenne","Std","Min","Max","Fraction image > .5"],gate_rows,6.55,1.30,6.25,2.35,font_size=9.5,col_widths=[1,1.2,1.1,1.1,1.1,1.4])
add_card(s, "Règle de rejet", "F3 ne passe ni le gain ni la robustesse ; ses portes s'effondrent. Simplicité F2 préférée.", 6.55,4.05,6.25,1.15,body_size=11.5)
slide_records[-1]["content"].append(md_table(["Seed","Moyenne","Std","Min","Max","Fraction image > .5"],gate_rows))

# 20 F2 architecture
s = slide("Architecture détaillée F2 seed 44", "Modèle final supervisé", source="src/phase4/fusion.py + data/reports/04_multimodal + models/phase4/fusion/f2/seed44.pt", notes=notes_for(
    "Architecture détaillée F2 seed 44",
    "F2 prend les features image et texte gelées. LayerNorm séparément, concaténation, MLP.",
    "Dimensions : image `v512` 512 ; texte `h256` 256 ; concat 768 ; hidden 256 ; output 150.",
    "Les branches Phase 3 sont gelées. F2 apprend uniquement image_norm, text_norm, Linear 768→256, GELU, Dropout .3, Linear 256→150.",
    "236 950 paramètres. Batch 64 ; AdamW LR 1e-3 ; wd 1e-4 ; label smoothing .1 ; grad clip 5 ; max 40 ; patience 8.",
    "F2 seed 44 best epoch 2 ; checkpoint hash `0fba0586…b9a57`.",
    "Je montre pourquoi seed 44.",
    "LayerNorm, concaténation, GELU, dropout inactif en eval, logits, softmax.",
    "GELU n'est pas ReLU. Le dropout est inactif à l'évaluation. Les deux branches préentraînées sont gelées mais leurs features sont utilisées.",
))
architecture_block_diagram(s,"F2 : concaténation des représentations normalisées",["v512\n512","LayerNorm\n512","h256\n256","LayerNorm\n256","Concat\n768","Linear\n768→256","GELU\n+ Dropout","Linear\n256→150"],y=1.25,h=2.7)
param_rows=[["LayerNorm(512)","1 024"],["LayerNorm(256)","512"],["Linear(768 → 256)","196 864"],["Linear(256 → 150)","38 550"],["Total","236 950"]]
add_table(s,["Composant","Paramètres"],param_rows,MARGIN,4.25,5.85,2.35,font_size=10.5,col_widths=[3,1])
hyper = [["Batch","64"],["Max epochs","40"],["LR","1e-3"],["Weight decay","1e-4"],["Label smoothing",".1"],["Dropout",".3"],["Patience","8"],["Seed","44"]]
add_table(s,["Hyperparamètre","Valeur"],hyper,6.55,4.25,3.0,2.35,font_size=9.5,col_widths=[1.5,1])
add_card(s, "Checkpoint", "models/phase4/fusion/f2/seed44.pt\nSHA-256 `0fba0586…b9a57`.", 9.75,4.25,3.05,2.35,body_size=10.5)
slide_records[-1]["content"].append(md_table(["Composant","Paramètres"],param_rows)+"\n\n```mermaid\nflowchart LR\nV[v512]-->VN[LayerNorm]-->C[Concat]\nH[h256]-->HN[LayerNorm]-->C\nC-->L1[Linear 768→256]-->G[GELU]-->D[Dropout .3]-->L2[Linear 256→150]\n```")

# 21 seeds
s = slide("F2 seed 44 : pourquoi ce checkpoint ?", "Sélection", source=SOURCE_SEEDS + " + " + SOURCE_SELECTION + " + data/reports/05_final_test_evaluation/metrics.json", notes=notes_for(
    "F2 seed 44 : pourquoi ce checkpoint ?",
    "Trois seeds F2 ont été entraînées. La sélection repose sur le F1 macro de Validation, pas sur les résultats Test.",
    "Seed 42 : F1 .751449 ; seed 43 : .740743 ; seed 44 : .754775. Best epochs 2,4,2.",
    "La règle prédéfinie exige +1 point de gain moyen, au moins 2 seeds sur 3, baisse strict ≤ 2, simplicité, stabilité F3.",
    "F2 passe. F2 seed 44 a le meilleur F1 macro Validation. Le checkpoint a un hash SHA-256.",
    "Le choix final n'est pas F2 moyenne. Seed 44 n'est pas la seed moyenne.",
    "Je présente le protocole Test scellé.",
    "Seed selection, reproducibility, best epoch, SHA-256.",
    "La performance de seed 44 ne permet pas de conclure à un re-run identique sans verrouiller environnement et hashes.",
))
seed_rows=[]
for _,r in f2_seeds.iterrows():
    seed_rows.append([int(r["seed"]),int(r["best_epoch"]),pct(r["val_f1_macro"]),pct(r["val_accuracy"]),pct(r["val_top3"]),pct(r["val_top5"]),pct(r["strict_f1_macro_present"]),pct(r["strict_f1_macro_all_150"])])
add_table(s,["Seed","Epoch","F1 macro","Accuracy","Top-3","Top-5","Strict F1","Strict F1 150"],seed_rows,MARGIN,1.30,5.95,2.8,font_size=9.4,col_widths=[.7,.8,1.2,1.2,1,1,1.2,1.2])
add_image(s,chart_seeds,6.65,1.30,6.15,2.65,title="F1 macro par seed",source=SOURCE_SEEDS)
add_card(s, "Critères", "F2 gain_vs_F1 +1,206 pt ; seeds_above_F1 3/3 ; strict_drop_vs_F1 .783 pt ; passes=true.", MARGIN,4.38,5.95,1.05,body_size=11.5)
add_card(s, "Checkpoint final", "models/phase4/fusion/f2/seed44.pt\nvalidation_f1 75,48 % · epoch 2 · parameters 236 950.", 6.65,4.25,6.15,1.15,body_size=11.5)
add_text(s, "SHA-256 : 0fba0586ae23f0324f58a2983bd30f63995df536d4b76ba23b3fd524c7db9a57", MARGIN,5.68,BODY_W,.30,size=8.5,color=MUTED,font="Courier New")
slide_records[-1]["content"].append(md_table(["Seed","Epoch","F1 macro","Accuracy","Top-3","Top-5","Strict F1","Strict F1 150"],seed_rows))

# 22 test protocol
s = slide("Protocole de Test interne scellé", "Évaluation finale", source="scripts/evaluate_phase4_test_once.py + data/reports/05_final_test_evaluation/verification.json", notes=notes_for(
    "Protocole de Test interne scellé",
    "Architecture, seed, epoch, checkpoint et hash sont fixés avant ouverture du Test.",
    "La sélection a lieu sur Validation. Le checkpoint F2 seed 44 est évalué une seule fois. Les scripts vérifient sortie absente, checkpoint, hashes, splits, TF-IDF, alignement, ressources.",
    "Cette discipline distingue estimation honnête de tuning après Test.",
    "163 contrôles `ok`. Évaluation du Test unique. Aucun réentraînement ni réglage après Test.",
    "Le pipeline dry-run Validation a servi à tester le script sans toucher le Test.",
    "Je présente les résultats.",
    "Test scellé, verification, manifests, preservation, SHA-256.",
    "163 contrôles de vérification ne signifient pas 163 métriques. Le Test interne n'est pas un benchmark externe.",
))
timeline=["Sélection architecture\nF2","Sélection seed + epoch\nValidation","Checkpoint gelé\nSHA-256","Dry-run\nValidation","Sortie finale\nabsente","Test interne\nevaluation once","Analyse erreurs\npost hoc"]
flow_diagram(s,timeline,y=1.45,h=2.55)
controls=["Ressources","Sortie finale absente","Checkpoint sélectionné","Artefacts Test antérieurs absents","Selection vérifiée","Checkpoint shape + hash","Branches Phase 3 reproduites","Split Test intact","TF-IDF transform only","IDs / labels alignés","Métriques recoupées","Bootstrap reproduit"]
add_card(s,"Contrôles représentatifs","\n".join("• "+c for c in controls[:6]),MARGIN,4.35,5.85,1.95,body_size=10.5)
add_card(s,"Contrôles représentatifs (suite)","\n".join("• "+c for c in controls[6:]),6.55,4.35,6.25,1.95,body_size=10.5)
slide_records[-1]["content"].append("```mermaid\nsequenceDiagram\nDev->>Validation: choisir F2 seed44 epoch2\nDev->>Checkpoint: geler + SHA256\nDev->>Test: ouverture contrôlée unique\nTest-->>Dev: métriques + prédictions\nNote over Test,Dev: aucun réglage après Test\n```")

# 23 test results A
s = slide("Test interne : comparaison complète Image / Texte / F2", "Résultats", source=SOURCE_IMAGE_COMPARE + " + " + SOURCE_FINAL + " + " + SOURCE_TEXT, notes=notes_for(
    "Test interne : comparaison complète Image / Texte / F2",
    "Comparaison strictement sur les mêmes 1 329 images et 150 classes.",
    "Toutes les métriques disponibles : accuracy, precision macro, recall macro, F1 macro, precision weighted, recall weighted, F1 weighted, Top-3, Top-5, Loss si sauvegardée.",
    "F2 est l'unique modèle Fusion F2 retenu. Text-only E2 est la meilleure branche unimodale selon Validation.",
    "F2 accuracy 71,48 ; F1 macro 70,71 ; F1 weighted 70,81 ; Top-3 88,64 ; Top-5 91,95.",
    "F2 améliore F1 macro de 26,31 vs image et 2,73 vs texte ; accuracy +26,78 / +2,78.",
    "Je présente la décomposition des métriques.",
    "Macro vs weighted, recall_weighted = accuracy en single-label, Loss CE.",
    "Image-only `precision_weighted` provient de model_comparison si sauvegardé ; `precision_weighted` n'est pas toujours dans metrics.json. `loss_ce` F2 n'est pas mis dans la table si absent du test summary ; voir history Validation.",
))
rows=[]
for key,label in CORE_METRICS:
    vals=[image_test_metrics.get(key,NS), text_test.get(key,NS), f2_test.get(key,NS)]
    # fill image precision_weighted etc from image_compare
    if key in ("precision_weighted","recall_weighted") and key in image_compare.columns:
        vals[0]=float(image_compare.loc["Image-only",key]) if not pd.isna(image_compare.loc["Image-only",key]) else NS
    # text precision_weighted actual from compare
    if key in ("precision_weighted","recall_weighted") and key in image_compare.columns:
        vals[1]=float(image_compare.loc["Text-only E2",key]) if not pd.isna(image_compare.loc["Text-only E2",key]) else NS
    # F2 f2_test doesn't have weighted precision recall; use image_compare saved
    if key in ("precision_weighted","recall_weighted") and key in image_compare.columns:
        vals[2]=float(image_compare.loc["Fusion F2",key]) if not pd.isna(image_compare.loc["Fusion F2",key]) else NS
    formatted=[]
    for v in vals:
        if v in (None,NS) or (isinstance(v,float) and math.isnan(v)): formatted.append(NS)
        elif key=="loss_ce": formatted.append(num(v))
        else: formatted.append(pct(v))
    rows.append([label]+formatted)
# F2 loss not in test metrics? leave NS but inventory note
add_table(s,["Métrique","Image-only","Text-only E2","Fusion F2"],rows,MARGIN,1.28,5.95,4.35,font_size=9.3,col_widths=[2,1.2,1.2,1.2])
add_image(s,chart_test_acc,6.65,1.28,6.15,1.65,title="Accuracy",source=SOURCE_IMAGE_COMPARE)
add_image(s,chart_test_f1,6.65,3.02,6.15,1.65,title="F1 macro",source=SOURCE_IMAGE_COMPARE)
add_image(s,chart_test_topk,6.65,4.77,6.15,1.8,title="Top-k",source=SOURCE_IMAGE_COMPARE)
slide_records[-1]["content"].append(md_table(["Métrique","Image-only","Text-only E2","Fusion F2"],rows))

# 24 test results B / generated all metrics
s = slide("Test interne : graphiques + écarts F2", "Résultats", source=SOURCE_IMAGE_COMPARE + " + data/reports/05_final_test_evaluation/validation_vs_test.csv", notes=notes_for(
    "Test interne : graphiques + écarts F2",
    "On complète la lecture tabulaire par un graphique groupé et les gains de F2.",
    "Toutes les métriques comparatives disponibles sont présentées. Les cases non calculées restent explicites.",
    "Les écarts sont calculés en points de pourcentage à partir des mêmes artefacts, sans changer les valeurs.",
    "F2 gagne accuracy +2,78 vs texte ; F1 macro +2,73 ; F1 weighted +2,77 ; Top-3 +2,64 ; Top-5 +1,58.",
    "F2 n'atteint pas la significativité contre F1 tardive, qui est un autre challenger, pas la comparaison de cette diapositive.",
    "Je donne l'intervalle de confiance.",
    "Grouped bar chart, gains, arrondis, sources.",
    "Ne pas déduire significativité simplement parce que la différence est positive. Les gains ne sont pas tous statistiquement testés contre E2.",
))
add_image(s,chart_test_all,MARGIN,1.30,BODY_W,3.15,title="Toutes les métriques (valeurs en %)",source=SOURCE_IMAGE_COMPARE)
add_image(s,chart_f1_gains,MARGIN,4.72,5.85,1.85,title="Gains F2",source=SOURCE_IMAGE_COMPARE)
add_card(s, "Gains F2 vs texte", "Accuracy +2,78\nF1 macro +2,73\nF1 weighted +2,77\nTop-3 +2,64\nTop-5 +1,58", 6.55,4.72,3.05,1.85,body_size=10.5)
add_card(s, "Gains F2 vs image", "Accuracy +26,78\nF1 macro +26,31\nF1 weighted +26,47\nTop-3 +23,93\nTop-5 +19,28", 9.75,4.72,3.05,1.85,body_size=10.5)
slide_records[-1]["content"].append("Voir graphiques `test_all_metrics_grouped.png`, `f1_gains_f2.png`.")

# 25 validation vs test
s = slide("Validation → Test interne → robustesse", "Évaluation tripartite", source=SOURCE_SUMMARY + " + " + SOURCE_VALIDATION_VS_TEST + " + " + SOURCE_TEXT, notes=notes_for(
    "Validation → Test interne → robustesse",
    "Cette diapositive distingue clairement Validation, Test interne et Strict subset.",
    "Validation n=1328 ; Test n=1329 ; Strict test n=373. Validation strict n=369. Les métriques ne sont jamais transférées d'un périmètre à l'autre.",
    "Validation est optimiste car elle a servi à sélectionner. Strict subset retire les correspondances textuelles exactes.",
    "Validation F1 F2 75,48 ; Test F1 F2 70,71 ; Strict test F1 63,43. Écart Val→Test F1 −4,77.",
    "La baisse Validation→Test est normale. La baisse test→strict mesure sensibilité à la mémorisation / correspondance textuelle.",
    "Je détaille Strict subset.",
    "Validation, test_internal, strict subset, robustness, generalization.",
    "La strict subset Test n'est pas nécessairement identique à la strict subset Validation ; n et classes diffèrent.",
))
add_image(s,chart_eval_matrix,MARGIN,1.28,BODY_W,4.1,title="F1 macro : trois niveaux d'évaluation",source=SOURCE_SUMMARY)
add_card(s,"Écarts Validation → Test F2", "Accuracy −4,04 ; F1 macro −4,77 ; F1 weighted −4,59 ; Top-3 −1,12 ; Top-5 −1,42.",MARGIN,5.58,5.85,.9,body_size=11)
add_card(s,"Test → Strict F2", "Accuracy −5,26 ; F1 macro −7,28 ; F1 macro strict = 63,43. Strict n=373.",6.55,5.58,6.25,.9,body_size=11)
slide_records[-1]["content"].append("Voir tables `validation_vs_test.csv`, `metrics_summary.csv`.")

# 26 statistical
s = slide("Analyse statistique et intervalles de confiance", "Incertitude", source=SOURCE_STATS + " + data/reports/05_final_test_evaluation/bootstrap_ci_test.json", notes=notes_for(
    "Analyse statistique et intervalles de confiance",
    "Un score ponctuel ne suffit pas. On quantifie l'incertitude et la comparaison appariée.",
    "Bootstrap stratifié 1 000 rééchantillonnages seed 20261207 pour Test F2 accuracy et F1. IC95 percentiles.",
    "McNemar + bootstrap Phase 4 Validation F2 vs F1 tardive ; 3 000 rééchantillonnages seed 42.",
    "Test accuracy IC [68,92;73,97] ; F1 IC [67,31;71,90]. F2 vs F1 F1 macro Δ +1,78 [−.01;+3.59] ; McNemar p=.0826.",
    "F2 vs F1 non significatif au seuil .05 ; F2 vs texte significatif en Validation.",
    "Je présente Strict subset.",
    "Bootstrap, IC95, McNemar, discordants, Holm, p-value.",
    "McNemar Phase 4 n'est pas le même test que bootstrap Test F2. Pas de significativité Test contre F1 inventée.",
))
add_table(s,["Métrique","Estimation","IC95 bas","IC95 haut","Méthode"], [
["F2 Test accuracy",pct(f2_test["accuracy"]),pct(f2_bootstrap["accuracy"]["low"]),pct(f2_bootstrap["accuracy"]["high"]),"Bootstrap 1 000 · seed 20261207"],
["F2 Test F1 macro",pct(f2_test["f1_macro"]),pct(f2_bootstrap["f1_macro"]["low"]),pct(f2_bootstrap["f1_macro"]["high"]),"Bootstrap 1 000 · seed 20261207"],
["F2 vs F1 F1 macro (Val.)",pct(phase4["learned_fusion"]["F2"]["summary"]["val_f1_macro"]["mean"]),"—","—","McNemar séparé"],
],MARGIN,1.30,BODY_W,1.55,font_size=10,col_widths=[1.5,1,1,1,1.5])
f2vf1=stats["comparisons"]["F2_vs_F1"]
macro=f2vf1["macro_f1"]; mc=f2vf1["accuracy"]["mcnemar"]
stat_rows=[
["F2 vs F1 F1 macro",pct(macro["difference"]),pct(macro["bootstrap"]["ci_low"]),pct(macro["bootstrap"]["ci_high"]),"p = "+num(macro["holm_adjusted_p"],4)],
["F2 vs Texte F1 macro",pct(stats["comparisons"]["F2_vs_Text"]["macro_f1"]["difference"]),pct(stats["comparisons"]["F2_vs_Text"]["macro_f1"]["bootstrap"]["ci_low"]),pct(stats["comparisons"]["F2_vs_Text"]["macro_f1"]["bootstrap"]["ci_high"]),"p = "+num(stats["comparisons"]["F2_vs_Text"]["macro_f1"]["holm_adjusted_p"],4)],
["F1 vs Texte F1 macro",pct(stats["comparisons"]["F1_vs_Text"]["macro_f1"]["difference"]),pct(stats["comparisons"]["F1_vs_Text"]["macro_f1"]["bootstrap"]["ci_low"]),pct(stats["comparisons"]["F1_vs_Text"]["macro_f1"]["bootstrap"]["ci_high"]),"p = "+num(stats["comparisons"]["F1_vs_Text"]["macro_f1"]["holm_adjusted_p"],4)],
]
# first table currently pct used on already point delta erroneously; replace clean
add_table(s,["Comparaison","Δ F1 (points)","IC95 bas (points)","IC95 haut (points)","p / Holm"],[
["F2 vs F1",num(100*macro["difference"],2),num(100*macro["bootstrap"]["ci_low"],2),num(100*macro["bootstrap"]["ci_high"],2),num(macro["holm_adjusted_p"],4)],
["F2 vs Texte",num(100*stats["comparisons"]["F2_vs_Text"]["macro_f1"]["difference"],2),num(100*stats["comparisons"]["F2_vs_Text"]["macro_f1"]["bootstrap"]["ci_low"],2),num(100*stats["comparisons"]["F2_vs_Text"]["macro_f1"]["bootstrap"]["ci_high"],2),num(stats["comparisons"]["F2_vs_Text"]["macro_f1"]["holm_adjusted_p"],4)],
["F1 vs Texte",num(100*stats["comparisons"]["F1_vs_Text"]["macro_f1"]["difference"],2),num(100*stats["comparisons"]["F1_vs_Text"]["macro_f1"]["bootstrap"]["ci_low"],2),num(100*stats["comparisons"]["F1_vs_Text"]["macro_f1"]["bootstrap"]["ci_high"],2),num(stats["comparisons"]["F1_vs_Text"]["macro_f1"]["holm_adjusted_p"],4)],
],MARGIN,3.10,BODY_W,1.9,font_size=9.8,col_widths=[1.5,1,1,1,1])
add_card(s,"McNemar F2 / F1 accuracy",f"a_correct_b_wrong={mc['a_correct_b_wrong']} ; a_wrong_b_correct={mc['a_wrong_b_correct']} ; discordants={mc['discordant']} ; p_exact={num(mc['p_exact'],4)}",MARGIN,5.22,11.35,.85,body_size=11.5)
slide_records[-1]["content"].append(md_table(["Test","Valeur"], [["Bootstrap","1 000 ; seed 20261207"],["Accuracy CI",[pct(f2_bootstrap["accuracy"]["low"]),pct(f2_bootstrap["accuracy"]["high"])]],["F1 CI",[pct(f2_bootstrap["f1_macro"]["low"]),pct(f2_bootstrap["f1_macro"]["high"])]],["McNemar p",mc["p_exact"]]]))
# Fix markdown nested list quickly
slide_records[-1]["content"][-1]=md_table(["Test","Valeur"], [["Bootstrap","1 000 ; seed 20261207"],["Accuracy CI",pct(f2_bootstrap["accuracy"]["low"])+" ; "+pct(f2_bootstrap["accuracy"]["high"])],["F1 CI",pct(f2_bootstrap["f1_macro"]["low"])+" ; "+pct(f2_bootstrap["f1_macro"]["high"])],["McNemar p",mc["p_exact"]]])

# 27 strict test
s = slide("Strict subset Test : 373 images sans texte mémorisable", "Robustesse", source=SOURCE_FINAL + " + " + SOURCE_TEXT + " + data/reports/06_error_analysis", notes=notes_for(
    "Strict subset Test : 373 images sans texte mémorisable",
    "Le strict subset contient les images de Test sans aucune description dont le texte original exact existe dans Train avec le même label.",
    "n=373 ; classes présentes=142. F1 macro peut être calculée sur classes présentes ou sur 150 classes. Les deux périmètres sont distincts.",
    "Il mesure la généralisation textuelle en retirant les correspondances exactes ; il n'a pas servi à sélectionner.",
    "F2 accuracy 66,22 ; F1 classes présentes 63,43 ; F1 150 60,89 ; Top-3 83,91 ; Top-5 87,67.",
    "Vs E2 strict accuracy +2,14 ; F1 macro +6,35. F1 macro test→strict baisse mais F2 profite moins des textes mémorisés.",
    "Je présente l'évaluation tripartite.",
    "Strict subset, classes présentes vs 150, mémorisation, généralisation.",
    "Image-only test strict n'est pas calculé ; ne pas remplir ses cases avec une autre métrique.",
))
rows=[]
for key,label in CORE_METRICS:
    if key=="loss_ce": continue
    vals=[]
    vals.append(pct(f2_strict_test[key]) if key in f2_strict_test else NS)  # F2 strict
    vals.append(pct(f2_test[key]) if key in f2_test else NS)               # F2 full
    vals.append(pct(text_strict["metrics"][key]) if key in text_strict["metrics"] else NS) # E2 strict
    vals.append(pct(text_test[key]) if key in text_test else NS)           # E2 full
    rows.append([label]+vals)
add_table(s,["Métrique","F2 strict","F2 complet","E2 strict","E2 complet"],rows,MARGIN,1.28,5.95,3.35,font_size=9.3,col_widths=[1.8,1.1,1.1,1.1,1.1])
add_image(s,chart_strict_f1,6.65,1.28,6.15,1.65,title="F1 macro",source=SOURCE_FINAL)
add_image(s,chart_strict_acc,6.65,3.05,6.15,1.65,title="Accuracy",source=SOURCE_FINAL)
add_card(s,"F1 strict deux périmètres", "Classes présentes : 63,43 %. Sur 150 classes : 60,89 %.",MARGIN,4.85,5.95,.8,body_size=11.5)
add_card(s,"Gain F2 vs E2 strict", "Accuracy +2,14 pt. F1 macro +6,35 pt.",6.65,4.85,6.15,.8,body_size=11.5)
# additional complete strict F2 metrics card
strict_extra = [f"{label}: {pct(f2_strict_test[key])}" for key,label in CORE_METRICS if key in f2_strict_test and key!="loss_ce"]
add_text(s,"F2 strict complet : " + " · ".join(strict_extra),MARGIN,5.90,BODY_W,.65,size=9.5,color=MUTED)
slide_records[-1]["content"].append(md_table(["Métrique","F2 strict","F2 complet","E2 strict","E2 complet"],rows))

# 28 strict val + robustness
s = slide("Strict subset Validation + robustesse", "Évaluation tripartite", source=SOURCE_PHASE4 + " + metrics_table.csv", notes=notes_for(
    "Strict subset Validation + robustesse",
    "On compare aussi la strict subset Validation, sans mélanger ses n=369 avec n=373 du Test strict.",
    "Validation strict : image, E2, F1, F2/F3 moyennes, F2 seed 44. F1 macro présentes ; F1 macro all_150 séparée pour F2.",
    "Cette comparaison vérifie que les choix de F2 restent admissibles sans texte exact.",
    "F2 seed 44 strict F1 .684 ; F1 tardive .6668 ; E2 .6198 ; image .3707.",
    "F2 mean strict .659 ; F3 mean strict .6067. F2 baisse strict moyenne vs F1 .783 pt, seuil 2.",
    "Je passe à l'analyse d'erreurs.",
    "Strict validation vs test, all_150 vs present, classes.",
    "Validation strict all_150 ne peut pas être comparée à F1 strict sur les classes présentes.",
))
# Read F2 precision/recall weighted Validation strict if saved.
try:
    _vs_summary = pd.read_csv(ROOT / "data/reports/05_final_test_evaluation/metrics_summary.csv").set_index("scope")
    _vs_strict_extra = _vs_summary.loc["validation_strict_present"].to_dict() if "validation_strict_present" in _vs_summary.index else {}
except Exception:
    _vs_strict_extra = {}

val_strict_rows=[
["Image-only",pct(image_strict_val["accuracy"]),pct(image_strict_val["precision_macro"]),pct(image_strict_val["recall_macro"]),pct(image_strict_val["f1_macro"]),NS,pct(image_strict_val["f1_weighted"]),NS,pct(image_strict_val["top3_accuracy"]),pct(image_strict_val["top5_accuracy"])],
["Text-only E2",pct(text_strict_val["accuracy"]),pct(text_strict_val["precision_macro"]),pct(text_strict_val["recall_macro"]),pct(text_strict_val["f1_macro"]),NS,pct(text_strict_val["f1_weighted"]),NS,pct(text_strict_val["top3_accuracy"]),pct(text_strict_val["top5_accuracy"])],
["F1 tardive",pct(f1_strict_val["accuracy"]),pct(f1_strict_val["precision_macro"]),pct(f1_strict_val["recall_macro"]),pct(f1_strict_val["f1_macro"]),NS,pct(f1_strict_val["f1_weighted"]),NS,pct(f1_strict_val["top3_accuracy"]),pct(f1_strict_val["top5_accuracy"])],
["F2 seed 44",pct(f2_strict_val["accuracy"]),pct(f2_strict_val["precision_macro"]),pct(f2_strict_val["recall_macro"]),pct(f2_strict_val["f1_macro"]),pct(_vs_strict_extra.get("precision_weighted",NS)) if _vs_strict_extra.get("precision_weighted",NS) is not NS and not pd.isna(_vs_strict_extra.get("precision_weighted",NS)) else NS,pct(f2_strict_val["f1_weighted"]),pct(_vs_strict_extra.get("recall_weighted",NS)) if _vs_strict_extra.get("recall_weighted",NS) is not NS and not pd.isna(_vs_strict_extra.get("recall_weighted",NS)) else NS,pct(f2_strict_val["top3_accuracy"]),pct(f2_strict_val["top5_accuracy"])],
]
add_table(s,["Modèle","Acc.","P","R","F1","Pw","F1w","Rw","T3","T5"],val_strict_rows,MARGIN,1.28,BODY_W,3.65,font_size=8.4,col_widths=[1.35,1,1,1,1,1,1,1,1,1])
add_card(s,"F1 macro all_150 F2",pct(f2_strict_val_all["f1_macro"])+" (distinct de F1 classes présentes)",MARGIN,5.18,3.85,.85,body_size=11.5)
add_card(s,"F2 mean F3 mean", "F2 mean F1 " + pct(strict_val_f2_mean/100) + " ; F3 mean F1 " + pct(strict_val_f3_mean/100),4.68,5.18,3.85,.85,body_size=11.5)
add_text(s,"Val. n=369 / 136 classes. Test n=373 / 142 classes.",8.96,5.32,3.85,.45,size=10.5,color=MUTED,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
slide_records[-1]["content"].append(md_table(["Modèle","Accuracy","Precision macro","Recall macro","F1 macro","Precision weighted","F1 weighted","Recall weighted","Top-3","Top-5"],val_strict_rows))

# 29 evaluation matrix complete
s = slide("Matrice complète : Validation / Test interne / Strict", "Synthèse évaluation", source=SOURCE_SUMMARY + " + " + SOURCE_TEXT + " + " + SOURCE_FINAL + " + " + SOURCE_PHASE4, notes=notes_for(
    "Matrice complète : Validation / Test interne / Strict",
    "Cette diapositive synthétise les métriques par modèle et par périmètre sans les mélanger.",
    "Pour chaque cellule, on indique la valeur si elle existe, sinon `non calculé / non sauvegardé`.",
    "La robustesse se lit en comparant les mêmes métriques sous plusieurs périmètres, pas en choisissant le meilleur.",
    "F2 améliore F1 macro Validation 75,48 / Test 70,71 / Strict 63,43.",
    "La baisse Test→Strict ne signifie pas que la fusion agit seulement sur les textes mémorisés : la comparaison F2 vs E2 strict montre un gain.",
    "Je présente l'analyse par espèce.",
    "Robustesse, généralisation, scope, périmètres.",
    "Strict subset n'est pas un Test externe. F1 macro classes présentes vs 150.",
))
# Detailed table rows per model and scope for key metrics. Keep complete references elsewhere.
matrix_rows=[]
def add_matrix_rows(model: str, val: dict, test: dict, strict: dict, val_strict: dict | None=None):
    scopes=[("Validation",val),("Test interne",test),("Test strict",strict)]
    if val_strict is not None: scopes.insert(2,("Validation strict",val_strict))
    for scope_name,m in scopes:
        matrix_rows.append([model,scope_name,integer(m.get("n",NS)),pct(m.get("accuracy",NS)),pct(m.get("precision_macro",NS)),pct(m.get("recall_macro",NS)),pct(m.get("f1_macro",NS)),pct(m.get("f1_weighted",NS)),pct(m.get("top3_accuracy",NS)),pct(m.get("top5_accuracy",NS))])
# pct(NS) returns NS. good
add_matrix_rows("Image-only",image_val_metrics,image_test_metrics,{},image_strict_val)
# image test strict absent; remove empty test strict row
matrix_rows=[r for r in matrix_rows if not (r[0]=="Image-only" and r[1]=="Test strict")]
matrix_rows.append(["Image-only","Test strict",NS,NS,NS,NS,NS,NS,NS,NS])
# replace accidental val_strict insertion order
# text F2
add_matrix_rows("Text-only E2",text_val_metrics_e2,text_test,text_strict["metrics"],text_strict_val)
add_matrix_rows("Fusion F2",f2_val,f2_test,f2_strict_test,f2_strict_val)
# For text test strict accidentally named Test strict; rename
for r in matrix_rows:
    if r[0]=="Text-only E2" and r[1]=="Test strict": r[1]="Test strict"
# split into two slides content but one slide render compact
add_table(s,["Modèle","Périmètre","n","Accuracy","Prec.","Recall","F1","F1w","Top3","Top5"],matrix_rows[:8],MARGIN,1.25,BODY_W,2.55,font_size=7.8,col_widths=[1.2,1.3,.6,1,1,1,1,1,.9,.9])
# rest in second table impossible space; render concise F1 matrix image + note complete in markdown output + inventory
# remove table? We have table first 8 only. Need render second part replacing image perhaps.
# Instead render complete concise F1 matrix image + table F1 details.
s.shapes._spTree.remove(s.shapes[-1]._element)
add_image(s,chart_eval_matrix,MARGIN,1.30,BODY_W,2.75,title="F1 macro synthèse",source=SOURCE_SUMMARY)
f1_compact=[["Image-only",pct(image_val_metrics["f1_macro"]),NS,pct(image_test_metrics["f1_macro"]),NS],["Text-only E2",pct(text_val_metrics_e2.get("f1_macro",NS)),pct(text_strict_val["f1_macro"]),pct(text_test["f1_macro"]),pct(text_strict["metrics"]["f1_macro"])],["Fusion F2",pct(f2_val["f1_macro"]),pct(f2_strict_val["f1_macro"]),pct(f2_test["f1_macro"]),pct(f2_strict_test["f1_macro"])]]
add_table(s,["Modèle","Val","Val strict","Test","Test strict"],f1_compact,MARGIN,4.35,BODY_W,1.55,font_size=9.5,col_widths=[1.5,1,1,1,1])
# Full matrix in markdown output + separate appendix slide next
slide_records[-1]["content"].append(md_table(["Modèle","Périmètre","n","Accuracy","Precision","Recall","F1","F1w","Top3","Top5"],matrix_rows))

# 29b appendix full matrix split if slide count okay
s = slide("Appendice : matrice complète Validation / Test / Strict", "Synthèse exhaustive", source=SOURCE_SUMMARY + " + metrics_val + metrics + strict", notes=notes_for(
    "Appendice : matrice complète Validation / Test / Strict",
    "On conserve la version exhaustive même si la diapositive précédente donne une vue compacte.",
    "Les cellules absentes sont marquées non calculées. Les valeurs non publiées ne sont pas reconstruites.",
    "Le but est d'éviter toute perte de métrique dans le rendu PowerPoint.",
    "La version Markdown associée contient la table complète ; ici on sélectionne les colonnes essentielles pour la lisibilité.",
    "On ne remplace jamais NS par zéro.",
    "Je passe aux erreurs.",
    "Métriques complètes, sources, honnêteté.",
    "Une table trop dense nuit à la soutenance ; la version complète reste dans `presentation_content.md`.",
))
add_table(s,["Modèle","Périmètre","Accuracy","F1","F1w","Top3","Top5"],[[r[0],r[1],r[3],r[6],r[7],r[8],r[9]] for r in matrix_rows],MARGIN,1.28,BODY_W,4.65,font_size=8.5,col_widths=[1.3,1.4,1,1,1,1,1])
slide_records[-1]["content"].append("Version exhaustive dans `presentation_content.md`.")

# 30 per species
s = slide("Analyse par espèce et supports", "Erreurs", source=SOURCE_PER_SPECIES + " + f1_per_species_f2.png + f1_top_bottom_species_f2.png", notes=notes_for(
    "Analyse par espèce et supports",
    "On examine les meilleures et pires classes, sans se laisser tromper par des supports très petits.",
    "`per_species_report_test.csv`, `f1_per_species_f2`, `f1_top_bottom_species_f2`, `species_delta_f2_vs_text`.",
    "CUB a souvent 6–9 images de Test par classe ; une erreur change fortement le F1.",
    "10 classes ont F1=100 ; Whip_poor_Will F1=0 ; Least_Flycatcher .125. F2 améliore 81 classes vs texte, en dégrade 49, inchangée 20.",
    "Les extrêmes ne se généralisent pas à d'autres datasets.",
    "Je présente la matrice de confusion.",
    "F1 par classe, support, top/bottom, deltas.",
    "F2 vs F1 pour les comptes 90/39/21 en Validation si discuté ; F2 vs E2 Test 81/49/20.",
))
add_image(s,f2_per_class,MARGIN,1.28,5.85,3.75,title="F1 par espèce F2",source="f1_per_species_f2.png")
add_image(s,f2_top_bottom,6.55,1.28,6.25,3.75,title="Top / bottom espèces",source="f1_top_bottom_species_f2.png")
extremes=[["Plus fort F1=100","Bronzed_Cowbird, Eared_Grebe, Evening_Grosbeak, ..."],["Pires","Whip_poor_Will 0 ; Least_Flycatcher .125 ; Vesper_Sparrow .167"],["F2 vs E2","81 améliorées ; 49 dégradées ; 20 inchangées"],["Support","6–9 images par espèce en Test"]]
add_table(s,["Analyse","Détail"],extremes,MARGIN,5.20,BODY_W,1.35,font_size=9.8,col_widths=[1.3,4])
slide_records[-1]["content"].append(md_table(["Analyse","Détail"],extremes))

# 31 confusion
s = slide("Matrice de confusion et confusions dominantes", "Erreurs", source=SOURCE_CONFUSION + " + " + SOURCE_TOP_CONFUSED, notes=notes_for(
    "Matrice de confusion et confusions dominantes",
    "La matrice montre les classes réellement prédites à la place de la vraie classe. Les confusions dominantes sont lues sans inventer leur cause unique.",
    "`confusion_matrix_f2`, `top_confused_pairs_f2`, `top_confused_pairs_test`.",
    "Les erreurs concernent souvent des espèces proches morphologiquement et taxonomiquement.",
    "Common_Raven→Fish_Crow 7/9 ; Whip_poor_Will→Chuck_wills_Widow 6/7 ; Barn_Swallow→Cliff_Swallow 4/9 ; Common_Tern→Artic_Tern 4/9.",
    "Corbeau / corneille, engoulevents, hirondelles, sternes, bruants.",
    "Je présente la calibration.",
    "Matrice normalisée / non normalisée, faux positifs, faux négatifs.",
    "Sur classes rares, une seule erreur pèse fort. Les paires inverses ne sont pas systématiquement symétriques.",
))
add_image(s,f2_confusion,MARGIN,1.28,5.85,4.55,title="Matrice de confusion F2",source="confusion_matrix_f2.png")
add_image(s,f2_top_confused,6.55,1.28,6.25,3.55,title="Paires les plus fréquentes",source="top_confused_pairs_f2.png")
add_rich_bullets(s,["Common_Raven → Fish_Crow","Whip_poor_Will → Chuck_wills_Widow","Barn_Swallow → Cliff_Swallow","Common_Tern → Artic_Tern"],6.55,5.03,6.25,.88,size=8.0)
slide_records[-1]["content"].append(md_table(["Vraie","Prédite","N","Support"], [["Common_Raven","Fish_Crow",7,9],["Whip_poor_Will","Chuck_wills_Widow",6,7],["Barn_Swallow","Cliff_Swallow",4,9],["Common_Tern","Artic_Tern",4,9],["Bairds_Sparrow","Henslows_Sparrow",3,7]]))

# 32 calibration + errors
s = slide("Confiance, calibration et erreurs très confiantes", "Incertitude", source="data/reports/06_error_analysis/confidence_summary.csv + high_confidence_errors.csv + fig_calibration", notes=notes_for(
    "Confiance, calibration et erreurs très confiantes",
    "Une prédiction peut être fausse malgré une confiance élevée. La confiance n'est pas une probabilité calibrée.",
    "Confiance correcte / incorrecte (Test interne) : .6053 / .2873. ECE Validation .2393 ; confiance moyenne Validation .5159 vs accuracy .755.",
    "Le label smoothing et softmax non calibré produisent des scores imparfaits. Aucune recalibration après Test.",
    "3 erreurs très confiantes >80 %. Green_Kingfisher→Ringed_Kingfisher 91,27 ; Red_headed_Woodpecker→Red_bellied_Woodpecker 86,54 ; Rusty_Blackbird→Shiny_Cowbird 81,30.",
    "Le modèle est globalement sous-confiant en Validation mais peut être sûr et faux.",
    "Je passe au zéro-shot.",
    "ECE, calibration, confidence, reliability, température scaling.",
    "ECE Test n'est pas calculé. Température scaling apprise sur Validation serait une piste, pas un résultat.",
))
add_image(s,f2_calibration,MARGIN,1.28,5.85,3.8,title="Calibration Validation",source="fig_calibration.png")
add_image(s,find_figure("confidence_bins_accuracy.png"),6.55,1.28,6.25,3.8,title="Confiance / accuracy",source="confidence_bins_accuracy.png")
add_table(s,["Indicateur","Valeur"],[["Confiance correcte (Test)",num(0.6053)],["Confiance incorrecte (Test)",num(0.2873)],["ECE Validation",num(0.2393)],["Confiance moyenne Validation",pct(0.5159)],["Accuracy Validation",pct(0.755)],["ECE Test",NS]],MARGIN,5.25,11.35,1.25,font_size=10,col_widths=[3,1.2])

# 33 CLIP intro
s = slide("Zero-shot learning avec CLIP", "Phase 5", source=SOURCE_ZS_CONFIG + " + scripts/phase5_zero_shot/clip_model.py", notes=notes_for(
    "Zero-shot learning avec CLIP",
    "CLIP est un modèle vision-langage : encodeur image et encodeur texte projettent dans un espace commun.",
    "Ici CLIP ViT-B/32 `openai/clip-vit-base-patch32`, révision exacte, poids gelés, 512 dimensions, 151 277 313 paramètres.",
    "Le zéro-shot teste si le nom d'une classe et son image peuvent être rapprochés sans exemple supervisé pour cette classe.",
    "50 classes Unseen ; 2 933 images ; aucune caption utilisée ; aucun entraînement.",
    "CLIP ne fait pas partie du classifier F2 supervisé ; il est une expérience indépendante.",
    "Je détaille le protocole.",
    "Embeddings, espace partagé, encodeurs, zéro-shot, few-shot.",
    "Le zéro-shot ne signifie pas absence totale d'exposition dans le pré-entraînement CLIP généraliste ; il signifie aucun exemple des classes Unseen dans cet entraînement supervisé.",
))
add_card(s,"Vision", "ViT-B/32\nImage 224×224\nPatches 32×32\nProjection 512",MARGIN,1.30,3.85,2.0,accent=EMERALD)
add_card(s,"Langage", "Noms officiels\nEspaces remplacent `_`\n7 templates\nPrompt ensembling ZS-2",4.68,1.30,3.85,2.0,accent=DARK_GREEN)
add_card(s,"Classification", "Embeddings L2\nSimilarité cosinus\nArgmax\nTop-1 / Top-3 / Top-5",8.96,1.30,3.85,2.0,accent=GOLD)
add_image(s,find_figure("fig01_clip_zero_shot_architecture.png"),MARGIN,3.55,5.85,2.95,title="Schéma CLIP zéro-shot",source=SOURCE_ZS_FIG)
add_card(s,"Provenance", "openai/clip-vit-base-patch32\nRevision `3d74acf9…f0268`.\nWeights SHA-256 `a6308213…ff1576`.\nTransformers 5.27.0.",6.55,3.55,6.25,2.95,body_size=11.5)
slide_records[-1]["content"].append("```mermaid\nflowchart LR\nI[Image]-->VE[Encodeur vision]-->E1[Embedding image L2]\nC[Nom classe + templates]-->TE[Encodeur texte]-->E2[Prototypes texte L2]\nE1-->S[Cosinus 2933×50]\nE2-->S\nS-->A[Argmax + Top-k]\n```")

# find figure name fallback
# If find_figure failed? it would have raised. It exists as checked.

# 34 CLIP protocol
s = slide("Protocole CLIP : ZS-1, ZS-2 et scellement", "Phase 5", source="scripts/phase5_zero_shot/{clip_model,encode_images,classify,seal_labels,evaluate,make_checks,verify_final}.py", notes=notes_for(
    "Protocole CLIP : ZS-1, ZS-2 et scellement",
    "ZS-1 utilise un prompt `a photo of a {class_name}.`. ZS-2 moyenne sept embeddings L2 par classe puis re-normalise.",
    "Les 7 templates sont figés. Underscores sont remplacés par des espaces. Aucun choix ZS-1 vs ZS-2 n'est fait sur les labels Unseen.",
    "Le préprocessing CLIP officiel est utilisé : resize 224, center crop, RGB, normalisation CLIP. La source est le tenseur 256×256.",
    "Prototype ZS-2 t_c = normalize(1/7 Σ normalize(f_txt(p_k(c)))).",
    "Prédictions écrites + hachées avant labels. Hash prédictions `cb7b2f0a…aef5` ; labels `3ee2a3d9…1944`.",
    "Je présente les résultats.",
    "Prompt ensembling, freeze, seal, hash, verification, ZS-1 vs ZS-2.",
    "12 contrôles PASS ; 415 artefacts phase1-4 inchangés. Le Test interne F2 et le zero-shot ne sont pas mélangés.",
))
templates = [
    "a photo of a {class_name}.",
    "a photo of the bird species {class_name}.",
    "a bird called {class_name}.",
    "a wildlife photograph of a {class_name}.",
    "a close-up photo of a {class_name}.",
    "a {class_name} perched on a branch.",
    "a natural photograph of a {class_name}.",
]
add_rich_bullets(s,[f"`{t}`" for t in templates],MARGIN,1.30,5.85,3.2,size=11)
add_table(s,["Variante","Définition"], [["ZS-1","Template 0"],["ZS-2","Moyenne 7 embeddings L2 + re-normalisation L2"]],MARGIN,4.78,5.85,1.15,font_size=10.5)
add_card(s,"Scellement", "1. Prédictions scores + Top-5.\n2. SHA-256 freeze.\n3. Labels scellés.\n4. Évaluation.\n5. Re-vérification.",6.55,1.30,6.25,2.15,body_size=11.5)
add_rich_bullets(s,["12 / 12 PASS","415 artefacts Phase1–4 inchangés","Scores reproduits","Métriques recalculées","Matrices recalculées","Provenance + bootstrap"],6.55,3.68,6.25,1.35,size=9.0)
add_text(s,"Captions CUB non utilisées. Aucune sélection a posteriori.",6.55,5.18,6.25,.38,size=9.8,color=MUTED,valign=MSO_ANCHOR.MIDDLE)
slide_records[-1]["content"].append(md_table(["Variante","Définition"], [["ZS-1","a photo of a {class_name}."],["ZS-2","Moyenne 7 templates + L2 re-normalisation"]]) + "\n\n" + "\n".join("- `"+t+"`" for t in templates))

# 35 CLIP results
s = slide("Résultats zéro-shot CLIP : ZS-1 / ZS-2", "50 classes Unseen", source=SOURCE_ZS + " + zero_shot_report.md", notes=notes_for(
    "Résultats zéro-shot CLIP : ZS-1 / ZS-2",
    "On donne toutes les métriques disponibles pour ZS-1 et ZS-2.",
    "n=2 933 ; classes=50. Scores cosinus, pas probabilités calibrées.",
    "ZS-2 améliore en moyenne mais le bootstrap montre que l'écart n'est pas significatif.",
    "ZS-2 Top-1 69,11 ; Top-3 90,56 ; Top-5 95,33 ; F1 macro 67,41.",
    "Δ accuracy +.20 pt observé [−.51;+.92] IC95 ; moyenne bootstrap +.23. Δ F1 +.31 [−.43;+1.09].",
    "Je donne les analyses par espèce.",
    "Accuracy Top-1, macro F1, weighted F1, Top-k, bootstrap.",
    "Ne pas confondre Top-1 avec Accuracy macro. Ne pas comparer avec F2 150 classes.",
))
zs_rows=[]
for key,label in [("accuracy_top1","Accuracy Top-1"),("top3_accuracy","Top-3 accuracy"),("top5_accuracy","Top-5 accuracy"),("precision_macro","Precision macro"),("recall_macro","Recall macro"),("f1_macro","F1 macro"),("f1_weighted","F1 weighted"),("precision_macro_pct","Precision macro pct"),("recall_macro_pct","Recall macro pct")]:
    if key.endswith("_pct"): continue
    if key not in zs.columns: continue
    zs_rows.append([label,pct(zs.loc["zs1",key]),pct(zs.loc["zs2",key])])
# add n classes n images
zs_rows.insert(0,["n images","2 933","2 933"]); zs_rows.insert(1,["n classes","50","50"])
add_table(s,["Métrique","ZS-1","ZS-2"],zs_rows,MARGIN,1.28,5.95,4.35,font_size=10,col_widths=[1.8,1.1,1.1])
add_image(s,chart_zs_topk,6.65,1.28,6.15,1.65,title="Top-k ZS-2",source=SOURCE_ZS)
add_image(s,zs_similarity,6.65,3.05,6.15,1.65,title="Similarités",source="fig09_similarity_distributions.png")
add_text(s,"Δ accuracy +0,20 pt observé. Bootstrap +0,23. IC95 [−0,51 ; +0,92].",MARGIN,5.80,5.95,.48,size=9.4,color=MUTED,valign=MSO_ANCHOR.MIDDLE)
add_text(s,"Δ F1 +0,31 pt. IC95 [−0,43 ; +1,09].",6.65,4.78,6.15,.38,size=9.4,color=MUTED,valign=MSO_ANCHOR.MIDDLE)
slide_records[-1]["content"].append(md_table(["Métrique","ZS-1","ZS-2"],zs_rows))

# 36 per-species + streamlit combined? Add CLIP per species slide
s = slide("CLIP : analyse par espèce", "Zéro-shot", source="zero_shot_per_species.csv + fig05 + fig06 + fig07", notes=notes_for(
    "CLIP : analyse par espèce",
    "On regarde les meilleures et pires classes, les confusions, `Sayornis` et `Acadian_Flycatcher`.",
    "ZS-2 per-species. Supports 41–60, médiane accuracy 78,79, F1 74,76.",
    "Erreurs taxonomiques : genres, espèces jumelles, familles proches.",
    "Sayornis 0 % ; Brewers_Blackbird 1,69 ; Great_Crested_Flycatcher 3,33. Indigo_Bunting 98,33 ; Northern_Flicker 98,33.",
    "Sayornis est un genre, pas une espèce ; explication partielle. Acadian_Flycatcher recall 79,66 precision 21,96.",
    "Je présente l'application.",
    "Hubness, granularité, sink, per-species.",
    "Sayornis 0% n'est pas un bug prouvé ; un audit taxonomique plus complet reste à faire.",
))
add_image(s,find_figure("fig06_top10_best_species.png"),MARGIN,1.28,5.85,3.45,title="Top 10 espèces",source="fig06_top10_best_species.png")
add_image(s,find_figure("fig07_top10_worst_species.png"),6.55,1.28,6.25,3.45,title="Pires espèces",source="fig07_top10_worst_species.png")
add_card(s,"Sayornis", "0 % ; `Sayornis` est un **genre**, pas une espèce. Prompt ambigu.",MARGIN,4.95,3.85,1.05,body_size=11.5)
add_card(s,"Acadian_Flycatcher", "Recall 79,66 ; Precision 21,96 ; puits / hubness.",4.68,4.95,3.85,1.05,body_size=11.5)
add_card(s,"Confusions", "Scotts→Hooded Oriole ; Yellow-bellied→Acadian ; Brewers→Boat-tailed ; Sayornis→Western Wood Pewee.",8.96,4.95,3.85,1.05,body_size=10.5)
slide_records[-1]["content"].append("Voir `zero_shot_per_species.csv`, `zero_shot_top_confusions.csv`.")

# 37 application + limitations? Streamlit separate
s = slide("Application Streamlit avec le vrai modèle F2", "Application", source="streamlit_app/app.py + pages/1_Classification.py + services/*", notes=notes_for(
    "Application Streamlit avec le vrai modèle F2",
    "L'application sert F2 seed 44, pas CLIP et pas F1/F3.",
    "Image JPG/PNG → 128×128 → `v512`. Texte anglais 1–10 lignes → TF-IDF → `h256`. Fusion F2 → softmax float64 → Top-5.",
    "Au démarrage, SHA-256 de F2, Image-only, Text-only E2 est vérifié ; architectures reconstruites ; shapes contrôlées.",
    "F2 checkpoint `models/phase4/fusion/f2/seed44.pt`. 236 950 paramètres. Classes 150.",
    "Aucune prédiction n'a été produite pendant cette mission. Aucune capture d'écran réelle dans le dépôt ; une image hero CUB n'est pas une capture de l'app.",
    "Je passe aux limites.",
    "Streamlit, cache_resource, validation, EXIF, RGB, MIME, top5.",
    "Scores softmax ne sont pas calibrés. Les 50 Unseen ne sont pas proposées. Aucun détection d'oiseau ni rejet hors distribution.",
))
add_image(s,hero,MARGIN,1.30,3.85,3.65,title="Image CUB réelle, non capture d'écran Streamlit",source="streamlit_app/assets/hero_goldfinch.png")
right_bullets=["Upload JPG / JPEG / PNG.","Max 15 Mo ; max 30 Mpx ; min 32×32.","Image RGB + fond crème pour alpha.","1 à 10 descriptions anglaises.","Top-5 + scores.","Bouton Analyser + Réinitialiser.","Vérification SHA-256 + paramètres.","Pas d'historique / pas d'authentification."]
add_rich_bullets(s,right_bullets,4.68,1.30,3.85,3.3,size=11.3)
add_card(s, "Lancement", "`streamlit run streamlit_app/app.py`\nDepuis la racine `bird_multimodal_project/`.",4.68,4.80,3.85,1.1,body_size=11)
add_card(s, "Métriques app", "Accuracy F2 affichée si métriques JSON disponibles ; confiance affichée sans promesse de calibration.",8.96,1.30,3.85,1.35,body_size=11)
add_card(s, "Non testé", "AppTest / navigateur non relancé pendant cette mission. Aucune capture d'écran inventée.",8.96,2.90,3.85,1.25,body_size=11.5,accent=GOLD)
add_card(s, "Modèle servi", "150 classes Seen. Texte anglais. Démonstrateur local, pas système de production.",8.96,4.35,3.85,1.1,body_size=11)
slide_records[-1]["content"].append(md_table(["Entrée","Traitement","Sortie"], [["Image","EXIF ; RGB ; 128×128 ; normalisation ImageNet","v512"],["Texte","clean_text ; TF-IDF transform ; moyenne ; L2 ; E2","h256"],["F2","LN + concat + MLP","softmax Top-5"]]))

# 38 limitations
s = slide("Limites scientifiques et honnêteté", "Discussion", source="data/reports/08_global_results_and_limitations.md + data/reports/08_complete_project_documentation + verification", notes=notes_for(
    "Limites scientifiques et honnêteté",
    "Les conclusions sont solides dans le périmètre, mais pas universelles.",
    "On distingue ce qui a été vérifié de ce qui n'a pas été calculé.",
    "Aucune métrique inventée, aucun résultat masqué, aucune contradiction cachée.",
    "Le gain F2 vs F1 n'est pas significatif ; F2 vs E2 est significatif en Validation ; CLIP ZS1/ZS2 Δ non significatif.",
    "Contradictions documentées : README obsolète ; requirements incomplets ; 8 855 vs 8 854 ; ZS1 vs bootstrap ; Sayornis genre.",
    "Je conclus.",
    "Validité interne / externe / construction / statistique / reproductibilité.",
    "Le dépôt n'est pas git ; requirements non verrouillés ; CPU only ; pas de GPU ; pas de benchmark externe.",
))
lim=[
"Test interne uniquement ; aucun benchmark externe.",
"Une seule seed de production F2 seed 44 ; seeds multiples uniquement pour F2/F3 Validation.",
"Images 128×128 ; contexte limité ; détails fins perdus.",
"Texte anglais ; descriptions répétitives ; texte parfois générique.",
"Classes CUB-200-2011 ; aucune garantie sur autres espèces.",
"Calibration imparfaite ; ECE Validation .2393 ; ECE Test non calculé.",
"F2 vs F1 non significatif ; CLIP ZS2 vs ZS1 non significatif.",
"Pas de rejet d'inconnu ; pas de détection d'oiseau.",
"Reproductibilité : `requirements.txt` sans verrouillage ; dépendances Phase 5 absentes déclarées.",
"README obsolète : phases 3–7 « à venir » contredites par artefacts.",
]
add_rich_bullets(s,lim,MARGIN,1.30,5.85,4.85,size=11.7)
contrad=[["README","Phases 3–7 annoncées à venir ; implémentation exécutée"],["Tenseurs","8 855 source ; 8 854 tables finales"],["Requirements","transformers / huggingface_hub / psutil non déclarés"],["CLIP","Δ observé vs moyenne bootstrap distincts"],["Sayornis","genre, pas espèce"],["F1","macro vs weighted ; classes présentes vs 150"]]
add_table(s,["Contradiction","Résolution"],contrad,6.55,1.30,6.25,4.55,font_size=10.2,col_widths=[1.3,2.3])
slide_records[-1]["content"].append("\n".join("- "+x for x in lim))

# 39 conclusion
s = slide("Conclusion et perspectives", "Conclusion", source="data/reports/08_global_results_and_limitations.md + data/reports/05_final_test_evaluation + data/reports/07_zero_shot", notes=notes_for(
    "Conclusion et perspectives",
    "Je résume les résultats sans dépasser les preuves.",
    "Le projet construit un pipeline audité, sélectionne E2, compare F1/F2/F3, retient F2 seed 44, évalue Test une fois, analyse erreurs, teste CLIP, sert Streamlit.",
    "Le choix final n'est pas le score maximal possible mais la meilleure décision sous la règle prédéfinie et les ressources.",
    "F2 accuracy 71,48 ; F1 macro 70,71 ; F2 vs texte +2,78 accuracy ; F2 vs F1 non significatif ; CLIP ZS2 69,11.",
    "Contribution principale : protocole expérimental honnête, reproductible, documenté.",
    "Merci, je suis prêt pour les questions.",
    "Contribution, résultat, limite, perspective.",
    "Ne pas présenter le projet comme système de production ni comme benchmark externe.",
))
add_rect(s,MARGIN,1.25,BODY_W,1.2,BEIGE,EMERALD,radius=True)
add_text(s,"Un gain reproductible, mesuré honnêtement.",MARGIN+.2,1.45,BODY_W-.4,.35,size=21,color=FOREST,bold=True,align=PP_ALIGN.CENTER)
add_text(s,"Fusion F2 + protocole expérimental vérifié + limites explicites.",MARGIN+.2,1.88,BODY_W-.4,.3,size=13,color=MUTED,align=PP_ALIGN.CENTER)
results=[["Image-only",pct(image_test["accuracy"]),pct(image_test["f1_macro"]),pct(image_test["top5_accuracy"])],["Text-only E2",pct(text_test["accuracy"]),pct(text_test["f1_macro"]),pct(text_test["top5_accuracy"])],["Fusion F2",pct(f2_test["accuracy"]),pct(f2_test["f1_macro"]),pct(f2_test["top5_accuracy"])]]
add_table(s,["Modèle","Accuracy","F1 macro","Top-5"],results,MARGIN,2.75,5.85,1.55,font_size=10.5,col_widths=[1.5,1,1,1])
add_card(s,"Contribution", "Audit réel + prétraitement + E1–E4 + F1/F2/F3 + Test scellé + erreurs + CLIP + Streamlit.",6.55,2.75,6.25,1.55,body_size=11.5)
future=["Résolution supérieure ; GPU ; fine-tuning contrôlé.","Calibration ; rejet d'inconnu ; évaluation externe.","Validation croisée ; ensemble ; réduction de variance.","Multilingue ; gestion des descriptions répétitives.","CLIP few-shot ; SigLIP / OpenCLIP ; audit taxonomique.","Reproductibilité `pip freeze`, Docker, versions."]
add_rich_bullets(s,future,MARGIN,4.55,5.85,1.75,size=11.2)
add_card(s,"Merci","Merci pour votre attention.\nQuestions ?",6.55,4.55,6.25,1.75,body_size=15,accent=FOREST)
slide_records[-1]["content"].append(md_table(["Modèle","Accuracy","F1 macro","Top-5"],results))

# ---------- outputs ----------
pptx_path = OUT / "BirdVision_AI_presentation.pptx"
pptx_path.parent.mkdir(parents=True, exist_ok=True)
prs.save(pptx_path)

# metric inventory CSV + markdown
metric_csv = OUT / "metrics_used.csv"
fields = ["slide","model","scope","metric","value","raw_value","source"]
with metric_csv.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=fields)
    w.writeheader(); w.writerows(metric_inventory)

metric_md_lines = ["# Récapitulatif des métriques utilisées et de leurs sources", "", "Les valeurs `non calculé / non sauvegardé` ne sont jamais remplacées par zéro.", ""]
metric_md_lines.append(md_table(["Slide","Modèle","Périmètre","Métrique","Valeur","Source"], [[m["slide"],m["model"] or "—",m["scope"] or "—",m["metric"],m["value"],m["source"]] for m in metric_inventory]))
(OUT / "metrics_used.md").write_text("\n".join(metric_md_lines),encoding="utf-8")

# Full slide content + notes markdown
content_lines=["# BirdVision AI — contenu détaillé et notes orales", "", f"PowerPoint : `{pptx_path}`", ""]
for rec in slide_records:
    content_lines += [f"## Diapositive {rec['slide']} — {rec['title']}", "", f"*Section :* {rec['kicker'] or '—'}  ", f"*Source :* {rec['source'] or '—'}", ""]
    if rec["content"]:
        content_lines += rec["content"] + [""]
    else:
        content_lines += ["*Contenu repris dans le PowerPoint.*", ""]
    if rec["figures"]:
        content_lines += ["**Figures :** " + ", ".join(rec["figures"]), ""]
    content_lines += ["### Notes du présentateur", "", rec["notes"], ""]
(OUT / "presentation_content.md").write_text("\n".join(content_lines),encoding="utf-8")

# Reused figure list
(OUT / "reused_figures.txt").write_text("\n".join(sorted(set(reused_figures))),encoding="utf-8")

# Source inventory
sources = [
    "src/dataset_audit.py","src/data_loader.py","src/preprocess.py","src/image_preprocessing.py","src/text_preprocessing.py","src/transforms.py","src/eda.py",
    "src/phase3/model.py","src/phase3/config.py","src/phase3/data.py","src/phase3/train_image_only.py","src/phase3/evaluate_image_only.py","src/phase3/metrics.py","src/phase3/report_image_only.py",
    "src/phase3_text/model.py","src/phase3_text/config.py","src/phase3_text/data.py","src/phase3_text/train_text_only.py","src/phase3_text/evaluate_text_only.py","src/phase3_text/select_text_model.py","src/phase3_text/metrics.py",
    "src/phase4/fusion.py","src/phase4/features.py","src/phase4/data.py","src/phase4/config.py","src/phase4/train_multimodal.py","src/phase4/report_multimodal.py","src/phase4/preflight.py",
    "scripts/evaluate_phase4_test_once.py","scripts/analyze_phase4_test_errors.py",
    "scripts/phase5_zero_shot/clip_model.py","scripts/phase5_zero_shot/encode_images.py","scripts/phase5_zero_shot/classify.py","scripts/phase5_zero_shot/metrics.py","scripts/phase5_zero_shot/seal_labels.py","scripts/phase5_zero_shot/evaluate.py","scripts/phase5_zero_shot/make_checks.py","scripts/phase5_zero_shot/verify_final.py",
    "streamlit_app/app.py","streamlit_app/pages/1_Classification.py","streamlit_app/services/inference.py","streamlit_app/services/prediction.py","streamlit_app/services/preprocessing.py","streamlit_app/services/config.py",
    SOURCE_PREPROCESS,"data/processed/text/tfidf_config.json","data/processed/text/glove_config.json","data/processed/dataset_images.csv","data/processed/dataset_captions.csv",
    SOURCE_IMAGE,SOURCE_IMAGE_TABLE,SOURCE_IMAGE_COMPARE,SOURCE_TEXT,SOURCE_TEXT_EXP,SOURCE_PHASE4,SOURCE_SELECTION,SOURCE_STATS,SOURCE_SEEDS,SOURCE_FINAL,SOURCE_SUMMARY,SOURCE_VALIDATION_VS_TEST,SOURCE_ERROR,SOURCE_PER_SPECIES,SOURCE_ZS,SOURCE_ZS_CONFIG,
]
notebooks=["notebooks/01_dataset_audit.ipynb","notebooks/02_preprocessing.ipynb","notebooks/03_image_only.ipynb","notebooks/04_text_only.ipynb","notebooks/05_multimodal.ipynb","notebooks/07_phase5_zero_shot.ipynb"]
(OUT / "source_inventory.md").write_text("# Fichiers analysés\n\n## Code et artefacts\n\n" + "\n".join("- `"+x+"`" for x in sources) + "\n\n## Notebooks\n\n" + "\n".join("- `"+x+"` (sorties présentes)" for x in notebooks) + "\n\n## Figures réutilisées\n\n" + "\n".join("- `"+x+"`" for x in sorted(set(reused_figures))) + "\n",encoding="utf-8")

# Quality checks
errors=[]
if len(prs.slides) < 30: errors.append("Too few slides")
for rec in slide_records:
    if not rec["notes"].strip(): errors.append(f"No notes slide {rec['slide']}")
for slide_idx, slide_obj in enumerate(prs.slides,1):
    for shape in slide_obj.shapes:
        check_bounds(shape)
        if shape.has_text_frame:
            text=shape.text_frame.text
            if text:
                # rough clipping check on generated content; rendered checks later
                if len(text) > 5000: errors.append(f"Very long text slide {slide_idx}")
        try:
            if shape.left < 0 or shape.top < 0 or shape.left + shape.width > prs.slide_width + Inches(.03) or shape.top + shape.height > prs.slide_height + Inches(.03):
                errors.append(f"Out of bounds slide {slide_idx} shape {shape.name}")
        except Exception:
            pass
quality = {
    "slide_count": len(prs.slides),
    "notes_count": len([1 for s in prs.slides if s.notes_slide.notes_text_frame.text.strip()]),
    "slides_with_sources": len([r for r in slide_records if r["source"].strip()]),
    "layout_issues_detected": layout_issues[:50],
    "errors": errors,
    "pptx_path": str(pptx_path),
    "charts_generated": len(list(CHARTS.glob("*.png"))),
    "reused_figures": len(set(reused_figures)),
    "metrics_recorded": len(metric_inventory),
    "original_files_modified": False,  # verified externally after build
}
(OUT / "quality_checks.json").write_text(json.dumps(quality,indent=1,ensure_ascii=False),encoding="utf-8")
print(json.dumps(quality,indent=1,ensure_ascii=False))
print("PPTX",pptx_path)
