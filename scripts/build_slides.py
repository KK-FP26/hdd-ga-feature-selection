"""Build the final-project deck (19 slides, Indonesian) for the HDD GA feature-selection project.

Narrative: the paper replication is Part 1; the optimizer comparison is Part 2 and is tagged on every slide.
Numbers come from results/extension.json and results/replication_ga_real.json; title and team from
configs/slides.yaml. Run from the repo root:

    .venv/bin/python scripts/build_slides.py

Writes docs/slides/hdd-ga-slides.pptx.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/slides/hdd-ga-slides.pptx"
FIG = ROOT / "docs/figures"
ASSET = ROOT / "docs/slides/assets"

R = json.loads((ROOT / "results/extension.json").read_text(encoding="utf-8"))
REP = json.loads((ROOT / "results/replication_ga_real.json").read_text(encoding="utf-8"))
US = json.loads((ROOT / "results/undersampling_check.json").read_text(encoding="utf-8"))
CFG = yaml.safe_load((ROOT / "configs/slides.yaml").read_text(encoding="utf-8"))

C = R["summary"]["classifier"]
P = R["summary"]["paper"]
BASE = R["baseline_all_features_test"]["nb"]
TIM = R["timing"]
CFGJSON = R["config"]


def row(features: str, model: str, protocol: str = "paper") -> dict:
    return next(r for r in REP["rows"] if r["features"] == features and r["model"] == model and r["protocol"] == protocol)


ALL24 = row("all (24)", "nb")
GA1 = row("ga (1)", "nb")
PGA12 = row("paper GA (12)", "nb")
PFINAL9 = row("paper final (9)", "nb")
try:
    LEAK = row("ga+tier2", "nb", "leakage_free")
except StopIteration:  # phase-6 result JSON omits the slow leakage-free table
    LEAK = None

# palette: warm paper + terracotta, teal only for the extension part
BG = RGBColor(0xFB, 0xFA, 0xF7)
INK = RGBColor(0x1E, 0x23, 0x28)
MUTED = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0xB4, 0x55, 0x2D)
TEAL = RGBColor(0x2C, 0x7A, 0x7B)
HEADER = RGBColor(0xEF, 0xE9, 0xE1)
STRIPE = RGBColor(0xF7, 0xF4, 0xEF)
RULE = RGBColor(0xE3, 0xDC, 0xD2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_ACCENT = RGBColor(0xF6, 0xE9, 0xE2)
PALE_TEAL = RGBColor(0xE6, 0xF0, 0xEF)
FAINT_ACCENT = RGBColor(0xE8, 0xD2, 0xC5)

SANS = "Inter"
MONO = "Noto Sans Mono"
M = 0.55
W = 12.23
FOOTER = "COMPUTATIONAL INTELLIGENCE · KELOMPOK 6"


def idn(v, digits: int = 0) -> str:
    return f"{v:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(v, digits: int = 1) -> str:
    return idn(100 * v, digits) + "%"


def _box(slide, left, top, width, height):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = 0
    return tf


def _run(par, text, size, color=INK, bold=False, italic=False, font=SANS):
    run = par.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return run


def flat(shape):
    """Drop the theme style ref that LibreOffice/PowerPoint render as a drop shadow."""
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    shape.shadow.inherit = False
    return shape


def rect(slide, left, top, width, height, fill=WHITE, line=None, line_w=0.75):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_w)
    flat(shape)
    return shape


def new_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    return slide


def no_borders(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    for side in ("B", "T", "R", "L"):
        tag = f"ln{side}"
        old = tcPr.find(qn(f"a:{tag}"))
        if old is not None:
            tcPr.remove(old)
        tcPr.insert(0, parse_xml(f'<a:{tag} {nsdecls("a")} w="0"><a:noFill/></a:{tag}>'))


def bottom_rule(cell, hex_color: str, width: int = 6350):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("a:lnB"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(parse_xml(
        f'<a:lnB {nsdecls("a")} w="{width}" cap="flat"><a:solidFill><a:srgbClr val="{hex_color}"/></a:solidFill></a:lnB>'
    ))


def add_header(slide, kicker: str, title: str, tone=ACCENT, section: str | None = None):
    rect(slide, M, 0.34, 0.055, 0.17, fill=tone)
    tf = _box(slide, M + 0.15, 0.29, W - 0.15, 0.26)
    _run(tf.paragraphs[0], kicker.upper(), 9.5, tone, True, font=MONO)
    if section:
        tf = _box(slide, 9.35, 0.29, 3.43, 0.26)
        tf.paragraphs[0].alignment = PP_ALIGN.RIGHT
        _run(tf.paragraphs[0], section, 8.5, MUTED, font=MONO)
    tf = _box(slide, M, 0.58, W, 0.8)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _run(tf.paragraphs[0], title, 21.5, INK, True)
    rect(slide, M, 1.43, W, 0.008, fill=RULE)


def add_footer(slide, n: int):
    tf = _box(slide, M, 7.1, 9.5, 0.2)
    _run(tf.paragraphs[0], FOOTER, 8, MUTED, font=MONO)
    tf = _box(slide, 12.0, 7.1, 0.78, 0.2)
    tf.paragraphs[0].alignment = PP_ALIGN.RIGHT
    _run(tf.paragraphs[0], f"{n:02d}", 8, ACCENT, True, font=MONO)


def bullets(slide, items, left, top, width, height, size: float = 12):
    tf = _box(slide, left, top, width, height)
    for i, item in enumerate(items):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(7)
        par.line_spacing = 1.08
        _run(par, "•  ", size, ACCENT, True)
        _run(par, item, size, INK)


def fit_picture(slide, path, left, top, width, height, border=True):
    ow, oh = Image.open(path).size
    scale = min(width / ow, height / oh)
    w, h = ow * scale, oh * scale
    pic = slide.shapes.add_picture(
        str(path),
        Inches(left + (width - w) / 2),
        Inches(top + (height - h) / 2),
        Inches(w),
        Inches(h),
    )
    if border:
        pic.line.color.rgb = RULE
        pic.line.width = Pt(0.75)
    return pic


def add_table(slide, data, left, top, width, col_widths, row_h=0.34, size: float = 10,
              mono_cols: set[int] | None = None):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(row_h * rows))
    table = shape.table
    tblPr = table._tbl.tblPr
    for style_el in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(style_el)
    for j, cw in enumerate(col_widths):
        table.columns[j].width = Inches(cw)
    for i in range(rows):
        table.rows[i].height = Inches(row_h)
    mono_cols = mono_cols or set()
    for i, row_values in enumerate(data):
        for j, value in enumerate(row_values):
            cell = table.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            no_borders(cell)
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = HEADER
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else STRIPE
            par = cell.text_frame.paragraphs[0]
            cell.text_frame.word_wrap = True
            font = MONO if (i > 0 and j in mono_cols) else SANS
            _run(par, str(value), size, INK, i == 0, font=font)
            bottom_rule(cell, "B4552D" if i == 0 else "E3DCD2", 12700 if i == 0 else 6350)
    return table


def fill_row(table, i: int, color):
    for j in range(len(table.columns)):
        table.cell(i, j).fill.solid()
        table.cell(i, j).fill.fore_color.rgb = color


def notes(slide, speaker: str, text: str):
    slide.notes_slide.notes_text_frame.text = f"Pembicara: {speaker}\n{text}"


def stat_cards(slide, items, top, height=1.05, left=M, width=W, tone=ACCENT):
    n = len(items)
    gap = 0.16
    w = (width - gap * (n - 1)) / n
    for i, (big, label) in enumerate(items):
        x = left + i * (w + gap)
        rect(slide, x, top, w, height, fill=WHITE, line=RULE)
        rect(slide, x, top, w, 0.035, fill=tone)
        tf = _box(slide, x + 0.14, top + 0.14, w - 0.24, height - 0.2)
        par = tf.paragraphs[0]
        _run(par, big, 19, tone, True, font=MONO)
        par2 = tf.add_paragraph()
        par2.space_before = Pt(2)
        _run(par2, label, 9.5, MUTED)


def stat_stack(slide, items, left, top, width, each=1.12, gap=0.12, tone=ACCENT):
    for i, (big, label) in enumerate(items):
        y = top + i * (each + gap)
        rect(slide, left, y, width, each, fill=WHITE, line=RULE)
        rect(slide, left, y, 0.055, each, fill=tone)
        tf = _box(slide, left + 0.18, y + 0.15, width - 0.28, each - 0.2)
        par = tf.paragraphs[0]
        _run(par, big, 24, tone, True, font=MONO)
        par2 = tf.add_paragraph()
        par2.space_before = Pt(2)
        _run(par2, label, 9.5, MUTED)


def callout(slide, text, left, top, width, height, tone=ACCENT, size: float = 11):
    rect(slide, left, top, width, height, fill=HEADER)
    rect(slide, left, top, 0.07, height, fill=tone)
    tf = _box(slide, left + 0.22, top + 0.08, width - 0.3, height - 0.12)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.LEFT
    par.line_spacing = 1.05
    _run(par, text, size, INK)


def formula_card(slide, lines, left, top, width, height, tone=ACCENT):
    rect(slide, left, top, width, height, fill=WHITE, line=RULE)
    rect(slide, left, top, 0.055, height, fill=tone)
    tf = _box(slide, left + 0.22, top + 0.16, width - 0.34, height - 0.28)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = True
    for i, (text, size, color, bold, font) in enumerate(lines):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(4)
        par.alignment = PP_ALIGN.LEFT
        _run(par, text, size, color, bold, font=font)


def protocol_card(slide, title, text, left, top, width, height, tone=ACCENT):
    rect(slide, left, top, width, height, fill=WHITE, line=RULE)
    rect(slide, left, top, width, 0.055, fill=tone)
    tf = _box(slide, left + 0.18, top + 0.12, width - 0.3, height - 0.2)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.LEFT
    _run(par, title, 10.5, tone, True, font=MONO)
    par2 = tf.add_paragraph()
    par2.space_before = Pt(4)
    par2.alignment = PP_ALIGN.LEFT
    par2.line_spacing = 1.05
    _run(par2, text, 9.8, INK)


def pipeline(slide, labels, top, height=0.95, size: float = 9.5, tone=ACCENT):
    n = len(labels)
    arrow_w = 0.2
    box_w = (W - arrow_w * (n - 1)) / n
    for i, label in enumerate(labels):
        x = M + i * (box_w + arrow_w)
        rect(slide, x, top, box_w, height, fill=WHITE, line=RULE)
        rect(slide, x, top, box_w, 0.04, fill=tone)
        tf = _box(slide, x + 0.04, top + 0.08, box_w - 0.08, height - 0.12)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        par = tf.paragraphs[0]
        par.alignment = PP_ALIGN.CENTER
        _run(par, label, size, INK, True)
        if i < n - 1:
            arrow = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(x + box_w + 0.035), Inches(top + height / 2 - 0.08),
                Inches(arrow_w - 0.07), Inches(0.16)
            )
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = tone
            arrow.line.fill.background()
            flat(arrow)


def section_label(slide, text, left, top, tone=ACCENT):
    tf = _box(slide, left, top, 6.0, 0.26)
    _run(tf.paragraphs[0], text.upper(), 9.5, tone, True, font=MONO)


# ---------------------------------------------------------------- slides


def slide_title(prs):
    slide = new_slide(prs)
    rect(slide, 0, 0, 0.16, 7.5, fill=ACCENT)

    tf = _box(slide, 0.9, 0.55, 11.8, 0.26)
    _run(tf.paragraphs[0], "FINAL PROJECT · COMPUTATIONAL INTELLIGENCE", 9.5, ACCENT, True, font=MONO)
    tf = _box(slide, 0.9, 0.88, 11.8, 1.35)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.line_spacing = 1.02
    _run(par, CFG["title"], 26.5, INK, True)
    tf = _box(slide, 0.9, 2.3, 11.8, 0.45)
    _run(tf.paragraphs[0], CFG["subtitle"], 14, MUTED)
    tf = _box(slide, 0.9, 2.8, 11.8, 0.26)
    _run(tf.paragraphs[0], f"COMPUTATIONAL INTELLIGENCE · {CFG['group'].upper()} · {CFG['date'].upper()}",
         9, MUTED, font=MONO)

    rows = [["Nama", "NRP"]] + [[m["name"], m["nrp"]] for m in CFG["team"]]
    add_table(slide, rows, 0.9, 3.22, 11.5, [8.0, 3.5], row_h=0.3, size=10, mono_cols={1})

    rect(slide, 0.9, 5.42, 11.5, 1.22, fill=WHITE, line=RULE)
    rect(slide, 0.9, 5.42, 0.07, 1.22, fill=ACCENT)
    tf = _box(slide, 1.15, 5.53, 11.0, 1.0)
    par = tf.paragraphs[0]
    _run(par, "REPLIKASI  ", 9, ACCENT, True, font=MONO)
    _run(par, f"1 fitur terpilih, FDR {pct(GA1['fdr'])} — klaim 99% paper tidak tereproduksi", 10.5, INK)
    par2 = tf.add_paragraph()
    par2.space_before = Pt(5)
    _run(par2, "EKSTENSI  ", 9, TEAL, True, font=MONO)
    _run(par2, f"fitness classifier → {pct(C['ga']['test']['nb']['accuracy']['mean'])} akurasi pada "
               f"{idn(CFGJSON['n_test'])} drive uji", 10.5, INK)
    notes(slide, "Nafi", "Buka dengan hierarki: paper dulu, ekstensi belakangan. Sebut hasil replikasi sebelum hasil ekstensi.")


def slide_agenda(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Agenda", "Dua bagian: replikasi paper, lalu ekstensi", section="BAGIAN 01")
    part1 = [
        ("01", "Latar belakang"),
        ("02", "Paper yang direplikasi"),
        ("03", "Dataset"),
        ("04", "Metodologi: fitness + GA"),
        ("05", "Metodologi: tier 2 + classifier"),
        ("06", "Alur pengerjaan"),
        ("07", "Keputusan desain"),
        ("08", "Evaluasi replikasi"),
        ("09", "Analisis hasil"),
        ("10", "Uji asumsi undersampling"),
    ]
    part2 = [
        ("11", "Optimizer GWO/PSO + fitness classifier"),
        ("12", "Evaluasi tiap algoritma"),
        ("13", "Tes skenario"),
        ("14", "Temuan & keterbatasan"),
        ("15", "Pembagian tugas"),
    ]
    section_label(slide, "Bagian 1 — replikasi paper", M, 1.62)
    tf = _box(slide, M, 1.96, 5.6, 3.9)
    for i, (num, text) in enumerate(part1):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(9)
        _run(par, num + "   ", 10, ACCENT, True, font=MONO)
        _run(par, text, 11.5, INK)
    section_label(slide, "Bagian 2 — ekstensi (di luar paper)", 6.9, 1.62, TEAL)
    tf = _box(slide, 6.9, 1.96, 5.6, 3.9)
    for i, (num, text) in enumerate(part2):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(9)
        _run(par, num + "   ", 10, TEAL, True, font=MONO)
        _run(par, text, 11.5, INK)
    callout(slide, "Inti penilaian ada di Bagian 1. Bagian 2 adalah inisiatif kelompok dan ditandai teal di setiap slide.",
            M, 5.85, W, 0.65, ACCENT, 11)
    add_footer(slide, n)
    notes(slide, "Nafi", "Tegaskan pembagian dua bagian; jangan campur klaim paper dengan hasil ekstensi.")


def slide_background(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Latar belakang", "Drive gagal, data melimpah, tetapi banyak atribut adalah noise",
               section="BAGIAN 01")
    stat_cards(slide, [
        ("12,6 jt", "baris drive-hari"),
        ("1.146", "drive gagal di 2015"),
        ("24", "atribut SMART dipakai"),
        ("2.061", "drive setelah sampling"),
    ], 1.62, 1.0)
    bullets(slide, [
        "Setiap HDD melaporkan puluhan atribut SMART: reallocated sectors (#5), power-on hours (#9), "
        "temperature (#194), reported uncorrectable (#187), dan lain-lain.",
        "Backblaze mempublikasikan snapshot harian untuk puluhan ribu drive; ini data operasional nyata, bukan simulasi.",
        "Kegagalan drive mahal: kehilangan data, penggantian, dan downtime. Pola awal sering sudah terlihat di SMART.",
        "Banyak atribut konstan, duplikat, atau tidak informatif; model dengan semua atribut lebih lambat dan lebih berisik.",
        "Seleksi fitur memilih subset kecil yang mempertahankan atau meningkatkan kemampuan deteksi.",
        "Paper yang direplikasi mengklaim 12 atribut dari GA, lalu 9 setelah tier 2, mencapai akurasi ~99% dan FDR ~98%.",
    ], M, 2.85, W, 2.9, size=12)
    callout(slide, "Pertanyaan proyek: apakah subset yang dipilih benar-benar lebih baik, dan seberapa besar "
                   "pengaruh optimizer dibanding fitness function?", M, 5.9, W, 0.7, ACCENT, 11.5)
    add_footer(slide, n)
    notes(slide, "Bima", "Jelaskan SMART dengan contoh konkret, lalu klaim paper: 42 atribut menjadi 9.")


def slide_paper(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Paper yang direplikasi", "Ahmad dkk. (2020): GA + skor signifikansi untuk seleksi fitur SMART",
               section="BAGIAN 01")
    rect(slide, M, 1.6, 7.55, 3.55, fill=WHITE, line=RULE)
    rect(slide, M, 1.6, 0.055, 3.55, fill=ACCENT)
    tf = _box(slide, M + 0.22, 1.72, 7.15, 3.3)
    par = tf.paragraphs[0]
    _run(par, "PAPER INTI", 9, ACCENT, True, font=MONO)
    par = tf.add_paragraph()
    par.space_before = Pt(4)
    par.line_spacing = 1.05
    _run(par, "Feature Selection for Improving Failure Detection in Hard Disk Drives Using a Genetic "
              "Algorithm and Significance Scores", 11, INK, True)
    par = tf.add_paragraph()
    par.space_before = Pt(2)
    _run(par, "Ahmad, Khan, Kim & Kim · Applied Sciences 10(9):3200 · 2020", 9, MUTED, font=MONO)
    steps = [
        ("01", "Data: 2.065 drive, 42 atribut SMART, under-sampling 1.500 drive sehat."),
        ("02", "Tier 1: GA memilih subset atribut (42 → 12) dengan fitness compactness/separability."),
        ("03", "Tier 2: skor signifikansi per fitur memangkas 12 → 9."),
        ("04", "Classifier: Naive Bayes, dengan SVM sebagai pembanding."),
        ("05", "Evaluasi: 3-fold cross-validation; akurasi, FPR, dan FDR."),
    ]
    for k, (num, text) in enumerate(steps):
        par = tf.add_paragraph()
        par.space_before = Pt(5 if k else 8)
        par.line_spacing = 1.02
        _run(par, num + "   ", 9.5, ACCENT, True, font=MONO)
        _run(par, text, 9.8, INK)
    stat_stack(slide, [
        ("99,01%", "akurasi Naive Bayes (klaim paper)"),
        ("98,4%", "FDR — kegagalan terdeteksi"),
        ("9", "atribut final, dari 42"),
    ], 8.4, 1.6, 4.38, each=1.08, gap=0.14, tone=ACCENT)

    rect(slide, M, 5.38, W, 1.45, fill=WHITE, line=RULE)
    rect(slide, M, 5.38, 0.055, 1.45, fill=TEAL)
    tf = _box(slide, M + 0.22, 5.48, W - 0.35, 1.25)
    par = tf.paragraphs[0]
    _run(par, "RUJUKAN EKSTENSI — BUKAN PAPER INTI", 9, TEAL, True, font=MONO)
    for text in [
        "Mirjalili, Mirjalili & Lewis (2014). Grey Wolf Optimizer. Adv. Eng. Software 69:46–61.",
        "Emary, Zawbaa & Hassanien (2016). Binary GWO for feature selection. Neurocomputing 172:371–381.",
        "Kennedy & Eberhart (1997). A discrete binary version of the particle swarm algorithm. IEEE SMC.",
    ]:
        par = tf.add_paragraph()
        par.space_before = Pt(3)
        _run(par, text, 8.6, MUTED, font=MONO)
    add_footer(slide, n)
    notes(slide, "Nabil", "Paper inti ini yang dinilai. Tiga rujukan bawah hanya untuk ekstensi, bukan bagian paper.")


def slide_dataset(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Dataset", "Backblaze 2015: 12,6 juta baris drive-hari menjadi 2.061 drive",
               section="BAGIAN 01")
    fit_picture(slide, ASSET / "backblaze_csv.png", M, 1.58, W, 2.62)
    tf = _box(slide, M, 4.25, W, 0.24)
    _run(tf.paragraphs[0], "Cuplikan data mentah Backblaze, 2015-01-11 — satu baris = satu drive per hari.",
         8.5, MUTED, font=MONO)
    rows = [
        ["Aspek", "Nilai"],
        ["Periode", "1 Jan – 30 Sep 2015 (273 hari)"],
        ["Baris drive-hari", "12.627.651"],
        ["Drive gagal", "1.146 → 561 setelah cleaning"],
        ["Setelah sampling", "561 gagal + 1.500 sehat"],
        ["Atribut", "24 (paper: 42)"],
    ]
    add_table(slide, rows, M, 4.58, 6.0, [2.2, 3.8], row_h=0.29, size=9, mono_cols={1})
    bullets(slide, [
        "Satu baris = satu drive; label 1 = gagal, 0 = sehat.",
        "Buang drive-day dengan nilai kosong; buang power-on hours > 87.600 jam.",
        "Drive gagal memakai baris hari kegagalan; drive sehat memakai satu hari acak.",
        "Hanya 24 atribut yang dilaporkan ≥50% drive gagal; semua drive tersisa Seagate.",
        "#3 dan #10 konstan 0; #190 = #194 dan #197 = #198.",
    ], 6.85, 4.55, 5.9, 1.8, size=9.2)
    callout(slide, "Konsekuensi: 24 atribut, bukan 42. Hasil tidak akan identik dengan paper; ini batas data, bukan bug.",
            M, 6.4, W, 0.48, ACCENT, 10)
    add_footer(slide, n)
    notes(slide, "Bima", "Tunjuk screenshot: satu baris per drive per hari. Lalu sebut aturan cleaning dan batas 24 atribut.")


def slide_fitness_ga(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Replikasi · metodologi (1/2)", "Fitness paper + GA: satu mask, satu skor, 100 kromosom",
               section="BAGIAN 01")
    formula_card(slide, [
        ("MASK", 9, MUTED, True, SANS),
        ("m ∈ {0,1}²⁴   1 = atribut dipakai, 0 = dibuang", 13, INK, True, MONO),
        ("", 4, INK, False, MONO),
        ("COMPACTNESS", 9, MUTED, True, SANS),
        ("Cₖ = rata-rata jarak sampel kelas k ke centroid kelas k", 10.2, INK, False, SANS),
        ("SEPARABILITY", 9, MUTED, True, SANS),
        ("S = jarak antara centroid sehat dan centroid gagal", 10.2, INK, False, SANS),
        ("", 4, INK, False, MONO),
        ("FITNESS", 9, MUTED, True, SANS),
        ("f(m) = ((C_sehat + C_gagal) / 2) / S", 12.5, ACCENT, True, MONO),
        ("lebih kecil lebih baik · mask kosong = ∞ · fitur di-z-score", 8.6, MUTED, False, MONO),
    ], M, 1.62, 6.35, 3.55)
    bullets(slide, [
        "Kromosom: satu bit per atribut; populasi awal 100 mask acak.",
        "Maksimum 80 generasi; tiap generasi melahirkan 100 anak.",
        "Crossover dua titik (p = 0,8), mutasi tiap bit 1/n.",
        "Elitism (μ+λ): 200 kandidat, 100 terbaik bertahan.",
        "GA tidak pernah melihat data uji saat memilih fitur.",
    ], 7.2, 1.68, 5.55, 3.4, size=11.5)
    callout(slide, "Ini metode paper. Belum ada PSO atau GWO di sini — keduanya muncul di Bagian 2.",
            M, 5.35, W, 0.62, ACCENT, 11)
    add_footer(slide, n)
    notes(slide, "Nabil", "Ini inti replikasi: fitness paper dan GA. Pastikan audiens paham 'lebih kecil lebih baik'.")


def slide_tier2(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Replikasi · metodologi (2/2)", "Tier 2, classifier, dan evaluasi: dari mask ke angka paper",
               section="BAGIAN 01")
    cards = [
        ("TIER 2 · SIGNIFIKANSI", [
            "Skor = proporsi drive gagal yang lebih dekat ke rata-rata kelas gagal.",
            "Threshold 0,5: fitur yang tidak lebih baik dari koin dibuang.",
            "Tidak pernah mengosongkan mask; minimal satu fitur disimpan.",
            "Contoh: #187 hanya 0,15 di data kami — dibahas di slide 11.",
        ], ACCENT),
        ("CLASSIFIER", [
            "Naive Bayes: 10 bin kuantil + CategoricalNB.",
            "SVM: RBF, C = 1, gamma = scale.",
            "Binning dan scaling di dalam Pipeline, fit di training fold.",
            "NB adalah classifier utama paper; SVM pembanding.",
        ], ACCENT),
        ("EVALUASI", [
            "Stratified 3-fold, diulang 10 kali.",
            "Metrik: akurasi, FPR (alarm palsu), FDR (kegagalan terdeteksi).",
            "Dua protokol: paper-style dan leakage-free.",
            "Metrik dilaporkan sebagai mean dan std antar-fold.",
        ], ACCENT),
    ]
    cw = (W - 0.4) / 3
    for i, (title, items, tone) in enumerate(cards):
        left = M + i * (cw + 0.2)
        rect(slide, left, 1.62, cw, 3.35, fill=WHITE, line=RULE)
        rect(slide, left, 1.62, cw, 0.055, fill=tone)
        tf = _box(slide, left + 0.18, 1.78, cw - 0.32, 0.3)
        _run(tf.paragraphs[0], title, 9.5, tone, True, font=MONO)
        bullets(slide, items, left + 0.2, 2.18, cw - 0.38, 2.6, size=10.5)
    callout(slide, "Tier 2 di paper membuang 3 dari 12 fitur. Di data kami, ia justru membuang fitur terbaik — "
                   "ini yang dibahas di slide analisis.", M, 5.25, W, 0.68, ACCENT, 11)
    add_footer(slide, n)
    notes(slide, "Nazwar", "Tiga kotak: tier 2, classifier, evaluasi. Sebut bahwa threshold 0,5 adalah asumsi.")


def slide_pipeline(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Replikasi · alur pengerjaan", "Dari CSV mentah ke metrik, tanpa kebocoran data",
               section="BAGIAN 01")
    pipeline(slide, [
        "Backblaze\nCSV harian", "build_dataset.py", "Dataset\n2.061 × 24", "Tier 1\nGA",
        "Tier 2\nsignificance", "Naive Bayes\n/ SVM", "3-fold CV",
    ], 1.65, 0.95, size=9.5)
    protocol_card(slide, "PAPER-STYLE",
                  "Pilih fitur sekali di semua data, lalu cross-validate. Ini yang dilaporkan paper; skornya "
                  "optimistis karena pemilihan sudah melihat data uji.\nDipakai untuk angka pembanding dengan paper.",
                  M, 3.05, 5.95, 1.35, ACCENT)
    protocol_card(slide, "LEAKAGE-FREE",
                  "Pilih ulang fitur di setiap training fold; test fold tidak pernah dilihat. Lebih lambat, "
                  "tetapi jujur. Kami melaporkan keduanya.\nDipakai untuk memastikan hasil tidak inflasi.",
                  6.83, 3.05, 5.95, 1.35, ACCENT)
    callout(slide, "Urutan ini yang membuat replikasi bisa dipercaya: pilih fitur, latih model, baru ukur di data "
                   "yang belum pernah dilihat proses seleksi.", M, 4.7, W, 0.68, ACCENT, 11)
    tf = _box(slide, M, 5.6, W, 0.26)
    _run(tf.paragraphs[0], "Split 2/3–1/3 untuk perbandingan optimizer dibahas di Bagian 2.",
         9, MUTED, font=MONO)
    add_footer(slide, n)
    notes(slide, "Bima", "Telusuri pipeline. Bedakan paper-style dan leakage-free.")


def slide_decisions(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Replikasi · keputusan desain", "Setiap detail yang paper tidak sebutkan, kami putuskan dan catat",
               section="BAGIAN 01")
    rows = [
        ["Keputusan", "Pilihan kami", "Alasan"],
        ["Atribut", "24 dari 45; dilaporkan ≥50% drive gagal", "42 atribut paper tidak tersedia di data"],
        ["Baris per drive", "gagal: hari kegagalan; sehat: hari acak", "snapshot terakhir, titik deteksi natural"],
        ["Nilai kosong", "drop (default); median untuk varian", "paper literal; imputasi dipisah dan dicatat"],
        ["Drive sehat", "1.500, seed 0", "protokol under-sampling paper"],
        ["Scaling fitness", "z-score", "skala atribut beda orde; hasil kolaps sama"],
        ["Threshold tier 2", "0,5", "paper tidak menyebut; fallback simpan 1 fitur"],
        ["Naive Bayes", "10 bin kuantil + CategoricalNB", "padanan terdekat MATLAB mvmn"],
        ["Fitness classifier", "0,99 balanced error + 0,01 ukuran", "kelas tidak seimbang; bobot Emary et al."],
        ["Split ekstensi", "2/3 selection, 1/3 test, seed 0", "test drive tidak pernah dilihat optimizer"],
        ["Evaluasi", "3-fold ×10; FPR + FDR", "accuracy sensitif terhadap rasio kelas"],
        ["Dataset 1.000", "tabel terpisah, seeded cap", "uji ketahanan; tidak dicampur dengan tabel paper"],
    ]
    add_table(slide, rows, M, 1.6, W, [2.55, 3.75, 5.93], row_h=0.36, size=8.4)
    callout(slide, "Keputusan yang tidak dilaporkan paper (hari snapshot, threshold, binning, split) adalah asumsi kami — "
                   "ditulis di docs/04-data.md dan docs/05-findings.md, bukan disembunyikan.",
            M, 6.08, W, 0.62, ACCENT, 9.8)
    add_footer(slide, n)
    notes(slide, "Bima", "Tabel ini untuk sesi tanya jawab: setiap angka bisa dilacak ke satu keputusan dan satu file.")


def slide_replication(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Replikasi · hasil", "Paper klaim 99%; formula aslinya memilih satu fitur",
               section="BAGIAN 01")
    rows = [
        ["Fitur", "Model", "Akurasi", "FPR", "FDR"],
        ["Semua 24 atribut", "NB", pct(ALL24["accuracy"]), pct(ALL24["fpr"]), pct(ALL24["fdr"])],
        ["GA kami (1 fitur: #187)", "NB", pct(GA1["accuracy"]), pct(GA1["fpr"]), pct(GA1["fdr"])],
        ["Daftar GA paper (12 fitur)", "NB", pct(PGA12["accuracy"]), pct(PGA12["fpr"]), pct(PGA12["fdr"])],
        ["Daftar final paper (9 fitur)", "NB", pct(PFINAL9["accuracy"]), pct(PFINAL9["fpr"]), pct(PFINAL9["fdr"])],
        ["Paper: semua 42 atribut", "NB", "86,98%", "1,03%", "55,2%"],
        ["Paper: GA (12 fitur)", "NB", "92,0%", "0,92%", "72,0%"],
        ["Paper: final (9 fitur)", "NB", "99,01%", "0,24%", "98,4%"],
    ]
    table = add_table(slide, rows, M, 1.6, W, [4.2, 1.15, 2.2, 2.2, 2.48], row_h=0.42, size=10, mono_cols={2, 3, 4})
    fill_row(table, 2, PALE_ACCENT)
    for i in (5, 6, 7):
        fill_row(table, i, PALE_TEAL)
    leak_text = (f" Versi leakage-free memberi cerita yang sama ({pct(LEAK['accuracy'])} akurasi, "
                 f"{pct(LEAK['fdr'])} FDR)." if LEAK else "")
    callout(slide, "FDR 35,8% vs klaim 98,4%. Bukan soal tuning: dengan mask satu fitur, classifier hanya menangkap "
                   "sepertiga drive yang benar-benar gagal." + leak_text,
            M, 5.2, W, 0.9, ACCENT, 10.5)
    add_footer(slide, n)
    notes(slide, "Nazwar", "Baris merah muda = hasil kita; baris biru muda = klaim paper. Selisih FDR adalah intinya.")


def slide_why(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Replikasi · analisis", "Kenapa fitness paper ambruk ke satu fitur", section="BAGIAN 01")
    bullets(slide, [
        "Menambah fitur menambah spread ke jarak dalam kelas, tetapi hanya menambah jarak antar-centroid jika "
        "kedua rata-rata benar-benar berbeda.",
        "Akibatnya satu fitur yang sangat baik (#187) mengalahkan kombinasi 12 fitur paper: 0,811 vs 0,955.",
        "GA dan GWO menemukan optimum yang sama di 30/30 seed; PSO meleset di sebagian run.",
        "Random search mendeteksi lebih banyak kegagalan (FDR 43,5% vs 35,8%): mengoptimalkan fitness ini "
        "membuat classifier lebih buruk.",
        "Daftar GA paper berisi #3, #10, dan #187; tier 2 paper membuang tepat ketiganya.",
        "Kesimpulan: formulanya benar secara matematis, tetapi bukan proxy yang baik untuk kualitas klasifikasi.",
    ], M, 1.66, 7.65, 4.2, size=11.5)
    stat_stack(slide, [
        ("0,811", "fitness #187 sendirian"),
        ("0,955", "fitness 12 fitur paper"),
        ("43,5% vs 35,8%", "FDR random search vs GA"),
    ], 8.45, 1.66, 4.33, each=1.08, gap=0.14, tone=ACCENT)
    callout(slide, "Ini yang memotivasi fitness alternatif di Bagian 2: optimasi yang lebih baik belum tentu "
                   "classifier yang lebih baik.", M, 6.05, W, 0.6, TEAL, 11)
    add_footer(slide, n)
    notes(slide, "Nabil", "Slide paling penting di Bagian 1. Jelaskan mekanisme rasio, bukan cuma angkanya.")


def slide_undersampling(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Replikasi · uji asumsi", "Ukuran dataset bukan penyebab: under-sampling kita sama dengan paper",
               section="BAGIAN 01")
    us = {v["n_healthy"]: v for v in US["variants"]}
    base = us[1500]
    rows = [
        ["", "Paper", "Kita"],
        ["Drive gagal", "565", idn(base["n_failed"])],
        ["Drive sehat", "1.500", idn(base["n_healthy_actual"])],
        ["Total", "2.065", idn(base["n"])],
        ["Proporsi gagal", "27,4%", pct(base["failed_share"])],
        ["Atribut", "42", str(base["masks"]["all24"]["n_features"])],
    ]
    add_table(slide, rows, M, 1.62, 4.95, [1.85, 1.45, 1.65], row_h=0.33, size=9.5, mono_cols={1, 2})
    callout(slide, "Under-sampling 1.500 drive sehat adalah protokol paper. Tidak ada sampling tambahan dari pihak kita.",
            M, 3.68, 4.95, 0.8, ACCENT, 9.8)

    rows = [["Sehat", "Total", "Gagal", "NB 24: acc / FDR", "NB paper-9: acc / FDR"]]
    for key in (1500, 5000, 20000):
        v = us[key]
        a, p9 = v["masks"]["all24"], v["masks"]["paper9"]
        rows.append([
            idn(v["n_healthy"]), idn(v["n"]), pct(v["failed_share"], 1),
            f"{pct(a['accuracy'])} / {pct(a['fdr'])}",
            f"{pct(p9['accuracy'])} / {pct(p9['fdr'])}",
        ])
    add_table(slide, rows, 5.7, 1.62, 7.08, [1.0, 1.25, 0.95, 1.94, 1.94],
              row_h=0.42, size=8.6, mono_cols={0, 1, 2, 3, 4})
    v20 = us[20000]["masks"]["paper9"]
    callout(slide, f"20.000 drive sehat: akurasi {pct(v20['accuracy'])} tetapi FDR {pct(v20['fdr'])}. "
                   "Accuracy naik karena kelas sehat mayoritas, bukan karena deteksi membaik.",
            5.7, 3.42, 7.08, 0.88, ACCENT, 9.8)

    f187 = " / ".join(idn(us[k]["masks"]["paper_feature_187"]["fitness"], 3) for k in (1500, 5000, 20000))
    fall = " / ".join(idn(us[k]["masks"]["all24"]["fitness"], 3) for k in (1500, 5000, 20000))
    bullets(slide, [
        "Kalau undersampling penyebabnya, memperbesar pool sehat seharusnya menaikkan FDR. Yang terjadi sebaliknya.",
        f"Fitness paper tetap memilih #187 di ketiga ukuran data: {f187} vs {fall} untuk 24 fitur.",
        "Uji arah sebaliknya (tabel 1.000 kegagalan) juga tidak mencapai 99%; FDR tertinggi ~66%.",
    ], M, 4.62, W, 1.3, size=10.2)
    callout(slide, "Kesimpulan: ukuran dan rasio data bukan penyebab. Kriteria seleksi (fitness + tier 2) yang bermasalah.",
            M, 6.05, W, 0.62, ACCENT, 10.5)
    add_footer(slide, n)
    notes(slide, "Nazwar", "Jawaban langsung untuk pertanyaan undersampling: ukuran baris sama dengan paper, "
                           "dan memperbesar pool sehat justru menurunkan FDR. Rujuk results/undersampling_check.json.")


def slide_divider(prs, n):
    slide = new_slide(prs)
    tf = _box(slide, 0.65, 0.85, 5.0, 2.3)
    _run(tf.paragraphs[0], "02", 150, FAINT_ACCENT, True, font=MONO)
    tf = _box(slide, 0.75, 3.05, 6.0, 0.3)
    _run(tf.paragraphs[0], "BAGIAN KEDUA", 10, TEAL, True, font=MONO)
    tf = _box(slide, 0.75, 3.38, 11.6, 1.0)
    _run(tf.paragraphs[0], "Ekstensi: di luar paper", 38, INK, True)
    tf = _box(slide, 0.75, 4.45, 10.8, 0.8)
    _run(tf.paragraphs[0], "Mulai dari sini, semua hasil adalah kontribusi kelompok. Paper inti berhenti di "
                           "Bagian 1; tidak ada klaim paper yang diubah.", 13, MUTED)
    items = [
        ("01", "Optimizer GWO dan PSO"),
        ("02", "Fitness berbasis classifier"),
        ("03", "Tes skenario terkontrol"),
    ]
    for i, (num, label) in enumerate(items):
        x = 0.75 + i * 3.95
        rect(slide, x, 5.62, 0.05, 0.5, fill=TEAL)
        tf = _box(slide, x + 0.18, 5.6, 3.6, 0.6)
        par = tf.paragraphs[0]
        _run(par, num + "  ", 10, TEAL, True, font=MONO)
        _run(par, label, 12, INK, True)
    add_footer(slide, n)
    notes(slide, "Rayyan", "Transisi tegas. Semua slide setelah ini bertanda teal dan bukan bagian paper.")


def slide_extension_method(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Ekstensi · metodologi", "Dua perubahan di luar paper: optimizer baru dan fitness classifier",
               tone=TEAL, section="BAGIAN 02")
    rect(slide, M, 1.6, 6.35, 3.1, fill=WHITE, line=RULE)
    rect(slide, M, 1.6, 0.055, 3.1, fill=TEAL)
    tf = _box(slide, M + 0.22, 1.72, 5.95, 3.6)
    par = tf.paragraphs[0]
    _run(par, "YANG BERUBAH", 9, TEAL, True, font=MONO)
    par = tf.add_paragraph()
    par.space_before = Pt(8)
    _run(par, "1. Optimizer", 11.5, INK, True)
    par = tf.add_paragraph()
    par.line_spacing = 1.05
    _run(par, "GA → GA / PSO / GWO / random. Mask, data, dan anggaran tetap sama: 100 kandidat × 80 iterasi.",
         10, INK)
    par = tf.add_paragraph()
    par.space_before = Pt(12)
    _run(par, "2. Fitness", 11.5, INK, True)
    par = tf.add_paragraph()
    _run(par, "f(m) = 0,99 × balanced error + 0,01 × fitur terpakai", 11, TEAL, True, font=MONO)
    par = tf.add_paragraph()
    par.space_before = Pt(4)
    _run(par, "balanced error = 1 − (FDR + (1 − FPR)) / 2, dihitung dengan inner 3-fold CV.", 9.5, MUTED)
    rows = [
        ["Optimizer", "Representasi", "Cara bergerak"],
        ["GA", "bit mask", "crossover + mutasi + elitism"],
        ["PSO", "posisi + velocity", "sigmoid(velocity), pbest/gbest"],
        ["GWO", "kontinu [0,1]", "alpha/beta/delta, lalu binarisasi"],
        ["Random", "mask acak", "sampling seragam"],
    ]
    add_table(slide, rows, 7.2, 1.6, 5.58, [1.15, 1.65, 2.78], row_h=0.62, size=9)
    callout(slide, "GWO dan PSO bukan bagian paper inti. Paper hanya memakai GA; perbandingan ini inisiatif kelompok.",
            M, 4.95, W, 0.68, TEAL, 11)
    tf = _box(slide, M, 5.85, W, 0.26)
    _run(tf.paragraphs[0], "Semua optimizer diukur dengan data split dan metrik yang sama.",
         9, MUTED, font=MONO)
    add_footer(slide, n)
    notes(slide, "Rayyan", "Dua perubahan saja: optimizer dan fitness. Tekankan GWO/PSO di luar paper.")


def slide_extension_results(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Ekstensi · evaluasi tiap algoritma",
               "Dengan fitness classifier, semua optimizer menemukan subset ~7 fitur",
               tone=TEAL, section="BAGIAN 02")
    tf = _box(slide, M, 1.58, 5.9, 0.26)
    _run(tf.paragraphs[0], "FITNESS PAPER (COMPACTNESS / SEPARABILITY)", 9, ACCENT, True, font=MONO)
    tf = _box(slide, 6.7, 1.58, 5.9, 0.26)
    _run(tf.paragraphs[0], "FITNESS CLASSIFIER (NB + UKURAN)", 9, TEAL, True, font=MONO)

    def mini(top, left, summary):
        rows = [["Opt", "Fitness", "#F", "Acc", "FPR", "FDR"]]
        for name in ("ga", "pso", "gwo", "random"):
            s = summary[name]
            rows.append([
                name.upper() if name != "random" else "Random",
                idn(s["fitness"]["mean"], 4),
                idn(s["n_selected"]["mean"], 1),
                pct(s["test"]["nb"]["accuracy"]["mean"]),
                pct(s["test"]["nb"]["fpr"]["mean"]),
                pct(s["test"]["nb"]["fdr"]["mean"]),
            ])
        return add_table(slide, rows, left, top, 5.9, [1.15, 1.35, 0.6, 1.0, 0.85, 0.95],
                         row_h=0.37, size=8.5, mono_cols={1, 2, 3, 4, 5})

    mini(1.9, M, P)
    t2 = mini(1.9, 6.7, C)
    fill_row(t2, 1, PALE_TEAL)
    callout(slide, f"Baseline semua 24 atribut: akurasi {pct(BASE['accuracy'])}, FPR {pct(BASE['fpr'])}, "
                   f"FDR {pct(BASE['fdr'])}. Semua mask classifier mengalahkannya pada drive uji.",
            M, 4.05, W, 0.6, TEAL, 10.5)
    bullets(slide, [
        f"GA: mean fitness terbaik dan variansi terkecil; GWO mencapai plateau paling cepat "
        f"({idn(C['gwo']['reached_at_iter']['mean'], 1)} iterasi vs GA {idn(C['ga']['reached_at_iter']['mean'], 1)}); "
        f"PSO paling lambat ({idn(C['pso']['reached_at_iter']['mean'], 1)}).",
        f"Pada test drive, keempat optimizer berada dalam 0,5 poin persentase pada semua metrik.",
        f"Model NB turun dari {idn(TIM['all']['nb']['model_bytes'] / 1024, 1)} KB menjadi "
        f"{idn(TIM['classifier/ga']['nb']['model_bytes'] / 1024, 1)} KB; inferensi "
        f"{idn(TIM['all']['nb']['us_per_sample'], 2)} → {idn(TIM['classifier/ga']['nb']['us_per_sample'], 2)} µs/drive.",
        "Fitness paper tetap memilih 2–3 fitur dengan FDR rendah; fitness classifier memilih 7–9 fitur.",
    ], M, 4.78, W, 2.0, size=10.5)
    add_footer(slide, n)
    notes(slide, "Rayyan", "Tabel kiri fitness bagus tapi FDR jelek; tabel kanan lebih seimbang. Semua mengalahkan baseline.")


def slide_scenario(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Ekstensi · tes skenario", "Ubah hanya optimizer, tahan semua yang lain",
               tone=TEAL, section="BAGIAN 02")
    bullets(slide, [
        "Data split tetap (seed 0): 1.374 drive selection, 687 drive test.",
        "Fitness sama, anggaran sama (100 × 80 = 8.000 evaluasi), seed 0–29.",
        "Satu-satunya variabel yang berubah: algoritma pencarian.",
        "Metrik diukur pada test drive yang tidak pernah dilihat optimizer.",
        "Tujuannya bukan mencari pemenang, tetapi mengukur seberapa besar pengaruh optimizer.",
    ], M, 1.68, 5.5, 3.4, size=11.5)
    fit_picture(slide, FIG / "convergence.png", 6.25, 1.6, 6.5, 3.0)
    tf = _box(slide, 6.25, 4.66, 6.5, 0.26)
    _run(tf.paragraphs[0], "Kurva konvergensi: GWO cepat, PSO lambat, GA paling stabil.", 9, MUTED, font=MONO)
    callout(slide, "Hasil: pada test drive, perbedaan antar-optimizer < 0,5 pp. GA vs PSO p = 0,18 (tidak berbeda); "
                   "GWO vs GA p = 0,004 (sedikit lebih buruk di akhir, tetapi konvergen ~2× lebih cepat).",
            M, 5.05, W, 0.9, TEAL, 10.5)
    callout(slide, "Kesimpulan: fitness menentukan, optimizer hanya memengaruhi kecepatan dan konsistensi.",
            M, 6.1, W, 0.5, TEAL, 12)
    add_footer(slide, n)
    notes(slide, "Rayyan", "Eksperimen terkontrol: satu variabel berubah. Sebut p-value dan kesimpulannya.")


def slide_findings(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Temuan & keterbatasan", "Apa yang berhasil direplikasi, apa yang tidak",
               section="PENUTUP")
    section_label(slide, "Replikasi", M, 1.62)
    bullets(slide, [
        "Data kami cocok dengan paper: 561 vs 565 drive gagal, 1.500 sehat.",
        "Daftar GA paper (12 fitur) mengalahkan semua 24 atribut: 86,8% vs 82,7% akurasi.",
        "SVM mendeteksi kegagalan jauh lebih buruk daripada Naive Bayes, seperti di paper.",
    ], M, 1.94, 7.2, 1.7, size=10.5)
    section_label(slide, "Ekstensi (di luar paper)", M, 3.55, TEAL)
    bullets(slide, [
        f"Klaim 99% tidak tereproduksi: fitness paper memilih satu fitur, FDR {pct(GA1['fdr'])}.",
        f"Fitness classifier menaikkan akurasi {pct(BASE['accuracy'])} → {pct(C['ga']['test']['nb']['accuracy']['mean'])} "
        f"dan FDR {pct(BASE['fdr'])} → {pct(C['ga']['test']['nb']['fdr']['mean'])} pada test drive.",
        "Optimizer hampir tidak berpengaruh pada performa akhir; GWO hanya lebih cepat konvergen.",
    ], M, 3.87, 7.2, 2.1, size=10.5)
    section_label(slide, "Keterbatasan", 8.1, 1.62, MUTED)
    bullets(slide, [
        "Dataset hanya Seagate dan 24 atribut, bukan 42.",
        "Protokol paper-style optimistis; kami juga melaporkan leakage-free.",
        "Naive Bayes kami CategoricalNB 10 bin, bukan mvmn MATLAB.",
        "Satu split test (seed 0); 30 seed hanya untuk optimizer.",
        "Threshold tier 2 = 0,5 adalah asumsi.",
    ], 8.1, 1.94, 4.7, 3.9, size=10)
    callout(slide, "Uji tambahan: 5.000–20.000 drive sehat menaikkan akurasi semu tetapi FDR jatuh ke 1–20%; "
                   "undersampling bukan penyebab. Metode paper tidak reprodusibel apa adanya, dan penyebabnya "
                   "bisa diisolasi ke fitness function.", M, 5.98, W, 0.78, ACCENT, 10)
    add_footer(slide, n)
    notes(slide, "Nazwar", "Pisahkan hasil replikasi dan hasil ekstensi. Bagian ekstensi dibantu Rayyan. Jujur soal keterbatasan.")


def slide_team(prs, n):
    slide = new_slide(prs)
    add_header(slide, "Pembagian tugas", "Lima orang, lima modul yang bisa ditunjuk di repo", section="PENUTUP")
    rows = [["Nama", "NRP", "Fokus presentasi", "File utama"]]
    for m in CFG["team"]:
        rows.append([m["name"], m["nrp"], m["focus"], m["files"]])
    table = add_table(slide, rows, M, 1.62, W, [2.65, 1.35, 3.5, 4.73], row_h=0.62, size=9, mono_cols={1, 3})
    table.rows[0].height = Inches(0.4)
    callout(slide, "Pembagian mengikuti PRD awal proyek. Modul inti tetap dibangun bersama; tabel ini untuk "
                   "menentukan siapa menjawab pertanyaan pada bagian tertentu saat demo.",
            M, 5.5, W, 0.75, ACCENT, 10.5)
    add_footer(slide, n)
    notes(slide, "Nafi", "Sebut tiap orang dan file yang mereka kuasai. Ini peta untuk sesi tanya jawab.")


def slide_close(prs, n):
    slide = new_slide(prs)
    rect(slide, 0, 0, 0.16, 7.5, fill=ACCENT)
    tf = _box(slide, 0.9, 0.95, 11.7, 0.9)
    _run(tf.paragraphs[0], "Terima kasih.", 38, INK, True)
    tf = _box(slide, 0.9, 1.95, 11.7, 0.4)
    _run(tf.paragraphs[0], "Pertanyaan dan diskusi dipersilakan.", 15, MUTED)
    bullets(slide, [
        "Replikasi jujur lebih berharga daripada angka yang dipaksakan cocok.",
        "Fitness function adalah keputusan desain paling berpengaruh di pipeline ini.",
        "Optimizer yang lebih cepat tidak otomatis memberi classifier yang lebih baik.",
    ], 0.9, 2.9, 11.5, 1.5, size=13)
    rect(slide, 0.9, 4.95, 11.5, 1.05, fill=WHITE, line=RULE)
    rect(slide, 0.9, 4.95, 0.07, 1.05, fill=ACCENT)
    tf = _box(slide, 1.15, 5.08, 11.0, 0.85)
    par = tf.paragraphs[0]
    _run(par, "REPO   ", 9, ACCENT, True, font=MONO)
    _run(par, CFG["repo"], 11, INK, True, font=MONO)
    par2 = tf.add_paragraph()
    par2.space_before = Pt(4)
    _run(par2, "Demo cepat: .venv/bin/python experiments/run_replication.py --synthetic", 9, MUTED, font=MONO)
    add_footer(slide, n)
    notes(slide, "Nafi", "Tutup dengan tiga takeaway, lalu buka sesi tanya jawab.")


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide_title(prs)
    slide_agenda(prs, 2)
    slide_background(prs, 3)
    slide_paper(prs, 4)
    slide_dataset(prs, 5)
    slide_fitness_ga(prs, 6)
    slide_tier2(prs, 7)
    slide_pipeline(prs, 8)
    slide_decisions(prs, 9)
    slide_replication(prs, 10)
    slide_why(prs, 11)
    slide_undersampling(prs, 12)
    slide_divider(prs, 13)
    slide_extension_method(prs, 14)
    slide_extension_results(prs, 15)
    slide_scenario(prs, 16)
    slide_findings(prs, 17)
    slide_team(prs, 18)
    slide_close(prs, 19)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"slides: {len(prs.slides._sldIdLst)}")
    print(OUT.relative_to(ROOT))
    print(f"size: {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
