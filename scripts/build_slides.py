"""Build the final-project deck (16 slides, Indonesian) for the HDD GA feature-selection project.

Numbers come from results/extension.json and results/replication_ga_real.json; team and title from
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

R = json.loads((ROOT / "results/extension.json").read_text(encoding="utf-8"))
REP = json.loads((ROOT / "results/replication_ga_real.json").read_text(encoding="utf-8"))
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
LEAK = row("ga+tier2", "nb", "leakage_free")

INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x5B, 0x67, 0x70)
BLUE = RGBColor(0x4C, 0x78, 0xA8)
RED = RGBColor(0xE4, 0x57, 0x56)
GREEN = RGBColor(0x2F, 0x8F, 0x5B)
LIGHT = RGBColor(0xF2, 0xF5, 0xF8)
PALE_RED = RGBColor(0xFD, 0xEC, 0xEA)
RULE = RGBColor(0xD9, 0xE2, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Calibri"
M = 0.55
W = 12.23
FOOTER = f"{CFG['course']} · {CFG['group']} · {CFG['event']}"


def idn(v, digits: int = 0) -> str:
    """Indonesian number format: '.' thousands, ',' decimals."""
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


def _run(par, text, size, color=INK, bold=False, italic=False):
    run = par.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return run


def flat(shape):
    """Drop the theme effect reference that renders as a grey drop shadow."""
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    shape.shadow.inherit = False
    return shape


def no_borders(cell):
    """Replace the inherited gridline with an explicit nothing, in schema order."""
    tcPr = cell._tc.get_or_add_tcPr()
    for side in ("B", "T", "R", "L"):
        tag = f"ln{side}"
        old = tcPr.find(qn(f"a:{tag}"))
        if old is not None:
            tcPr.remove(old)
        tcPr.insert(0, parse_xml(f'<a:{tag} {nsdecls("a")} w="0"><a:noFill/></a:{tag}>'))


def add_header(slide, kicker: str, title: str):
    tf = _box(slide, M, 0.32, W, 0.3)
    _run(tf.paragraphs[0], kicker.upper(), 10.5, BLUE, True)
    tf = _box(slide, M, 0.6, W, 0.8)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _run(tf.paragraphs[0], title, 23, INK, True)
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(M), Inches(1.44), Inches(W), Inches(0.012))
    rule.fill.solid()
    rule.fill.fore_color.rgb = RULE
    rule.line.fill.background()
    flat(rule)


def add_footer(slide, n: int):
    tf = _box(slide, M, 7.06, 9.0, 0.25)
    _run(tf.paragraphs[0], FOOTER, 8.5, MUTED)
    tf = _box(slide, 12.0, 7.06, 0.78, 0.25)
    tf.paragraphs[0].alignment = PP_ALIGN.RIGHT
    _run(tf.paragraphs[0], str(n), 8.5, MUTED)


def bullets(slide, items, left, top, width, height, size: float = 14):
    tf = _box(slide, left, top, width, height)
    for i, item in enumerate(items):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(7)
        par.line_spacing = 1.1
        _run(par, "• " + item, size, INK)


def fit_picture(slide, name: str, left, top, width, height):
    path = FIG / f"{name}.png"
    ow, oh = Image.open(path).size
    scale = min(width / ow, height / oh)
    w, h = ow * scale, oh * scale
    slide.shapes.add_picture(
        str(path),
        Inches(left + (width - w) / 2),
        Inches(top + (height - h) / 2),
        Inches(w),
        Inches(h),
    )


def add_table(slide, data, left, top, width, col_widths, row_h=0.33, size: float = 10.5):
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
    for i, row_values in enumerate(data):
        for j, value in enumerate(row_values):
            cell = table.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            no_borders(cell)
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = BLUE
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
            par = cell.text_frame.paragraphs[0]
            cell.text_frame.word_wrap = True
            _run(par, str(value), size, WHITE if i == 0 else INK, i == 0)
    return table


def notes(slide, speaker: str, text: str):
    slide.notes_slide.notes_text_frame.text = f"Pembicara: {speaker}\n{text}"


def stat_cards(slide, items, top, height=1.05, left=M, width=W):
    n = len(items)
    gap = 0.16
    w = (width - gap * (n - 1)) / n
    for i, (big, label) in enumerate(items):
        card = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left + i * (w + gap)), Inches(top), Inches(w), Inches(height)
        )
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT
        card.line.fill.background()
        flat(card)
        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = Inches(0.06)
        par = tf.paragraphs[0]
        par.alignment = PP_ALIGN.CENTER
        _run(par, big, 22, BLUE, True)
        par2 = tf.add_paragraph()
        par2.alignment = PP_ALIGN.CENTER
        _run(par2, label, 9.5, MUTED)


def callout(slide, text, left, top, width, height, color=BLUE, size=11.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.fill.background()
    flat(box)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.06), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()
    flat(bar)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.1)
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.LEFT
    _run(par, text, size, INK)


def formula_card(slide, lines, left, top, width, height):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.fill.background()
    flat(box)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.18)
    for i, (text, size, color, bold) in enumerate(lines):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(5)
        par.alignment = PP_ALIGN.LEFT
        _run(par, text, size, color, bold)


def pipeline(slide, labels, top, height=1.0, size: float = 10):
    n = len(labels)
    arrow_w = 0.2
    box_w = (W - arrow_w * (n - 1)) / n
    for i, label in enumerate(labels):
        x = M + i * (box_w + arrow_w)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(top), Inches(box_w), Inches(height))
        box.fill.solid()
        box.fill.fore_color.rgb = BLUE
        box.line.fill.background()
        flat(box)
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = Inches(0.04)
        par = tf.paragraphs[0]
        par.alignment = PP_ALIGN.CENTER
        _run(par, label, size, WHITE, True)
        if i < n - 1:
            arrow = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(x + box_w + 0.03), Inches(top + height / 2 - 0.09),
                Inches(arrow_w - 0.06), Inches(0.18)
            )
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = BLUE
            arrow.line.fill.background()
            flat(arrow)


def protocol_card(slide, title, text, left, top, width, height, color=BLUE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = RULE
    box.line.width = Pt(0.75)
    flat(box)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()
    flat(bar)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.12)
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.LEFT
    _run(par, title, 11.5, color, True)
    par2 = tf.add_paragraph()
    par2.space_before = Pt(4)
    par2.alignment = PP_ALIGN.LEFT
    _run(par2, text, 10, INK)


# ---------------------------------------------------------------- slides


def slide_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    flat(bar)

    tf = _box(slide, 0.9, 0.62, 11.9, 0.3)
    _run(tf.paragraphs[0], "FINAL PROJECT · PEMBELAJARAN MESIN", 11, BLUE, True)
    tf = _box(slide, 0.9, 0.98, 11.9, 1.5)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.line_spacing = 1.05
    _run(par, CFG["title"], 30, INK, True)
    tf = _box(slide, 0.9, 2.52, 11.9, 0.7)
    _run(tf.paragraphs[0], CFG["subtitle"], 14, MUTED)
    tf = _box(slide, 0.9, 3.22, 11.9, 0.3)
    _run(tf.paragraphs[0], f"{CFG['course']} · {CFG['group']} · {CFG['date']}", 12, MUTED)

    rows = [["Nama", "NRP"]] + [[m["name"], m["nrp"]] for m in CFG["team"]]
    add_table(slide, rows, 0.9, 3.72, 11.5, [8.0, 3.5], row_h=0.31, size=10.5)

    callout(
        slide,
        f"Hasil pada {idn(CFGJSON['n_test'])} drive uji yang tidak pernah dilihat optimizer: "
        f"akurasi {pct(C['ga']['test']['nb']['accuracy']['mean'])}, "
        f"FDR {pct(C['ga']['test']['nb']['fdr']['mean'])}, alarm palsu {pct(C['ga']['test']['nb']['fpr']['mean'])}.",
        0.9, 5.95, 11.5, 0.72, GREEN, 11.5,
    )
    notes(slide, "Nafi", "Perkenalkan tim, lalu buka dengan satu kalimat: kita mereplikasi paper GA untuk seleksi fitur HDD, "
                         "lalu menguji apakah optimizer atau fitness yang menentukan.")


def slide_agenda(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Agenda", "Tujuh bagian, satu pertanyaan: apa yang benar-benar menentukan hasil?")
    items = [
        ("Latar belakang", "mengapa prediksi kegagalan HDD dan seleksi fitur"),
        ("Referensi paper", "metode yang direplikasi dan paper pendukung ekstensi"),
        ("Dataset", "Backblaze SMART 2015: 2.061 drive, 24 atribut"),
        ("Metodologi", "fitness, GA, PSO, GWO, dan tier 2 significance"),
        ("Alur pengerjaan", "dari CSV mentah sampai metrik evaluasi"),
        ("Evaluasi tiap algoritma", "replikasi paper dan perbandingan optimizer"),
        ("Tes skenario", "eksperimen terkontrol: fitness vs optimizer"),
    ]
    for col, chunk in enumerate((items[:4], items[4:])):
        left = M + col * 6.2
        tf = _box(slide, left, 1.75, 5.9, 4.6)
        for k, (title, text) in enumerate(chunk):
            i = k + (0 if col == 0 else 4)
            par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            par.space_after = Pt(0)
            _run(par, f"{i + 1:02d}  ", 14, BLUE, True)
            _run(par, title, 14, INK, True)
            par2 = tf.add_paragraph()
            par2.space_before = Pt(2)
            par2.space_after = Pt(16)
            _run(par2, "     " + text, 11, MUTED)
    callout(slide, "Bagian 6 dan 7 adalah inti kontribusi: replikasi yang jujur, lalu eksperimen yang mengisolasi penyebabnya.",
            M, 5.85, W, 0.7, BLUE, 11.5)
    add_footer(slide, n)
    notes(slide, "Nafi", "Bacakan alur singkat; tekankan bahwa evaluasi dan tes skenario adalah bagian yang paling penting.")


def slide_background(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Latar belakang", "Drive gagal, data kesehatan berlimpah, tetapi sebagian besar atribut adalah noise")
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
        "Masalahnya, banyak atribut konstan, duplikat, atau tidak informatif; model dengan semua atribut lebih lambat "
        "dan lebih berisik.",
        "Seleksi fitur memilih subset kecil yang mempertahankan atau meningkatkan kemampuan deteksi.",
        "Paper yang direplikasi mengklaim 12 atribut dari GA, lalu 9 setelah tier 2, mencapai akurasi ~99% dan FDR ~98%.",
    ], M, 2.85, W, 3.4, size=12.5)
    callout(slide, "Pertanyaan proyek: apakah subset yang dipilih benar-benar lebih baik, dan seberapa besar "
                   "pengaruh optimizer dibanding fitness function?",
            M, 5.7, W, 0.7, BLUE, 12)
    add_footer(slide, n)
    notes(slide, "Nafi", "Jelaskan SMART dengan contoh konkret. Akhiri dengan klaim paper: 42 atribut menjadi 9, akurasi 99%.")


def slide_refs(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Referensi paper", "Satu paper direplikasi, tiga paper menjadi rujukan ekstensi")
    rows = [
        ["Peran", "Paper", "Dipakai untuk"],
        ["Inti (direplikasi)",
         "Ahmad, Khan, Kim & Kim (2020). Feature Selection for Improving Failure Detection in HDD Using a "
         "Genetic Algorithm and Significance Scores. Applied Sciences 10(9):3200.",
         "GA + skor signifikansi + Naive Bayes/SVM"],
        ["Algoritma",
         "Mirjalili, Mirjalili & Lewis (2014). Grey Wolf Optimizer. Advances in Engineering Software 69:46–61.",
         "Persamaan GWO kontinu"],
        ["Biner",
         "Emary, Zawbaa & Hassanien (2016). Binary grey wolf optimization for feature selection. Neurocomputing 172:371–381.",
         "Binarisasi GWO + bobot fitness 0,99/0,01"],
        ["Algoritma",
         "Kennedy & Eberhart (1997). A discrete binary version of the particle swarm algorithm. IEEE SMC.",
         "Binary PSO"],
        ["Data",
         "Backblaze Drive Stats, https://www.backblaze.com/drivestats",
         "SMART harian Jan–Sep 2015"],
    ]
    table = add_table(slide, rows, M, 1.62, W, [1.75, 7.2, 3.28], row_h=0.72, size=9)
    table.rows[0].height = Inches(0.36)
    callout(slide, "Paper inti hanya memakai GA. GWO dan PSO adalah inisiatif kelompok, bukan bagian dari paper.",
            M, 5.78, W, 0.62, RED, 11)
    add_footer(slide, n)
    notes(slide, "Nafi", "Tegaskan pembagian peran: paper inti untuk replikasi, tiga paper lain hanya rujukan algoritma.")


def slide_dataset(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Dataset", "Backblaze 2015: 12,6 juta baris drive-hari menjadi 2.061 drive")
    rows = [
        ["Aspek", "Nilai"],
        ["Periode", "1 Jan – 30 Sep 2015 (273 hari)"],
        ["Baris drive-hari", "12.627.651"],
        ["Drive unik", "54.398"],
        ["Drive gagal (periode)", "1.146"],
        ["Setelah cleaning", "561 gagal + 1.500 sehat = 2.061"],
        ["Atribut", "24 (paper: 42)"],
    ]
    add_table(slide, rows, M, 1.62, 6.1, [2.3, 3.8], row_h=0.42, size=10)
    bullets(slide, [
        "Aturan cleaning: buang drive-day dengan nilai kosong; buang power-on hours > 87.600 jam (10 tahun).",
        "Drive gagal memakai baris pada hari kegagalan; drive sehat memakai satu hari acak.",
        "1.500 drive sehat diambil acak (seed 0) dari 24.419 kandidat.",
        "Hanya 24 atribut yang dilaporkan oleh ≥50% drive gagal; paper memakai 42.",
        "Semua drive yang tersisa adalah Seagate (6 model); #3 dan #10 konstan 0; #190 = #194 dan #197 = #198.",
    ], 6.95, 1.68, 5.85, 3.8, size=11.5)
    callout(slide, "Konsekuensi: hasil kami tidak akan identik dengan paper karena atribut dan sampel drive berbeda. "
                   "Selisih 4 drive dari sampel paper bukan masalah; selisih 18 atribut adalah batas data.",
            M, 5.9, W, 0.8, BLUE, 11)
    add_footer(slide, n)
    notes(slide, "Bima", "Sebut sumber, periode, aturan cleaning, dan kenapa hanya 24 atribut. Ini yang membuat replikasi tidak apple-to-apple.")


def slide_fitness(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Metodologi · fitness", "Satu mask, satu skor: optimizer mencari subset, fitness menilai subset")
    formula_card(slide, [
        ("Representasi", 11, MUTED, True),
        ("m ∈ {0,1}²⁴   →   1 = atribut dipakai, 0 = dibuang", 12.5, INK, False),
        ("", 5, INK, False),
        ("Fitness paper (lebih kecil lebih baik)", 11, MUTED, True),
        ("compactnessₖ = rata-rata jarak sampel kelas k ke centroid kelas k", 11.5, INK, False),
        ("separability = jarak antara centroid sehat dan centroid gagal", 11.5, INK, False),
        ("fitness(m) = ((C_sehat + C_gagal) / 2) / separability", 12.5, BLUE, True),
        ("", 5, INK, False),
        ("Mask kosong = ∞ · fitur di-z-score sebelum dihitung", 10.5, MUTED, False),
    ], M, 1.75, 6.8, 3.55)
    bullets(slide, [
        "Setiap drive adalah titik; setiap atribut terpilih adalah satu sumbu.",
        "Compactness kecil = kelas rapat. Separability besar = dua kelas berjauhan.",
        "Rasio ini yang dipakai paper; kami mengimplementasikannya persis (eq. 5–10).",
        "Contoh pada data kami: #187 sendiri memberi fitness 0,811; 12 fitur pilihan paper justru 0,955.",
        "Angka itu adalah benih masalah yang dibahas di bagian evaluasi.",
    ], 7.65, 1.75, 5.15, 4.3, size=12)
    callout(slide, "Pertanyaannya: apakah fitness yang lebih rendah selalu berarti classifier yang lebih baik?",
            M, 5.65, W, 0.62, BLUE, 12)
    add_footer(slide, n)
    notes(slide, "Nabil", "Pastikan audiens paham 'lebih kecil lebih baik'. Sebut contoh 0,811 vs 0,955 sebagai teaser.")


def slide_optimizers(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Metodologi · optimizer", "Empat pencari, satu anggaran: 100 kandidat × 80 iterasi = 8.000 evaluasi")
    rows = [
        ["Optimizer", "Representasi", "Cara bergerak", "Peran"],
        ["GA", "bit mask", "crossover 2 titik (p=0,8) + mutasi 1/n; elitism (μ+λ): 200 kandidat, sisakan 100 terbaik",
         "metode paper"],
        ["PSO", "posisi + velocity per bit", "v = 0,7v + 1,5r₁(pbest−x) + 1,5r₂(gbest−x); bit = sigmoid(v)",
         "ekstensi"],
        ["GWO", "posisi kontinu [0,1]", "alpha/beta/delta; A = 2ar₁−a, C = 2r₂; binarisasi sigmoid(10(x−0,5))",
         "ekstensi"],
        ["Random", "mask acak", "sampling seragam dari 2²⁴ kemungkinan", "baseline"],
    ]
    add_table(slide, rows, M, 1.62, W, [1.3, 2.5, 6.3, 2.13], row_h=0.74, size=9.5)
    callout(slide, "Semua optimizer memakai fitness, data, dan anggaran yang sama. Setiap run memakai seed; "
                   "ekstensi mengulang 30 seed untuk mengukur variansi.",
            M, 5.48, W, 0.68, BLUE, 11)
    bullets(slide, [
        "GA adalah metode paper; PSO dan GWO adalah kontribusi kelompok.",
        "GWO berjalan di ruang kontinu lalu dibinarisasi; PSO memakai sigmoid pada velocity.",
    ], M, 6.3, W, 0.6, size=10.5)
    add_footer(slide, n)
    notes(slide, "Nafi", "Satu kalimat per optimizer. Tekankan anggaran identik supaya perbandingan adil.")


def slide_pipeline(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Alur pengerjaan", "Dari CSV mentah ke metrik, dengan tiga protokol evaluasi")
    pipeline(slide, [
        "Backblaze\nCSV harian", "build_dataset.py", "Dataset\n2.061 × 24", "Tier 1\noptimizer",
        "Tier 2\nsignificance", "Naive Bayes\n/ SVM", "3-fold CV",
    ], 1.65, 0.95, size=9.5)
    cards = [
        ("Paper-style", "Pilih fitur sekali di semua data, lalu cross-validate. Ini yang dilaporkan paper; "
                        "skornya optimistis karena pemilihan sudah melihat data uji.", BLUE),
        ("Leakage-free", "Pilih ulang fitur di setiap training fold; test fold tidak pernah dilihat. "
                         "Lebih lambat, tetapi jujur.", GREEN),
        ("Ekstensi", "Split tetap 2/3 selection dan 1/3 test. Optimizer hanya melihat 1.374 drive; "
                     "687 drive test disimpan sampai akhir.", RED),
    ]
    cw = (W - 0.4) / 3
    for i, (title, text, color) in enumerate(cards):
        protocol_card(slide, title, text, M + i * (cw + 0.2), 3.05, cw, 1.9, color)
    callout(slide, "Urutan ini yang membuat hasil bisa dipercaya: pilih fitur, latih model, baru ukur di data yang "
                   "belum pernah dilihat proses seleksi.", M, 5.35, W, 0.7, BLUE, 11.5)
    add_footer(slide, n)
    notes(slide, "Nafi", "Telusuri panah alur. Bedakan tiga protokol: paper-style, leakage-free, dan split ekstensi.")


def slide_significance(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Metodologi · tier 2", "Skor signifikansi per fitur — dan mengapa ia menghukum fitur terbaik")
    bullets(slide, [
        "Tier 2 menilai satu fitur pada satu waktu, bukan sebagai kelompok seperti GA.",
        "Skor = proporsi drive gagal yang nilainya lebih dekat ke rata-rata kelas gagal daripada ke rata-rata kelas sehat.",
        "Threshold 0,5: fitur yang tidak lebih baik dari koin dibuang. Paper tidak menyebut angkanya; ini asumsi kami.",
        "Jika semua fitur jatuh di bawah threshold, fitur dengan skor tertinggi tetap disimpan.",
    ], M, 1.68, 6.5, 3.0, size=12)
    formula_card(slide, [
        ("skorⱼ = mean atas drive gagal i dari [ |xᵢⱼ − μ_gagalⱼ| < |xᵢⱼ − μ_sehatⱼ| ]", 12, BLUE, True),
    ], M, 4.05, 6.5, 0.9)
    rows = [
        ["Fitur", "Skor", "Keputusan"],
        ["#187 Reported Uncorrectable", "0,15", "buang"],
        ["#197 Pending Sector", "0,11", "buang"],
        ["#5 Reallocated Sector", "0,14", "buang"],
        ["#189 High Fly Writes", "0,95", "simpan"],
        ["#191 G-Sense Error Rate", "0,95", "simpan"],
    ]
    table = add_table(slide, rows, 7.55, 1.68, 5.23, [3.0, 1.0, 1.23], row_h=0.42, size=9.5)
    for j in range(3):
        table.cell(1, j).fill.fore_color.rgb = PALE_RED
        table.cell(2, j).fill.fore_color.rgb = PALE_RED
        table.cell(3, j).fill.fore_color.rgb = PALE_RED
    callout(slide, "Penyebab: counter error bernilai 0 di mayoritas drive, termasuk sekitar separuh drive gagal. "
                   "Beberapa outlier menarik rata-rata, sehingga drive gagal tipikal justru lebih dekat ke rata-rata sehat. "
                   "Tier 2 jadi mempertahankan fitur yang salah pada data ini.",
            M, 5.2, W, 1.05, RED, 10.5)
    add_footer(slide, n)
    notes(slide, "Nazwar", "Bacakan definisi skor. Jelaskan kenapa #187 dapat 0,15: distribusinya nol dan sangat skewed.")


def slide_replication(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Evaluasi · replikasi", "Paper mengklaim 99%; implementasi persis formulanya memilih satu fitur")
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
    table = add_table(slide, rows, M, 1.6, W, [4.2, 1.2, 2.2, 2.2, 2.43], row_h=0.42, size=10)
    for j in range(5):
        table.cell(2, j).fill.fore_color.rgb = PALE_RED
    for i in (5, 6, 7):
        for j in range(5):
            table.cell(i, j).fill.fore_color.rgb = LIGHT
    callout(slide, "FDR 35,8% vs klaim 98,4%. Bukan soal tuning: dengan mask satu fitur, classifier hanya menangkap "
                   "sepertiga drive yang benar-benar gagal. Versi leakage-free memberi cerita yang sama "
                   f"({pct(LEAK['accuracy'])} akurasi, {pct(LEAK['fdr'])} FDR).",
            M, 5.25, W, 0.95, RED, 11)
    add_footer(slide, n)
    notes(slide, "Nabil", "Bacakan baris GA kami dan baris klaim paper. Tegaskan selisihnya bukan overfitting, tapi perilaku fitness.")


def slide_why(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Evaluasi · analisis", "Rasio compactness/separability secara struktural menyukai subset sangat kecil")
    bullets(slide, [
        "Menambah fitur menambah spread ke jarak dalam kelas, tetapi hanya menambah jarak antar-centroid jika kedua "
        "rata-rata benar-benar berbeda.",
        "Akibatnya satu fitur yang sangat baik (#187) mengalahkan kombinasi 12 fitur paper: 0,811 vs 0,955.",
        "GA dan GWO menemukan optimum yang sama di 30/30 seed; PSO meleset di sebagian run.",
        "Random search justru mendeteksi lebih banyak kegagalan (FDR 43,5% vs 35,8%): mengoptimalkan fitness ini "
        "membuat classifier lebih buruk.",
        "Daftar GA paper berisi #3, #10, dan #187; tier 2 paper membuang tepat ketiganya. Konsisten dengan optimum "
        "#187 plus bit konstan yang tidak berpengaruh.",
        "Kesimpulan: formulanya benar secara matematis, tetapi bukan proxy yang baik untuk kualitas klasifikasi.",
    ], M, 1.68, 7.75, 5.0, size=12)
    cards = [
        ("0,811", "fitness #187 sendirian"),
        ("0,955", "fitness 12 fitur paper"),
        ("43,5% vs 35,8%", "FDR random search vs GA"),
    ]
    for i, (big, label) in enumerate(cards):
        top = 1.72 + i * 1.28
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.55), Inches(top), Inches(4.23), Inches(1.08))
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT
        card.line.fill.background()
        flat(card)
        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = Inches(0.14)
        par = tf.paragraphs[0]
        _run(par, big, 20, RED if i != 2 else BLUE, True)
        par2 = tf.add_paragraph()
        _run(par2, label, 10, MUTED)
    add_footer(slide, n)
    notes(slide, "Nabil", "Ini slide paling penting. Jelaskan mekanismenya pelan-pelan; angka 0,811 vs 0,955 adalah buktinya.")


def slide_extension(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Evaluasi tiap algoritma", "Dengan fitness berbasis classifier, semua optimizer menemukan subset ~7 fitur")
    tf = _box(slide, M, 1.58, 5.9, 0.3)
    _run(tf.paragraphs[0], "Fitness paper (compactness / separability)", 11, BLUE, True)
    tf = _box(slide, 6.7, 1.58, 5.9, 0.3)
    _run(tf.paragraphs[0], "Fitness classifier (NB + ukuran)", 11, GREEN, True)

    def mini(top, left, summary, color):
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
        return add_table(slide, rows, left, top, 5.9, [1.25, 1.35, 0.6, 0.95, 0.85, 0.9], row_h=0.37, size=8.5)

    mini(1.95, M, P, BLUE)
    t2 = mini(1.95, 6.7, C, GREEN)
    for j in range(6):
        t2.cell(1, j).fill.fore_color.rgb = RGBColor(0xE8, 0xF3, 0xEC)

    callout(slide, f"Baseline semua 24 atribut: akurasi {pct(BASE['accuracy'])}, FPR {pct(BASE['fpr'])}, "
                   f"FDR {pct(BASE['fdr'])}. Semua mask classifier mengalahkannya pada drive uji.",
            M, 4.1, W, 0.62, BLUE, 11)
    bullets(slide, [
        f"GA: mean fitness terbaik dan variansi terkecil; GWO mencapai plateau paling cepat "
        f"({idn(C['gwo']['reached_at_iter']['mean'], 1)} iterasi vs GA {idn(C['ga']['reached_at_iter']['mean'], 1)}); "
        f"PSO paling lambat ({idn(C['pso']['reached_at_iter']['mean'], 1)}).",
        f"Pada test drive, keempat optimizer berada dalam 0,5 poin persentase pada semua metrik.",
        f"Ukuran model NB turun dari {idn(TIM['all']['nb']['model_bytes'] / 1024, 1)} KB menjadi "
        f"{idn(TIM['classifier/ga']['nb']['model_bytes'] / 1024, 1)} KB; inferensi "
        f"{idn(TIM['all']['nb']['us_per_sample'], 2)} → {idn(TIM['classifier/ga']['nb']['us_per_sample'], 2)} µs/drive.",
        "Fitness paper tetap memilih 2–3 fitur dan FDR-nya rendah; fitness classifier memilih 7–9 fitur dan mendeteksi "
        "lebih banyak kegagalan.",
    ], M, 4.85, W, 2.1, size=11)
    add_footer(slide, n)
    notes(slide, "Rayyan", "Bacakan dua tabel. Tekankan: tabel kiri fitness bagus tapi FDR jelek; tabel kanan lebih seimbang.")


def slide_scenario(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Tes skenario", "Ubah hanya optimizer, tahan semua yang lain")
    bullets(slide, [
        "Data split tetap (seed 0): 1.374 drive selection, 687 drive test.",
        "Fitness sama, anggaran sama (100 × 80 = 8.000 evaluasi), seed 0–29.",
        "Satu-satunya variabel yang berubah: algoritma pencarian.",
        "Metrik diukur pada test drive yang tidak pernah dilihat optimizer.",
        "Tujuannya bukan mencari pemenang, tetapi mengukur seberapa besar pengaruh optimizer.",
    ], M, 1.68, 5.5, 3.4, size=12)
    fit_picture(slide, "convergence", 6.25, 1.62, 6.5, 3.1)
    tf = _box(slide, 6.25, 4.78, 6.5, 0.3)
    _run(tf.paragraphs[0], "Kurva konvergensi: GWO cepat, PSO lambat, GA paling stabil.", 9.5, MUTED)
    callout(slide, "Hasil: pada test drive, perbedaan antar-optimizer < 0,5 pp. GA vs PSO p = 0,18 (tidak berbeda); "
                   "GWO vs GA p = 0,004 (sedikit lebih buruk di akhir, tetapi konvergen ~2× lebih cepat). "
                   "Perbedaan fitness 0,0004 lebih kecil dari resolusi 687 drive.",
            M, 5.28, W, 1.0, GREEN, 10.5)
    callout(slide, "Kesimpulan: fitness menentukan, optimizer hanya memengaruhi kecepatan dan konsistensi.",
            M, 6.42, W, 0.5, BLUE, 12)
    add_footer(slide, n)
    notes(slide, "Nafi", "Ini eksperimen terkontrol. Sebut satu variabel yang berubah dan hasil p-value-nya.")


def slide_findings(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Temuan & keterbatasan", "Tiga temuan, empat keterbatasan yang kami akui")
    tf = _box(slide, M, 1.62, 6.0, 0.3)
    _run(tf.paragraphs[0], "TEMUAN", 11, BLUE, True)
    bullets(slide, [
        "Replikasi tidak menghasilkan 99%. Fitness paper, diimplementasikan persis, ambruk ke satu fitur (#187).",
        f"Fitness menentukan hasil: fitness classifier menaikkan akurasi {pct(BASE['accuracy'])} → "
        f"{pct(C['ga']['test']['nb']['accuracy']['mean'])} dan FDR {pct(BASE['fdr'])} → "
        f"{pct(C['ga']['test']['nb']['fdr']['mean'])} pada test drive.",
        "Optimizer hampir tidak berpengaruh pada performa akhir; GWO hanya lebih cepat konvergen.",
    ], M, 1.98, 6.0, 3.6, size=12)
    tf = _box(slide, 6.92, 1.62, 5.86, 0.3)
    _run(tf.paragraphs[0], "KETERBATASAN", 11, RED, True)
    bullets(slide, [
        "Dataset hanya Seagate dan 24 atribut, bukan 42 seperti paper.",
        "Protokol paper-style optimistis; kami juga melaporkan versi leakage-free.",
        "Naive Bayes kami adalah CategoricalNB dengan 10 bin, bukan mvmn MATLAB.",
        "Satu split test (seed 0); 30 seed hanya untuk optimizer, bukan split.",
        "Threshold tier 2 = 0,5 adalah asumsi karena paper tidak menyebutnya.",
    ], 6.92, 1.98, 5.86, 3.4, size=11.5)
    stat_cards(slide, [
        (f"{pct(BASE['accuracy'])} → {pct(C['ga']['test']['nb']['accuracy']['mean'])}", "akurasi NB pada test drive"),
        (f"{pct(BASE['fpr'])} → {pct(C['ga']['test']['nb']['fpr']['mean'])}", "alarm palsu (FPR)"),
        (f"{pct(BASE['fdr'])} → {pct(C['ga']['test']['nb']['fdr']['mean'])}", "kegagalan terdeteksi (FDR)"),
    ], 4.05, 1.0)
    callout(slide, "Yang kami klaim bukan 'mengalahkan paper', tetapi: metode paper tidak reprodusibel apa adanya pada "
                   "data ini, dan penyebabnya bisa diisolasi ke fitness function.",
            M, 5.75, W, 0.85, BLUE, 11.5)
    add_footer(slide, n)
    notes(slide, "Nafi", "Jujur soal keterbatasan. Klaim yang benar: masalahnya di fitness, bukan di optimizer.")


def slide_team(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Pembagian tugas", "Lima orang, lima modul yang bisa ditunjuk di repo")
    rows = [["Nama", "NRP", "Fokus presentasi", "File utama"]]
    for m in CFG["team"]:
        rows.append([m["name"], m["nrp"], m["focus"], m["files"]])
    table = add_table(slide, rows, M, 1.62, W, [2.65, 1.35, 3.5, 4.73], row_h=0.62, size=9)
    table.rows[0].height = Inches(0.4)
    callout(slide, "Pembagian mengikuti PRD awal proyek. Modul inti tetap dibangun bersama; tabel ini untuk "
                   "menentukan siapa menjawab pertanyaan pada bagian tertentu saat demo.",
            M, 5.5, W, 0.75, BLUE, 11)
    add_footer(slide, n)
    notes(slide, "Nafi", "Sebut tiap orang dan file yang mereka kuasai. Ini peta untuk sesi tanya jawab.")


def slide_close(prs, n):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    flat(bar)
    tf = _box(slide, 0.9, 1.0, 11.7, 1.2)
    _run(tf.paragraphs[0], "Terima kasih.", 36, INK, True)
    tf = _box(slide, 0.9, 2.1, 11.7, 0.5)
    _run(tf.paragraphs[0], "Pertanyaan dan diskusi dipersilakan.", 16, MUTED)
    bullets(slide, [
        "Replikasi jujur lebih berharga daripada angka yang dipaksakan cocok.",
        "Fitness function adalah keputusan desain paling berpengaruh di pipeline ini.",
        "Optimizer yang lebih cepat tidak otomatis memberi classifier yang lebih baik.",
    ], 0.9, 3.0, 11.6, 1.8, size=14)
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(5.05), Inches(11.6), Inches(1.0))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.fill.background()
    flat(card)
    tf = card.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.2)
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.LEFT
    _run(par, "Repo: ", 12, MUTED, True)
    _run(par, CFG["repo"], 12, BLUE, True)
    par2 = tf.add_paragraph()
    par2.alignment = PP_ALIGN.LEFT
    _run(par2, "Demo cepat: .venv/bin/python experiments/run_replication.py --synthetic", 10.5, MUTED)
    notes(slide, "Nafi", "Tutup dengan tiga takeaway, lalu buka sesi tanya jawab.")


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide_title(prs)
    slide_agenda(prs, 2)
    slide_background(prs, 3)
    slide_refs(prs, 4)
    slide_dataset(prs, 5)
    slide_fitness(prs, 6)
    slide_optimizers(prs, 7)
    slide_pipeline(prs, 8)
    slide_significance(prs, 9)
    slide_replication(prs, 10)
    slide_why(prs, 11)
    slide_extension(prs, 12)
    slide_scenario(prs, 13)
    slide_findings(prs, 14)
    slide_team(prs, 15)
    slide_close(prs, 16)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"slides: {len(prs.slides._sldIdLst)}")
    print(OUT.relative_to(ROOT))
    print(f"size: {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
