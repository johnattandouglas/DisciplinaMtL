"""Build the IJCNN talk as a 16:9 .pptx (10 x 5.625 in) for upload to Google Slides.

Usage: python build_pptx.py DECK_SOURCE_DIR OUT.pptx
DECK_SOURCE_DIR holds slides/<id>.html; each slide's <aside> becomes its speaker notes.
Fonts are Google fonts (EB Garamond for headings and numbers, Public Sans for text) so Google Slides renders them.
"""
import html
import re
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HEAD, BODY = "EB Garamond", "Public Sans"
RED, RED_DEEP, BLUE = "7A1C26", "5E1520", "3D63C9"
BLUE_LIGHT, CREAM = "AFC3F2", "F6ECE8"
INK, MUTED = "2A1B1E", "5B4A4E"
PAPER, PAPER2, CARD = "F7F2EE", "EFE6E0", "FFFDFB"
RED_TINT, BLUE_TINT, DARK_CARD = "F3E3E5", "E3E9F8", "742634"
LINE = "E0D3CB"
FOOT = "Rethinking dataset representations in meta-learning · IJCNN 2027"
ORDER = ["cover", "bet", "gap", "controls", "questions", "margin", "fast", "bench",
         "rq1", "rq2", "rq3", "rq4", "why", "close"]


def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self, notes_dir):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(10), Inches(5.625)
        self.notes_dir = Path(notes_dir)
        self.n = 0

    def slide(self, sid, bg):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])  # blank
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(bg)
        self.n += 1
        src = (self.notes_dir / f"{sid}.html").read_text(encoding="utf-8")
        m = re.search(r"<aside>(.*?)</aside>", src, re.S)
        if m:
            s.notes_slide.notes_text_frame.text = html.unescape(m.group(1).strip())
        return s

    # ---- primitives ----
    def box(self, s, x, y, w, h, fill, rounded=True, name=None):
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        shp.line.fill.background()
        shp.shadow.inherit = False
        if rounded:
            shp.adjustments[0] = min(0.12 / min(w, h), 0.5)
        if name:
            shp.name = name
        return shp

    def text(self, s, x, y, w, h, paras, size=14, color=INK, font=BODY, bold=False, italic=False,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=0, spacing=None, name=None):
        """paras: str, or list of paragraphs; a paragraph is a str or a list of (text, bold) runs."""
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = Inches(0.05)
        tf.margin_top = tf.margin_bottom = Inches(0.03)
        tf.vertical_anchor = anchor
        if isinstance(paras, str):
            paras = [paras]
        for i, p in enumerate(paras):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = align
            if space_after:
                para.space_after = Pt(space_after)
            runs = [(p, bold)] if isinstance(p, str) else p
            for t, b in runs:
                r = para.add_run()
                r.text = t
                f = r.font
                f.name, f.size, f.bold, f.italic = font, Pt(size), b, italic
                f.color.rgb = rgb(color)
                if spacing:
                    r._r.get_or_add_rPr().set("spc", str(spacing))
        return tb

    def arrow(self, s, x, y, w, h, color=BLUE):
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        a.fill.solid()
        a.fill.fore_color.rgb = rgb(color)
        a.line.fill.background()
        a.shadow.inherit = False
        return a

    def hline(self, s, x1, x2, y, color=LINE, weight=1.0):
        ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
        ln.line.color.rgb = rgb(color)
        ln.line.width = Pt(weight)
        return ln

    # ---- deck furniture ----
    def eyebrow(self, s, t, color=BLUE):
        self.text(s, 0.5, 0.32, 9, 0.3, t.upper(), size=12, bold=True, color=color, spacing=150)

    def title(self, s, t, color=RED, h=0.62):
        self.text(s, 0.5, 0.6, 9, h, t, size=30, bold=True, color=color, font=HEAD, name="Title")

    def footer(self, s, color=MUTED, note=None):
        self.text(s, 0.5, 5.2, 7, 0.25, FOOT, size=9, color=color)
        self.text(s, 8.5, 5.2, 1, 0.25, str(self.n), size=9, color=color, align=PP_ALIGN.RIGHT)
        if note:
            self.text(s, 0.5, 4.88, 9, 0.28, note, size=10, color=color)


def build(d):
    # 1 cover
    s = d.slide("cover", RED_DEEP)
    d.text(s, 0.6, 1.45, 8.6, 1.55, "Rethinking Dataset Representations in Meta-Learning", size=40, bold=True,
           color=CREAM, font=HEAD, name="Title")
    d.text(s, 0.6, 3.05, 8.6, 0.5, "The limits of similarity and why popularity also matters", size=20,
           color=BLUE_LIGHT)
    d.text(s, 0.6, 4.35, 8.6, 0.4, "[Authors] · IJCNN 2027", size=16, color=CREAM)

    # 2 mechanism
    s = d.slide("bet", PAPER)
    d.eyebrow(s, "The mechanism")
    d.title(s, "Meta-learning bets on similarity")
    steps = [("New dataset", "No results yet"), ("Embed it", "z = φ(D), a dataset representation"),
             ("Find neighbors", "The k nearest past datasets in z"), ("Copy their best", "Configurations, pipelines or algorithms")]
    cw, gap = 1.82, 0.57
    for i, (h, b) in enumerate(steps):
        x = 0.5 + i * (cw + gap)
        d.box(s, x, 1.5, cw, 1.45, BLUE_TINT)
        d.text(s, x + 0.12, 1.6, cw - 0.24, 0.4, h, size=17, bold=True, color=RED, font=HEAD)
        d.text(s, x + 0.12, 2.05, cw - 0.24, 0.85, b, size=14, color=MUTED)
        if i < 3:
            d.arrow(s, x + cw + 0.13, 2.11, 0.31, 0.22)
    d.box(s, 0.5, 3.3, 9, 1.05, RED_TINT)
    d.text(s, 0.7, 3.42, 8.6, 0.85, [[("The field assumes that a ", False), ("better representation", True),
                                      (" gives ", False), ("better neighbors", True), (", and therefore a ", False),
                                      ("better recommendation", True), (". We test that assumption.", False)]],
           size=16, anchor=MSO_ANCHOR.MIDDLE)
    d.footer(s)

    # 3 review
    s = d.slide("gap", PAPER)
    d.eyebrow(s, "Scoping review of learned dataset representations")
    d.title(s, "Popularity is rarely tested as a baseline")
    nums = [("3", "studies compare with the constant recommendation of the most popular configurations"),
            ("1", "study compares with random neighbors"),
            ("0", "studies measure how much a representation could gain over popularity")]
    for i, (n, c) in enumerate(nums):
        x = 0.5 + i * 3.08
        d.box(s, x, 1.45, 2.84, 2.05, BLUE_TINT)
        d.text(s, x + 0.18, 1.52, 2.48, 0.85, n, size=48, bold=True, color=BLUE, font=HEAD)
        d.text(s, x + 0.18, 2.4, 2.48, 1.0, c, size=14, color=MUTED)
    d.box(s, 0.5, 3.75, 9, 1.0, RED_TINT)
    d.text(s, 0.7, 3.83, 8.6, 0.85, [[("When the constant was run, it was strong. In liltab (Płudowski et al., 2024) it ", False),
                                      ("beats every warm-start", True),
                                      (". Representations are judged against each other, so a gain that comes from "
                                       "popularity is credited to similarity.", False)]], size=15, anchor=MSO_ANCHOR.MIDDLE)
    d.footer(s)

    # 4 controls
    s = d.slide("controls", PAPER2)
    d.eyebrow(s, "Controls that need no representation")
    d.title(s, "Separating popularity from similarity")
    cards = [("Popularity", "Constant", "Gives every new dataset the configurations that score best over all other "
              "datasets. It is the single best solver.", RED_TINT),
             ("Popularity without similarity", "Random neighbors", "Replace the k nearest datasets by k drawn at random. "
              "Same averaging, no similarity. For the random forest, a random representation plays this role.", BLUE_TINT),
             ("Upper reference", "Oracle", "Uses the past dataset whose best configuration scores highest on the target, "
              "the virtual best solver over sources.", CARD)]
    for i, (k, h, b, fill) in enumerate(cards):
        x = 0.5 + i * 3.08
        d.box(s, x, 1.45, 2.84, 3.2, fill)
        d.text(s, x + 0.18, 1.6, 2.48, 0.5, k.upper(), size=12, bold=True, color=BLUE, spacing=100)
        d.text(s, x + 0.18, 2.1, 2.48, 0.5, h, size=22, bold=True, color=RED, font=HEAD)
        d.text(s, x + 0.18, 2.65, 2.48, 1.9, b, size=14, color=MUTED)
    d.footer(s)

    # 5 questions
    s = d.slide("questions", PAPER)
    d.eyebrow(s, "Research questions")
    d.title(s, "Four questions")
    qs = ["Does any representation recommend better than the constant?",
          "When the meta-model averages k neighbors, how much of the gain comes from popularity?",
          "Can the performance matrix alone tell where a representation can gain over popularity?",
          "Does a representation gain more when it costs more to extract, or when it is trained on what "
          "meta-learning transfers?"]
    for i, q in enumerate(qs):
        y = 1.45 + i * 0.88
        c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.5), Inches(y + 0.07), Inches(0.66), Inches(0.66))
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(BLUE)
        c.line.fill.background()
        c.shadow.inherit = False
        tf = c.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = f"RQ{i + 1}"
        r.font.name, r.font.size, r.font.bold = BODY, Pt(14), True
        r.font.color.rgb = rgb(CREAM)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        d.text(s, 1.4, y, 8.1, 0.8, q, size=18, anchor=MSO_ANCHOR.MIDDLE)
        if i < 3:
            d.hline(s, 1.4, 9.5, y + 0.84)
    d.footer(s)

    # 6 margin
    s = d.slide("margin", PAPER2)
    d.eyebrow(s, "Improvement margin")
    d.title(s, "How much is there to gain? The improvement margin")
    d.box(s, 0.5, 1.45, 5.3, 3.4, CARD)
    d.text(s, 0.7, 1.95, 0.95, 0.75, "H =", size=32, italic=True, color=RED, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    d.text(s, 1.65, 1.8, 4.0, 0.45, "oracle − max(random, constant)", size=18, align=PP_ALIGN.CENTER)
    d.hline(s, 1.75, 5.55, 2.32, color=INK, weight=1.5)
    d.text(s, 1.65, 2.4, 4.0, 0.45, "oracle − random", size=18, align=PP_ALIGN.CENTER)
    d.text(s, 0.75, 3.2, 4.85, 1.5, "Computed from the performance matrix before any representation is trained. "
           "Near 0, the popular configuration is almost as good as the best neighbor. Near 1, popularity adds nothing "
           "over chance.", size=14, color=MUTED)
    for i, (k, b, v, fill) in enumerate([("PIPES", "Popular configuration in the top set on 51× the uniform share",
                                          "H = 0.23", RED_TINT),
                                         ("HPO", "Popular configuration in the top set on 30× the uniform share",
                                          "H = 0.85", BLUE_TINT)]):
        y = 1.45 + i * 1.75
        d.box(s, 6.05, y, 3.45, 1.6, fill)
        d.text(s, 6.22, y + 0.1, 3.1, 0.3, k, size=12, bold=True, color=BLUE, spacing=100)
        d.text(s, 6.22, y + 0.4, 3.1, 0.6, b, size=14, color=MUTED)
        d.text(s, 6.22, y + 0.98, 3.1, 0.55, v, size=28, bold=True, color=BLUE, font=HEAD)
    d.footer(s)

    # 7 FAST
    s = d.slide("fast", PAPER)
    d.eyebrow(s, "Our extractor")
    d.title(s, "FAST, Fast Attention over Sets of Tables")
    steps = [("Raw table", "Every cell, with the target column marked"), ("Row attention", "Features meet each other and the target"),
             ("Gated pooling", "Rows meet only here, so order never matters"), ("Embedding z", "32 dimensions"),
             ("Linear heads", "Predict the components of the best configurations")]
    cw, gap = 1.44, 0.45
    for i, (h, b) in enumerate(steps):
        x = 0.5 + i * (cw + gap)
        d.box(s, x, 1.45, cw, 1.85, RED_TINT if i == 4 else BLUE_TINT)
        d.text(s, x + 0.1, 1.53, cw - 0.2, 0.62, h, size=16, bold=True, color=RED, font=HEAD)
        d.text(s, x + 0.1, 2.15, cw - 0.2, 1.1, b, size=14, color=MUTED)
        if i < 4:
            d.arrow(s, x + cw + 0.1, 2.27, 0.25, 0.2)
    for i, (n, c) in enumerate([("0.21 M", "parameters, trained from scratch per meta-task"),
                                ("≤ 0.035 s", "to embed one dataset"),
                                ("Y only", "the loss needs just the performance matrix, so it runs on every meta-task")]):
        x = 0.5 + i * 3.08
        d.box(s, x, 3.5, 2.84, 1.5, CARD)
        d.text(s, x + 0.18, 3.55, 2.48, 0.6, n, size=30, bold=True, color=BLUE, font=HEAD)
        d.text(s, x + 0.18, 4.15, 2.48, 0.8, c, size=14, color=MUTED)
    d.footer(s)

    # 8 benchmark
    s = d.slide("bench", PAPER2)
    d.eyebrow(s, "Benchmark")
    d.title(s, "One protocol for every representation")
    cols = [("12", "meta-tasks", ["HPO, PIPES, IR, tune or not, MetaML, SCALING, XGB, LCBench, TabRepo, HPO-B, "
                                  "NN vs. GBDT, AMLB"]),
            ("14", "representations", [[("Hand-crafted. ", True), ("PyMFE, ECoL", False)],
                                       [("Other signals. ", True), ("Dataset2Vec, TabPFN, TabMF, liltab, ClustRecNet", False)],
                                       [("Past results. ", True), ("MetaBu, Dida, TRIO, Zajko and Woźnica, AutoIRAD, "
                                                                  "Maldonado et al., FAST", False)]]),
            ("3", "meta-models", ["1-NN, k-NN and random forest. 5-fold cross-validation over datasets, the same folds "
                                  "and distance for all, paired Wilcoxon tests with Holm correction."])]
    for i, (n, h, b) in enumerate(cols):
        x = 0.5 + i * 3.08
        d.box(s, x, 1.45, 2.84, 3.5, CARD)
        d.text(s, x + 0.18, 1.5, 2.48, 0.7, n, size=40, bold=True, color=BLUE, font=HEAD)
        d.text(s, x + 0.18, 2.2, 2.48, 0.45, h, size=20, bold=True, color=RED, font=HEAD)
        d.text(s, x + 0.18, 2.7, 2.48, 2.2, b, size=14, color=MUTED, space_after=4)
    d.footer(s)

    # 9 RQ1
    s = d.slide("rq1", RED)
    d.eyebrow(s, "RQ1 · Does any representation beat the constant?", color=BLUE_LIGHT)
    d.title(s, "With one neighbor, no representation beats the constant on 8 of the 12 meta-tasks†", color=CREAM, h=1.15)
    d.text(s, 0.5, 1.85, 9, 0.85, "On PIPES and IR every representation is below it. The random forest gains on HPO even "
           "with a random representation (0.837 against 0.814), so that gain needs no information about the dataset.",
           size=16, color=CREAM)
    for i, (k, b) in enumerate([("Where they win", "SCALING, 12 of 14 with the random forest. Landmarkers measure "
                                 "classifier accuracy, which is the target."),
                                ("Also", "TabRepo, 11 of 13†, and XGB, 7 of 14, with the random forest.")]):
        x = 0.5 + i * 4.65
        d.box(s, x, 2.95, 4.35, 1.6, DARK_CARD)
        d.text(s, x + 0.18, 3.07, 4.0, 0.3, k.upper(), size=12, bold=True, color=BLUE_LIGHT, spacing=100)
        d.text(s, x + 0.18, 3.42, 4.0, 1.05, b, size=16, color=CREAM)
    d.footer(s, color=CREAM, note="† Counts on TabRepo, HPO-B, NN vs. GBDT and AMLB are still running.")

    # 10 RQ2
    s = d.slide("rq2", PAPER)
    d.eyebrow(s, "RQ2 · Averaging k neighbors")
    d.title(s, "Random neighbors recover most of the averaging gain")
    rows = [["Meta-task", "FAST, k = 1", "FAST, k = 11", "Random, k = 11", "FAST lead"],
            ["HPO (ADTM, lower is better)", "0.1885", "0.1681", "0.174", "0.006 (p = 0.50)"],
            ["PIPES (accuracy)", "0.716", "0.789", "0.772", "0.017 (p < 0.001)"],
            ["IR (F1)", "0.241", "0.292", "0.288", "0.003 (p = 0.004)"]]
    table(s, 0.5, 1.45, [3.1, 1.3, 1.35, 1.45, 1.8], 0.4, rows)
    for i, (t, fill) in enumerate([([("On HPO, ", False), ("30 random neighbors beat the constant", True),
                                     (" (ADTM 0.169 against 0.187). Averaging alone pulls every recommendation toward "
                                      "the popular configurations.", False)], BLUE_TINT),
                                    ([("The exception is ", False), ("MetaML", True), (", where FAST and most references "
                                      "stay above random neighbors for every k.", False)], RED_TINT)]):
        x = 0.5 + i * 4.62
        d.box(s, x, 3.4, 4.38, 1.4, fill)
        d.text(s, x + 0.18, 3.5, 4.02, 1.2, [t], size=14, anchor=MSO_ANCHOR.MIDDLE)
    d.footer(s)

    # 11 RQ3
    s = d.slide("rq3", PAPER2)
    d.eyebrow(s, "RQ3 · Meta-tasks grouped by the margin H")
    d.title(s, "Small margin, no gain. Large margin, no guarantee")
    groups = [("H ≤ 0.35", "At most one wins", ["LCBench 0.23: none", "PIPES 0.23: 1 (RF)", "AMLB 0.34†: none",
                                                "IR 0.35: none"], RED_TINT),
              ("0.40 to 0.50", "Mixed", ["HPO-B 5965 0.40†: 5 (1-NN)", "XGB 0.42: 7 (RF)", "HPO-B 5971 0.48†: none",
                                         "NN vs. GBDT 0.50†: none"], CARD),
              ("H ≥ 0.66", "Gains on 5 of 6", ["HPO-B 5527 0.66†: 3 (RF)", "Tune or not 0.76: none",
                                               "TabRepo 0.81†: 11 (RF)", "SCALING 0.84: 12 (RF)", "HPO 0.85: 3 (RF)",
                                               "MetaML 0.89: 3 (RF)"], BLUE_TINT)]
    for i, (k, h, items, fill) in enumerate(groups):
        x = 0.5 + i * 3.08
        d.box(s, x, 1.45, 2.84, 3.25, fill)
        d.text(s, x + 0.18, 1.57, 2.48, 0.3, k, size=12, bold=True, color=BLUE, spacing=100)
        d.text(s, x + 0.18, 1.9, 2.48, 0.5, h, size=22, bold=True, color=RED, font=HEAD)
        d.text(s, x + 0.18, 2.5, 2.48, 2.1, items, size=14, color=MUTED, space_after=2)
    d.footer(s, note="Each line gives the margin H and how many representations beat the constant under the better "
                     "meta-model. † Still running.")

    # 12 RQ4
    s = d.slide("rq4", PAPER)
    d.eyebrow(s, "RQ4 · Cost and supervision")
    d.title(s, "Paying more, or supervising better, did not buy gains")
    d.text(s, 0.5, 1.45, 4.6, 0.3, "EXTRACTION TIME PER DATASET", size=12, bold=True, color=BLUE, spacing=100)
    for i, (k, w, v, c) in enumerate([("FAST", 0.33, "0.035 s", BLUE), ("Dida", 0.42, "0.049 s", BLUE),
                                      ("TabPFN", 1.77, "7.8 s", BLUE), ("ECoL", 2.6, "176 s", RED)]):
        y = 1.92 + i * 0.5
        d.text(s, 0.5, y, 0.95, 0.35, k, size=14, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        d.box(s, 1.5, y + 0.05, w, 0.26, c, rounded=False)
        d.text(s, 1.5 + w + 0.08, y, 1.0, 0.35, v, size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    d.text(s, 0.5, 3.95, 4.6, 0.5, "Upper end of each range, on a log scale that starts at 0.01 s.", size=12, color=MUTED)
    notes = [("Cost does not track gain. Spearman from −0.67 to 0.21 within each meta-task, none different from zero.",
              BLUE_TINT),
             ("A greedy portfolio with no representation matches them all at equal total cost on TabRepo, NN vs. GBDT "
              "and LCBench†.", BLUE_TINT),
             ("FAST, trained on what meta-learning transfers, ties with the seven original references and trails PyMFE "
              "on SCALING.", RED_TINT)]
    for i, (t, fill) in enumerate(notes):
        y = 1.45 + i * 1.17
        d.box(s, 5.35, y, 4.15, 1.05, fill)
        d.text(s, 5.5, y + 0.07, 3.85, 0.91, t, size=14, anchor=MSO_ANCHOR.MIDDLE)
    d.footer(s, note="† Partial results. On AMLB the portfolio matches up to three configurations.")

    # 13 why
    s = d.slide("why", PAPER2)
    d.eyebrow(s, "Why neighbors fail")
    d.title(s, "The signal is in the target, but it does not generalize")
    d.text(s, 0.5, 1.45, 4.9, 0.3, "PERCENTILE OF THE CHOSEN NEIGHBOR (LOWER IS BETTER)", size=12, bold=True,
           color=BLUE, spacing=60)
    for i, (k, f, o) in enumerate([("HPO", 44, 34), ("PIPES", 43, 26), ("IR", 39, 4)]):
        y = 1.9 + i * 0.75
        d.text(s, 0.5, y, 0.85, 0.3, k, size=14, bold=True)
        for j, (v, lab, c) in enumerate([(f, "FAST", BLUE), (o, "oracle q", RED)]):
            yy = y + j * 0.3
            w = v * 0.06
            d.box(s, 1.4, yy + 0.04, w, 0.22, c, rounded=False)
            d.text(s, 1.4 + w + 0.06, yy - 0.02, 1.3, 0.3, f"{v} {lab}", size=12, color=MUTED)
    d.text(s, 0.5, 4.2, 4.9, 0.6, "A random source sits at the 50th percentile. Oracle q uses the true targets of each "
           "dataset as its representation.", size=12, color=MUTED)
    for i, t in enumerate(["Six alternative distances change neither the value nor the chosen neighbor.",
                           "The heads beat the mean on training datasets, but on test datasets they do no better "
                           "(cross-entropy 1.136 against 1.118, p = 0.23).",
                           "DeepSets, the Set Transformer and the Dataset2Vec encoder, trained with the same loss, "
                           "do no better."]):
        y = 1.45 + i * 1.17
        d.box(s, 5.6, y, 3.9, 1.05, CARD)
        d.text(s, 5.75, y + 0.07, 3.6, 0.91, t, size=14, anchor=MSO_ANCHOR.MIDDLE)
    d.footer(s)

    # 14 close
    s = d.slide("close", RED_DEEP)
    d.eyebrow(s, "Takeaways", color=BLUE_LIGHT)
    d.title(s, "How to report a new dataset representation", color=CREAM)
    for i, (h, b) in enumerate([("Beat the constant", "Compare with the most popular configurations, which need no "
                                 "representation."),
                                ("Beat random neighbors", "Use the same k. Averaging alone recovers most of what a k-NN gains."),
                                ("Report the margin", "Give H for the meta-task and the share of it the representation closes.")]):
        x = 0.5 + i * 3.08
        d.box(s, x, 1.5, 2.84, 2.35, DARK_CARD)
        d.text(s, x + 0.18, 1.55, 2.48, 0.65, str(i + 1), size=36, bold=True, color=BLUE_LIGHT, font=HEAD)
        d.text(s, x + 0.18, 2.2, 2.48, 0.45, h, size=19, bold=True, color=CREAM, font=HEAD)
        d.text(s, x + 0.18, 2.7, 2.48, 1.05, b, size=14, color=CREAM)
    d.text(s, 0.5, 4.1, 9, 0.75, "Limits: tabular meta-tasks only, neighbor and forest meta-models only, one seed per fold. "
           "Our failures do not show that a useful representation cannot be learned. Code, performance matrices and "
           "representations will be released.", size=14, color=CREAM)
    d.footer(s, color=CREAM)


def table(s, x, y, col_w, row_h, rows):
    nr, nc = len(rows), len(rows[0])
    gf = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nr))
    gf.name = "Table"
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "1")
    tblPr.set("bandRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # No Style, No Grid
    for c, w in enumerate(col_w):
        tbl.columns[c].width = Inches(w)
    for r in range(nr):
        tbl.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            run = p.add_run()
            run.text = rows[r][c]
            run.font.name, run.font.size = BODY, Pt(14)
            run.font.bold = r == 0 or c == 0
            run.font.color.rgb = rgb(INK)
            tcPr = cell._tc.get_or_add_tcPr()
            for child in list(tcPr):
                tcPr.remove(child)
            for side in ("lnL", "lnR", "lnT", "lnB"):
                ln = etree.SubElement(tcPr, qn(f"a:{side}"))
                if side == "lnB":
                    ln.set("w", str(Emu(Pt(1.5 if r == 0 else 0.75))))
                    fill = etree.SubElement(ln, qn("a:solidFill"))
                    clr = etree.SubElement(fill, qn("a:srgbClr"))
                    clr.set("val", INK if r == 0 else LINE)
                else:
                    ln.set("w", "0")
                    etree.SubElement(ln, qn("a:noFill"))
            etree.SubElement(tcPr, qn("a:noFill"))
    return gf


if __name__ == "__main__":
    deck = Deck(Path(sys.argv[1]) / "slides")
    build(deck)
    deck.prs.save(sys.argv[2])
    print(f"{deck.n} slides -> {sys.argv[2]}")
