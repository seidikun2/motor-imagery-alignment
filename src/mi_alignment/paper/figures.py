"""One drawing per question, shared between editable Office shapes and SVG text."""

from dataclasses import dataclass, field
from html import escape

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt

from .evidence import NAMES, SOURCE, column

INK, MUTED, GRID = "#142F40", "#455E6B", "#CCD9DD"
BLUE, GREEN, RUST = "#235CA4", "#006E65", "#AD461D"
WIDTH, HEIGHT = 1000, 223


def num(x, digits=2):
    return f"{float(x):.{digits}f}".replace("-", "−")


def interval(r):
    return f"{num(r['estimate'])} [{num(r['lo'])}, {num(r['hi'])}]"


def pvalue(r):
    value = float(r["p_holm"])
    return "< 0.001" if value < 0.001 else f"= {value:.4f}".rstrip("0").rstrip(".")


@dataclass
class Panel:
    name: str
    question: str
    caption: str
    description: str = ""
    marks: list = field(default_factory=list)
    note: str = ""

    def text(self, x, y, label, size=17, color=INK, bold=False, anchor="start"):
        self.marks.append(("text", x, y, str(label), size, color, bold, anchor))

    def line(self, x, y, x2, y2, color=GRID, weight=1):
        self.marks.append(("line", x, y, x2, y2, color, weight))

    def box(self, x, y, w, h, color, round_=False):
        self.marks.append(("ellipse" if round_ else "rect", x, y, w, h, color, 0))

    def svg(self):
        parts = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
                f'role="img" aria-label="{escape(self.description, quote=True)}" '
                'font-family="Arial, Helvetica, sans-serif">'
            ),
            f"<title>{escape(self.question)}</title><desc>{escape(self.description)}</desc>",
        ]
        for kind, x, y, a, b, c, d, *align in self.marks:
            if kind == "text":
                tag = f'<text x="{x}" y="{y + b * 0.34}" text-anchor="{align[0]}" font-size="{b}" font-weight="{700 if d else 400}" fill="{c}">{escape(a)}</text>'
            elif kind == "line":
                tag = f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{d}"/>'
            elif kind == "ellipse":
                tag = f'<ellipse cx="{x + a / 2}" cy="{y + b / 2}" rx="{a / 2}" ry="{b / 2}" fill="{c}"/>'
            else:
                tag = f'<rect x="{x}" y="{y}" width="{a}" height="{b}" fill="{c}"/>'
            parts.append(tag)
        return "\n".join([*parts, "</svg>"])

    def office(self, shapes):
        for kind, x, y, a, b, c, d, *align in self.marks:
            color = RGBColor.from_string(c[1:])
            if kind == "text":
                w = {"start": WIDTH - x, "middle": min(x, WIDTH - x) * 2, "end": x}[
                    align[0]
                ]
                w = min(w, b * (len(a) * 0.60 + 0.8))
                left = x - {"start": 0, "middle": w / 2, "end": w}[align[0]]
                frame = shapes.add_textbox(
                    Pt(left), Pt(y - b * 0.7), Pt(w), Pt(b * 1.4)
                ).text_frame
                frame.margin_left = frame.margin_right = frame.margin_top = (
                    frame.margin_bottom
                ) = 0
                frame.vertical_anchor = MSO_ANCHOR.MIDDLE
                frame.auto_size = None
                frame.word_wrap = False
                p = frame.paragraphs[0]
                p.alignment = {
                    "start": PP_ALIGN.LEFT,
                    "end": PP_ALIGN.RIGHT,
                    "middle": PP_ALIGN.CENTER,
                }[align[0]]
                p.text = a
                p.font.name = "Arial"
                p.font.size = Pt(b)
                p.font.bold = d
                p.font.color.rgb = color
            elif kind == "line":
                obj = shapes.add_connector(
                    MSO_CONNECTOR.STRAIGHT, Pt(x), Pt(y), Pt(a), Pt(b)
                )
                obj.line.color.rgb = color
                obj.line.width = Pt(d)
            else:
                obj = shapes.add_shape(
                    MSO_SHAPE.OVAL if kind == "ellipse" else MSO_SHAPE.RECTANGLE,
                    Pt(x),
                    Pt(y),
                    Pt(a),
                    Pt(b),
                )
                obj.fill.solid()
                obj.fill.fore_color.rgb = color
                obj.line.fill.background()
            if kind != "text":
                for effect in obj.element.xpath("./p:style/a:effectRef"):
                    effect.set("idx", "0")


def generalization(s):
    panel = Panel(
        "Transfer",
        "Can a beta decoder generalize to another dataset?",
        "Both directions exceeded chance."
        if all(
            float(s.row(site, "post")["p_holm"]) < 0.05
            and s.row(site, "post")["estimate"] > 50
            for site in ("openbmi", "bnci2a")
        )
        else "The two directions were tested separately.",
    )
    panel.caption += " Target labels were withheld. The first 16 trials set the covariance reference."
    panel.line(500, 3, 500, HEIGHT - 9)
    for x, site, color in [(0, "openbmi", GREEN), (522, "bnci2a", BLUE)]:
        row = s.row(site, "post")
        title = f"{NAMES[SOURCE[site]]} → {NAMES[site]}"
        panel.text(x, 14, title, 21, INK, True)
        panel.text(x + 470, 14, f"n = {row['n']}", 18, MUTED, False, "end")
        panel.text(x, 45, f"{interval(row)}%", 19, color, True)
        panel.text(x + 470, 45, "p (Holm) " + pvalue(row), 17, INK, False, "end")
        panel.description += f"{title}, mean balanced accuracy {interval(row)} percent, adjusted p {pvalue(row)}. "
        vals = column(s.transfers(site), "external_bacc")
        edges = np.arange(0, 101, 5)
        hist = np.histogram(vals.round(10), edges)[0] * 100 / len(vals)
        bottom = 180
        start = x + 57
        high = max(30, 10 * np.ceil(max(hist) / 10))
        for tick in (0, high // 2, high):
            y = bottom - 104 * tick / high
            panel.text(start - 10, y, f"{tick:.0f}%", 15, MUTED, False, "end")
            panel.line(start, y, start + 402, y)
        for i, k in enumerate(hist):
            if k:
                h = k * 104 / high
                panel.box(start + 20.1 * i + 1, bottom - h, 18.1, h, color)
        panel.line(start + 201, 65, start + 201, bottom, INK, 2)
        for tick in (0, 25, 50, 75, 100):
            panel.text(start + tick * 4.02, 199, tick, 16, MUTED, False, "middle")
    return panel


def physiology(s):
    rows = {(r["dataset"], r["contrast"]): r for r in s.tables["statistics"]}
    panel = Panel(
        "Physiology",
        "Is central beta lateralization associated with later decoding?",
        "The correlation compares people. Removing beta also changes the inputs to principal component analysis.",
    )
    panel.line(500, 3, 500, HEIGHT - 9)
    for x, key, title, limit, ticks in (
        (0, "beta_removed", "Full bank − bank without beta (pp)", 8, [-8, -4, 0, 4, 8]),
        (
            522,
            "beta_performance",
            "C3/C4 beta ERD/ERS vs. later BACC (ρ)",
            1,
            [-1, -0.5, 0, 0.5, 1],
        ),
    ):
        panel.text(x, 14, title, 20, INK, True)

        def scale(v, x=x, limit=limit):
            return x + 308 + float(v) * 155 / limit

        panel.line(scale(0), 38, scale(0), 180, MUTED, 1.5)
        for y, site, color in [(59, "openbmi", GREEN), (135, "bnci2a", BLUE)]:
            r = rows[site, key]
            panel.text(x, y, NAMES[site], 18, INK, True)
            panel.text(x, y + 30, "p (Holm) " + pvalue(r), 15, MUTED)
            panel.text(x + 465, y + 30, interval(r), 17, color, True, "end")
            panel.line(scale(r["lo"]), y, scale(r["hi"]), y, color, 4)
            panel.box(scale(r["estimate"]) - 6, y - 6, 12, 12, color, True)
            panel.description += (
                f"{NAMES[site]}, {title} {interval(r)}, adjusted p {pvalue(r)}. "
            )
        panel.line(scale(-limit), 182, scale(limit), 182)
        for t in ticks:
            panel.text(
                scale(t), 201, f"{t:g}".replace("-", "−"), 16, MUTED, False, "middle"
            )
    a, b = [float(rows[k, "beta_performance"]["p_holm"]) for k in ("openbmi", "bnci2a")]
    if a < 0.05 <= b and float(rows["openbmi", "beta_performance"]["estimate"]) > 0:
        panel.caption = "Stronger day 1 lateralization tracked higher day 2 accuracy in OpenBMI. BCI IV 2a was inconclusive."
    return panel


def timing(s):
    a, b, d = [s.row("stieger", k) for k in ("pre", "post", "post_minus_pre")]
    panel = Panel(
        "Timing",
        "Can the instructed hand be decoded before the cue?",
        f"Post − pre was {interval(d)} pp (exploratory). Timing and trial order limit motor-specific claims.",
    )
    panel.text(0, 14, f"Stieger  /  S5    ·    n = {a['n']}", 20, INK, True)
    for y, r, label, color in [
        (53, a, "Pre-cue    −1.5 to 0 s", RUST),
        (141, b, "Post-cue   0.5 to 2 s", GREEN),
    ]:
        panel.box(0, y - 6, 12, 12, color, r is b)
        panel.text(22, y, label, 18, color, True)
        panel.text(22, y + 26, f"{interval(r)}%", 19, INK, True)
        panel.text(22, y + 51, "p (Holm) " + pvalue(r), 16, MUTED)
        panel.description += f"{label}. Balanced accuracy {interval(r)} percent, adjusted p {pvalue(r)}. "
    people = s.tables["stieger/transfer_paired"]
    pre, post = 50 + column(people, "pre_cue"), column(people, "beta_lr")
    panel.text(393, 14, "Balanced accuracy (%)", 18, INK, True)
    panel.text(
        993,
        14,
        f"{sum(post - pre > 1e-8)} of {len(pre)} had higher post-cue BACC",
        17,
        MUTED,
        False,
        "end",
    )

    def scale(pct):
        return 183 - 1.42 * pct

    for v in [0, 25, 50, 75, 100]:
        panel.line(401, scale(v), 993, scale(v), MUTED if v == 50 else GRID)
        panel.text(387, scale(v), v, 15, MUTED, False, "end")
    for x, i in zip(
        np.linspace(411, 983, len(pre)), np.argsort(post - pre), strict=True
    ):
        panel.line(x, scale(pre[i]), x, scale(post[i]), MUTED, 1.7)
        panel.box(x - 5, scale(pre[i]) - 5, 9, 9, RUST)
        panel.box(x - 2, scale(post[i]) - 4, 9, 9, GREEN, True)
    panel.text(
        697,
        206,
        "Participants ordered by post − pre difference",
        16,
        MUTED,
        False,
        "middle",
    )
    return panel


def sequence(study):
    """Supplement only. Show how balancing changes the pre-cue control."""
    panel = Panel(
        "Sequence",
        "How does trial order affect pre-cue decoding?",
        "Within each run and previous target, both current hands must be present. Each eligible stratum has equal weight.",
    )
    rows = {(r["dataset"], r["contrast"]): r for r in study.audit["statistics"]}
    keys = (
        ("pre_minus_chance", "Pre-cue − chance"),
        ("balanced_pre_minus_chance", "After balancing"),
        ("pre_balancing_change", "Paired change"),
    )
    for j, (key, label) in enumerate(keys):
        x = 275 + j * 288
        panel.text(x, 15, label, 19, INK, True, "middle")
        if j:
            panel.line(x - 144, 5, x - 144, 210)
        for i, site in enumerate(SOURCE):
            y = 59 + i * 62
            r = rows[site, key]
            if j == 0:
                panel.text(0, y, NAMES[site], 17, INK, True)
                if r.get("p_holm") is not None:
                    panel.text(0, y + 23, "p (Holm) " + pvalue(r), 14, MUTED)
            if r.get("lo") is None:
                panel.text(x, y, "Insufficient data", 16, MUTED, False, "middle")
                continue
            panel.text(x, y, interval(r), 18, GREEN if j == 1 else INK, True, "middle")
            panel.text(x, y + 21, f"n = {r['n']}", 15, MUTED, False, "middle")
            panel.description += (
                f"{NAMES[site]} {label} {interval(r)} percentage points. "
            )
    return panel


def slides(path, panels):
    deck = Presentation()
    deck.slide_width = Pt(WIDTH + 64)
    deck.slide_height = Pt(HEIGHT + 142)
    deck.core_properties.title = "Hand motor imagery | EEG decoding"
    for i, panel in enumerate(panels, 1):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        labels = Panel("", "", "")
        number = i if i <= 3 else f"S{i - 3}"
        labels.text(0, 23, f"{number}    {panel.question}", 26, INK, True)
        labels.text(0, HEIGHT + 78, panel.caption, 16, INK)
        labels.text(0, HEIGHT + 106, panel.note or NOTES[i - 1], 15, MUTED)
        labels.office(slide.shapes)
        chart = slide.shapes.add_group_shape()
        panel.office(chart.shapes)
        chart.left += Pt(32)
        chart.top += Pt(68)
        chart.name = panel.name
        chart.element.nvGrpSpPr.cNvPr.set("descr", panel.description)
        for obj in list(slide.shapes)[:-1]:
            obj.left += Pt(32)
            obj.top += Pt(9)
        slide.notes_slide.notes_text_frame.text = panel.description
    deck.save(path)


NOTES = (
    "Train → test. Participant share by balanced accuracy (5-point bins). Vertical line at chance (50%). Mean [95% CI].",
    "Individual models. Points and lines show estimates and 95% CIs. pp = percentage points. ρ = Spearman correlation.",
    "Full montage. Each line connects one person’s pre-cue (square) and post-cue (circle) estimates. Mean [95% CI].",
    "Percentage points [95% CI]. The paired change compares balanced and unbalanced estimates on identical eligible trials.",
)


def stages(study):
    """Show both intervals in the same participant order, including decreases."""
    panel = Panel(
        "Practice",
        "How did recorded cursor performance change across visits?",
        "S1 preceded an eight-week intervention or waiting period. The two intervals represent different exposures.",
        note="Bars follow participant ID order. Mean change in percentage points [95% CI]. Holm correction over eight tests.",
    )
    visits = {
        (r["participant"], int(r["session"])): r.get("cursor_pct")
        for r in study.tables["history_visits"]
    }
    panel.line(500, 3, 500, 219)
    for x, row in zip(
        (0, 517),
        (r for r in study.tables["stages"] if r["contrast"] == "cursor_pct"),
        strict=True,
    ):
        a, b = row["source"], row["target"]
        label = f"S{a} → S{b}"
        deltas = [
            float(visits[p, b]) - float(v)
            if v not in (None, "") and visits.get((p, b)) not in (None, "")
            else None
            for p in sorted({p for p, d in visits})
            for v in [visits.get((p, a))]
        ]
        panel.text(x, 14, label, 20, INK, True)
        panel.text(
            x + 478,
            14,
            f"{row['positive']} increased   ·   {row['negative']} decreased",
            17,
            MUTED,
            False,
            "end",
        )
        for tick in (-50, 0, 50):
            y = 105 - tick * 0.69
            panel.line(x + 44, y, x + 478, y, MUTED if tick == 0 else GRID)
            panel.text(
                x + 38, y, f"{tick:g}".replace("-", "−"), 14, MUTED, False, "end"
            )
        step = 434 / max(1, len(deltas))
        for i, v in enumerate(deltas):
            if v is not None:
                panel.box(
                    x + 44 + step * i,
                    105 - max(0, 0.69 * v),
                    step - 1,
                    max(0.4, 0.69 * abs(v)),
                    GREEN if v >= 0 else RUST,
                )
        if row["p_holm"] is not None:
            panel.text(x, 195, interval(row) + " pp", 18, INK, True)
            panel.text(x + 478, 195, "p (Holm) " + pvalue(row), 17, MUTED, False, "end")
            panel.description += f"{label}, {interval(row)} pp, {row['positive']} increased and {row['negative']} decreased. "
        else:
            panel.text(x, 195, "Insufficient paired data", 17)
    return panel
