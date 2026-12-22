"""Offline article with a printable first page and accessible numerical supplements."""

from html import escape

from .evidence import NAMES
from .figures import NOTES, interval, pvalue

HEAD = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hand imagery EEG | Transfer and motor physiology</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:2rem 3%;max-width:1080px;color:#142f40;background:white;
font:17px/1.45 Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums}
header{margin-bottom:20px}h1{font: bold 2.15em/1.15 Georgia,serif;margin:10px 0 7px;letter-spacing:-.02em}
h2{font-size:1.39em;line-height:1.17;margin:0}p,h3{margin:8px 0}strong,summary{color:#00635e}
small,figcaption,footer{font-size:.92em;color:#435b67}header small{font-weight:bold;letter-spacing:.11em}
article{border-top:1.5px solid #142f40;padding:15px 0}span{color:#00635e;margin-right:.65em}
figure{margin:11px 0 0}svg{display:block;width:100%;height:auto}
button,summary,a{font:inherit;color:#005d72;font-weight:bold;cursor:pointer;text-underline-offset:3px}
button{float:right;background:white;padding:3px 8px;border:1px solid #91abb6;border-radius:4px;font-size:.81em}
details{border-bottom:1px solid #b5c7ce;padding:13px 0}summary{font-size:1.07em}
aside{margin-top:30px}footer{border-top:2px solid #142f40;padding-top:9px}
section{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.96em;text-align:left}
th,td{border-bottom:1px solid #cdd9dd;padding:8px 10px;vertical-align:top}th{color:#142f40;background:#eff5f5}
:focus-visible{outline:3px solid #ad461d;outline-offset:3px}
@media screen and (max-width:730px){body{font-size:16px;padding:1rem}h1{font-size:1.9em}
button{float:none;margin-bottom:8px}article svg{min-width:780px}figure{overflow-x:auto}}
@page{size:A4;margin:11mm 13mm}
@media print{body{padding:0;font-size:10.5pt;line-height:1.35}aside,button,nav{display:none}
article{padding:13px 0;break-inside:avoid}header{margin-bottom:12px}figure{margin:9px 0 0}
h1{font-size:2.05em}h2{font-size:1.31em}p{margin:4px 0}figcaption,footer{font-size:.94em}}
</style>
<body><main><header><small>EEG  /  HAND MOTOR IMAGERY</small>
<h1>Hand decoding, physiology and cursor performance</h1>
<p>Instructed left vs. right hand · Offline decoding · Stieger EEG precedes cursor control</p>
<nav><a href="#supplement">Numerical results and methods</a> · <a href="Figures.pptx">Edit figures</a> ·
<a href="Results.xlsx">Private workbook</a></nav></header>"""

END = """</aside></main>
<script>
for(const button of document.querySelectorAll('button')){
 button.onclick=()=>{
 const graph=button.parentElement.querySelector('svg');
 const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(graph)],{type:'image/svg+xml'}));
 const a=document.createElement('a');a.href=url;a.download=button.dataset.file+'.svg';a.click();
 setTimeout(()=>URL.revokeObjectURL(url),2000);
 };
}
</script></body></html>"""


def table(headers, rows):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    return f'<section tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></section>'


def article(p, i):
    number = f"{i:02}" if i <= 3 else f"S{i - 3}"
    return f"""<article><button data-file="{number}-{p.name}" aria-label="Download figure {number} as an editable SVG">Save SVG</button>
    <h2><span>{number}</span>{escape(p.question)}</h2>
    <figure tabindex="0">{p.svg()}<figcaption>{escape(p.note or NOTES[i - 1])}</figcaption></figure>
    <p>{escape(p.caption)}</p></article>"""


def supplement(study, panels):
    yield '<aside id="supplement"><h2>Numerical results and methods</h2>'
    yield "<p>Results.xlsx contains pseudonymous records. Keep it private. Use the Index or select Guide for notation.</p>"
    if "stages" in study.tables:
        yield "<details open><summary>Stieger trajectories and period contrasts</summary>"
        yield table(
            [
                "Period",
                "Outcome",
                "n",
                "Increased",
                "Decreased",
                "Change [95% CI]",
                "Holm p",
            ],
            [
                (
                    f"S{r['source']} → S{r['target']}",
                    r["contrast"].replace("_", " "),
                    r["n"],
                    r["positive"],
                    r["negative"],
                    interval(r) if r["lo"] is not None else "Unavailable",
                    pvalue(r) if r["p_holm"] is not None else "Unavailable",
                )
                for r in study.tables["stages"]
            ],
        )
        yield """<p>Paired sign flips and 10,000 participant bootstrap draws. Holm correction covers all eight exploratory comparisons.
        Cursor accuracy uses valid outcomes in six equally weighted runs. The other outcomes use EEG during target presentation, before active control.
        BACC uses the first three runs to train and the last three to test. Separation is the dot product of the two hand contrasts in log-covariance space.
        Their cosine measures orientation. EEG records use retrospective artifact screening. Differences between visits do not identify a learning mechanism.</p></details>"""
    yield "<details><summary>Timing audit</summary>"
    for i, panel in enumerate(panels[3:], 4):
        yield article(panel, i)
    if study.audit:
        yield """<p>The original decoders were reproduced per participant. The three pre-cue tests form a separate Holm family.
        The switch rule predicts the opposite of the previous hand. The previous-hand control scores pre-cue predictions
        against the previous target. These controls use consecutive hand trials within runs, or within the labeled OpenBMI phase.
        See A participants for matched trial and stratum counts.</p>"""
        yield "<p>Effects in percentage points relative to 50% unless shown as a difference. Models are fixed. The previous target is a diagnostic control only.</p>"
        yield table(
            ["Test dataset", "Control", "n", "Mean [95% CI]", "Holm p"],
            [
                (
                    NAMES[r["dataset"]],
                    r["contrast"].replace("_", " "),
                    r["n"],
                    interval(r) if r.get("lo") is not None else "Unavailable",
                    pvalue(r) if r.get("p_holm") is not None else "Descriptive",
                )
                for r in study.audit["statistics"]
            ],
        )
    else:
        yield "<p>The original Stieger control is shown here. The optional sequence analysis uses local trial data.</p>"
    yield "</details><details><summary>Individual models and calibration</summary>"
    yield table(
        ["Dataset", "Contrast", "n", "Estimate [95% CI]", "Unit", "Holm p"],
        [
            (
                NAMES[r["dataset"]],
                r["contrast"].replace("_", " "),
                r["n"],
                interval(r),
                r["unit"],
                pvalue(r) if r["p_holm"] else "Descriptive",
            )
            for r in study.tables["statistics"]
            if r["dataset"] in NAMES
            and r["contrast"]
            in ("beta_removed", "beta_performance", "translation_gain")
        ],
    )
    yield """<p>Day 1 → day 2, or S3 → S5 in Stieger. A logistic regression used up to 16 principal components of
    tangent-space covariance features. The beta contrast compares the full filter bank with a bank refitted without beta.
    Translation changes the decision threshold of a linear model. It preserves the ranking of scores within a visit.</p>
    <p>ERD/ERS refers to event-related desynchronization or synchronization relative to baseline. Beta performance is the Spearman correlation between training-day C3/C4 lateralization and later calibrated
    broadband (5–35 Hz) accuracy. We averaged ipsilateral minus contralateral changes equally across hands.
    Changes were 10 log₁₀(active / baseline) in dB using 0.75–1.75 s and −1.5 to −0.5 s relative to cue onset.</p>
    </details><details><summary>Transfer, personalization and spatial controls</summary>"""
    yield table(
        ["Test dataset", "Estimate", "n", "Value [95% CI]", "Unit", "Holm p"],
        [
            (
                NAMES[r["dataset"]],
                r["contrast"].replace("_", " "),
                r["n"],
                interval(r),
                r["unit"],
                pvalue(r) if r.get("p_holm") else "Descriptive",
            )
            for r in study.tables["estimates"]
        ],
    )
    delta = interval(study.row("openbmi", "delta_rho"))
    hybrid = interval(study.row("openbmi", "hybrid_minus_external"))
    yield f"""<p>In OpenBMI, central minus posterior correlation was {delta}. The hybrid minus external difference
    was {hybrid} pp. Both comparisons were exploratory.</p>"""
    yield """<p>In Q1, training used day 1 from the other dataset. The seven electrodes were FC1, FC2, C3, Cz, C4, CP1 and CP2.
    Each donor contributed one normalized logistic direction. We averaged directions and normalized again.
    The target reference used only the first 16 trials of day 2. The suffix starts at trial 17.
    OpenBMI used labeled offline blocks. All four 2a targets entered calibration and scoring before restricting evaluation to hands.</p>
    <p>The hybrid uses equal weights for external and personal margins. The post hoc spatial check compares
    training-day C3/C4 and O1/O2 lateralization with the <em>external</em> decoder’s accuracy. Both correlations
    use the same resampled people. BCI IV 2a lacks O1/O2. These associations cannot identify a cortical source.</p>
    <p>The timing control uses a separate full-montage Stieger model trained on other participants’ available S1–S4 visits.
    The pre- and post-cue models were fitted separately. Central and posterior r are within-person associations
    after excluding four sensors and removing run-by-hand means.</p></details>
    <details><summary>Statistical scope and source coverage</summary>
    <p>One observation per participant per contrast. Pointwise percentile intervals use 10,000 participant draws.
    Q1 conditions on fitted templates. The timing control resamples donor and recipient roles jointly for the main post-cue
    estimate and holds templates fixed for the pre-cue control and paired difference.</p>
    <p>Two-sided sign flips for differences and permutations of participant ranks for correlations.
    Exact enumeration when feasible, otherwise 49,999 draws. Separate Holm families cover the two transfer
    directions, six individual-model tests, three primary Stieger tests and four Stieger controls.
    Intervals are unadjusted. Repeated observations across analyses do not constitute independent replications.</p>
    <p>Stieger S1–S5 informed model development. BCI IV 2b provides complementary conditions with feedback
    confounded by session order. The outcome is instructed hand. Live cursor control, temporal validation
    and MI-12 generalization remain open questions.</p>"""
    yield table(
        ["Archive", "Coverage", "SHA-256 prefix"],
        [(r["archive"], r["status"], (r["sha256"] or "—")[:16]) for r in study.sources],
    )
    yield "</details>"


def write(path, study, panels):
    with path.open("w", encoding="utf-8") as file:
        file.write(HEAD)
        for i, p in enumerate(panels[:3], 1):
            file.write(article(p, i))
        file.write("""<footer>Balanced accuracy (BACC) averages left and right recall. All intervals are pointwise.
        Two-sided participant tests use Holm correction within each family. Stieger target onset is 0 s. The archived EEG windows end before control at +2 s.</footer>""")
        file.writelines(supplement(study, panels))
        file.write(END)
