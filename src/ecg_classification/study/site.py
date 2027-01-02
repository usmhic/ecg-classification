"""The project website: docs/index.html, built from the results tables.

Run `ecg-classify study site`. Numbers on the page come from results/tables/,
the methods table from REFERENCES.md and the reference list from
docs/references.bib, so the site never disagrees with the paper's tables.
GitHub Pages can serve docs/ as it is.
"""
import html
import re
import shutil
from pathlib import Path
from string import Template

import numpy as np

from ..config import RESULTS_DIR
from ..labels import DESCRIPTIONS
from .experiments import read_table

DOCS = Path("docs")
REPO = "https://github.com/usmhic/ecg-classification"
DB_NAMES = {"mitdb": "MIT-BIH Arrhythmia", "incartdb": "St Petersburg INCART",
            "svdb": "MIT-BIH Supraventricular", "afdb (unaudited beats)": "MIT-BIH AF (rough check)"}
TASK_NAMES = {"binary": "Normal vs Abnormal", "aami4": "AAMI 4-class"}


def esc(x):
    return html.escape(str(x))


# --- Sources -----------------------------------------------------------------------

def read_bib(path=DOCS / "references.bib"):
    """key -> {author, title, year, venue, doi, url} from a simple BibTeX file."""
    entries = {}
    for key, body in re.findall(r"@\w+\{([\w-]+),(.*?)\n\}", path.read_text(), re.S):
        fields = {k.lower(): re.sub(r"\s+", " ", v).replace("{", "").replace("}", "").strip()
                  for k, v in re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body)}
        entries[key] = fields
    return entries


def cite(entry):
    authors = entry.get("author", "").split(" and ")
    first = authors[0].split(",")[0]
    who = first if len(authors) == 1 else f"{first} et al." if len(authors) > 2 else \
        f"{first} and {authors[1].split(',')[0]}"
    venue = entry.get("journal") or entry.get("booktitle") or entry.get("howpublished") \
        or entry.get("school") or entry.get("publisher") or ""
    return who, entry.get("year", ""), entry.get("title", ""), venue


def reference_list(bib):
    items = []
    for key, e in sorted(bib.items(), key=lambda kv: cite(kv[1])[0].lower()):
        who, year, title, venue = cite(e)
        link = (f"https://doi.org/{e['doi']}" if "doi" in e else e.get("url")
                or (f"https://arxiv.org/abs/{e['eprint']}" if "eprint" in e else ""))
        title_html = f'<a href="{esc(link)}">{esc(title)}</a>' if link else esc(title)
        items.append(f'<li id="ref-{esc(key)}"><b>{esc(who)} ({esc(year)}).</b> '
                     f'{title_html}. <i>{esc(venue)}</i>.</li>')
    return "\n".join(items)


def methods_rows(bib, path=Path("REFERENCES.md")):
    """The Methods table of REFERENCES.md, with keys turned into links."""
    text = path.read_text()
    table = text.split("## Methods", 1)[1].split("\n\n", 2)[1]
    rows = []
    for line in table.splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 4:
            continue
        section, step, code, source = cells
        code = esc(code).replace("`", "")
        source = re.sub(r"\[([\w-]+)\]", lambda m: (
            f'<a href="#ref-{m[1]}">{esc(cite(bib[m[1]])[0])} {esc(cite(bib[m[1]])[1])}</a>'
            if m[1] in bib else esc(m[0])), esc(source))
        rows.append(f"<tr><td>{esc(section)}</td><td>{esc(step)}</td>"
                    f"<td><code>{code}</code></td><td>{source}</td></tr>")
    return "\n".join(rows)


# --- Figures and numbers -------------------------------------------------------------

def strip_data(record="233", seconds=8.0):
    """The first seconds of a DS2 record, with the cardiologists' and the package's labels."""
    from ..classifier import train_default
    from ..config import FS, RAW_DIR
    from ..datasets import DATASETS, read_wfdb
    from ..detection import match_beats
    from ..labels import AAMI
    from ..preprocessing import preprocess

    raw, fs, _, ann = read_wfdb(str(RAW_DIR / "mitdb" / record), DATASETS["mitdb"]["lead"], "atr")
    clf = train_default("aami4")
    result = clf.classify(raw[: int(fs * (seconds + 2))], fs)
    ecg = preprocess(raw[: int(fs * seconds)], fs)
    is_beat = np.isin(ann.symbol, list(AAMI))
    ref = np.round(ann.sample[is_beat] * FS / fs).astype(int)
    ref_cls = np.array([AAMI[s] for s in np.array(ann.symbol)[is_beat]])
    found = np.round(result.time * FS).astype(int)
    pairs, _, _ = match_beats(ref, found)
    beats = [{"t": found[k] / FS, "ref": ref_cls[r], "pred": result.label[k]}
             for r, k in pairs if found[k] / FS < seconds]
    step = 3   # 120 points per second is plenty for the drawing
    return {"y": np.round(ecg[::step], 3).tolist(), "fs": FS / step, "beats": beats,
            "record": record, "seconds": seconds}


def bars(rows, lo=0.9, fmt="{:.2%}"):
    """HTML bar rows: [(label, value)] scaled from `lo` to 1."""
    out = []
    for label, value in rows:
        width = max(0.0, (value - lo) / (1 - lo)) * 100
        out.append(f'<div class="bar"><span class="lab">{esc(label)}</span>'
                   f'<span class="track"><span class="fill" style="width:{width:.1f}%"></span></span>'
                   f'<span class="val">{esc(fmt.format(value))}</span></div>')
    return "\n".join(out)


def interval_rows(df):
    """Leaderboard rows with a point and its 95% interval on a 0-1 scale."""
    out = []
    for r in df.itertuples():
        best = " best" if np.isnan(r.p_vs_best) else ""
        out.append(f'<div class="bar ci{best}"><span class="lab">{esc(r.model)}</span>'
                   f'<span class="track"><span class="whisker" style="left:{100 * r.ci_low:.1f}%;'
                   f'width:{100 * (r.ci_high - r.ci_low):.1f}%"></span><span class="dot" '
                   f'style="left:{100 * r.value:.1f}%"></span></span>'
                   f'<span class="val">{r.value:.3f}</span></div>')
    return "\n".join(out)


def conditions_html():
    """Cards for bundle-branch block beats, atrial fibrillation and rhythm states."""
    conditions, af, states = read_table("conditions"), read_table("af"), read_table("states")
    parts = []
    if not af.empty:
        rows = "".join(f"<tr><td>{esc(r.test)}</td><td class=n>{r.se:.1%}</td>"
                       f"<td class=n>{r.sp:.1%}</td><td class=n>{r.ppv:.1%}</td></tr>"
                       for r in af.itertuples())
        parts.append('<div class="card"><h3>Atrial fibrillation from the rhythm alone</h3>'
                     '<p>64-beat windows from detected beats, trained on the MIT-BIH Atrial '
                     'Fibrillation Database.</p><div class="scroll"><table><thead><tr>'
                     '<th>Tested on</th><th>Sensitivity</th><th>Specificity</th><th>+P</th>'
                     f'</tr></thead><tbody>{rows}</tbody></table></div></div>')
    if not conditions.empty:
        cv = conditions[conditions.stage == "cv"].sort_values("macro_f1", ascending=False).iloc[0]
        te = conditions[(conditions.stage == "test") & (conditions.model == cv.model)
                        & (conditions.feature_set == cv.feature_set)].iloc[0]
        cls = [("Normal", "f1_n"), ("Left bundle-branch block", "f1_lbbb"),
               ("Right bundle-branch block", "f1_rbbb"), ("S", "f1_s"), ("V", "f1_v"),
               ("F", "f1_f")]
        parts.append('<div class="card"><h3>Bundle-branch block beats</h3>'
                     f'<p>Six classes on DS2, {esc(cv.model)} on <code>{esc(cv.feature_set)}</code> '
                     f'(chosen by cross-validation on DS1). F1 per class; macro F1 '
                     f'{te.macro_f1:.3f}.</p>' + bars([(n, te[k]) for n, k in cls], lo=0.0,
                                                     fmt="{:.2f}") + '</div>')
    if not states.empty:
        names = {"bigeminy": "Ventricular bigeminy", "trigeminy": "Ventricular trigeminy",
                 "vt": "Ventricular tachycardia", "svta": "Supraventricular tachyarrhythmia",
                 "af": "Atrial fibrillation"}
        rows = "".join(f"<tr><td>{esc(names[r.state])}</td><td class=n>{r.reference_beats:,}</td>"
                       f"<td class=n>{r.se:.1%}</td><td class=n>{r.ppv:.1%}</td></tr>"
                       for r in states[states.beat_labels == "predicted"].itertuples())
        parts.append('<div class="card wide"><h3>Rhythm states on patients never seen</h3>'
                     '<p>Share of the beats in each state found by the rules (sensitivity) and '
                     'share of flagged beats that are right (+P), on the 21 DS2 patients.</p>'
                     '<div class="scroll"><table><thead><tr><th>State</th><th>Beats</th>'
                     f'<th>Sensitivity</th><th>+P</th></tr></thead><tbody>{rows}</tbody></table>'
                     '</div></div>')
    return "\n".join(parts)


def beyond_html():
    """Cards for the 12-lead diagnoses, measurements, findings, age and sex, and sleep."""
    models, diag = read_table("diagnosis_models"), read_table("diagnosis")
    intervals, findings = read_table("intervals"), read_table("findings")
    age_sex, apnea, stages = read_table("age_sex"), read_table("apnea"), read_table("sleep_stages")
    groups = {"superclass": "5 main classes", "subclass": "Diagnostic subclasses",
              "form": "Wave shape statements", "rhythm": "Rhythm statements"}
    parts = []
    if not models.empty:
        chosen = models[models.chosen.astype(str) == "True"]
        parts.append('<div class="card"><h3>12-lead diagnoses: macro AUROC on fold 10</h3>'
                     '<p>One yes/no model per condition; bars start at 0.5. The PTB-XL benchmark '
                     'reports 0.930 for its best single deep network on the 5 main classes.</p>'
                     + bars([(f"{groups[r.group]} ({r.conditions})", r.fold10_macro_auroc)
                             for r in chosen.itertuples()], lo=0.5, fmt="{:.3f}") + '</div>')
    if not diag.empty:
        top = diag.sort_values("auroc", ascending=False)
        rows = "".join(f"<tr><td>{esc(r.description)}</td><td>{esc(r.code)}</td>"
                       f"<td class=n>{r.test}</td><td class=n>{r.auroc:.3f}</td></tr>"
                       for r in top.itertuples())
        parts.append('<div class="card wide"><h3>Every condition, best first</h3>'
                     '<p>AUROC on fold 10 (1 is perfect, 0.5 is chance); "test" is the number '
                     'of fold-10 recordings with the label.</p><div class="scroll tall"><table><thead>'
                     '<tr><th>Condition</th><th>Code</th><th>Test</th><th>AUROC</th></tr></thead>'
                     f'<tbody>{rows}</tbody></table></div></div>')
    if not intervals.empty:
        names = {"pr": "PR", "qrs": "QRS", "qt": "QT", "qtc_bazett": "QTc (Bazett)",
                 "hr": "Heart rate", "qrs_axis": "QRS axis", "t_axis": "T axis"}
        units = {"hr": "/min", "qrs_axis": "deg", "t_axis": "deg"}
        d = intervals.set_index(["measurement", "compared"])
        rows = "".join(
            f"<tr><td>{names[m]}</td><td class=n>{d.loc[(m, 'this package vs 12SL'), 'median_abs_error']:.0f}"
            f" {units.get(m, 'ms')}</td><td class=n>{d.loc[(m, 'Uni-G vs 12SL'), 'median_abs_error']:.0f}"
            f" {units.get(m, 'ms')}</td></tr>" for m in names)
        parts.append('<div class="card"><h3>Measurements against a commercial program</h3>'
                     '<p>Median absolute difference from GE\'s 12SL on fold 10, and, for scale, '
                     'between two commercial programs (Uni-G and 12SL).</p><div class="scroll">'
                     '<table><thead><tr><th></th><th>This package</th><th>Uni-G</th></tr></thead>'
                     f'<tbody>{rows}</tbody></table></div></div>')
    if not findings.empty:
        f = findings[findings.measured_by == "this package"]
        rows = "".join(f"<tr><td>{esc(r.rule)}</td><td class=n>{r.positives}</td>"
                       f"<td class=n>{r.se:.0%}</td><td class=n>{r.sp:.0%}</td></tr>"
                       for r in f.itertuples())
        parts.append('<div class="card"><h3>Textbook findings from the measurements</h3>'
                     '<p>Each rule against the cardiologists\' statement on fold 10. PTB-XL does not '
                     'state every finding, so some flags that look false are only unstated.</p>'
                     '<div class="scroll"><table><thead><tr><th>Rule</th><th>Labelled</th>'
                     f'<th>Sensitivity</th><th>Specificity</th></tr></thead><tbody>{rows}</tbody>'
                     '</table></div></div>')
    if not age_sex.empty:
        a = age_sex.set_index("metric")
        mae = a.loc["mean absolute error (years)"]
        parts.append('<div class="card"><h3>Age and sex from the ECG</h3>'
                     f'<p>Age: off by {mae.value:.1f} years on '
                     f'average (guessing the median age: {mae.baseline:.1f}). '
                     f'Sex: AUROC {a.loc["AUROC", "value"]:.2f}. A deep network trained on far more '
                     'ECGs did better (6.9 years, 0.97), so this is a rough estimate.</p></div>')
    if not apnea.empty:
        t = apnea[apnea.evaluation.str.startswith("test")].iloc[0]
        parts.append('<div class="card"><h3>Sleep apnea, minute by minute</h3>'
                     f'<p>On 35 people never used in training: {t.accuracy:.1%} of {t.minutes:,} minutes '
                     f'right (sensitivity {t.se:.0%}, specificity {t.sp:.0%}). Apnea minutes per hour '
                     f'follow the experts\' count with r = {t.per_hour_r:.2f}, and '
                     f'{t.recording_accuracy:.0%} of people are sorted right into apnea or not.</p></div>')
    if not stages.empty:
        s = stages.set_index("stage")
        parts.append('<div class="card"><h3>Sleep stages: tried, weak</h3>'
                     f'<p>Awake, non-REM and REM per 30 s from heart rate alone, one person left out at '
                     f'a time (16 people): agreement kappa {s.loc["all", "kappa"]:.2f}, REM found '
                     f'{s.loc["REM", "se"]:.0%}. Not good enough to rely on.</p></div>')
    parts.append('<div class="card"><h3>Not included</h3><p>Stress, emotion, fatigue, blood '
                 'potassium and the like are not included: no public ECG data with such labels '
                 'was used to check them here. WESAD (Schmidt et al., 2018) has laboratory stress for 15 '
                 'people and is the natural next step for stress.</p></div>')
    return "\n".join(parts)


def results_html():
    detection, pipeline, board = read_table("detection"), read_table("pipeline"), read_table("leaderboard")
    parts = []
    if not detection.empty:
        se = bars([(DB_NAMES[r.database], r.se) for r in detection.itertuples()])
        ppv = bars([(DB_NAMES[r.database], r.ppv) for r in detection.itertuples()])
        parts.append('<div class="card"><h3>Beat detection finds almost every beat</h3>'
                     '<p>Pan-Tompkins against every annotated beat, 150 ms window.</p>'
                     f'<h4>Sensitivity (bars start at 90%)</h4>{se}'
                     f'<h4>Positive predictive value (bars start at 90%)</h4>{ppv}</div>')
    if not pipeline.empty:
        rows = []
        for task in ["binary", "aami4"]:
            d = pipeline[pipeline.task == task].set_index("beats")
            metric = "f1_abnormal" if task == "binary" else "macro_f1"
            rows.append(f"<tr><td>{TASK_NAMES[task]}</td><td>{esc(d.model.iloc[0])}, "
                        f"<code>{esc(d.feature_set.iloc[0])}</code></td>"
                        f"<td class=n>{d.loc['detected', metric]:.3f}</td>"
                        f"<td class=n>{d.loc['annotated', metric]:.3f}</td></tr>")
        parts.append('<div class="card"><h3>The detector costs little</h3>'
                     '<p>The study\'s chosen classifiers on the 21 DS2 patients never seen in training. '
                     'Binary: Abnormal F1. 4-class: macro F1.</p>'
                     '<div class="scroll"><table><thead><tr><th>Goal</th><th>Default</th>'
                     '<th>Detected beats</th><th>Annotated beats</th></tr></thead><tbody>'
                     + "".join(rows) + '</tbody></table></div></div>')
    if not board.empty:
        for task in ["binary", "aami4"]:
            df = board[board.task == task].sort_values("value", ascending=False)
            metric = "Abnormal F1" if task == "binary" else "macro F1"
            parts.append(f'<div class="card wide"><h3>{TASK_NAMES[task]}: every model on DS2</h3>'
                         f'<p>{metric} with 95% intervals from resampling whole patients. '
                         'Each model uses the feature set with its best validation score.</p>'
                         + interval_rows(df) + '</div>')
    return "\n".join(parts)


def figures_html():
    names = [("mean_beats.png", "Average beat of each class in each database"),
             ("heatmap_aami4.png", "4-class macro F1 of every model and feature set"),
             ("protocols.png", "Random beat splits overstate results"),
             ("sources_aami4.png", "Training on one database, testing on another")]
    out = []
    target = DOCS / "figures"
    target.mkdir(parents=True, exist_ok=True)
    for name, caption in names:
        src = RESULTS_DIR / "figures" / name
        if src.exists():
            shutil.copy(src, target / name)
            out.append(f'<figure><img src="figures/{name}" alt="{esc(caption)}" loading="lazy">'
                       f'<figcaption>{esc(caption)}</figcaption></figure>')
    return "\n".join(out)


def make_site():
    import json
    bib = read_bib()
    strip = strip_data()
    page = Template((Path(__file__).parent / "site_template.html").read_text()).substitute(
        repo=REPO,
        strip_json=json.dumps(strip),
        strip_record=esc(strip["record"]),
        classes="".join(f"<li><b>{c}</b> {esc(DESCRIPTIONS[c])}</li>" for c in "NSVF"),
        results=results_html(),
        conditions=conditions_html(),
        beyond=beyond_html(),
        figures=figures_html(),
        methods=methods_rows(bib),
        references=reference_list(bib),
    )
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    (DOCS / ".nojekyll").touch()
    print("Wrote", DOCS / "index.html")
