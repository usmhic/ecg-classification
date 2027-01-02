"""Figures and results/REPORT.md, built only from the tables in results/tables/.

Paper section: Results (every table and figure of the paper comes from here).

Re-running this never retrains anything.
"""
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..config import RESULTS_DIR  # noqa: E402
from ..datasets import DATASETS, load_beats  # noqa: E402
from ..labels import CLASSES, PRIMARY_METRIC, STUDY_TASKS  # noqa: E402
from .experiments import read_table  # noqa: E402

FIGURES = RESULTS_DIR / "figures"
# Reference categorical palette (fixed order), sequential blue, chart chrome.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQUENTIAL = "Blues"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TASK_TITLE = {"binary": "Binary (Normal vs Abnormal)", "aami4": "AAMI 4-class (N, S, V, F)"}
METRIC_TITLE = {"f1_abnormal": "Abnormal F1", "macro_f1": "Macro F1"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "grid.color": GRID,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    return f"figures/{name}"


def md(df, digits=3):
    return df.to_markdown(index=False, floatfmt=f".{digits}f")


def ordered(values):
    """Unique values in order of first appearance."""
    return list(dict.fromkeys(values))


# --- Figures ----------------------------------------------------------------------

def fig_mean_beats():
    """Average beat of each class in each database: shows how much the databases differ."""
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(10, 2.8), sharey=True)
    for ax, db in zip(axes, DATASETS):
        beats = load_beats(db)
        t = (np.arange(beats.wave.shape[1]) - 72) / 360
        for color, c in zip(SERIES, "NSVF"):
            if (beats.aami == c).sum() >= 20:
                ax.plot(t, beats.wave[beats.aami == c].mean(0), color=color, lw=2, label=c)
        ax.set_title(DATASETS[db]["name"])
        ax.set_xlabel("Seconds from R peak")
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    axes[0].set_ylabel("Mean amplitude (mV)")
    axes[-1].legend(title="AAMI class", loc="upper right")
    return save(fig, "mean_beats.png")


def fig_class_mix(datasets):
    """Share of each abnormal class per database (the remainder is N)."""
    fig, ax = plt.subplots(figsize=(6, 2.6))
    labelled = datasets[list("NSVF")].sum(1)
    x = np.arange(len(datasets))
    for i, (color, c) in enumerate(zip(SERIES[1:], "SVF")):
        share = 100 * datasets[c] / labelled
        bars = ax.bar(x + (i - 1) * 0.26, share, width=0.24, color=color, label=c)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, color=INK_2, padding=2)
    ax.set_xticks(x, datasets["name"])
    ax.set_ylabel("% of labelled beats")
    ax.legend(title="AAMI class", ncols=3, loc="upper left")
    return save(fig, "class_mix.png")


def fig_heatmaps(models, task):
    """Primary metric for every model x feature set, cross-validation and test side by side."""
    metric = PRIMARY_METRIC[task]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, stage, title in zip(axes, ["cv", "test"], ["DS1 grouped CV (selection)", "DS2 test (report)"]):
        grid = models[(models.task == task) & (models.stage == stage)].pivot(
            index="model", columns="feature_set", values=metric)
        grid = grid.loc[ordered(models.model), ordered(models.feature_set)]
        ax.imshow(grid.values, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(grid.values):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 else INK)
        ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=35, ha="right")
        ax.set_yticks(range(grid.shape[0]), grid.index)
        ax.set_title(f"{title}: {METRIC_TITLE[metric]}")
        ax.spines[:].set_visible(False)
    fig.suptitle(TASK_TITLE[task], color=INK, x=0.06, ha="left")
    return save(fig, f"heatmap_{task}.png")


def fig_cv_vs_test(models, task):
    """Does the cross-validation ranking carry over to the unseen DS2 patients?"""
    metric = PRIMARY_METRIC[task]
    df = models[models.task == task].pivot_table(index=["model", "feature_set"],
                                                 columns="stage", values=metric)
    rho = spearmanr(df.cv, df.test).statistic
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", zorder=0)
    ax.scatter(df.cv, df.test, s=40, color=SERIES[0], edgecolor="white", linewidth=1.5)
    best = df.cv.idxmax()
    ax.annotate(f"{best[0]} [{best[1]}]", (df.cv[best], df.test[best]), xytext=(-8, 10),
                textcoords="offset points", ha="right", fontsize=7, color=INK)
    ax.set_xlabel(f"{METRIC_TITLE[metric]}, DS1 grouped CV")
    ax.set_ylabel(f"{METRIC_TITLE[metric]}, DS2 test")
    ax.set_title(f"{TASK_TITLE[task]}\nSpearman ρ = {rho:.2f}")
    lo = min(df.min()) - 0.05
    ax.set_xlim(lo, 1), ax.set_ylim(lo, 1)
    return save(fig, f"cv_vs_test_{task}.png"), rho


def fig_protocols(protocols):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, task in zip(axes, STUDY_TASKS):
        metric = PRIMARY_METRIC[task]
        df = protocols[protocols.task == task].pivot(index="model", columns="protocol", values=metric)
        df = df.sort_values("inter-patient")
        y = np.arange(len(df))
        for k, (protocol, color) in enumerate(zip(["intra-patient", "inter-patient"], SERIES)):
            ax.barh(y + (0.2 if k == 0 else -0.2), df[protocol], height=0.38, color=color,
                    label=protocol)
        ax.set_yticks(y, df.index)
        ax.set_xlim(0, 1)
        ax.set_xlabel(METRIC_TITLE[metric])
        ax.set_title(TASK_TITLE[task])
    axes[0].legend(loc="lower right")
    return save(fig, "protocols.png")


def fig_sources(sources, task):
    metric = PRIMARY_METRIC[task]
    grid = sources[sources.task == task].pivot(index="train", columns="test", values=metric)
    grid = grid.loc[ordered(sources.train)]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.imshow(grid.values, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(grid.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if v > 0.6 else INK)
    ax.set_xticks(range(grid.shape[1]), grid.columns)
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.set_xlabel("Test database")
    ax.set_ylabel("Training source")
    ax.spines[:].set_visible(False)
    model = sources[sources.task == task].iloc[0]
    ax.set_title(f"{TASK_TITLE[task]}: {METRIC_TITLE[metric]}\n{model.model} [{model.feature_set}]")
    return save(fig, f"sources_{task}.png")


def fig_leaderboard(board, task):
    df = board[board.task == task].sort_values("value")
    fig, ax = plt.subplots(figsize=(6, 0.32 * len(df) + 1))
    y = np.arange(len(df))
    ax.hlines(y, df.ci_low, df.ci_high, color=SERIES[0], lw=2)
    ax.scatter(df.value, y, s=40, color=SERIES[0], edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_yticks(y, df.model)
    ax.set_xlabel(f"{METRIC_TITLE[df.metric.iloc[0]]} on DS2 (95% record-bootstrap CI)")
    ax.set_title(TASK_TITLE[task])
    ax.grid(axis="x")
    return save(fig, f"leaderboard_{task}.png")


def fig_confusion(task):
    """Row-normalised confusion matrix of the final model on DS2."""
    from .experiments import mitdb_split, prediction_file, selected, task_data
    model_name, feature_set, _ = selected(task)
    _, test = mitdb_split()
    _, y = task_data(test, task)
    pred = np.load(prediction_file(task, model_name, feature_set, "tuned"))
    labels = CLASSES[task]
    cm = pd.crosstab(pd.Categorical(y, labels), pd.Categorical(pred, labels), dropna=False).values
    share = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.0 * len(labels) + 1.6, 0.9 * len(labels) + 1.2))
    ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(share):
        ax.text(j, i, f"{v:.0%}\n({cm[i, j]:,})", ha="center", va="center", fontsize=7,
                color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.spines[:].set_visible(False)
    ax.set_title(f"{model_name} [{feature_set}]")
    return save(fig, f"confusion_{task}.png")


# --- Report -----------------------------------------------------------------------

def make_report():
    """Write results/REPORT.md. Sections whose stage has not been run are left out."""
    datasets, models = read_table("datasets"), read_table("models")
    external, tuning = read_table("external"), read_table("tuning")
    protocols, sources = read_table("protocols"), read_table("sources")
    board, final = read_table("leaderboard"), read_table("final_model")
    detection, pipeline = read_table("detection"), read_table("pipeline")
    conditions, af, states = read_table("conditions"), read_table("af"), read_table("states")
    out = ["# ECG beat classification: a comparison of datasets, features and models",
           "",
           "*Generated by `python run.py report` from the tables in `results/tables/`. "
           "Methods are described in the repository README; the sources of every method "
           "are in REFERENCES.md.*", ""]
    missing = [name for name, df in [("datasets", datasets), ("models", models),
                                     ("external", external), ("tuning", tuning),
                                     ("protocols", protocols), ("sources", sources),
                                     ("final", board), ("detection", detection)] if df.empty]
    if missing:
        out += [f"*Stages not run yet, so left out: {', '.join(missing)}.*", ""]

    if not board.empty:
        out += ["## Headline", ""]
        for task in STUDY_TASKS:
            m = PRIMARY_METRIC[task]
            df = board[board.task == task]
            row = df[df.model.str.endswith("tuned")].iloc[0]
            base = df[df.model.str.startswith("v0 baseline")].iloc[0]
            top = df.sort_values("value", ascending=False).iloc[0]
            choice = row.model.removesuffix(" tuned")
            out.append(f"- **{TASK_TITLE[task]}**: the study's choice, **{choice}** "
                       f"(tuned, chosen without DS2), scores {METRIC_TITLE[m]} **{row.value:.3f}** on unseen "
                       f"DS2 patients (95% CI {row.ci_low:.3f}-{row.ci_high:.3f}). The highest DS2 score is "
                       f"{top.model} at {top.value:.3f}; the v0 baseline scores {base.value:.3f}.")
        out.append("")

    if not datasets.empty:
        out += ["## 1. Datasets", "",
                md(datasets.drop(columns="database"), 1), "",
                f"![Class mix]({fig_class_mix(datasets)})", "",
                f"![Mean beats]({fig_mean_beats()})", ""]

    rhos = {}
    if not models.empty:
        out += ["## 2. Models x feature sets (inter-patient, MIT-BIH DS1 -> DS2)", ""]
        for task in STUDY_TASKS:
            m = PRIMARY_METRIC[task]
            out += [f"### {TASK_TITLE[task]}", "", f"![Heatmap]({fig_heatmaps(models, task)})", ""]
            path, rhos[task] = fig_cv_vs_test(models, task)
            cv = models[(models.task == task) & (models.stage == "cv")].set_index(["model", "feature_set"])
            te = models[(models.task == task) & (models.stage == "test")].set_index(["model", "feature_set"])
            cols = ([m, "balanced_accuracy", "se_abnormal", "ppv_abnormal", "auroc"] if task == "binary"
                    else [m, "balanced_accuracy", "f1_s", "f1_v", "f1_f"])
            top = (te[cols].join(cv[[m]].rename(columns={m: f"cv_{m}"}))
                   .sort_values(f"cv_{m}", ascending=False))
            out += ["Top 10 configurations, ranked by cross-validation (selection never looks at DS2):",
                    "", md(top.head(10).reset_index()), "",
                    f"![CV vs test]({path})", ""]
            best_set = (models[(models.task == task) & (models.stage == "cv")]
                        .groupby("feature_set")[m].agg(["mean", "max"])
                        .sort_values("max", ascending=False))
            out += ["Feature sets (CV score across the models trained on each set):", "",
                    md(best_set.reset_index()), ""]

    if not external.empty:
        out += ["## 3. External databases (trained on DS1, tested on INCART and SVDB)", ""]
        for task in STUDY_TASKS:
            m = PRIMARY_METRIC[task]
            df = (external[external.task == task]
                  .pivot_table(index=["model", "feature_set"], columns="test", values=m)
                  .sort_values(list(external.test.unique()), ascending=False))
            out += [f"### {TASK_TITLE[task]}: {METRIC_TITLE[m]}", "", md(df.head(10).reset_index()), ""]

    if not tuning.empty:
        out += ["## 4. Hyperparameter tuning (top 3 configurations per task, by validation score)", ""]
        best_tuned = (tuning.sort_values("validation", ascending=False)
                      .groupby(["task", "model", "feature_set"], sort=False).head(1))
        out += [md(best_tuned), ""]

    if not board.empty:
        out += ["## 5. Final leaderboard on DS2 with 95% confidence intervals", "",
                "Each model with its best feature set (by validation score). `p_vs_best` is the "
                "share of record-bootstrap resamples in which that model scores at least as high as "
                "the best one (a one-sided paired bootstrap p-value).", ""]
        for task in STUDY_TASKS:
            df = board[board.task == task].sort_values("value", ascending=False)
            out += [f"### {TASK_TITLE[task]}", "",
                    md(df.drop(columns=["task"])), "",
                    f"![Leaderboard]({fig_leaderboard(board, task)})", "",
                    f"![Confusion]({fig_confusion(task)})", ""]
            f = final[final.task == task]
            out += [f"Every metric of the final model (params: `{f.params.iloc[0]}`):", "",
                    md(f[["metric", "value", "ci_low", "ci_high"]]), ""]

    if not protocols.empty:
        out += ["## 6. Evaluation protocol: intra-patient vs inter-patient", "",
                "Intra-patient = random 5-fold split of all MIT-BIH beats (beats of one patient "
                "land in both training and test). Inter-patient = DS1 -> DS2 (no shared patients).", "",
                f"![Protocols]({fig_protocols(protocols)})", ""]
        gap = protocols.pivot_table(index=["task", "model"], columns="protocol",
                                    values=["macro_f1"]).droplevel(0, axis=1).reset_index()
        gap["gap"] = gap["intra-patient"] - gap["inter-patient"]
        out += ["Macro F1 under both protocols:", "", md(gap), ""]

    if not sources.empty:
        out += ["## 7. Data sources: training on one database, testing on another", "",
                "Cells where the test database is also a training source use 5-fold "
                "record-grouped CV over the test database (its test records are never trained on).", ""]
        for task in STUDY_TASKS:
            cols = (["f1_abnormal", "se_abnormal", "ppv_abnormal", "specificity"] if task == "binary"
                    else ["macro_f1", "se_s", "ppv_s", "se_v", "ppv_v", "se_f"])
            df = sources[sources.task == task][["train", "test", "evaluation", *cols]]
            out += [f"### {TASK_TITLE[task]}", "", f"![Sources]({fig_sources(sources, task)})", "",
                    md(df), ""]

    if not detection.empty:
        out += ["## 8. Beat detection and the full pipeline", "",
                "Pan-Tompkins R-peak detection against every annotated beat "
                "(150 ms matching window):", "", md(detection, 4), ""]
        if not pipeline.empty:
            out += ["The default classifier (trained on DS1 annotations) on DS2, with beats "
                    "from the detector vs from the annotations:", "",
                    md(pipeline[["task", "model", "feature_set", "beats", "missed_beats",
                                 "extra_detections", "macro_f1", "balanced_accuracy"]]), ""]

    if not conditions.empty:
        cv = conditions[conditions.stage == "cv"].set_index(["model", "feature_set"])
        te = conditions[conditions.stage == "test"].set_index(["model", "feature_set"])
        cols = ["macro_f1", "f1_n", "f1_lbbb", "f1_rbbb", "f1_s", "f1_v", "f1_f"]
        top = (te[cols].join(cv[["macro_f1"]].rename(columns={"macro_f1": "cv_macro_f1"}))
               .sort_values("cv_macro_f1", ascending=False))
        out += ["## 9. Bundle-branch block beats (N, LBBB, RBBB, S, V, F; DS1 -> DS2)", "",
                "Only MIT-BIH labels left and right bundle-branch block beats, so the "
                "configuration is chosen by cross-validation on DS1 alone. Ranked by that score:",
                "", md(top.reset_index()), ""]

    if not af.empty:
        out += ["## 10. Atrial fibrillation and rhythm states", "",
                "Atrial fibrillation per 64-beat window from detected beats, trained on the "
                "MIT-BIH Atrial Fibrillation Database:", "", md(af), ""]
    if not states.empty:
        out += ["Rhythm states per beat on DS2, against the cardiologists' rhythm annotations, "
                "from the default classifier's beat labels and from the reference beat labels:",
                "", md(states), ""]

    tables = {n: read_table(n) for n in ["diagnosis_models", "diagnosis", "intervals", "findings",
                                          "age_sex", "apnea", "sleep_stages"]}
    if not tables["diagnosis_models"].empty:
        out += ["## 11. 12-lead diagnoses (PTB-XL, folds 1-8 -> fold 10)", "",
                "One yes/no model per condition on the 12-lead features. The model type of each "
                "group is chosen on fold 9 (`chosen`); fold 10 is reported, with a 95% interval "
                "from resampling fold-10 patients for the chosen model.", "",
                md(tables["diagnosis_models"]), ""]
    if not tables["diagnosis"].empty:
        out += ["Every condition (chosen model, fold 10):", "",
                md(tables["diagnosis"].sort_values(["group", "auroc"], ascending=[True, False])), ""]
    if not tables["intervals"].empty:
        out += ["## 12. 12-lead measurements against 12SL (fold 10)", "",
                "Differences in ms (heart rate in beats per minute, axes in degrees). The Uni-G "
                "rows compare two commercial programs on the same recordings, for scale.", "",
                md(tables["intervals"]), ""]
    if not tables["findings"].empty:
        out += ["## 13. Textbook findings against the cardiologists' statements (fold 10)", "",
                "The same rules applied to this package's measurements and to 12SL's. PTB-XL does "
                "not state every finding (for example a slow rate without a bradycardia statement), "
                "so the positive predictive values are low for both.", "",
                md(tables["findings"]), ""]
    if not tables["age_sex"].empty:
        out += ["## 14. Age and sex from the ECG (fold 10)", "", md(tables["age_sex"]), ""]
    if not tables["apnea"].empty:
        out += ["## 15. Sleep apnea per minute (Apnea-ECG)", "",
                "Trained on the 35 learning recordings, tested on the 35 test recordings of other "
                "people. `per_hour_*`: apnea minutes per hour against the experts' count; "
                "`recording_accuracy`: recordings sorted right into 5 or more apnea minutes per hour or not.",
                "", md(tables["apnea"]), ""]
    if not tables["sleep_stages"].empty:
        out += ["## 16. Sleep stages (MIT-BIH Polysomnographic, one person left out at a time)", "",
                "Awake, non-REM and REM from heart rate and respiration alone. Weak: accuracy below "
                "always guessing the most common stage, kappa about 0.26.", "",
                md(tables["sleep_stages"]), ""]

    out += ["## Reproducibility", ""]
    if rhos:
        out.append("- CV-to-test rank agreement (Spearman ρ): "
                   + ", ".join(f"{TASK_TITLE[t]} {r:.2f}" for t, r in rhos.items()))
    out += ["- All randomness is seeded (`SEED = 42` in `src/ecg_classification/config.py`).", ""]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "REPORT.md").write_text("\n".join(out), encoding="utf-8")
    print("Wrote", RESULTS_DIR / "REPORT.md")


if __name__ == "__main__":
    make_report()

