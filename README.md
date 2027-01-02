# ECG Classification

A Python package that reads an ECG beat by beat and as a whole, plus the reproducible study behind it.

- **Beats:** N (normal or bundle-branch block), S (supraventricular ectopic), V (ventricular ectopic), F (fusion); or Normal vs Abnormal; or N, left and right bundle-branch block, S, V, F.
- **Rhythm:** atrial fibrillation from RR irregularity, ventricular bigeminy and trigeminy, ventricular and supraventricular runs, slow and fast heart rate, heart rate variability.
- **12-lead ECG:** PR, QRS, QT and QTc intervals and the QRS and T axes; textbook findings (long QT, first-degree AV block, wide QRS, axis deviation, low voltage); and a probability for each of 50 labels in PTB-XL's four groups of cardiologist statements, among them myocardial infarction (anterior, inferior, lateral), ischemia, left and right bundle-branch block, fascicular block, AV block, left and right ventricular hypertrophy, atrial enlargement, WPW, atrial fibrillation and flutter, pacemaker; plus a rough age and sex estimate.
- **Sleep:** apnea minute by minute from an overnight single-lead ECG. Sleep stages were tried and work poorly (see Results).
- **Pipeline:** filtering, Pan-Tompkins R-peak detection, beat segmentation, RR and morphology features, and a classifier, so it works on recordings without annotations.
- **Study:** 7 public databases, 12 feature sets, 10 models, and evaluation that keeps patients separate between training and testing.
- **Sources:** [REFERENCES.md](REFERENCES.md) maps every step to the paper it comes from and the module that implements it; BibTeX in [docs/references.bib](docs/references.bib).
- **Results:** [results/REPORT.md](results/REPORT.md) (generated). **Website:** [docs/index.html](docs/index.html), built by `ecg-classify study site`. **Previous version:** [v0/](v0/) (the original notebook and presentation).

## Install

Python 3.10+.

```bash
pip install -e .              # the package
pip install -e ".[cnn]"       # + PyTorch, for the 1D CNN
pip install -e ".[study,dev]" # + everything the study, the report and the tests need
```

## Use

From the command line:

```bash
ecg-classify train --task aami4 --out model.joblib        # downloads MIT-BIH (~100 MB), trains on DS1
                                                          # (--task binary or bbb for the other goals)
ecg-classify predict path/to/record --model model.joblib  # a WFDB record (path without extension)
ecg-classify predict ecg.csv --fs 250 --out beats.csv     # or a one-column CSV / .npy signal in mV
ecg-classify evaluate path/to/record --model model.joblib # compare with the record's own annotations
ecg-classify diagnose path/to/12-lead-record              # intervals, findings, conditions (WFDB, 12 leads)
ecg-classify apnea path/to/overnight-record               # apnea minutes per hour (single lead)
```

`diagnose` prints the measurements and findings at once; the condition probabilities and `apnea` need their models, built once by `ecg-classify study diagnosis apnea` (downloads PTB-XL with PTB-XL+, about 800 MB, and Apnea-ECG, about 400 MB).

From Python:

```python
from ecg_classification import BeatClassifier, train_default

clf = train_default("aami4")                 # or BeatClassifier("aami4", "Random Forest", "rr+wavelet").fit(beats)
result = clf.classify(signal, fs=250)        # 1-D signal in mV, any sampling rate
print(result)                                # beats per class and mean heart rate
result.to_csv("beats.csv")                   # time, RR interval and class of every beat
```

`predict` prints the beats per class and what they add up to, for example for MIT-BIH record 221, a patient never seen in training:

```
2421 beats in 30.1 min, mean heart rate 81 bpm
  N           1994   82.4%  normal or bundle-branch block
  S             35    1.4%  supraventricular ectopic
  V            390   16.1%  ventricular ectopic
  F              2    0.1%  fusion
Heart rate variability (normal beats): SDNN 171 ms, RMSSD 220 ms, pNN50 68.3%
S beats: 35 single, 0 pairs, 0 runs of 3 or more (longest 1)
V beats: 383 single, 2 pairs, 1 runs of 3 or more (longest 3)
F beats: 2 single, 0 pairs, 0 runs of 3 or more (longest 1)
Rhythm states:
  ventricular trigeminy: 8 episodes, 3.1% of beats
  ventricular tachycardia (3+ V beats above 100 bpm): 1 episode, 0.1% of beats
  atrial fibrillation: 1 episode, 98.1% of beats
```

The cardiologists' annotations agree on most of it: 2,031 N and 396 V beats, atrial fibrillation throughout, with 8 trigeminy and 2 ventricular tachycardia episodes. The 35 S beats and 2 F beats are wrong, and heart rate variability means little during AF. Results vary a lot from one patient to the next (see below).

For left and right bundle-branch block beats as classes of their own, train with `--task bbb`.

`diagnose` on PTB-XL recording 1014, a fold-10 patient never seen in training (cardiologists: anterior infarction, first-degree AV block, prolonged PR, sinus rhythm):

```
Measurements: hr 97.2, pr 204.0, qrs 70.0, qt 332.0, qtc_bazett 422.6, qtc_fridericia 389.9, qrs_axis 49.9, t_axis 69.4
Findings: first_degree_av_block
subclass:
   0.59  AMI        anterior myocardial infarction
   0.34  LVH        left ventricular hypertrophy
   0.28  STTC       ST/T change
rhythm:
   0.93  SR         sinus rhythm
```

It also gives ventricular premature complex 0.73, which the cardiologists did not state. From Python: `ecg_classification.diagnosis.diagnose(signal, fs, Diagnoser.load(path))` with a `(samples, 12)` array in the order I, II, III, aVR, aVL, aVF, V1-V6.

## Layout

The modules follow the order of the method, which is also the order of the paper's Methods section.

```
src/ecg_classification/
  datasets.py       Data            PhysioNet download, the 3 databases, the DS1/DS2 split
  labels.py         Data            annotation symbols -> AAMI classes; the two goals
  preprocessing.py  Preprocessing   resampling to 360 Hz, 0.5-40 Hz band-pass
  detection.py      Beat detection  Pan-Tompkins R-peak detector, detection scores
  beats.py          Segmentation    one 216-sample window and RR intervals per beat
  features.py       Features        feature blocks and the 12 feature sets
  models.py, cnn.py Classifiers     the 10 classifiers and a shared training helper
  evaluation.py     Evaluation      metrics, record-level bootstrap confidence intervals
  classifier.py     Pipeline        BeatClassifier: raw ECG in, one label per beat out
  af.py             Rhythm          atrial fibrillation from RR intervals (model shipped in af_model.json)
  rhythm.py         Rhythm          heart rate variability, ectopic runs, rhythm states
  twelve_lead.py    12-lead         median beat, wave boundaries, intervals, axes, findings, features
  diagnosis.py      12-lead         PTB-XL labels, one model per condition, age and sex
  sleep.py          Sleep           apnea per minute, sleep stages
  config.py                         every fixed choice (window, filters, seeds, paths)
  cli.py                            the ecg-classify command
  study/
    experiments.py  Results         the study stages on beats and rhythm; each writes one table
    ptbxl.py        Results         the 12-lead stages (PTB-XL)
    sleep.py        Results         the sleep stages (Apnea-ECG, MIT-BIH Polysomnographic)
    report.py       Results         figures and results/REPORT.md from those tables
    site.py         Website         docs/index.html from the same tables
tests/              synthetic-ECG tests (no download needed): pytest
results/            tables/ (raw numbers), figures/, REPORT.md
REFERENCES.md       method -> paper -> module
v0/                 the first version, unchanged
```

## Run the study

```bash
ecg-classify study                   # everything (~3.5 GB download the first time; a few hours on a laptop CPU)
ecg-classify study models final      # or some stages: datasets, models, external, tuning, protocols,
                                     # sources, final, detection, conditions, rhythm, diagnosis,
                                     # intervals, findings, age_sex, apnea, sleep_stages, report, site
python run.py models                 # the same, without installing
```

Downloads go to `data/raw/`, extracted beats and predictions to `data/cache/`; both are git-ignored and rebuilt when missing (set `ECG_DATA_DIR` to put them elsewhere). If physionet.org cannot be reached, the download falls back to PhysioNet's open-data mirror on AWS. Stages `models` and `external` resume where they stopped. `ecg-classify study report` only re-draws the figures and the report from `results/tables/`.

## Results

Every stage of the study has been run; all tables are in `results/tables/` and the figures in [results/REPORT.md](results/REPORT.md).

| Pan-Tompkins detection (150 ms window) | Records | Sensitivity | +P |
|---|---|---|---|
| MIT-BIH Arrhythmia | 44 | 99.76% | 99.11% |
| St Petersburg INCART (lead II) | 75 | 99.65% | 98.89% |
| MIT-BIH Supraventricular | 78 | 99.92% | 99.29% |
| MIT-BIH Atrial Fibrillation (against its unaudited beat marks) | 23 | 97.37% | 94.51% |

Beat classes on DS2 (21 patients never seen in training), with 95% intervals from resampling whole patients:

| Goal | The study's choice (tuned, chosen without DS2) | Score | Highest on DS2 |
|---|---|---|---|
| Binary, Abnormal F1 | Gradient Boosting, `rr+wavelet+template` | 0.678 (0.408-0.894) | v0 Logistic Regression, 0.730 |
| AAMI 4-class, macro F1 | Gradient Boosting, `rr+wavelet+template` | 0.586 (0.482-0.688) | MLP, `rr+amplitude+template`, 0.603 |
| 6 classes with bundle-branch block, macro F1 | Logistic Regression, `rr+template` (chosen by DS1 cross-validation) | 0.382 | |

The 4-class choice scores F1 0.96 for N, 0.93 for V, 0.27 for F and 0.18 for S.

Rhythm, on patients never seen in training:

| | Sensitivity | Specificity or +P |
|---|---|---|
| Atrial fibrillation, AF Database (record-grouped CV), 128-beat windows | 95.0% | specificity 95.3% |
| Atrial fibrillation, MIT-BIH DS2, ventricular beats left out | 100% | specificity 89.7%, +P 60.9% |
| Ventricular bigeminy, DS2 beats | 91.6% | +P 85.3% |
| Ventricular trigeminy, DS2 beats | 69.1% | +P 75.9% |
| Ventricular tachycardia, DS2 beats | 66.7% | +P 66.7% |

- The `template` features compare each beat with the median beat of its own recording. They gave the largest gain of the study: 4-class macro F1 on DS2 went from 0.453 to 0.586, and false ventricular tachycardia alarms from 98% of alarms to 33%.
- The P-wave check and 128-beat windows cut false atrial fibrillation alarms on DS2: specificity 82% to 90%, +P 47% to 61%.
- The choice is made by the validation score, never by DS2, so it is not always the model with the highest DS2 score. The intervals are wide and overlap: patients differ a lot, and 21 of them cannot separate most models.
- With beats from the detector instead of the annotations, the choices score 0.674 (binary) and 0.586 (4-class).
- A random beat split, where one patient's beats land in both training and test, overstates 4-class macro F1 by 0.1 to 0.4 (`protocols`).
- S and F beats stay hard. Bundle-branch block beats too: with `template` features left bundle-branch block reaches F1 0.51 on DS2 but right bundle-branch block is not found at all, because each patient's block beats become their own reference. Only 2 to 3 training patients show each.
- Linear discriminants, the classifier of de Chazal et al., reach 0.586 (binary) and 0.539 (4-class) on DS2 but rank below the choices on validation.


12-lead ECGs, PTB-XL fold 10 (2,198 recordings of patients in no training fold), one gradient-boosted model per condition, 95% intervals from resampling patients:

| Label group | Conditions | Macro AUROC |
|---|---|---|
| 5 main classes (normal, infarction, ST/T change, conduction disturbance, hypertrophy) | 5 | 0.929 (0.923-0.936) |
| Diagnostic subclasses | 21 | 0.931 (0.921-0.939) |
| Wave shape statements | 15 | 0.904 (0.891-0.915) |
| Rhythm statements | 9 | 0.930 (0.888-0.962) |

- For the 5 main classes the PTB-XL benchmark reports 0.930 for its best single deep network and 0.874 for its wavelet baseline [strodthoff2021]; these simple features and trees reach the same level. The other groups keep fewer conditions than the benchmark (those with at least 50 training and 5 test recordings), so they are not directly comparable.
- Best found: complete left and right bundle-branch block (0.998), sinus tachycardia (0.994), premature ventricular complexes (0.986), atrial fibrillation (0.985), fascicular block (0.983), anterior infarction (0.967). Weakest: non-specific intraventricular conduction disturbance (0.766), atrial flutter (0.798, 7 test recordings), non-specific ST changes (0.829), abnormal QRS (0.822). Every condition is in `results/tables/diagnosis.csv`.
- Measurements against GE's 12SL program (PTB-XL+), median absolute difference: QRS 4 ms, QT 6 ms, QTc 7 ms, PR 12 ms, QRS axis 5 degrees. Two commercial programs (Uni-G and 12SL) differ by 4, 6, 6, 4 ms and 2 degrees on the same recordings, so PR and the axes are the weakest points here.
- Findings from those measurements against the cardiologists' statements: QRS of 120 ms or more finds 94% of complete bundle-branch blocks (specificity 95%); PR over 200 ms finds 78% of first-degree AV blocks (specificity 86%); QTc of 460 ms or more finds 9 of 11 long QT statements. PTB-XL does not state every finding, so positive predictive values are low for this package and for 12SL's own measurements alike.
- Age from the ECG: off by 8.5 years on average (14.0 when guessing the median age). Sex: AUROC 0.87. A deep network trained on far more ECGs reached 6.9 years and 0.97 [attia2019].

Sleep:

| | Accuracy | Sensitivity | Specificity | Other |
|---|---|---|---|---|
| Apnea per minute, Apnea-ECG test set (35 people never used in training) | 88.5% | 78.9% | 94.5% | AUROC 0.946; apnea minutes per hour r = 0.94; all 35 people sorted right into 5 or more apnea minutes per hour or not |
| Sleep stages (awake, non-REM, REM) per 30 s, MIT-BIH Polysomnographic, one person left out (16 people) | 59.7% | REM 12.9% | | kappa 0.26; always guessing non-REM gives 61.9% |

- De Chazal et al. reported 89.4% of minutes right on the same test set with linear discriminants [dechazal2003]; this is close.
- Sleep stages from heart rate alone are not reliable here and are reported only to show that.

Not included, because no public ECG data with such labels was used to check them: stress, emotion, fatigue, blood potassium or glucose, blood pressure. WESAD [schmidt2018] has laboratory stress for 15 people and is the natural next step for stress.

These tables were computed with scikit-learn 1.10, except the rows of `models.csv` from the earlier run. DS2 predictions missing from the cache were recomputed for `final`, so a few leaderboard values differ slightly from `models.csv`.

## Study design

### Classification goals

| Goal | Classes | Main metric |
|---|---|---|
| **Binary** (as in v0) | Normal (AAMI N) vs Abnormal (S + V + F) | F1 of the Abnormal class |
| **AAMI 4-class** (standard in the literature) | N normal / bundle-branch block, S supraventricular ectopic, V ventricular ectopic, F fusion | Macro F1 (mean F1 of the four classes) |

Beat labels follow the AAMI EC57 grouping of the cardiologists' annotations ([labels.py](src/ecg_classification/labels.py)). Q beats (paced or unclassifiable) are left out of both goals, and the four paced MIT-BIH records are excluded, as is standard.

### Data sources

A database was included only if it is **openly available**, has **beat-by-beat expert annotations** (not one label per recording), identifies **which recording each beat comes from** (needed to keep patients apart), and contains enough **abnormal beats**.

| Database | Records | Rate | Role here |
|---|---|---|---|
| [MIT-BIH Atrial Fibrillation](https://physionet.org/content/afdb/1.0.0/) (afdb) | 25 × 10 h (23 with signals) | 250 Hz | Training and CV for atrial fibrillation (rhythm labels only) |
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) (mitdb) | 48 × 30 min, 47 subjects | 360 Hz | Main benchmark: DS1 (train) / DS2 (test) |
| [St Petersburg INCART](https://physionet.org/content/incartdb/1.0.0/) (incartdb) | 75 × 30 min, 32 subjects, 12 leads | 257 Hz | Independent test and extra training data; rich in V beats |
| [MIT-BIH Supraventricular](https://physionet.org/content/svdb/1.0.0/) (svdb) | 78 × 30 min | 128 Hz | Independent test and extra training data; rich in S beats |
| [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) | 21,799 × 10 s, 18,869 patients, 12 leads | 100 Hz used | 12-lead diagnoses; its own patient-wise folds |
| [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/) | 12SL and Uni-G measurements of every PTB-XL recording | | Reference for the intervals |
| [Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/) | 70 overnight recordings (35 learning, 35 test) | 100 Hz | Sleep apnea, a label every minute |
| [MIT-BIH Polysomnographic](https://physionet.org/content/slpdb/1.0.0/) (slpdb) | 18 overnight recordings, 16 people | 250 Hz | Sleep stages every 30 s |

Considered and not used:

| Source | Why not |
|---|---|
| Chapman-Shaoxing, PhysioNet/CinC 2017 and 2020-21 | One label per recording like PTB-XL; PTB-XL was used for that task because it has published patient-wise folds and a benchmark |
| WESAD (stress) | Chest ECG with laboratory stress for 15 people; not added yet |
| Kaggle "ECG Heartbeat Categorization" (derived from MIT-BIH/PTB) | Pre-cut beats without patient identifiers, so an inter-patient split is impossible |
| AHA Database | Not openly available |
| MIT-BIH Normal Sinus Rhythm | Almost no abnormal beats |
| European ST-T, Long-Term AF/ST | Annotated for ST changes or long-term rhythm, not beat classification; possible future work |

### Processing (same for every database and for new recordings)

1. One lead: MLII (MIT-BIH), II (INCART), ECG1 (SVDB).
2. Resample to 360 Hz, then 0.5–40 Hz zero-phase Butterworth band-pass (as in v0).
3. Cut 0.20 s before to 0.40 s after each annotated R peak (216 samples, as in v0).
4. RR intervals from consecutive beats.

In the study, beat positions come from the reference annotations, as in most published comparisons. On a new recording they come from the Pan-Tompkins detector; the `detection` stage measures what that changes.

### Feature sets

| Set | Features | Count |
|---|---|---|
| `v0` | mean, std, min, max, range, RMS of the window + RR before/after (the v0 features) | 8 |
| `rr` | RR before/after, local mean RR (last 10 beats), record median RR, RR before/after divided by the record median | 6 |
| `morphology` | the baseline-corrected waveform averaged over 6-sample blocks | 36 |
| `wavelet` | Daubechies-4 coefficients, approximation level 4 + details levels 3–4 | 73 |
| `template` block | each beat against its recording's median beat: correlations (QRS, beat, P wave), RMS difference, amplitude and QRS width ratios | 8 |
| `rr+amplitude`, `rr+morphology`, `rr+wavelet` | combinations | 12–79 |
| `rr+template`, `rr+amplitude+template`, `rr+wavelet+template` | combinations with the `template` block | 14–87 |
| `all` | rr + amplitude + morphology + wavelet | 121 |
| `waveform+rr` | the full 216-sample beat + `rr` (used by the CNN) | 222 |

### Models

Logistic Regression, Gaussian Naive Bayes, KNN and Decision Tree (the four v0 models), plus Random Forest, Gradient Boosting (histogram-based), SVM with an RBF kernel, a two-layer MLP, linear discriminants with equal class priors (the classifier of de Chazal et al.), and a small 1D CNN (three convolution blocks on the raw beat, RR features joined before the classifier). Defaults are in [models.py](src/ecg_classification/models.py).

Class imbalance is handled the same way for all models: each training beat is weighted inversely to its class frequency. KNN cannot use weights; linear discriminants use equal priors instead. To bound training time, at most 20,000 beats per AAMI class are used for training (this only affects N).

### Evaluation

The key rule is that **no patient appears in both training and test data**, and that **the test set is never used to choose anything**.

| Stage | What it answers | How |
|---|---|---|
| `datasets` | What is in each database? | Beat counts per class |
| `models` | Which model and feature set? | Every model × feature set. **Selection** by 5-fold CV on DS1 grouped by record (with `external`, the mean of CV, INCART and SVDB). **Reporting** on DS2 (patients never seen) |
| `tuning` | Do the best configurations improve with tuning? | Small grid search, grouped CV on DS1, for the top 3 per goal |
| `protocols` | How misleading is a random beat split? | Same models under an intra-patient random 5-fold split vs the inter-patient split |
| `sources` | Which training data generalise best? | The selected model trained on each database or combination and tested on the others |
| `external` | Do the configurations transfer to other hospitals? | Every configuration trained on DS1 and tested on INCART and SVDB |
| `final` | How certain are the differences? | 95% confidence intervals by resampling whole records (1,000 bootstrap draws), and a paired bootstrap comparison against the best model |
| `detection` | Does it still work without annotated beat positions? | Pan-Tompkins detection on every database, and the default classifier on DS2 with detected beats |
| `conditions` | Can bundle-branch block beats be told apart? | 6 classes, 5 models x 4 feature sets, grouped CV on DS1, test on DS2 |
| `rhythm` | Atrial fibrillation and rhythm states | AF detector trained on afdb (record-grouped CV), tested on MIT-BIH; rule-based states on DS2 against the rhythm annotations |
| `diagnosis` | 12-lead conditions | PTB-XL folds 1-8 train, fold 9 chooses gradient boosting or logistic regression per group, fold 10 reports; patients never cross folds |
| `intervals` | Are the measurements right? | PR, QRS, QT, QTc, heart rate and axes against 12SL on fold 10, with Uni-G against 12SL for scale |
| `findings` | Do textbook rules on the measurements match the cardiologists? | Each rule against its PTB-XL statement on fold 10 |
| `age_sex` | Age and sex from the ECG | Folds 1-8 train, fold 10 reports |
| `apnea` | Sleep apnea per minute | Apnea-ECG: grouped CV on the 35 learning recordings, then the 35 test recordings |
| `sleep_stages` | Sleep stages | MIT-BIH Polysomnographic, one person left out at a time |

Metrics: sensitivity (Se), positive predictive value (+P), F1 per class, macro F1, balanced accuracy, specificity, and for the binary goal AUROC and AUPRC. Accuracy is reported but not used, because about 89% of beats are normal.

## Limitations

- Study results use annotated beat positions; the `detection` stage checks the detector separately.
- RR-after, the record median RR and the `template` features use information after the beat: the setting is offline (Holter analysis), not real-time.
- One lead per database, and the leads are not the same: MLII, II and ECG1 differ in morphology.
- SVDB is sampled at 128 Hz; resampling to 360 Hz cannot restore the missing detail.
- INCART has 75 records from 32 subjects, and the record-to-subject mapping is not published, so record-grouped folds inside INCART may share a subject.
- The labels group many rhythms into a few classes. This is a methods comparison, not a diagnostic tool.
- The 12-lead work uses PTB-XL's 100 Hz version, which limits interval precision to about 10 ms, and a single hospital's patients; the wave-boundary thresholds and the 24 ms T-end shift were set against 12SL on training folds, so "agreement with 12SL" is partly by design.
- PTB-XL's statements are not complete (a recording with a slow rate may have no bradycardia statement), so specificity and +P of the findings are lower bounds.
- Apnea-ECG holds mostly clear cases (severe apnea or none), which flatters the per-person result.

- The default classifiers in [classifier.py](src/ecg_classification/classifier.py) are the study's choices; re-running `tuning` can change them, so update `DEFAULTS` from its result.
- This is a research tool, not a medical device.

## References

See [REFERENCES.md](REFERENCES.md) for which method comes from which publication, and [docs/references.bib](docs/references.bib) for the BibTeX entries.
