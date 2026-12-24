# ECG Heartbeat Classification

Which combination of **dataset, features and model** classifies individual ECG heartbeats best when the patient has never been seen during training?

This repository answers that question with one reproducible comparison: 3 public databases, 9 feature sets, 9 models (8 classical + a 1D CNN), 2 classification goals, and evaluation protocols that keep patients separate between training and testing.

- **Results:** [results/REPORT.md](results/REPORT.md) (all tables and figures, generated)
- **Previous version:** [v0/](v0/) (the original notebook and presentation; 8 features, 4 models, MIT-BIH only)

<!-- FINDINGS -->

## Repository layout

```
run.py              entry point: runs every stage, or one stage by name
ecg/
  config.py         every fixed choice (datasets, split, labels, window, seeds)
  data.py           download, filter, resample and cut beats; cached per database
  features.py       feature blocks and the 9 feature sets
  models.py         the 9 classifiers and a shared training helper
  evaluate.py       metrics and record-level bootstrap confidence intervals
  experiments.py    the 6 experiment stages; each writes one table
  report.py         figures and results/REPORT.md from those tables
results/
  tables/           one CSV per stage (the raw numbers)
  figures/          PNG figures
  REPORT.md         generated report
v0/                 the first version, unchanged
```

## How to run

Python 3.10+.

```bash
pip install -r requirements.txt
python run.py                 # everything (~1.5 GB download the first time; a few hours on a laptop CPU)
python run.py models          # or one stage: datasets, models, tuning, protocols, sources, final, report
```

Downloads go to `data/raw/`, extracted beats and predictions to `data/cache/`; both are git-ignored and rebuilt when missing. Stage `models` resumes where it stopped. `python run.py report` only re-draws the figures and the report from `results/tables/`.

## Study design

### Classification goals

| Goal | Classes | Main metric |
|---|---|---|
| **Binary** (as in v0) | Normal (AAMI N) vs Abnormal (S + V + F) | F1 of the Abnormal class |
| **AAMI 4-class** (standard in the literature) | N normal / bundle-branch block, S supraventricular ectopic, V ventricular ectopic, F fusion | Macro F1 (mean F1 of the four classes) |

Beat labels follow the AAMI EC57 grouping of the cardiologists' annotations ([ecg/config.py](ecg/config.py)). Q beats (paced or unclassifiable) are left out of both goals, and the four paced MIT-BIH records are excluded, as is standard.

### Data sources

A database was included only if it is **openly available**, has **beat-by-beat expert annotations** (not one label per recording), identifies **which recording each beat comes from** (needed to keep patients apart), and contains enough **abnormal beats**.

| Database | Records | Rate | Role here |
|---|---|---|---|
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) (mitdb) | 48 × 30 min, 47 subjects | 360 Hz | Main benchmark: DS1 (train) / DS2 (test) |
| [St Petersburg INCART](https://physionet.org/content/incartdb/1.0.0/) (incartdb) | 75 × 30 min, 32 subjects, 12 leads | 257 Hz | Independent test and extra training data; rich in V beats |
| [MIT-BIH Supraventricular](https://physionet.org/content/svdb/1.0.0/) (svdb) | 78 × 30 min | 128 Hz | Independent test and extra training data; rich in S beats |

Considered and not used:

| Source | Why not |
|---|---|
| PTB-XL, Chapman-Shaoxing, PhysioNet/CinC 2017 | One label per 10–60 s recording (rhythm or diagnosis), not per beat: a different task |
| Kaggle "ECG Heartbeat Categorization" (derived from MIT-BIH/PTB) | Pre-cut beats without patient identifiers, so an inter-patient split is impossible |
| AHA Database | Not openly available |
| MIT-BIH Normal Sinus Rhythm | Almost no abnormal beats |
| European ST-T, Long-Term AF/ST | Annotated for ST changes or long-term rhythm, not beat classification; possible future work |

### Processing (same for every database)

1. One lead: MLII (MIT-BIH), II (INCART), ECG1 (SVDB).
2. Resample to 360 Hz, then 0.5–40 Hz zero-phase Butterworth band-pass (as in v0).
3. Cut 0.20 s before to 0.40 s after each annotated R peak (216 samples, as in v0).
4. RR intervals from consecutive beat annotations.

Beat positions come from the reference annotations, as in most published comparisons, so results assume a perfect R-peak detector.

### Feature sets

| Set | Features | Count |
|---|---|---|
| `v0` | mean, std, min, max, range, RMS of the window + RR before/after (the v0 features) | 8 |
| `rr` | RR before/after, local mean RR (last 10 beats), record median RR, RR before/after divided by the record median | 6 |
| `morphology` | the baseline-corrected waveform averaged over 6-sample blocks | 36 |
| `wavelet` | Daubechies-4 coefficients, approximation level 4 + details levels 3–4 | 73 |
| `rr+amplitude`, `rr+morphology`, `rr+wavelet` | combinations | 12–79 |
| `all` | rr + amplitude + morphology + wavelet | 121 |
| `waveform+rr` | the full 216-sample beat + `rr` (used by the CNN) | 222 |

### Models

Logistic Regression, Gaussian Naive Bayes, KNN and Decision Tree (the four v0 models), plus Random Forest, Gradient Boosting (histogram-based), SVM with an RBF kernel, a two-layer MLP, and a small 1D CNN (three convolution blocks on the raw beat, RR features joined before the classifier). Defaults are in [ecg/models.py](ecg/models.py).

Class imbalance is handled the same way for all models: each training beat is weighted inversely to its class frequency. KNN cannot use weights. To bound training time, at most 20,000 beats per AAMI class are used for training (this only affects N).

### Evaluation

The key rule is that **no patient appears in both training and test data**, and that **the test set is never used to choose anything**.

| Stage | What it answers | How |
|---|---|---|
| `datasets` | What is in each database? | Beat counts per class |
| `models` | Which model and feature set? | Every model × feature set. **Selection** by 5-fold CV on DS1 grouped by record. **Reporting** on DS2 (patients never seen) |
| `tuning` | Do the best configurations improve with tuning? | Small grid search, grouped CV on DS1, for the top 3 per goal |
| `protocols` | How misleading is a random beat split? | Same models under an intra-patient random 5-fold split vs the inter-patient split |
| `sources` | Which training data generalise best? | The selected model trained on each database or combination and tested on the others |
| `final` | How certain are the differences? | 95% confidence intervals by resampling whole records (1,000 bootstrap draws), and a paired bootstrap comparison against the best model |

Metrics: sensitivity (Se), positive predictive value (+P), F1 per class, macro F1, balanced accuracy, specificity, and for the binary goal AUROC and AUPRC. Accuracy is reported but not used, because about 89% of beats are normal.

## Limitations

- Beat positions come from the reference annotations, not from an R-peak detector.
- RR-after and the record median RR use information after the beat: the setting is offline (Holter analysis), not real-time.
- One lead per database, and the leads are not the same: MLII, II and ECG1 differ in morphology.
- SVDB is sampled at 128 Hz; resampling to 360 Hz cannot restore the missing detail.
- INCART has 75 records from 32 subjects, and the record-to-subject mapping is not published, so record-grouped folds inside INCART may share a subject.
- The labels group many rhythms into a few classes. This is a methods comparison, not a diagnostic tool.

## References

1. Moody, G. B. & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45–50. https://doi.org/10.1109/51.932724
2. Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215
3. de Chazal, P., O'Dwyer, M. & Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196–1206. https://doi.org/10.1109/TBME.2004.827359
4. ANSI/AAMI EC57:2012. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.
5. Luz, E. J. da S. et al. (2016). ECG-based heartbeat classification for arrhythmia detection: A survey. *Computer Methods and Programs in Biomedicine*, 127, 144–164. https://doi.org/10.1016/j.cmpb.2015.12.008
6. Mondéjar-Guerra, V. et al. (2019). Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers. *Biomedical Signal Processing and Control*, 47, 41–48. https://doi.org/10.1016/j.bspc.2018.08.007
7. Greenwald, S. D. (1990). Improved detection and classification of arrhythmias in noise-corrupted electrocardiograms using contextual information. PhD thesis, MIT (the MIT-BIH Supraventricular Arrhythmia Database).
8. Tihonenko, V. et al. (2008). St Petersburg INCART 12-lead Arrhythmia Database. PhysioNet. https://doi.org/10.13026/C2V88N
