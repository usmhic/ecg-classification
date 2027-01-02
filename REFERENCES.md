# Methods and their sources

Each step of the method, in the order of the paper's Methods section, with the
module that implements it and the publication it comes from. Keys in square
brackets are the BibTeX entries in [docs/references.bib](docs/references.bib);
the same keys appear in the docstrings of the code.

## Methods

| Paper section | Step | Code | Source |
|---|---|---|---|
| Data | MIT-BIH Arrhythmia Database (48 half-hour two-lead recordings, 360 Hz) | `datasets.py` | [moody2001], [goldberger2000] |
| Data | St Petersburg INCART 12-lead Arrhythmia Database | `datasets.py` | [incartdb], [goldberger2000] |
| Data | MIT-BIH Supraventricular Arrhythmia Database | `datasets.py` | [greenwald1990], [goldberger2000] |
| Data | MIT-BIH Atrial Fibrillation Database (25 ten-hour recordings with rhythm labels) | `datasets.RHYTHM_DATASETS` | [moody1983], [goldberger2000] |
| Data | Inter-patient split DS1 / DS2 (record 202 moved to DS1, see below) | `datasets.DS1`, `datasets.DS2` | [dechazal2004] |
| Data | Paced records excluded; beat symbols grouped into AAMI classes N, S, V, F, Q | `labels.py` | [aami-ec57], [dechazal2004] |
| Preprocessing | Polyphase resampling to 360 Hz | `preprocessing.resample` | [virtanen2020] |
| Preprocessing | 0.5-40 Hz zero-phase Butterworth band-pass | `preprocessing.bandpass` | [butterworth1930], [virtanen2020] |
| Beat detection | R-peak detection: band-pass, derivative, squaring, moving-window integration, adaptive thresholds, search-back, T-wave rejection | `detection.detect_r_peaks` | [pan1985] |
| Beat detection | Scoring detections with a 150 ms matching window (Se, +P) | `detection.match_beats`, `detection.detection_scores` | [aami-ec57] |
| Beat segmentation | 0.20 s before to 0.40 s after each R peak (216 samples) | `beats.segment` | as in v0 |
| Features | RR before / after, local RR (last 10 beats), record average RR | `features.rr` | [dechazal2004] |
| Features | RR divided by the record's average RR | `features.rr` | [mondejar2019] |
| Features | Down-sampled beat waveform (morphology) | `features.morphology` | [dechazal2004] |
| Features | Daubechies-4 discrete wavelet coefficients, approximation level 4 and details 3-4 | `features.wavelet` | [daubechies1988], [mallat1989], [lee2019], used for beats in [mondejar2019] |
| Features | Each beat against its recording's median beat: correlations (QRS, whole beat, P wave), relative RMS difference and amplitude, QRS width | `features.template` | idea of normalising by the patient's own beats from [saenz2020] (they use the last 32 beats); median of the recording is this work |
| Features | Amplitude statistics (mean, std, min, max, range, RMS) | `features.amplitude` | v0 baseline |
| Classifiers | Logistic Regression, Gaussian Naive Bayes, k-nearest neighbours, CART decision tree | `models.make_model` | [hastie2009], [pedregosa2011] |
| Classifiers | Random Forest | `models.make_model` | [breiman2001] |
| Classifiers | Gradient Boosting (histogram-based) | `models.make_model` | [friedman2001], [ke2017] |
| Classifiers | SVM with RBF kernel | `models.make_model` | [cortes1995] |
| Classifiers | Multilayer perceptron, trained with Adam | `models.make_model` | [hastie2009], [kingma2015] |
| Classifiers | 1D CNN on the raw beat (batch normalisation, Adam) | `cnn.CNNClassifier` | [kiranyaz2016], [ioffe2015], [kingma2015] |
| Classifiers | Class-balanced sample weights, at most 20,000 training beats per class | `models.fit`, `classifier.capped` | this work |
| More conditions | Six beat classes: normal, left and right bundle-branch block, S, V, F | `labels.TASKS["bbb"]`, `study.experiments.run_conditions` | [huang2014] |
| Rhythm | Atrial fibrillation from RR irregularity: normalised RMSSD, turning point ratio, Shannon entropy, on 128-beat windows | `af.py` | [dash2009]; combined by logistic regression (this work) |
| Rhythm | Atrial fibrillation from the absence of regular P waves: consistency of the segment before each R peak | `af.p_consistency` | approach of [ladavich2015]; the consistency measure is this work |
| Rhythm | Rhythm states from beat labels: bigeminy, trigeminy, ventricular and supraventricular runs, slow and fast heart rate, named as in the MIT-BIH rhythm annotations | `rhythm.beat_states` | [moody2001]; rules are this work |
| Classifiers | Linear discriminants with equal class priors | `models.BalancedLDA` | [dechazal2004] |
| 12-lead data | PTB-XL: 21,799 ten-second 12-lead ECGs of 18,869 patients, cardiologist SCP-ECG statements, patient-wise folds (1-8 train, 9 choose, 10 test) | `diagnosis.py` | [wagner2020], [goldberger2000] |
| 12-lead data | PTB-XL+: 12SL and Uni-G measurements of every PTB-XL recording, used as reference and for scale | `study.ptbxl.run_intervals` | [strodthoff2023] |
| 12-lead diagnosis | Median beat per lead from beats aligned on R peaks found on the 12-lead magnitude | `twelve_lead.median_beat` | [pan1985] for the peaks; median beat is standard practice |
| 12-lead diagnosis | QRS onset and offset from the spatial velocity, T end by the tangent method, P wave before the QRS; thresholds set on training folds against 12SL | `twelve_lead.boundaries` | this work, checked against [strodthoff2023] |
| 12-lead diagnosis | Heart-rate corrected QT: Bazett and Fridericia | `twelve_lead.measure` | [bazett1920], [fridericia1920] |
| 12-lead diagnosis | Findings from measurements: QTc 460 ms or more, QRS 120 ms or more | `twelve_lead.FLAGS` | [rautaharju2009], [surawicz2009] |
| 12-lead diagnosis | Findings from measurements: PR over 200 ms, axis below -30 or above 90 degrees, low limb-lead voltage, rate under 60 or over 100 | `twelve_lead.FLAGS` | usual textbook cut-offs (no single source) |
| 12-lead diagnosis | Four label groups (5 superclasses, 23 subclasses, 19 form and 12 rhythm statements), one-vs-rest models, macro AUROC on fold 10 | `diagnosis.labels`, `diagnosis.Diagnoser` | [strodthoff2021] |
| 12-lead diagnosis | Gradient-boosted trees or logistic regression per condition, chosen on fold 9 | `diagnosis.make_model` | [friedman2001], [ke2017], [hastie2009] |
| 12-lead estimates | Age and sex estimated from the ECG | `diagnosis.AgeSex` | idea of [attia2019] (a deep network); features and trees are this work |
| Sleep apnea | Apnea-ECG Database: 70 overnight single-lead ECGs (35 learning, 35 test), apnea label for every minute | `study.sleep` | [penzel2000], [goldberger2000] |
| Sleep apnea | Minute features from RR intervals and ECG-derived respiration (R-peak amplitude); neighbouring minutes and 7-minute smoothing chosen by grouped CV | `sleep.py` | [dechazal2003]; band shares, trees and smoothing are this work |
| Sleep stages | MIT-BIH Polysomnographic Database: 18 overnight recordings of 16 people, EEG-scored stage every 30 s | `study.sleep.run_sleep_stages` | [ichimaru1999], [goldberger2000] |
| Sleep stages | Awake, non-REM or REM from the same heart-rate and respiration features, one person left out at a time | `sleep.SleepStager` | this work (weak, reported as such) |
| Not included | Stress, emotion and similar states: not checked on public ECG data here; WESAD is a public laboratory stress set that could be used next | none | [schmidt2018] |
| Recording summary | Heart rate variability from normal-to-normal intervals: SDNN, RMSSD, pNN50 | `rhythm.hrv` | [taskforce1996] |
| Recording summary | Runs of consecutive ectopic beats (single, pairs, 3 or more) | `rhythm.ectopic_runs` | this work |
| Evaluation | Se, +P and F1 per class; macro F1 | `evaluation.metrics` | [aami-ec57], [dechazal2004] |
| Evaluation | Inter-patient vs intra-patient protocols | `study.experiments.run_protocols` | [luz2016], [dechazal2004] |
| Evaluation | 95% confidence intervals by resampling whole records | `evaluation.bootstrap` | [field2007] |

Record 202 is moved from DS2 to DS1 because records 201 and 202 come from the
same subject (stated on the database's PhysioNet page,
https://physionet.org/content/mitdb/1.0.0/); this keeps the two sets subject-disjoint. This
differs from the original split of [dechazal2004], where 202 is in DS2.

## Results

Every table of the paper is one CSV written by one stage of the study; the report
turns them into figures.

| Paper section | Stage (`ecg-classify study <stage>`) | Table in `results/tables/` |
|---|---|---|
| Data | `datasets` | `datasets.csv` |
| Models and feature sets | `models` | `models.csv` |
| External validation | `external` | `external.csv` |
| Tuning | `tuning` | `tuning.csv` |
| Evaluation protocol | `protocols` | `protocols.csv` |
| Training data sources | `sources` | `sources.csv` |
| Final comparison with confidence intervals | `final` | `leaderboard.csv`, `final_model.csv` |
| Beat detection and the full pipeline | `detection` | `detection.csv`, `pipeline.csv` |
| Bundle-branch block beats | `conditions` | `conditions.csv` |
| Atrial fibrillation and rhythm states | `rhythm` | `af.csv`, `states.csv` |
| 12-lead diagnoses | `diagnosis` | `diagnosis_models.csv`, `diagnosis.csv` |
| 12-lead intervals against 12SL | `intervals` | `intervals.csv` |
| Textbook findings against cardiologists' labels | `findings` | `findings.csv` |
| Age and sex from the ECG | `age_sex` | `age_sex.csv` |
| Sleep apnea | `apnea` | `apnea.csv` |
| Sleep stages | `sleep_stages` | `sleep_stages.csv` |
| Website | `site` | `docs/index.html` |
| All figures and tables | `report` | `results/REPORT.md`, `results/figures/` |

## Software

NumPy, SciPy [virtanen2020], scikit-learn [pedregosa2011], PyWavelets [lee2019],
WFDB for Python, joblib, and PyTorch for the CNN. pandas, matplotlib and tabulate
are used only by the study and its report.
