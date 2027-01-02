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
| Website | `site` | `docs/index.html` |
| All figures and tables | `report` | `results/REPORT.md`, `results/figures/` |

## Software

NumPy, SciPy [virtanen2020], scikit-learn [pedregosa2011], PyWavelets [lee2019],
WFDB for Python, joblib, and PyTorch for the CNN. pandas, matplotlib and tabulate
are used only by the study and its report.
