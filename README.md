# ECG Heartbeat Classification

A small machine-learning project. It compares four basic models for classifying labelled ECG beats as **Normal** or **Abnormal**.

## Files

- `ECG_Heartbeat_Classification.ipynb` - data preparation, beat extraction, 8 features, model training and comparison.
- `Presentation.pptx` - editable 9-slide presentation.
- `Presentation.pdf` - final presentation as a PDF.
- `Presentation_Preview.png` - overview of the slides.
- `requirements.txt` - Python packages.

## Run the notebook

Open the notebook in Google Colab or Jupyter and run it from top to bottom. It downloads the selected ECG recordings from PhysioNet, so internet access is needed.

For a local environment:

```bash
pip install -r requirements.txt
```

## Project in brief

1. Load 44 recordings from the MIT-BIH Arrhythmia Database (23 for training, 21 for testing).
2. Filter the ECG signal with a 0.5-40 Hz bandpass filter.
3. Use the database annotations to extract a short window around each beat.
4. Calculate 8 features: mean, standard deviation, minimum, maximum, range, RMS, RR-before and RR-after.
5. Compare Logistic Regression, K-Nearest Neighbors, Decision Tree and Naive Bayes.
6. Evaluate with accuracy, balanced accuracy, precision, recall and F1-score. Abnormal-class F1 is the main comparison metric.

The notebook includes short, typeset equations for the features, four models, scaling and evaluation metrics. Re-run the notebook before submission and use the same final results in the presentation.

## Sources

- Moody, G. & Mark, R. (2005). [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). PhysioNet. https://doi.org/10.13026/C2F305
- Moody, G. B. & Mark, R. G. (2001). [The impact of the MIT-BIH Arrhythmia Database](https://doi.org/10.1109/51.932724). *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45-50.
- Elgendi, M. et al. (2014). [Revisiting QRS Detection Methodologies](https://doi.org/10.1371/journal.pone.0084018). *PLOS ONE*, 9(1), e84018. ECG figure attribution is included in the notebook and presentation. The article is open access under a Creative Commons Attribution License.
- [WFDB-Python documentation](https://wfdb.readthedocs.io/)
- [SciPy signal processing documentation](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [Scikit-learn documentation](https://scikit-learn.org/stable/user_guide.html)