"""The classifiers compared in the study, plus one helper to train any of them.

Paper section: Methods, Classifiers.

All classical models are the scikit-learn implementations [pedregosa2011]:
- Logistic Regression, Gaussian Naive Bayes, k-nearest neighbours and a CART
  decision tree: textbook methods, described in Hastie et al. [hastie2009]
- Random Forest [breiman2001]
- Gradient Boosting [friedman2001], in its histogram-based form [ke2017]
- SVM with an RBF kernel [cortes1995]
- a two-layer MLP trained with Adam [kingma2015]
- a small 1D CNN on the raw beat (cnn.py), in the spirit of Kiranyaz et al.
  [kiranyaz2016]
- linear discriminants with equal class priors, the classifier of de Chazal et
  al. [dechazal2004] (shrinkage of the covariance estimate added for stability)

Class imbalance is handled the same way for every model: each training beat is
weighted inversely to its class frequency ("balanced" weights). KNN is the only
model that cannot use weights and is trained without them.
"""
import inspect

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .config import SEED


def make_model(name, **params):
    """A fresh, untrained model. `params` override the defaults below."""
    scaled = lambda est: make_pipeline(StandardScaler(), est)  # noqa: E731
    builders = {
        # The four v0 models
        "Logistic Regression": lambda p: scaled(LogisticRegression(max_iter=3000, **p)),
        "Naive Bayes": lambda p: GaussianNB(**p),
        "KNN": lambda p: scaled(KNeighborsClassifier(**{"n_neighbors": 5, "n_jobs": -1, **p})),
        "Decision Tree": lambda p: DecisionTreeClassifier(
            **{"max_depth": 8, "min_samples_leaf": 20, "random_state": SEED, **p}),
        # Stronger classical learners
        "Random Forest": lambda p: RandomForestClassifier(
            **{"n_estimators": 300, "min_samples_leaf": 5, "n_jobs": -1, "random_state": SEED, **p}),
        "Gradient Boosting": lambda p: HistGradientBoostingClassifier(
            **{"max_iter": 300, "learning_rate": 0.05, "early_stopping": False,
               "random_state": SEED, **p}),
        "SVM (RBF)": lambda p: scaled(SVC(**{"C": 1.0, "gamma": "scale", **p})),
        "MLP": lambda p: scaled(MLPClassifier(
            **{"hidden_layer_sizes": (128, 64), "early_stopping": True, "max_iter": 300,
               "random_state": SEED, **p})),
        "LDA": lambda p: scaled(BalancedLDA(**p)),
        # Deep learning on the raw beat
        "1D CNN": lambda p: _cnn()(**p),
    }
    return builders[name](params)


MODELS = ["Logistic Regression", "Naive Bayes", "KNN", "Decision Tree",
          "Random Forest", "Gradient Boosting", "SVM (RBF)", "MLP", "LDA"]
CNN = "1D CNN"


class BalancedLDA(ClassifierMixin, BaseEstimator):
    """Linear discriminant analysis with equal class priors [dechazal2004].

    Equal priors play the role that balanced sample weights play for the other
    models, which LinearDiscriminantAnalysis does not accept.
    """

    def __init__(self, shrinkage="auto"):
        self.shrinkage = shrinkage

    def fit(self, X, y):
        classes = np.unique(y)
        self.lda_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=self.shrinkage,
                                               priors=np.full(len(classes), 1 / len(classes)))
        self.lda_.fit(X, y)
        self.classes_ = self.lda_.classes_
        return self

    def predict(self, X):
        return self.lda_.predict(X)

    def predict_proba(self, X):
        return self.lda_.predict_proba(X)


def fit(model, X, y):
    """Train with balanced class weights whenever the model supports them."""
    weights = compute_sample_weight("balanced", y)
    final = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if "sample_weight" not in inspect.signature(final.fit).parameters:
        return model.fit(X, y)
    key = f"{model.steps[-1][0]}__sample_weight" if isinstance(model, Pipeline) else "sample_weight"
    return model.fit(X, y, **{key: weights})


def scores(model, X, positive):
    """Continuous score for the `positive` class (binary problems only), for ROC/PR curves.

    Classes are sorted alphabetically by scikit-learn, so the positive class is
    looked up by name rather than assumed to be the second column.
    """
    classes = list(model.classes_)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, classes.index(positive)]
    decision = model.decision_function(X)   # > 0 means classes_[1]
    return decision if classes[1] == positive else -decision


def _cnn():
    """The CNN needs PyTorch, which is optional: import it only when asked for."""
    from .cnn import CNNClassifier
    return CNNClassifier
