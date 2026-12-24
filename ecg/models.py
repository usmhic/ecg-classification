"""The classifiers compared in the study, plus one helper to train any of them.

Class imbalance is handled the same way for every model: each training beat is
weighted inversely to its class frequency ("balanced" weights). KNN is the only
model that cannot use weights and is trained without them.
"""
import inspect

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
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
from torch import nn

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
        # Deep learning on the raw beat
        "1D CNN": lambda p: CNNClassifier(**p),
    }
    return builders[name](params)


MODELS = ["Logistic Regression", "Naive Bayes", "KNN", "Decision Tree",
          "Random Forest", "Gradient Boosting", "SVM (RBF)", "MLP"]
CNN = "1D CNN"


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


# --- 1D convolutional network ------------------------------------------------

class _BeatNet(nn.Module):
    """Three convolution blocks on the waveform; RR features join before the classifier."""

    def __init__(self, n_side, n_classes):
        super().__init__()
        block = lambda i, o, k: [nn.Conv1d(i, o, k, padding=k // 2),  # noqa: E731
                                 nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
        self.conv = nn.Sequential(*block(1, 16, 7), *block(16, 32, 5), *block(32, 64, 5),
                                  nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64 * 8 + n_side, 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, wave, side):
        return self.head(torch.cat([self.conv(wave.unsqueeze(1)), side], dim=1))


class CNNClassifier(ClassifierMixin, BaseEstimator):
    """A small 1D CNN with a scikit-learn interface.

    X holds the waveform in its first `n_wave` columns and the RR features after it.
    """

    def __init__(self, n_wave=216, epochs=20, batch_size=256, lr=1e-3, seed=SEED):
        self.n_wave, self.epochs, self.batch_size = n_wave, epochs, batch_size
        self.lr, self.seed = lr, seed

    def _tensors(self, X):
        X = torch.as_tensor((X - self.mean_) / self.std_, dtype=torch.float32)
        return X[:, :self.n_wave], X[:, self.n_wave:]

    def fit(self, X, y, sample_weight=None):
        torch.manual_seed(self.seed)
        self.classes_, y = np.unique(y, return_inverse=True)
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-6
        wave, side = self._tensors(X)
        y = torch.as_tensor(y)
        w = torch.as_tensor(np.ones(len(y)) if sample_weight is None else sample_weight,
                            dtype=torch.float32)

        self.net_ = _BeatNet(side.shape[1], len(self.classes_))
        optimiser = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        self.net_.train()
        for _ in range(self.epochs):
            for batch in torch.randperm(len(y)).split(self.batch_size):
                optimiser.zero_grad()
                loss = loss_fn(self.net_(wave[batch], side[batch]), y[batch])
                (loss * w[batch]).sum().div(w[batch].sum()).backward()
                optimiser.step()
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.net_.eval()
        wave, side = self._tensors(X)
        out = [self.net_(wv, sd).softmax(1) for wv, sd in
               zip(wave.split(4096), side.split(4096))]
        return torch.cat(out).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
