"""A small 1D convolutional network for single beats, with a scikit-learn interface.

Paper section: Methods, Classifiers.

Three convolution blocks (convolution, batch normalisation [ioffe2015], ReLU,
max-pooling) read the raw 216-sample beat, as in the 1D CNNs of Kiranyaz et al.
[kiranyaz2016]; the RR features join the learned features before the final
layers. Trained with Adam [kingma2015] and a class-weighted cross-entropy loss.

Needs PyTorch: pip install "ecg-classification[cnn]".
"""
import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn

from .config import SEED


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
