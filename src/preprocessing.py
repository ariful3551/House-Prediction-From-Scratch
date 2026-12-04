"""Reusable preprocessing tools written with NumPy only.

The classes follow the same fit / transform idea as scikit-learn, so they are
easy to compare with scikit-learn later: fit() learns numbers from the TRAIN
set only, transform() applies those numbers to any set.
"""
import numpy as np


def train_val_test_split(n_rows, train_frac=0.70, val_frac=0.15, seed=42):
    """Return shuffled row indices for the train, validation and test sets."""
    if train_frac + val_frac >= 1:
        raise ValueError("train_frac + val_frac must be less than 1")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_rows)

    n_train = int(n_rows * train_frac)
    n_val = int(n_rows * val_frac)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    return train_idx, val_idx, test_idx


class MedianImputer:
    """Fill NaN values with the per-column median of the data it was fitted on."""

    def fit(self, X):
        self.medians_ = np.nanmedian(X, axis=0)
        return self

    def transform(self, X):
        return np.where(np.isnan(X), self.medians_, X)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class StandardScaler:
    """Standardize chosen columns: (x - mean) / std, using fitted mean and std."""

    def __init__(self, columns):
        self.columns = list(columns)

    def fit(self, X):
        part = X[:, self.columns]
        self.mean_ = part.mean(axis=0)
        self.std_ = part.std(axis=0)
        self.std_[self.std_ == 0] = 1.0  # avoid dividing by zero
        return self

    def transform(self, X):
        X = X.copy()
        X[:, self.columns] = (X[:, self.columns] - self.mean_) / self.std_
        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)