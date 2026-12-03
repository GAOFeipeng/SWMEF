"""Linear classifier for 68-dimensional SWMEF feature vectors."""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class Classifier:
    scaler: StandardScaler
    svc: SVC

    def decision_function(self, features):
        """Return one signed score per segment. Larger scores favor stego."""
        return self.svc.decision_function(self.scaler.transform(features))

    def predict(self, features):
        """Return 1 for a positive score and 0 otherwise."""
        return (self.decision_function(features) > 0).astype(int)


def fit_classifier(cover_features, stego_features):
    """Fit on cover and stego feature matrices from the fitting set F."""
    cover = np.asarray(cover_features, dtype=np.float64)
    stego = np.asarray(stego_features, dtype=np.float64)
    for matrix in (cover, stego):
        if matrix.ndim != 2 or matrix.shape[1] != 68 or len(matrix) == 0:
            raise ValueError("Each fitting matrix must have shape (n, 68) with n > 0.")

    features = np.concatenate((cover, stego))
    labels = np.repeat([0, 1], [len(cover), len(stego)])
    scaler = StandardScaler().fit(features)
    svc = SVC(kernel="linear", C=1.0, tol=0.001, shrinking=True, cache_size=256)
    svc.fit(scaler.transform(features), labels)
    return Classifier(scaler, svc)
