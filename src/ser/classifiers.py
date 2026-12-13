"""Small classifiers not available in scikit-learn as-is."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.mixture import GaussianMixture


class GMMClassifier(BaseEstimator, ClassifierMixin):
    """One Gaussian mixture per class; predicts the class with the highest log-likelihood.

    This is the classic generative SER setup (one GMM per emotion). Equal class
    priors are used so that class imbalance does not decide the prediction.
    """

    def __init__(self, n_components: int = 2, covariance_type: str = "diag", random_state: int = 0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = []
        for c in self.classes_:
            Xc = X[y == c]
            k = min(self.n_components, max(1, len(Xc) // 10))
            gm = GaussianMixture(n_components=k, covariance_type=self.covariance_type,
                                 reg_covar=1e-3, random_state=self.random_state)
            self.models_.append(gm.fit(Xc))
        return self

    def _loglik(self, X):
        return np.column_stack([m.score_samples(X) for m in self.models_])

    def predict_proba(self, X):
        ll = self._loglik(X)
        ll -= ll.max(axis=1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self._loglik(X), axis=1)]
