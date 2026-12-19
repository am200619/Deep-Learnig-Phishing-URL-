"""Preprocessing fitted on Train only, then applied unchanged to Val, Test and the shift slice."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler


def signed_log1p(x):
    # Flow statistics span 0..1e8 with very heavy tails. The transform is stateless,
    # so applying it before the train-fitted scaler cannot leak anything.
    return np.sign(x) * np.log1p(np.abs(x))


class Preprocessor:
    def __init__(self, clip=10.0):
        self.clip = clip

    def fit(self, X_train, cols):
        X = X_train.astype("float64")
        nun = X.nunique(dropna=True)
        self.dropped_constant = nun[nun <= 1].index.tolist()  # decided on Train only
        self.cols, self.dropped_duplicate, seen = [], {}, {}
        for c in cols:
            if c in self.dropped_constant:
                continue
            key = int(pd.util.hash_pandas_object(X[c], index=False).sum())
            if key in seen and X[c].equals(X[seen[key]]):  # exact copy of an earlier column
                self.dropped_duplicate[c] = seen[key]
            else:
                seen[key] = c
                self.cols.append(c)
        A = signed_log1p(X[self.cols].to_numpy())
        self.imputer = SimpleImputer(strategy="median").fit(A)
        self.scaler = RobustScaler().fit(self.imputer.transform(A))
        return self

    def transform(self, X):
        A = signed_log1p(X[self.cols].to_numpy(dtype="float64"))
        A = self.scaler.transform(self.imputer.transform(A))
        return np.clip(A, -self.clip, self.clip).astype("float32")
