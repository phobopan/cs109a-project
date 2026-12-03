"""Baseline-beating models for the beach-litter forecasting task.

Everything is wrapped in an sklearn ``Pipeline`` so imputation, scaling and
one-hot encoding are fitted on training folds only. That is not tidiness: it
is the leakage guard. Fitting a scaler on the whole panel would let the test
period influence the training representation.

The model predicts ``log1p(total)``; predictions are returned to the count
scale with ``expm1`` so they can be compared against the baselines, which live
in counts. Back-transforming a conditional median stays a median, which is the
quantity MAE rewards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_pipeline(model=None) -> Pipeline:
    """Impute -> scale / one-hot -> linear model, all fitted per training fold."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("prepare", ColumnTransformer([
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ])),
        ("model", LinearRegression() if model is None else model),
    ])


def fit_predict_counts(pipeline: Pipeline, X_train, y_train_log,
                       X_test) -> np.ndarray:
    """Fit on log-scale targets, return predictions on the count scale."""
    pipeline.fit(X_train, y_train_log)
    return np.expm1(pipeline.predict(X_test))


def coefficient_table(pipeline: Pipeline) -> pd.DataFrame:
    """Fitted coefficients with readable names, largest effect first.

    Numeric features are standardized, so their coefficients are comparable to
    one another; they are on the log1p scale, so a coefficient of 0.1 means
    about a 10% change in the count per standard deviation.
    """
    prepare = pipeline.named_steps["prepare"]
    names = list(NUMERIC_FEATURES)
    encoder = prepare.named_transformers_["categorical"].named_steps["onehot"]
    names += list(encoder.get_feature_names_out(CATEGORICAL_FEATURES))

    coefficients = pipeline.named_steps["model"].coef_
    table = pd.DataFrame({"feature": names, "coefficient": coefficients})
    table["magnitude"] = table["coefficient"].abs()
    return table.sort_values("magnitude", ascending=False).drop(columns="magnitude")
