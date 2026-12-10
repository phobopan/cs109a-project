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
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# The candidates compared in Milestone 4, with the grid each is tuned over.
# Linear regression has nothing to tune and is the Milestone 3 model.
MODELS = {
    "linear regression": (LinearRegression, {}),
    "ridge": (Ridge, {"alpha": [0.1, 1.0, 10.0, 100.0]}),
    "lasso": (Lasso, {"alpha": [0.001, 0.01, 0.1], "max_iter": [5000]}),
    "random forest": (RandomForestRegressor, {
        "n_estimators": [300], "max_depth": [8, 16, None],
        "min_samples_leaf": [1, 5, 20], "random_state": [0], "n_jobs": [-1]}),
    "gradient boosting": (HistGradientBoostingRegressor, {
        "max_depth": [3, 6, None], "learning_rate": [0.05, 0.1],
        "max_iter": [300], "random_state": [0]}),
}


def make_pipeline(model=None, numeric=None, categorical=None) -> Pipeline:
    """Impute -> scale / one-hot -> model, all fitted per training fold.

    ``numeric`` and ``categorical`` default to the Milestone 3 feature set, so
    existing calls are unchanged; pass them to try a different set.
    """
    numeric_features = NUMERIC_FEATURES if numeric is None else list(numeric)
    categorical_features = CATEGORICAL_FEATURES if categorical is None else list(categorical)
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("prepare", ColumnTransformer([
            ("numeric", numeric_steps, numeric_features),
            ("categorical", categorical_steps, categorical_features),
        ])),
        ("model", LinearRegression() if model is None else model),
    ])


def fit_predict_counts(pipeline: Pipeline, X_train, y_train_log,
                       X_test) -> np.ndarray:
    """Fit on log-scale targets, return predictions on the count scale."""
    pipeline.fit(X_train, y_train_log)
    return np.expm1(pipeline.predict(X_test))


def tune_on_validation(factory, grid, X, y_log, truth, train, validate,
                       numeric=None, categorical=None) -> pd.DataFrame:
    """Fit one model per parameter setting on train, score each on validation.

    Selection happens here and only here. The test split is never passed to
    this function, which is what keeps the final number an estimate of
    performance rather than the maximum of a search.
    """
    rows = []
    for setting in ParameterGrid(grid):
        pipeline = make_pipeline(factory(**setting), numeric, categorical)
        pipeline.fit(X[train], y_log[train])
        predicted = np.expm1(pipeline.predict(X[validate]))
        error = np.abs(truth[validate] - predicted)
        # Keep the setting as its own object: putting integers through a
        # DataFrame column turns them into floats, and estimators reject a
        # float where they expect an int.
        rows.append({**setting, "val_MAE": float(error.mean()), "params": setting})
    return pd.DataFrame(rows).sort_values("val_MAE").reset_index(drop=True)


def mae_ci(truth, predicted, reference, n_boot: int = 2000, seed: int = 0
           ) -> dict[str, float]:
    """Paired bootstrap interval for MAE(predicted) - MAE(reference)."""
    paired = (np.abs(truth - predicted) - np.abs(truth - reference)).to_numpy()
    rng = np.random.default_rng(seed)
    draws = paired[rng.integers(0, len(paired), (n_boot, len(paired)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"difference": float(paired.mean()), "ci_low": float(low),
            "ci_high": float(high),
            "verdict": "better" if high < 0 else "worse" if low > 0 else "tie"}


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
