"""Splits, baselines and metrics for the beach-litter forecasting task.

The task is to predict the total litter count of a beach's *next* survey from
information available before it. Everything here respects that: no predictor
uses the row it is predicting, and anything fitted is fitted on training rows
only.

Typical use::

    from src.data import load_panel, add_lags
    from src.evaluate import add_baselines, per_beach_split, baseline_table

    panel = add_baselines(add_lags(load_panel(min_surveys=8)))
    train, test = per_beach_split(panel)
    print(baseline_table(panel, train, test))
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "total"
BEACH = "Beach ID"

# Rolling windows offered as baselines. 1 is the previous survey's value.
BASELINE_WINDOWS = (1, 3, 5, 8, 12)


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values([BEACH, "date"])


def add_baselines(df: pd.DataFrame,
                  windows: tuple[int, ...] = BASELINE_WINDOWS) -> pd.DataFrame:
    """Add one prediction column per baseline, all shifted to exclude self.

    ``median_w{k}``  rolling median of the beach's previous k surveys
    ``median_all``   expanding median of every earlier survey of that beach

    The global-median baseline is not added here: it depends on the training
    split, so :func:`baseline_table` fits it per split instead.
    """
    df = _ordered(df).copy()
    by_beach = df.groupby(BEACH)[TARGET]

    for window in windows:
        df[f"median_w{window}"] = (
            by_beach.apply(lambda s, w=window:
                           s.shift(1).rolling(w, min_periods=1).median())
            .reset_index(level=0, drop=True)
        )
    df["median_all"] = (
        by_beach.apply(lambda s: s.shift(1).expanding().median())
        .reset_index(level=0, drop=True)
    )
    return df


def per_beach_split(df: pd.DataFrame, holdout_frac: float = 0.25
                    ) -> tuple[pd.Series, pd.Series]:
    """Hold out the most recent ``holdout_frac`` of *each beach's* surveys.

    Every beach contributes history to training and surveys to testing, so the
    test set measures what the project question asks -- forecasting a beach we
    already monitor -- rather than generalizing to unseen beaches.

    The trade-off to state when reporting: test rows come from different dates
    across beaches, so in principle a later survey on one beach could inform an
    earlier one on another. :func:`date_split` is the stricter alternative.
    """
    df = _ordered(df)
    rank = df.groupby(BEACH).cumcount()
    size = df.groupby(BEACH)[TARGET].transform("size")
    is_test = rank >= np.ceil(size * (1.0 - holdout_frac))
    return ~is_test, is_test


def per_beach_split_three(df: pd.DataFrame, val_frac: float = 0.2,
                          test_frac: float = 0.2
                          ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Split each beach's surveys in time into train, validation and test.

    Milestone 3 used a two-way split and reported on the holdout once, which is
    honest only while nothing is selected against it. Comparing model families
    and tuning hyperparameters means selecting, so the holdout stops being an
    unbiased estimate the moment it picks a winner. Here validation carries the
    tuning and model choice, and test is scored once at the very end.

    Each beach contributes its earliest surveys to training, the next block to
    validation and its most recent to test, so every split is forward in time
    within a beach and no beach is missing from any of the three.
    """
    df = _ordered(df)
    rank = df.groupby(BEACH).cumcount()
    size = df.groupby(BEACH)[TARGET].transform("size")
    position = rank / size

    train = position < (1.0 - val_frac - test_frac)
    test = position >= (1.0 - test_frac)
    return train, ~train & ~test, test


def date_split(df: pd.DataFrame, train_end: int = 2018, val_end: int = 2020
               ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Global cut by calendar year: the stricter, cold-start-prone split.

    Both known code-change boundaries (2010, 2015) stay inside training.
    """
    df = _ordered(df)
    year = df["date"].dt.year
    return year <= train_end, year.between(train_end + 1, val_end), year > val_end


def metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE and R2. MAE is primary: see the note in :func:`baseline_table`."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_true - y_pred
    ss_res = float((error ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
        "R2": float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot,
        "n": int(len(y_true)),
    }


def baseline_table(df: pd.DataFrame, train: pd.Series, test: pd.Series,
                   windows: tuple[int, ...] = BASELINE_WINDOWS) -> pd.DataFrame:
    """Score every baseline on one common set of rows.

    Baselines need different amounts of history, so scoring each on whatever
    rows it happens to support would compare them on different data. Every
    baseline is therefore evaluated on the rows where *all* of them are
    defined.

    MAE is the headline metric because the top 1% of surveys contribute 99% of
    squared error and are transect-estimated rather than counted, so RMSE would
    rank methods by their behaviour on the least reliable observations. RMSE is
    reported alongside it rather than hidden.
    """
    df = _ordered(df)
    columns = [f"median_w{w}" for w in windows] + ["median_all"]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"run add_baselines first; missing {missing}")

    usable = df[columns].notna().all(axis=1) & df[TARGET].notna()
    test_rows = df[test & usable]
    # Fitted on training rows only, so it carries no information from the test period.
    global_median = float(df.loc[train & usable, TARGET].median())

    predictions = {f"rolling median, last {w}": test_rows[f"median_w{w}"]
                   for w in windows}
    predictions["expanding median (all history)"] = test_rows["median_all"]
    predictions["global median (train)"] = pd.Series(global_median,
                                                     index=test_rows.index)

    rows = {name: metrics(test_rows[TARGET], pred)
            for name, pred in predictions.items()}
    table = pd.DataFrame(rows).T
    table["skill vs previous"] = 1.0 - table["MAE"] / table.loc[
        "rolling median, last 1", "MAE"]
    return table.sort_values("MAE")


def mae_difference_ci(df: pd.DataFrame, test: pd.Series, column: str,
                      reference: str = "median_all", n_boot: int = 2000,
                      seed: int = 0) -> dict[str, float]:
    """Paired bootstrap CI for MAE(column) - MAE(reference) on the test rows.

    Ranking baselines by a point estimate invites reading noise as a result.
    On this panel every rolling median ties with the expanding median once the
    interval is computed; only the previous-survey baseline is clearly worse.
    A positive interval that excludes zero means ``column`` is worse.
    """
    df = _ordered(df)
    needed = [column, reference, TARGET]
    rows = df[test & df[needed].notna().all(axis=1)]

    paired = ((rows[TARGET] - rows[column]).abs()
              - (rows[TARGET] - rows[reference]).abs()).to_numpy()
    rng = np.random.default_rng(seed)
    draws = paired[rng.integers(0, len(paired), (n_boot, len(paired)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])

    return {"mean_difference": float(paired.mean()),
            "ci_low": float(low), "ci_high": float(high),
            "verdict": "worse" if low > 0 else "better" if high < 0 else "tie",
            "n": int(len(paired))}
