"""Model features for the beach-litter forecasting task.

Every feature here must be knowable *before* the survey it describes. Three
kinds qualify:

  * static properties of the beach (where it is, which country)
  * properties of the calendar (season, how long since the last visit)
  * summaries of that beach's *earlier* surveys

Nothing may come from the row being predicted. The current survey's litter
breakdown sums to the target, and even its protocol-deviation flag is only
known once the survey has happened -- so where a survey was transect-estimated
matters, we use the beach's history of estimation, never its own flag.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

BEACH = "Beach ID"
TARGET = "total"

LAT_COLUMN = "100m Start N/S"
LON_COLUMN = "100m Start E/W"

# OSPAR expanded its code list in these years (see PROJECT_PLAN.md). A survey's
# era is a function of its date, so it is known in advance.
CODE_ERAS = [(2010, "pre2010"), (2015, "2010-2014"), (2018, "2015-2017")]

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_HEMISPHERE = re.compile(r"[NSEW]", re.I)


def parse_coordinate(value) -> float:
    """Decimal degrees from OSPAR's inconsistent coordinate strings.

    The column mixes at least five spellings, including seconds closed with a
    doubled apostrophe (``53°47'19.494''N``), Unicode primes (``2°35′57.26″W``),
    comma decimal separators (``54°47'26,68"N``) and bare degrees (``48``).
    Degrees, minutes and seconds are taken as the first three numbers found;
    a trailing N/S/E/W sets the sign. Nonsense minutes or seconds (one entry
    records 367 seconds) are dropped rather than allowed to shift the value.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        # Whole numbers here are truncated degrees, not exact positions; see
        # the note below. Fractional values are already decimal degrees.
        return np.nan if float(value).is_integer() else float(value)

    text = str(value).strip()
    numbers = _NUMBER.findall(text)
    if not numbers:
        return np.nan

    # A bare whole number with no degree symbol and no hemisphere is a
    # truncated entry -- "53" where the beach is at 53 deg 47' 19" N. Taking it
    # at face value misplaces the beach by up to a degree, about 111 km, and it
    # is why 124 beaches appeared to drift in latitude but only one in
    # longitude. Treat it as missing; add_coordinates fills it from the same
    # beach's properly recorded surveys.
    if "\u00b0" not in text and not _HEMISPHERE.search(text) and len(numbers) == 1:
        if float(numbers[0].replace(",", ".")).is_integer():
            return np.nan

    parts = [float(n.replace(",", ".")) for n in numbers[:3]]
    degrees = parts[0]
    minutes = parts[1] if len(parts) > 1 else 0.0
    seconds = parts[2] if len(parts) > 2 else 0.0
    if minutes >= 60:
        minutes = 0.0
    if seconds >= 60:
        seconds = 0.0

    decimal = degrees + minutes / 60.0 + seconds / 3600.0
    hemisphere = _HEMISPHERE.search(text)
    if hemisphere and hemisphere.group().upper() in ("S", "W"):
        decimal = -decimal
    return decimal


def add_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Add numeric ``latitude`` and ``longitude``, filled in per beach.

    A beach does not move, so a survey missing its coordinates takes the median
    of that beach's other surveys. This is a property of the site rather than
    of the survey, so filling it leaks nothing.
    """
    df = df.copy()
    df["latitude"] = df[LAT_COLUMN].map(parse_coordinate)
    df["longitude"] = df[LON_COLUMN].map(parse_coordinate)
    for column in ("latitude", "longitude"):
        df[column] = df[column].fillna(df.groupby(BEACH)[column].transform("median"))
    return df


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Summaries of each beach's earlier surveys, shifted to exclude the row."""
    df = df.sort_values([BEACH, "date"]).copy()
    by_beach = df.groupby(BEACH)

    df["prev_log_total_2"] = by_beach["log_total"].shift(2)
    df["beach_log_median_to_date"] = (
        by_beach["log_total"].apply(lambda s: s.shift(1).expanding().median())
        .reset_index(level=0, drop=True)
    )
    # Volatility: a beach whose counts swing is harder to predict.
    df["beach_log_std_to_date"] = (
        by_beach["log_total"].apply(lambda s: s.shift(1).expanding().std())
        .reset_index(level=0, drop=True)
    )
    df["surveys_so_far"] = by_beach.cumcount()

    # Whether EARLIER surveys of this beach were transect-estimated. The row's
    # own flag is not available before its survey happens.
    estimated = (df[TARGET] % 1 != 0).astype(float)
    df["prev_estimated"] = df.assign(_e=estimated).groupby(BEACH)["_e"].shift(1)
    df["share_estimated_to_date"] = (
        df.assign(_e=estimated).groupby(BEACH)["_e"]
        .apply(lambda s: s.shift(1).expanding().mean())
        .reset_index(level=0, drop=True)
    )
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Season and coding era -- both functions of the date, known in advance."""
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year

    era = pd.Series("2018+", index=df.index, dtype=object)
    for cutoff, label in reversed(CODE_ERAS):
        era[df["year"] < cutoff] = label
    df["code_era"] = era
    return df


# Material groups used for composition features. These six cover about 96% of
# all recorded items; the remainder are too sparse to estimate a stable share.
COMPOSITION_GROUPS = ["Plastic", "San", "Paper", "Metal", "Wood", "Glass"]


def add_composition_features(df: pd.DataFrame) -> pd.DataFrame:
    """Each beach's litter mix, averaged over its *earlier* surveys.

    Two beaches can record the same number of items and be polluted by
    different things -- one by packaging, another by fishing gear -- and that
    difference may carry information the total does not. The share is averaged
    over the beach's history rather than taken from the previous survey alone,
    because a single survey's mix is noisy and the thing we want to capture is
    a property of the site.

    Shifted by one survey, so a row never sees its own composition. The row's
    own shares would leak: they are computed from the counts that sum to the
    target.
    """
    from .data import count_columns

    df = df.sort_values([BEACH, "date"]).copy()
    groups: dict[str, list] = {}
    for column in count_columns(df):
        groups.setdefault(str(column).split(":")[0], []).append(column)

    # A survey with no litter at all has no meaningful composition.
    denominator = df[TARGET].replace(0, np.nan)
    for group in COMPOSITION_GROUPS:
        columns = groups.get(group, [])
        if not columns:
            continue
        share = df[columns].sum(axis=1) / denominator
        df[f"share_{group.lower()}_to_date"] = (
            df.assign(_share=share).groupby(BEACH)["_share"]
            .apply(lambda s: s.shift(1).expanding().mean())
            .reset_index(level=0, drop=True)
        )
    return df


COMPOSITION_FEATURES = [f"share_{g.lower()}_to_date" for g in COMPOSITION_GROUPS]

NUMERIC_FEATURES = [
    "prev_log_total_1", "prev_log_total_2", "beach_log_median_to_date",
    "beach_log_std_to_date", "days_since_prev", "surveys_so_far",
    "latitude", "longitude", "prev_estimated", "share_estimated_to_date",
]
CATEGORICAL_FEATURES = ["Period", "code_era", "Region"]


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Panel plus every model feature. Expects :func:`src.data.add_lags` output."""
    if "prev_log_total_1" not in panel.columns:
        raise KeyError("run add_lags(panel) before build_features")
    df = add_coordinates(panel)
    df = add_history_features(df)
    df = add_calendar_features(df)
    df = add_composition_features(df)
    return df


def feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The model's X and y, restricted to rows with a usable history."""
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    usable = df[["prev_log_total_1", "beach_log_median_to_date", "log_total"]].notna().all(axis=1)
    return df.loc[usable, columns], df.loc[usable, "log_total"]
