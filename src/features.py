"""Feature engineering, preprocessing, and clustering utilities for SmartCart.

The module is shared by training (``src/train.py``) and serving (``app.py``) so that exactly
the same transformations run in both places.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClusterMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances_argmin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler
from sklearn.utils.validation import check_is_fitted

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
# Fixed (not "today") so a model trained now scores identically when served in a later year.
REFERENCE_YEAR = 2026
AGE_RANGE = (18, 95)
INCOME_K_RANGE = (5.0, 200.0)
SPENDING_SCORE_RANGE = (0.0, 100.0)
# Total two-year spend (in currency units) that maps to a spending score of 100.
SPENDING_CAP = 2_000.0
RECENCY_MAX = 365
# Robust-scaled values are winsorized to +/- this many scaled units.
SCALED_CLIP = 5.0
# One-hot columns are down-weighted so binary flags do not dominate behavioral distances.
CATEGORICAL_WEIGHT = 0.5

NUMERIC_FEATURES = [
    "age",
    "annual_income_k",
    "spending_score",
    "income_per_age",
    "spending_intensity",
    "total_purchases",
    "recency",
]
CATEGORICAL_FEATURES = ["education", "marital_status"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EDUCATION_LEVELS = ["Undergraduate", "Graduate", "Postgraduate"]
MARITAL_STATUSES = ["Single", "Partnered"]

ID_COLUMNS = {"id", "customerid", "customer_id"}
COLUMN_ALIASES = {"spending_score_1_100": "spending_score"}

_EDUCATION_MAP = {
    "basic": "Undergraduate",
    "2n cycle": "Undergraduate",
    "undergraduate": "Undergraduate",
    "graduation": "Graduate",
    "graduate": "Graduate",
    "bachelor": "Graduate",
    "master": "Postgraduate",
    "phd": "Postgraduate",
    "postgraduate": "Postgraduate",
}
_MARITAL_MAP = {
    "married": "Partnered",
    "together": "Partnered",
    "partnered": "Partnered",
    "partner": "Partnered",
    "single": "Single",
    "divorced": "Single",
    "widow": "Single",
    "widowed": "Single",
    "alone": "Single",
    "absurd": "Single",
    "yolo": "Single",
}


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------
def read_customer_csv(source: str | Path | IO) -> pd.DataFrame:
    """Read a customer file, auto-detecting comma, tab, or semicolon delimiters."""
    return pd.read_csv(source, sep=None, engine="python")


# --------------------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------------------
def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    names = [re.sub(r"[^0-9a-z]+", "_", str(c).strip().lower()).strip("_") for c in out.columns]
    out.columns = [COLUMN_ALIASES.get(n, n) for n in names]
    return out.loc[:, ~out.columns.duplicated()]


def _numeric(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _row_sum(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    if not columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    values = df[columns].apply(pd.to_numeric, errors="coerce")
    return values.sum(axis=1, min_count=1).astype("float64")


def _categorical(df: pd.DataFrame, name: str, mapping: dict[str, str]) -> pd.Series:
    if name not in df.columns:
        return pd.Series("Unknown", index=df.index, dtype="object")
    key = df[name].astype("string").str.strip().str.lower()
    return key.map(mapping).fillna("Unknown").astype("object")


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw customer records into the model's feature frame.

    Accepts raw marketing columns (``Year_Birth``, ``Income``, ``Mnt*``, ``Num*Purchases``,
    ``Recency``, ``Education``, ``Marital_Status``) and/or pre-engineered columns
    (``age``, ``annual_income_k``, ``spending_score``, ``total_purchases``, ...). Pre-engineered
    columns take precedence. Missing information becomes NaN and is imputed downstream, so a
    single partially filled record can still be scored.
    """
    df = _normalize_columns(raw)
    df = df.drop(columns=[c for c in df.columns if c in ID_COLUMNS])

    age = _numeric(df, "age") if "age" in df else REFERENCE_YEAR - _numeric(df, "year_birth")
    age = age.clip(*AGE_RANGE)

    if "annual_income_k" in df:
        income_k = _numeric(df, "annual_income_k")
    else:
        income_k = _numeric(df, "income") / 1_000.0
    income_k = income_k.clip(*INCOME_K_RANGE)

    if "spending_score" in df:
        spending = _numeric(df, "spending_score")
    else:
        spend_total = _row_sum(df, [c for c in df.columns if c.startswith("mnt")])
        spending = spend_total / SPENDING_CAP * 100.0
    spending = spending.clip(*SPENDING_SCORE_RANGE)

    if "total_purchases" in df:
        purchases = _numeric(df, "total_purchases")
    else:
        channels = ["numwebpurchases", "numcatalogpurchases", "numstorepurchases"]
        purchases = _row_sum(df, [c for c in channels if c in df.columns])
    purchases = purchases.clip(lower=0)

    features = pd.DataFrame(
        {
            "age": age,
            "annual_income_k": income_k,
            "spending_score": spending,
            "income_per_age": income_k / age,
            "spending_intensity": spending / income_k,
            "total_purchases": purchases,
            "recency": _numeric(df, "recency").clip(0, RECENCY_MAX),
            "education": _categorical(df, "education", _EDUCATION_MAP),
            "marital_status": _categorical(df, "marital_status", _MARITAL_MAP),
        },
        index=df.index,
    )
    return features[FEATURE_COLUMNS]


# --------------------------------------------------------------------------------------
# Preprocessing and model
# --------------------------------------------------------------------------------------
def _winsorize(values: np.ndarray) -> np.ndarray:
    return np.clip(values, -SCALED_CLIP, SCALED_CLIP)


def build_preprocessor() -> ColumnTransformer:
    """Median-impute + robust-scale numerics; mode-impute + one-hot encode categoricals."""
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", RobustScaler()),
            ("winsorize", FunctionTransformer(_winsorize, feature_names_out="one-to-one")),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        transformer_weights={"num": 1.0, "cat": CATEGORICAL_WEIGHT},
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


class NearestCentroidClusterer(ClusterMixin, BaseEstimator):
    """Wrap any clustering estimator so that ``predict`` works on unseen records.

    ``AgglomerativeClustering`` has no ``predict``. This wrapper fits the base estimator, computes
    one centroid per discovered cluster, and assigns new points to the nearest centroid. The same
    rule is used for every algorithm so training labels and serving labels stay consistent.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y=None):
        X = np.asarray(X, dtype="float64")
        base = (
            self.estimator if self.estimator is not None else KMeans(n_clusters=4, random_state=42)
        )
        labels = clone(base).fit_predict(X)
        self.classes_ = np.unique(labels)
        self.cluster_centers_ = np.vstack([X[labels == c].mean(axis=0) for c in self.classes_])
        self.labels_ = labels
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "cluster_centers_")
        nearest = pairwise_distances_argmin(np.asarray(X, dtype="float64"), self.cluster_centers_)
        return self.classes_[nearest]


def build_pipeline(estimator) -> Pipeline:
    """Full serving pipeline: preprocessing followed by the nearest-centroid clusterer."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("cluster", NearestCentroidClusterer(estimator)),
        ]
    )


def summarize_segments(features: pd.DataFrame, labels) -> pd.DataFrame:
    """Per-segment customer counts and mean numeric features."""
    frame = features[NUMERIC_FEATURES].copy()
    frame["segment"] = np.asarray(labels)
    grouped = frame.groupby("segment")
    profile = grouped[NUMERIC_FEATURES].mean()
    profile.insert(0, "customers", grouped.size())
    return profile
