from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .discrimination import Floats, binary

TARGET_CLASSES = {"grade": 3, "subtype": 4, "nodal_status": 2}
MEASURED = ("age", "size", "grade", "dcis_extent")
CATEGORICAL = ("eic", "lvi", "subtype", "multifocal")


def finite_matrix(features: ArrayLike) -> Floats:
    matrix = np.asarray(features, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) < 1 or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty finite embedding matrix")
    return matrix


@dataclass(frozen=True)
class Fold:
    index: int
    training_specimens: int
    held_specimens: int
    training_groups: int
    held_groups: int
    auc: float


@dataclass(frozen=True)
class Probe:
    target: str
    folds: tuple[Fold, ...]
    pooled_auc: float
    out_of_fold: Floats


def probe_auc(labels: np.ndarray, probabilities: Floats, classes: np.ndarray) -> float:
    if len(classes) == 2:
        return float(roc_auc_score(labels == classes[1], probabilities[:, 1]))
    return float(roc_auc_score(labels, probabilities, multi_class="ovr", labels=classes, average="macro"))


def linear_probe(
    target: str, features: ArrayLike, labels: ArrayLike, clusters: Sequence[str], seed: int, splits: int = 5
) -> Probe:
    values = finite_matrix(features)
    truth = np.asarray(labels)
    patients = np.asarray(clusters)
    if truth.shape != (len(values),) or patients.shape != truth.shape:
        raise ValueError("Embeddings, labels and patient clusters must align")
    classes = np.unique(truth)
    if target not in TARGET_CLASSES or len(classes) != TARGET_CLASSES[target]:
        raise ValueError("Endpoint does not match the transfer protocol")
    if splits < 2 or len(np.unique(patients)) < splits:
        raise ValueError("Insufficient independent groups")
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
    held_scores = np.full((len(values), len(classes)), np.nan)
    summaries = []
    for index, (training, held) in enumerate(splitter.split(values, truth, patients)):
        if not np.array_equal(np.unique(truth[held]), classes) or not np.array_equal(
            np.unique(truth[training]), classes
        ):
            raise ValueError("A probe fold lacks an endpoint class")
        pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        pipeline.fit(values[training], truth[training])
        scores = pipeline.predict_proba(values[held])
        held_scores[held] = scores
        summaries.append(
            Fold(
                index,
                len(training),
                len(held),
                len(np.unique(patients[training])),
                len(np.unique(patients[held])),
                probe_auc(truth[held], scores, classes),
            )
        )
    if not np.isfinite(held_scores).all():
        raise ValueError("Incomplete held-fold predictions")
    return Probe(target, tuple(summaries), probe_auc(truth, held_scores, classes), held_scores)


def design_matrix(rows: Sequence[Mapping[str, object]]) -> np.ndarray:
    if not rows:
        raise ValueError("Empty nomogram cohort")
    combined = []
    for row in rows:
        if row.keys() != set(MEASURED + CATEGORICAL):
            raise ValueError("Nomogram expects the eight prespecified predictors")
        numerics = [np.nan if row[field] is None else float(str(row[field])) for field in MEASURED]
        if np.isinf(numerics).any() or np.any(np.asarray(numerics) < 0):
            raise ValueError("Invalid quantitative clinical predictor")
        categories = ["missing" if row[field] is None else str(row[field]) for field in CATEGORICAL]
        combined.append([*numerics, *categories])
    return np.asarray(combined, dtype=object)


class Nomogram:
    def __init__(self, penalty_c: float = 1.0) -> None:
        if penalty_c <= 0:
            raise ValueError("Regularisation constant must be positive")
        quantitative = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler()
        )
        categorical = OneHotEncoder(handle_unknown="ignore")
        transform = ColumnTransformer(
            [
                ("quantitative", quantitative, list(range(len(MEASURED)))),
                ("categorical", categorical, list(range(len(MEASURED), len(MEASURED + CATEGORICAL)))),
            ]
        )
        self.fit_model: Pipeline = make_pipeline(transform, LogisticRegression(C=penalty_c, max_iter=1000))

    def fit(self, rows: Sequence[Mapping[str, object]], outcomes: ArrayLike, partition: str) -> None:
        if partition != "training":
            raise ValueError("Fit nomogram on development training specimens")
        labels = binary(outcomes)
        if len(labels) != len(rows) or len(np.unique(labels)) < 2:
            raise ValueError("Aligned positive and negative training observations required")
        self.fit_model.fit(design_matrix(rows), labels)

    def evaluate(self, rows: Sequence[Mapping[str, object]]) -> Floats:
        return np.asarray(self.fit_model.predict_proba(design_matrix(rows))[:, 1], dtype=float)
