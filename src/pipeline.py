"""Data loading, paper-aligned model construction, and metric helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.io import arff
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_TYPES = {
    "gaussian_nb": GaussianNB,
    "svm": SVC,
    "knn": KNeighborsClassifier,
    "logistic_regression": LogisticRegression,
    "mlp": MLPClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "random_forest": RandomForestClassifier,
}


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load the project YAML configuration."""
    config_path = path or PROJECT_ROOT / "config.yaml"
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    return config


def load_dataset(path: Path, target_column: str, id_column: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load the nominal numeric UCI ARFF data and encode phishing as 1."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records, _ = arff.loadarff(path)
    frame = pd.DataFrame(records)
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(
                lambda value: value.decode("utf-8") if isinstance(value, bytes) else value
            )
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    target_matches = [column for column in frame.columns if column.casefold() == target_column.casefold()]
    if len(target_matches) != 1:
        raise ValueError(f"Expected one '{target_column}' target column; found {target_matches}")
    actual_target = target_matches[0]
    id_matches = [column for column in frame.columns if column.casefold() == id_column.casefold()]
    frame = frame.drop(columns=id_matches)

    raw_target = frame.pop(actual_target)
    labels = set(raw_target.dropna().unique())
    if labels != {-1, 1}:
        raise ValueError(f"Expected target labels -1 and 1; found {sorted(labels)}")

    # UCI encodes phishing as -1 and legitimate websites as +1.
    target = raw_target.map({-1: 1, 1: 0}).astype("int8").rename(actual_target)
    features = frame.apply(pd.to_numeric, errors="raise")
    if features.empty or features.isna().any().any() or target.isna().any():
        raise ValueError("Dataset contains no features or contains missing values")
    return features, target


def make_dataset_variants(
    features: pd.DataFrame,
    target: pd.Series,
    config: dict[str, Any],
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Create the three data variants documented for the reproduction."""
    combined = features.copy()
    combined[target.name] = target
    variants = {}
    for name, options in config["runs"].items():
        data = combined.drop_duplicates() if options.get("drop_duplicates", False) else combined.copy()
        if options.get("subsample", False):
            size = int(config["subsample_size"])
            if size > len(data):
                raise ValueError(
                    f"Run '{name}' requests {size} rows but only {len(data)} are available"
                )
            data = data.sample(n=size, random_state=int(config["subsample_seed"]))
        data = data.reset_index(drop=True)
        variants[name] = (
            data.drop(columns=[target.name]),
            data[target.name].astype("int8"),
        )
    return variants


def get_paper_features(features: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Return the exact nine feature names listed in the paper."""
    selected = list(config["paper_features"])
    missing = [feature for feature in selected if feature not in features.columns]
    if missing:
        raise ValueError(f"Paper-selected features are missing from the dataset: {missing}")
    if len(selected) != int(config["n_selected_features"]):
        raise ValueError(
            "The number of configured paper features does not match n_selected_features"
        )
    return selected


def feature_importance(features: pd.DataFrame, target: pd.Series, seed: int) -> pd.DataFrame:
    """Calculate random-forest-regressor importance for the paper's selection step."""
    selector = RandomForestRegressor(random_state=seed)
    selector.fit(features, target)
    return (
        pd.DataFrame({"feature": features.columns, "importance": selector.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
        .assign(importance_rank=lambda result: np.arange(1, len(result) + 1))
    )


def build_models(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Build the seven scikit-learn classifiers used in the paper's vote."""
    models = {}
    for name, model_type in MODEL_TYPES.items():
        if name not in config["models"]:
            raise ValueError(f"Model '{name}' is missing from config.yaml")
        parameters = dict(config["models"][name] or {})
        if "random_state" in model_type().get_params(deep=False):
            parameters.setdefault("random_state", seed)
        models[name] = model_type(**parameters)
    return models


def build_ensemble(config: dict[str, Any], seed: int) -> VotingClassifier:
    """Create a hard-voting ensemble over the seven configured models."""
    models = build_models(config, seed)
    return VotingClassifier(estimators=list(models.items()), voting="hard")


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    *,
    run: str,
    model: str,
    seed: int,
) -> dict[str, Any]:
    """Compute paper-comparable binary metrics with phishing as positive."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "run": run,
        "model": model,
        "seed": seed,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
