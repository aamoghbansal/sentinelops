"""Local model retraining, triggered from the website ("Retrain Model" button).

The model artifact never leaves this machine: the Agent reloads the existing
estimator, refits a fresh clone of it on the reference + current data it finds
next to the model file, overwrites the local .joblib file, and reports only
the resulting metrics (never the data or the model itself) back to the
backend.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone

from sentinelops_agent.model_check import _resolve_model_path
from sentinelops_agent.monitoring import performance_report
from sentinelops_agent.scanner import discover_monitoring_inputs

logger = logging.getLogger(__name__)


def run_local_retrain(*, model_id: str, model_path: str) -> dict[str, Any]:
    """Retrain the model in place and return a payload for /agent/models/{id}/retrain."""
    model_file = _resolve_model_path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found at {model_file}")

    model = joblib.load(model_file)
    if not hasattr(model, "fit"):
        raise ValueError("Loaded object is not a retrainable scikit-learn estimator (missing 'fit').")

    model_features = [str(x) for x in getattr(model, "feature_names_in_", [])] or None
    detection = discover_monitoring_inputs(str(model_file), model_features)
    label_column = detection.get("label_column")
    if not label_column:
        raise ValueError(
            "Could not find a ground-truth label column next to the model, so there is "
            "nothing to retrain against. Add a labeled reference/current CSV pair."
        )

    reference = pd.read_csv(detection["reference_path"])
    current = pd.read_csv(detection["current_path"])
    combined = pd.concat([reference, current], ignore_index=True).drop_duplicates()
    if label_column not in combined.columns:
        raise ValueError(f"Label column '{label_column}' missing from the combined training data.")

    features = combined.drop(columns=[label_column])
    labels = combined[label_column]

    new_model = clone(model)
    logger.info(
        "Retraining %s on %d rows (%s + %s)",
        type(new_model).__name__,
        len(combined),
        detection["reference_path"],
        detection["current_path"],
    )
    new_model.fit(features, labels)

    joblib.dump(new_model, model_file)
    logger.info("Retrained model saved to %s", model_file)

    raw_metrics = performance_report(new_model, current, label_column)
    metrics = {k: v for k, v in raw_metrics.items() if isinstance(v, (int, float))}
    artifact_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()[:16]

    return {
        "training_reason": (
            f"Retrained via website on {len(combined)} rows "
            f"({len(reference)} reference + {len(current)} current)"
        ),
        "artifact_hash": artifact_hash,
        "metrics": metrics,
    }
