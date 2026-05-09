from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from monitoring.feature_extraction import DriftMetrics, MonitoringIndicators, compute_drift_score


def train_isolation_forest(reference_log_df: pd.DataFrame, seed: int = 42) -> IsolationForest:
    feature_frame = reference_log_df[["confidence_score", "entropy"]]
    detector = IsolationForest(
        n_estimators=100,
        contamination=0.1,
        random_state=seed,
    )
    detector.fit(feature_frame)
    return detector


def detect_drift(
    baseline: MonitoringIndicators,
    candidate: MonitoringIndicators,
    detector: IsolationForest,
    candidate_log_df: pd.DataFrame,
    drift_threshold: float = 0.05,
) -> Tuple[bool, DriftMetrics]:
    confidence_drop = baseline.average_confidence - candidate.average_confidence
    entropy_increase = candidate.average_entropy - baseline.average_entropy
    iso_predictions = detector.predict(candidate_log_df[["confidence_score", "entropy"]])
    anomaly_ratio = float(np.mean(iso_predictions == -1))
    drift_score = compute_drift_score(
        confidence_drop=confidence_drop,
        entropy_increase=entropy_increase,
        anomaly_ratio=anomaly_ratio,
    )

    drift_detected = drift_score > drift_threshold

    return drift_detected, DriftMetrics(
        confidence_drop=confidence_drop,
        entropy_increase=entropy_increase,
        anomaly_ratio=anomaly_ratio,
        drift_score=drift_score,
    )
