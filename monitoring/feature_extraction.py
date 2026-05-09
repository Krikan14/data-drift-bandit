from dataclasses import dataclass
from typing import Dict

import pandas as pd


@dataclass
class MonitoringIndicators:
    average_confidence: float
    average_entropy: float
    class_distribution: Dict[int, float]


@dataclass
class DriftMetrics:
    confidence_drop: float
    entropy_increase: float
    anomaly_ratio: float
    drift_score: float


def compute_monitoring_indicators(log_df: pd.DataFrame, n_classes: int = 10) -> MonitoringIndicators:
    class_distribution = (
        log_df["predicted_label"]
        .value_counts(normalize=True)
        .reindex(range(n_classes), fill_value=0.0)
        .to_dict()
    )
    return MonitoringIndicators(
        average_confidence=float(log_df["confidence_score"].mean()),
        average_entropy=float(log_df["entropy"].mean()),
        class_distribution=class_distribution,
    )


def drift_severity(baseline: MonitoringIndicators, current: MonitoringIndicators) -> float:
    confidence_component = max(0.0, baseline.average_confidence - current.average_confidence)
    entropy_component = max(0.0, current.average_entropy - baseline.average_entropy)
    return confidence_component + entropy_component


def compute_drift_score(confidence_drop: float, entropy_increase: float, anomaly_ratio: float) -> float:
    return (
        0.4 * max(confidence_drop, 0.0)
        + 0.4 * max(entropy_increase, 0.0)
        + 0.2 * max(anomaly_ratio, 0.0)
    )
