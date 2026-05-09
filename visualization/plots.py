from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _prepare_output_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_model_monitoring(
    epoch_losses: List[float],
    epoch_accuracies: List[float],
    clean_log_df: pd.DataFrame,
    representative_drift_log_df: pd.DataFrame,
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Create the review figure for CNN training and drift-monitoring behavior."""
    output_dir = _prepare_output_dir(output_dir)
    figure, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)

    epochs = np.arange(1, len(epoch_accuracies) + 1)
    axes[0, 0].plot(epochs, epoch_accuracies, marker="o", color="tab:blue", linewidth=2, label="Accuracy")
    axes[0, 0].plot(epochs, epoch_losses, marker="s", color="tab:orange", linewidth=2, label="Loss")
    axes[0, 0].set_title("Training Accuracy vs Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(clean_log_df["image_index"], clean_log_df["confidence_score"], color="tab:green")
    axes[0, 1].set_title("Prediction Confidence Before Drift")
    axes[0, 1].set_xlabel("Image Index")
    axes[0, 1].set_ylabel("Confidence")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(
        representative_drift_log_df["image_index"],
        representative_drift_log_df["confidence_score"],
        color="tab:red",
    )
    axes[1, 0].set_title("Prediction Confidence After Drift")
    axes[1, 0].set_xlabel("Image Index")
    axes[1, 0].set_ylabel("Confidence")
    axes[1, 0].grid(alpha=0.3)

    mean_confidences = [
        clean_log_df["confidence_score"].mean(),
        representative_drift_log_df["confidence_score"].mean(),
    ]
    axes[1, 1].bar(["Before drift", "After drift"], mean_confidences, color=["tab:green", "tab:red"])
    axes[1, 1].set_title("Mean Confidence Before vs After Drift")
    axes[1, 1].set_ylabel("Mean Confidence")
    axes[1, 1].grid(axis="y", alpha=0.3)

    figure.suptitle("Model Monitoring Overview", fontsize=16)
    output_path = output_dir / "model_monitoring.png"
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
    return output_path


def plot_bandit_learning(
    episode_results_df: pd.DataFrame,
    output_dir: Path,
    drift_threshold: float = 0.05,
    show: bool = True,
) -> Path:
    """Create the review figure that proves the bandit learns across episodes."""
    output_dir = _prepare_output_dir(output_dir)
    figure, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)

    axes[0, 0].plot(
        episode_results_df["episode"],
        episode_results_df["reward"],
        marker="o",
        color="tab:purple",
        linewidth=2,
    )
    axes[0, 0].set_title("Reward Over Drift Episodes")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("Reward")
    axes[0, 0].set_xticks(episode_results_df["episode"])
    axes[0, 0].grid(alpha=0.3)

    valid_actions = episode_results_df[episode_results_df["action"] >= 0]
    axes[0, 1].step(valid_actions["episode"], valid_actions["action"], where="mid", color="tab:blue", linewidth=2)
    axes[0, 1].scatter(valid_actions["episode"], valid_actions["action"], color="tab:blue", s=55)
    axes[0, 1].set_title("Selected Action Per Episode")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].set_ylabel("Action Index")
    axes[0, 1].set_xticks(episode_results_df["episode"])
    if not valid_actions.empty:
        axes[0, 1].set_yticks(sorted(valid_actions["action"].unique()))
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(episode_results_df["episode"], episode_results_df["value_alert"], marker="o", label="Alert")
    axes[1, 0].plot(
        episode_results_df["episode"],
        episode_results_df["value_delay"],
        marker="o",
        label="Delay intervention",
    )
    axes[1, 0].plot(
        episode_results_df["episode"],
        episode_results_df["value_retrain"],
        marker="o",
        label="Trigger retraining",
    )
    axes[1, 0].set_title("Bandit Action-Value Estimates")
    axes[1, 0].set_xlabel("Episode")
    axes[1, 0].set_ylabel("Estimated Value")
    axes[1, 0].set_xticks(episode_results_df["episode"])
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(
        episode_results_df["episode"],
        episode_results_df["drift_score"],
        marker="o",
        color="tab:red",
        linewidth=2,
        label="Drift score",
    )
    axes[1, 1].plot(
        episode_results_df["episode"],
        episode_results_df["drift_severity"],
        marker="s",
        color="tab:orange",
        linewidth=2,
        label="Drift severity",
    )
    axes[1, 1].axhline(drift_threshold, color="black", linestyle=":", linewidth=1.8, label="Threshold")
    axes[1, 1].set_title("Drift Severity Over Episodes")
    axes[1, 1].set_xlabel("Episode")
    axes[1, 1].set_ylabel("Value")
    axes[1, 1].set_xticks(episode_results_df["episode"])
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend()

    figure.suptitle("Bandit Learning Across Repeated Drift Events", fontsize=16)
    output_path = output_dir / "bandit_learning.png"
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
    return output_path


def plot_results(
    epoch_losses: List[float],
    epoch_accuracies: List[float],
    clean_log_df: pd.DataFrame,
    representative_drift_log_df: pd.DataFrame,
    episode_results_df: pd.DataFrame,
    drift_threshold: float = 0.05,
    output_dir: Path = Path("results/plots"),
    show: bool = True,
) -> Dict[str, Path]:
    """Save and optionally display the two final-review figures."""
    return {
        "model_monitoring": plot_model_monitoring(
            epoch_losses=epoch_losses,
            epoch_accuracies=epoch_accuracies,
            clean_log_df=clean_log_df,
            representative_drift_log_df=representative_drift_log_df,
            output_dir=output_dir,
            show=show,
        ),
        "bandit_learning": plot_bandit_learning(
            episode_results_df=episode_results_df,
            output_dir=output_dir,
            drift_threshold=drift_threshold,
            show=show,
        ),
    }
