from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    dataset_name: str = "CIFAR-10"
    review_mode: bool = True
    epochs: int = 3
    drift_episodes: int = 6
    drift_threshold: float = 0.02
    epsilon: float = 0.2
    learning_rate: float = 1e-3
    train_size: int = 3000
    test_size: int = 300
    batch_size: int = 128
    seed: int = 42
    show_plots: bool = False
    verbose_predictions: bool = False
    action_log_path: Path = Path("results/logs/bandit_actions.csv")
    episode_log_path: Path = Path("results/logs/episode_results.csv")
    clean_prediction_log_path: Path = Path("results/logs/clean_predictions.csv")
    latest_drift_prediction_log_path: Path = Path("results/logs/latest_drift_predictions.csv")
    plots_dir: Path = Path("results/plots")


DEFAULT_CONFIG = Config()
