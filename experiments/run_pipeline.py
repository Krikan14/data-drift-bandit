from dataclasses import asdict
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from bandit.actions import ACTION_NAMES, apply_action
from bandit.bandit_agent import BanditActionLogger, EpsilonGreedyBandit
from config import Config, DEFAULT_CONFIG
from data.drift_simulation import DriftScenario, build_drift_scenarios, create_drifted_dataset
from data.load_data import get_device, prepare_datasets, set_seed
from models.cnn_model import SimpleCNN
from models.train_model import train_model
from monitoring.drift_detection import detect_drift, train_isolation_forest
from monitoring.feature_extraction import compute_monitoring_indicators, drift_severity
from monitoring.prediction_logger import sequential_prediction_log
from visualization.plots import plot_results


def _compute_reward(action: int, baseline_severity: float, post_action_severity: float) -> float:
    """Score whether the selected mitigation was useful for a confirmed drift event."""
    severity_improvement = baseline_severity - post_action_severity

    if severity_improvement > 1e-4:
        return 1.0
    if severity_improvement < -1e-4:
        return -1.0
    if action == 0:
        return 0.3
    if action == 1:
        return -0.5
    if action == 2:
        return 0.6
    return 0.0


def _run_drift_episode(
    episode: int,
    scenario: DriftScenario,
    model: SimpleCNN,
    test_dataset,
    class_names,
    device,
    clean_indicators,
    detector,
    bandit: EpsilonGreedyBandit,
    action_logger: BanditActionLogger,
    drift_threshold: float,
    verbose_predictions: bool,
) -> Dict[str, Any]:
    """Run one deployment drift episode using the shared bandit agent."""
    print(f"\nEpisode {episode}: drift scenario {asdict(scenario)}")
    drifted_dataset = create_drifted_dataset(
        test_dataset,
        brightness_factor=scenario.brightness_factor,
        noise_std=scenario.noise_std,
        blur_kernel_size=scenario.blur_kernel_size,
    )
    drifted_log_df = sequential_prediction_log(
        model=model,
        dataset=drifted_dataset,
        class_names=class_names,
        device=device,
        verbose=verbose_predictions,
    )
    drifted_indicators = compute_monitoring_indicators(drifted_log_df)
    drift_detected, drift_metrics = detect_drift(
        baseline=clean_indicators,
        candidate=drifted_indicators,
        detector=detector,
        candidate_log_df=drifted_log_df,
        drift_threshold=drift_threshold,
    )
    severity = drift_severity(clean_indicators, drifted_indicators)

    print(
        f"Episode {episode} metrics | confidence_drop={drift_metrics.confidence_drop:.4f}, "
        f"entropy_increase={drift_metrics.entropy_increase:.4f}, "
        f"anomaly_ratio={drift_metrics.anomaly_ratio:.4f}, drift_score={drift_metrics.drift_score:.4f}"
    )

    action = -1
    action_name = "No action"
    reward = 0.0
    action_message = "No action taken because drift was not confirmed."
    post_action_severity = severity

    if drift_detected:
        baseline_severity = severity
        action = bandit.select_action()
        action_name = ACTION_NAMES[action]
        print(f"Episode {episode} selected action: {action} ({action_name})")

        action_message = apply_action(
            action=action,
            model=model,
            drifted_dataset=drifted_dataset,
            device=device,
        )
        print(action_message)

        post_action_log_df = sequential_prediction_log(
            model=model,
            dataset=drifted_dataset,
            class_names=class_names,
            device=device,
            verbose=verbose_predictions,
        )
        post_action_indicators = compute_monitoring_indicators(post_action_log_df)
        post_action_severity = drift_severity(clean_indicators, post_action_indicators)
        reward = _compute_reward(action, baseline_severity, post_action_severity)
        bandit.update(action, reward)
        action_logger.log_action(
            step=episode,
            selected_action=action_name,
            reward=reward,
            drift_score=drift_metrics.drift_score,
            action_values=bandit.action_values.tolist(),
        )
        print(f"Episode {episode} reward: {reward:+.1f}")
        print(f"Episode {episode} action values: {bandit.action_values}")
    else:
        action_logger.log_action(
            step=episode,
            selected_action=action_name,
            reward=reward,
            drift_score=drift_metrics.drift_score,
            action_values=bandit.action_values.tolist(),
        )
        print(f"Episode {episode}: drift not confirmed. Bandit values unchanged: {bandit.action_values}")

    return {
        "episode": episode,
        "brightness_factor": scenario.brightness_factor,
        "noise_std": scenario.noise_std,
        "blur_kernel_size": scenario.blur_kernel_size,
        "action": action,
        "action_name": action_name,
        "reward": reward,
        "confidence_before_drift": clean_indicators.average_confidence,
        "confidence_after_drift": drifted_indicators.average_confidence,
        "entropy_before_drift": clean_indicators.average_entropy,
        "entropy_after_drift": drifted_indicators.average_entropy,
        "drift_detected": drift_detected,
        "confidence_drop": drift_metrics.confidence_drop,
        "entropy_increase": drift_metrics.entropy_increase,
        "anomaly_ratio": drift_metrics.anomaly_ratio,
        "drift_score": drift_metrics.drift_score,
        "drift_severity": severity,
        "post_action_severity": post_action_severity,
        "severity_change": severity - post_action_severity,
        "value_alert": float(bandit.action_values[0]),
        "value_delay": float(bandit.action_values[1]),
        "value_retrain": float(bandit.action_values[2]),
        "current_bandit_action_values": str([round(value, 4) for value in bandit.action_values.tolist()]),
        "action_values": bandit.action_values.copy(),
        "action_message": action_message,
        "drift_log_df": drifted_log_df,
        "drift_metrics": drift_metrics,
    }


def run_pipeline(
    config: Optional[Config] = None,
    train_size: Optional[int] = None,
    test_size: Optional[int] = None,
    batch_size: Optional[int] = None,
    epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    seed: Optional[int] = None,
    show_plots: Optional[bool] = None,
    verbose_predictions: Optional[bool] = None,
) -> Dict[str, Any]:
    config = config or DEFAULT_CONFIG
    train_size = train_size if train_size is not None else config.train_size
    test_size = test_size if test_size is not None else config.test_size
    batch_size = batch_size if batch_size is not None else config.batch_size
    epochs = epochs if epochs is not None else config.epochs
    learning_rate = learning_rate if learning_rate is not None else config.learning_rate
    seed = seed if seed is not None else config.seed
    show_plots = show_plots if show_plots is not None else config.show_plots
    verbose_predictions = (
        verbose_predictions if verbose_predictions is not None else config.verbose_predictions
    )

    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")
    print(f"Dataset: {config.dataset_name}")
    print(f"Drift episodes: {config.drift_episodes}")

    train_loader, test_dataset, class_names = prepare_datasets(
        train_size=train_size,
        test_size=test_size,
        batch_size=batch_size,
    )
    model = SimpleCNN(num_classes=len(class_names)).to(device)

    print("\nTraining CNN on CIFAR-10...")
    epoch_losses, epoch_accuracies = train_model(
        model=model,
        train_loader=train_loader,
        device=device,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    print("\nRunning deployment simulation on clean data...")
    clean_log_df = sequential_prediction_log(
        model=model,
        dataset=test_dataset,
        class_names=class_names,
        device=device,
        verbose=verbose_predictions,
    )
    config.clean_prediction_log_path.parent.mkdir(parents=True, exist_ok=True)
    clean_log_df.to_csv(config.clean_prediction_log_path, index=False)
    print("\nPrediction log sample:")
    print(clean_log_df.head())

    clean_indicators = compute_monitoring_indicators(clean_log_df)
    print("\nBehavioral indicators before drift:")
    print(f"Average confidence: {clean_indicators.average_confidence:.4f}")
    print(f"Average entropy: {clean_indicators.average_entropy:.4f}")
    print(f"Class distribution: {clean_indicators.class_distribution}")

    detector = train_isolation_forest(clean_log_df, seed=seed)
    bandit = EpsilonGreedyBandit(n_actions=3, epsilon=config.epsilon)
    action_logger = BanditActionLogger(log_path=config.action_log_path)
    scenarios = build_drift_scenarios(config.drift_episodes)

    episode_results = []
    for episode_index, scenario in enumerate(scenarios, start=1):
        print(
            f"\nEpisode {episode_index}/{config.drift_episodes} "
            f"| brightness={scenario.brightness_factor:.2f}, "
            f"noise={scenario.noise_std:.2f}, blur={scenario.blur_kernel_size}"
        )
        episode_results.append(
            _run_drift_episode(
                episode=episode_index,
                scenario=scenario,
                model=model,
                test_dataset=test_dataset,
                class_names=class_names,
                device=device,
                clean_indicators=clean_indicators,
                detector=detector,
                bandit=bandit,
                action_logger=action_logger,
                drift_threshold=config.drift_threshold,
                verbose_predictions=verbose_predictions,
            )
        )

    action_df = action_logger.save()
    action_logger.print_summary()

    episode_results_df = pd.DataFrame(
        [
            {
                key: value
                for key, value in episode_result.items()
                if key not in {"drift_log_df", "drift_metrics", "action_values"}
            }
            for episode_result in episode_results
        ]
    )

    latest_episode = episode_results[-1]
    latest_episode["drift_log_df"].to_csv(config.latest_drift_prediction_log_path, index=False)
    config.episode_log_path.parent.mkdir(parents=True, exist_ok=True)
    episode_results_df.to_csv(config.episode_log_path, index=False)
    latest_metrics = latest_episode["drift_metrics"]
    latest_bandit_summary = {
        "action": latest_episode["action"],
        "action_name": latest_episode["action_name"],
        "reward": latest_episode["reward"],
        "message": latest_episode["action_message"],
        "updated_values": bandit.action_values.copy(),
    }

    print("\nEpisode results summary:")
    print(
        episode_results_df[
            [
                "episode",
                "action_name",
                "reward",
                "drift_detected",
                "drift_score",
                "current_bandit_action_values",
                "value_alert",
                "value_delay",
                "value_retrain",
            ]
        ]
    )

    plot_paths = plot_results(
        epoch_losses=epoch_losses,
        epoch_accuracies=epoch_accuracies,
        clean_log_df=clean_log_df,
        representative_drift_log_df=latest_episode["drift_log_df"],
        episode_results_df=episode_results_df,
        drift_threshold=config.drift_threshold,
        output_dir=config.plots_dir,
        show=show_plots,
    )

    print("\nSaved review artifacts:")
    print(f"Clean prediction log: {config.clean_prediction_log_path}")
    print(f"Latest drift prediction log: {config.latest_drift_prediction_log_path}")
    print(f"Episode results log: {config.episode_log_path}")
    print(f"Bandit actions log: {config.action_log_path}")
    print(f"Model monitoring plot: {plot_paths['model_monitoring']}")
    print(f"Bandit learning plot: {plot_paths['bandit_learning']}")

    return {
        "model": model,
        "class_names": class_names,
        "epoch_losses": epoch_losses,
        "epoch_accuracies": epoch_accuracies,
        "clean_log_df": clean_log_df,
        "clean_indicators": clean_indicators,
        "episode_results_df": episode_results_df,
        "episode_details": episode_results,
        "drift_detected": bool(latest_episode["drift_detected"]),
        "drift_details": latest_metrics,
        "bandit_summary": latest_bandit_summary,
        "action_log_df": action_df,
        "final_action_values": bandit.action_values.copy(),
        "plot_paths": plot_paths,
    }


if __name__ == "__main__":
    run_pipeline()
