from dataclasses import asdict

from config import DEFAULT_CONFIG
from experiments.run_pipeline import run_pipeline


def main() -> None:
    results = run_pipeline(config=DEFAULT_CONFIG)
    drift_details = results["drift_details"]
    bandit_summary = results["bandit_summary"]
    episode_results_df = results["episode_results_df"]

    print("\nKey outputs:")
    print(f"Drift metrics: {asdict(drift_details)}")
    print(f"Drift score: {drift_details.drift_score:.4f}")
    print(f"Selected bandit action: {bandit_summary['action_name']}")
    print(f"Reward update: {bandit_summary['reward']:+.1f}")
    print(f"Final bandit action values: {bandit_summary['updated_values']}")
    print("\nLearning progression:")
    print(
        episode_results_df[
            ["episode", "action_name", "reward", "drift_score", "value_alert", "value_delay", "value_retrain"]
        ].to_string(index=False)
    )
    print("\nOpen dashboard with: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
