# Detection and Mitigation of Performance Degradation in Deployed Machine Learning Models Using Bandit Reinforcement Learning

This project demonstrates a deployed-machine-learning monitoring system. A CNN classifier is trained on CIFAR-10, deployment predictions are monitored for confidence and entropy, synthetic image drift is introduced over repeated episodes, and an epsilon-greedy bandit learns which corrective action receives the best reward over time.

The final review version includes both an experiment pipeline and a Streamlit dashboard.

## Project Structure

```text
project_root/
|-- bandit/
|   |-- actions.py
|   `-- bandit_agent.py
|-- dashboard/
|   `-- app.py
|-- data/
|   |-- drift_simulation.py
|   `-- load_data.py
|-- experiments/
|   `-- run_pipeline.py
|-- models/
|   |-- cnn_model.py
|   `-- train_model.py
|-- monitoring/
|   |-- drift_detection.py
|   |-- feature_extraction.py
|   `-- prediction_logger.py
|-- results/
|   |-- logs/
|   `-- plots/
|-- visualization/
|   `-- plots.py
|-- config.py
|-- main.py
|-- run_dashboard.py
|-- requirements.txt
`-- README.md
```

## What the System Does

- Trains a CNN image classifier on CIFAR-10.
- Simulates deployment predictions and logs image-level confidence and entropy.
- Tracks behavioral indicators such as mean confidence, mean entropy, and class distribution.
- Simulates repeated drift events with changing brightness, Gaussian noise, and blur.
- Computes a combined drift score:

```text
0.4 * confidence_drop + 0.4 * entropy_increase + 0.2 * anomaly_ratio
```

- Confirms drift when `drift_score > drift_threshold`.
- Uses one persistent epsilon-greedy bandit across all drift episodes.
- Updates bandit action-value estimates from rewards over repeated events.
- Saves logs and figures for review.
- Displays a Streamlit monitoring dashboard.

## Corrective Actions

The bandit chooses among:

- `Alert`
- `Delay intervention`
- `Trigger retraining`

The same bandit agent is reused across episodes, so its action preferences evolve as rewards are observed.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full experiment:

```bash
python main.py
```

Open the dashboard after the experiment finishes:

```bash
streamlit run dashboard/app.py
```

Or:

```bash
python run_dashboard.py
```

## Review Mode

`config.py` is set up for a practical final-review run:

- `review_mode = True`
- `epochs = 3`
- `train_size = 3000`
- `test_size = 300`
- `drift_episodes = 6`
- `drift_threshold = 0.02`
- `verbose_predictions = False`

These settings keep the demo manageable while still showing confirmed drift episodes, non-zero rewards, and the full monitoring and bandit-learning loop.

## Generated Artifacts

After running `python main.py`, the project writes:

```text
results/logs/bandit_actions.csv
results/logs/episode_results.csv
results/logs/clean_predictions.csv
results/logs/latest_drift_predictions.csv
results/plots/model_monitoring.png
results/plots/bandit_learning.png
```

These files power the dashboard and provide evidence for the project review.

## Dashboard Sections

The Streamlit dashboard shows:

- Sidebar controls for filtering by episode range, action, and drift-confirmed episodes
- Overall system status: stable, warning, or drift detected
- Latest drift score and threshold
- Latest selected action, reward, cumulative reward, and positive reward count
- Best learned action
- Mean confidence and entropy before vs after drift
- Reward over episodes
- Drift score and severity over episodes
- Bandit action-value estimates over episodes
- Selected action history
- Prediction confidence logs
- Saved review figures
- Raw experiment tables

## Suggested Review Explanation

This project treats drift mitigation as an adaptive decision problem. The CNN represents the deployed model. The monitoring layer detects behavioral degradation using confidence, entropy, and anomaly ratio. Each drift episode represents a new deployment condition. The bandit chooses a corrective action and receives a reward based on action usefulness and whether the action reduces drift severity. Over repeated episodes, the bandit updates its action-value estimates, demonstrating reinforcement learning behavior rather than a single one-off decision.
