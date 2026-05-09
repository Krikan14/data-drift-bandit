from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


class EpsilonGreedyBandit:
    def __init__(self, n_actions: int, epsilon: float = 0.2) -> None:
        self.n_actions = n_actions
        self.epsilon = epsilon
        self.action_values = np.zeros(n_actions, dtype=np.float32)
        self.action_counts = np.zeros(n_actions, dtype=np.int32)

    def select_action(self) -> int:
        if np.random.rand() < self.epsilon:
            return int(np.random.randint(self.n_actions))
        return int(np.argmax(self.action_values))

    def update(self, action: int, reward: float) -> None:
        self.action_counts[action] += 1
        count = self.action_counts[action]
        current_value = self.action_values[action]
        self.action_values[action] = current_value + (reward - current_value) / count


class BanditActionLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict[str, float | int | str]] = []

    def log_action(
        self,
        step: int,
        selected_action: str,
        reward: float,
        drift_score: float,
        action_values: List[float] | None = None,
    ) -> None:
        self.records.append(
            {
                "step": step,
                "selected_action": selected_action,
                "reward": reward,
                "drift_score": drift_score,
                "action_values": "" if action_values is None else str([round(value, 4) for value in action_values]),
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.records,
            columns=["step", "selected_action", "reward", "drift_score", "action_values"],
        )

    def save(self) -> pd.DataFrame:
        action_df = self.to_dataframe()
        action_df.to_csv(self.log_path, index=False)
        return action_df

    def print_summary(self) -> None:
        if not self.records:
            print("Bandit action history is empty.")
            return

        print("\nBandit action history summary:")
        for record in self.records:
            print(
                f"Step {record['step']}: action={record['selected_action']}, "
                f"reward={record['reward']:+.1f}, drift_score={record['drift_score']:.4f}, "
                f"action_values={record['action_values']}"
            )
