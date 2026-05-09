from typing import Dict

import torch.nn as nn
from torch.utils.data import Dataset

from models.train_model import adapt_model_on_drift


ACTION_NAMES: Dict[int, str] = {
    0: "Alert",
    1: "Delay intervention",
    2: "Trigger retraining",
}


def apply_action(
    action: int,
    model: nn.Module,
    drifted_dataset: Dataset,
    device,
) -> str:
    if action == 0:
        return "Alert raised for model monitoring team."
    if action == 1:
        return "Intervention delayed; monitoring continues."
    if action == 2:
        adapt_model_on_drift(model=model, drifted_dataset=drifted_dataset, device=device)
        return "Retraining trigger simulated with short adaptation on drifted data."
    raise ValueError(f"Unknown action: {action}")
