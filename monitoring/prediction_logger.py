from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def sequential_prediction_log(
    model: nn.Module,
    dataset: Dataset,
    class_names: List[str],
    device: torch.device,
    verbose: bool = True,
) -> pd.DataFrame:
    model.eval()
    records: List[Dict[str, float]] = []

    with torch.no_grad():
        for index in range(len(dataset)):
            image, _ = dataset[index]
            image_batch = image.unsqueeze(0).to(device)
            logits = model(image_batch)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            predicted_idx = int(np.argmax(probabilities))
            confidence = float(np.max(probabilities))
            entropy = float(-(probabilities * np.log(probabilities + 1e-12)).sum())

            if verbose:
                print(
                    f"Image {index:04d} | Predicted Class: {class_names[predicted_idx]} | "
                    f"Confidence: {confidence:.4f}"
                )

            records.append(
                {
                    "image_index": index,
                    "predicted_label": predicted_idx,
                    "predicted_class": class_names[predicted_idx],
                    "confidence_score": confidence,
                    "entropy": entropy,
                }
            )

    return pd.DataFrame(records)
