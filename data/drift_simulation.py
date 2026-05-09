from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass(frozen=True)
class DriftScenario:
    brightness_factor: float
    noise_std: float
    blur_kernel_size: int


class DriftedDataset(Dataset):
    def __init__(
        self,
        base_dataset: Dataset,
        brightness_factor: float = 1.35,
        noise_std: float = 0.12,
        blur_kernel_size: int = 5,
    ) -> None:
        self.base_dataset = base_dataset
        self.brightness_factor = brightness_factor
        self.noise_std = noise_std
        self.blur = transforms.GaussianBlur(kernel_size=blur_kernel_size, sigma=(0.1, 1.5))

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        image, label = self.base_dataset[index]
        drifted = torch.clamp(image * self.brightness_factor, 0.0, 1.0)
        drifted = torch.clamp(drifted + torch.randn_like(drifted) * self.noise_std, 0.0, 1.0)
        drifted = self.blur(drifted)
        return drifted, label


def create_drifted_dataset(
    base_dataset: Dataset,
    brightness_factor: float = 1.35,
    noise_std: float = 0.12,
    blur_kernel_size: int = 5,
) -> DriftedDataset:
    return DriftedDataset(
        base_dataset=base_dataset,
        brightness_factor=brightness_factor,
        noise_std=noise_std,
        blur_kernel_size=blur_kernel_size,
    )


def build_drift_scenarios(num_episodes: int) -> List[DriftScenario]:
    """Create progressively different drift settings for repeated deployment episodes."""
    scenarios: List[DriftScenario] = []
    blur_options = [3, 5, 7, 9]

    for episode in range(num_episodes):
        brightness = min(1.15 + 0.06 * episode, 1.55)
        noise = min(0.05 + 0.02 * episode, 0.18)
        blur_kernel = blur_options[min(episode, len(blur_options) - 1)]
        scenarios.append(
            DriftScenario(
                brightness_factor=brightness,
                noise_std=noise,
                blur_kernel_size=blur_kernel,
            )
        )

    return scenarios
