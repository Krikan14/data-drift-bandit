from pathlib import Path
import random
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_datasets(
    data_root: str = "data",
    train_size: int = 8000,
    test_size: int = 1200,
    batch_size: int = 128,
) -> Tuple[DataLoader, Dataset, List[str]]:
    transform = transforms.ToTensor()
    root = Path(data_root)

    train_dataset = datasets.CIFAR10(root=str(root), train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root=str(root), train=False, download=True, transform=transform)

    train_subset = Subset(train_dataset, list(range(train_size)))
    test_subset = Subset(test_dataset, list(range(test_size)))
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)

    return train_loader, test_subset, train_dataset.classes
