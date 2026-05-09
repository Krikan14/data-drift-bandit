from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    learning_rate: float = 1e-3,
) -> Tuple[List[float], List[float]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    epoch_losses: List[float] = []
    epoch_accuracies: List[float] = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / max(total, 1)
        epoch_accuracy = correct / max(total, 1)
        epoch_losses.append(epoch_loss)
        epoch_accuracies.append(epoch_accuracy)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {epoch_loss:.4f} | Train Accuracy: {epoch_accuracy:.4f}"
        )

    return epoch_losses, epoch_accuracies


def adapt_model_on_drift(
    model: nn.Module,
    drifted_dataset: Dataset,
    device: torch.device,
    adaptation_steps: int = 1,
    batch_size: int = 64,
    learning_rate: float = 5e-4,
) -> None:
    loader = DataLoader(drifted_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    for step, (images, labels) in enumerate(loader):
        if step >= adaptation_steps:
            break

        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
