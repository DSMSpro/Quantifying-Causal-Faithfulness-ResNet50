import torch
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
import os

import src.config as config
from src.models.baseline_resnet18 import BaselineResNet18
from src.utils.dataloader import get_dataloaders
from src.utils.seed import set_seed


def train():

    set_seed()

    device = config.DEVICE
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders()

    model = BaselineResNet18(num_classes=config.NUM_CLASSES).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    best_accuracy = 0

    os.makedirs("results/checkpoints", exist_ok=True)

    for epoch in range(config.EPOCHS):

        model.train()
        running_loss = 0
        correct = 0
        total = 0

        loop = tqdm(train_loader, leave=True)

        for images, labels in loop:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loop.set_description(f"Epoch [{epoch+1}/{config.EPOCHS}]")
            loop.set_postfix(
                loss=loss.item(),
                acc=100 * correct / total
            )

        train_accuracy = 100 * correct / total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_accuracy = 100 * val_correct / val_total

        print(f"\nEpoch {epoch+1}")
        print(f"Training Loss: {running_loss/len(train_loader):.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Accuracy: {val_accuracy:.2f}%\n")

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(
                model.state_dict(),
                "results/checkpoints/baseline_model_best.pth"
            )
            print("Best baseline model saved!\n")

    print("Training complete.")
    print(f"Best Validation Accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    train()