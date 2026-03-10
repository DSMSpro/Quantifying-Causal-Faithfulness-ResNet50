import torch
import torch.optim as optim
from tqdm import tqdm
import os

import src.config as config
from src.models.dual_head_resnet18 import DualHeadResNet18
from src.losses.integrity_loss import integrity_loss
from src.utils.dataloader import get_dataloaders
from src.utils.seed import set_seed


def train():

    set_seed()

    device = config.DEVICE
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders()

    model = DualHeadResNet18(num_classes=config.NUM_CLASSES).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    best_accuracy = 0

    os.makedirs("results/checkpoints", exist_ok=True)

    for epoch in range(config.EPOCHS):

        # ================= TRAINING =================
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        loop = tqdm(train_loader, leave=True)

        for images, labels in loop:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits, recon = model(images)

            loss, ce_loss, recon_loss = integrity_loss(
                logits,
                labels,
                recon,
                images,
                config.LAMBDA_RECON
            )

            # NaN protection
            if torch.isnan(loss):
                print("NaN detected — skipping batch")
                continue

            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loop.set_description(f"Epoch [{epoch+1}/{config.EPOCHS}]")
            loop.set_postfix(
                loss=loss.item(),
                ce=ce_loss.item(),
                recon=recon_loss.item(),
                acc=100 * correct / total
            )

        train_accuracy = 100 * correct / total

        # ================= VALIDATION =================
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                logits, _ = model(images)

                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_accuracy = 100 * val_correct / val_total

        print(f"\nEpoch {epoch+1}")
        print(f"Training Loss: {running_loss/len(train_loader):.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Accuracy: {val_accuracy:.2f}%\n")

        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(
                model.state_dict(),
                "results/checkpoints/integrity_model_best.pth"
            )
            print("Best model saved!\n")

    print("Training complete.")
    print(f"Best Validation Accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    train()