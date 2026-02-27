import torch
import torch.optim as optim
from tqdm import tqdm
import config
from models.dual_head_resnet50 import DualHeadResNet50
from losses.integrity_loss import integrity_loss
from utils.dataloader import get_dataloaders
from utils.seed import set_seed


def train():

    set_seed()

    device = config.DEVICE

    train_loader, test_loader = get_dataloaders()

    model = DualHeadResNet50().to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    for epoch in range(config.EPOCHS):

        model.train()
        running_loss = 0

        for images, labels in tqdm(train_loader):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits, recon = model(images)

            loss, ce_loss, rec_loss = integrity_loss(
                logits,
                labels,
                recon,
                images,
                config.LAMBDA_RECON
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1} Loss: {running_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), "results/checkpoints/integrity_model.pth")


if __name__ == "__main__":
    train()