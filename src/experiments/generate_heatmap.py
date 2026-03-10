import torch
import matplotlib.pyplot as plt
from captum.attr import IntegratedGradients

from src.models.baseline_resnet18 import BaselineResNet18
from src.utils.dataloader import get_dataloaders
from src import config

device = config.DEVICE

# Load model
model = BaselineResNet18().to(device)
checkpoint = torch.load("results/baseline_model.pth", map_location=device)
model.load_state_dict(checkpoint)
model.eval()

# Load test data
_, test_loader = get_dataloaders()

images, labels = next(iter(test_loader))
image = images[0].unsqueeze(0).to(device)
label = labels[0].item()

# Integrated Gradients
ig = IntegratedGradients(model)

attr = ig.attribute(image, target=label)

attr = attr.squeeze().cpu()

# Normalize
attr = (attr - attr.min()) / (attr.max() - attr.min())

plt.imshow(attr.permute(1,2,0))
plt.title("Integrated Gradients Heatmap")
plt.axis("off")

plt.savefig("heatmap.png", bbox_inches="tight")

print("Heatmap saved as heatmap.png")