import torch
import torch.nn as nn
import torchvision.models as models


class DualHeadResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super(DualHeadResNet18, self).__init__()

        self.backbone = models.resnet18(weights=None)

        # Modify for CIFAR-10
        self.backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.backbone.maxpool = nn.Identity()

        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.classifier = nn.Linear(num_features, num_classes)

        self.reconstruction_head = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Linear(128, 3 * 32 * 32)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        features = self.backbone(x)

        logits = self.classifier(features)

        recon = self.reconstruction_head(features)
        recon = recon.view(-1, 3, 32, 32)

        return logits, recon