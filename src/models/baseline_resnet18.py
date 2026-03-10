import torch
import torch.nn as nn
import torchvision.models as models


class BaselineResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super(BaselineResNet18, self).__init__()

        self.model = models.resnet18(weights=None)

        # Modify for CIFAR-10
        self.model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.model.maxpool = nn.Identity()

        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.model(x)