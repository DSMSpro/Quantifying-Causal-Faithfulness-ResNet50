import torch.nn as nn
import torchvision.models as models

class BaselineResNet50(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        model = models.resnet50(weights=None)

        model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(2048, num_classes)

        self.model = model

    def forward(self, x):
        return self.model(x)