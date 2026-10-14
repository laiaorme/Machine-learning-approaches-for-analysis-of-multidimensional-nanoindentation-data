import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet34_Weights


class MultiResNet34(nn.Module):
    def __init__(self, num_classes, num_curves, use_pretrained=True, dropout_prob=0.5):
        """
        num_classes: number of output labels
        num_curves: how many curve images per sample
        use_pretrained: whether to load ImageNet pretrained weights
        dropout_prob: dropout probability before final classifier
        """
        super(MultiResNet34, self).__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if use_pretrained else None
        self.num_curves = num_curves
        # Create one ResNet34 backbone per curve
        self.resnets = nn.ModuleList([
            models.resnet34(weights=weights) for _ in range(self.num_curves)
        ])
        # Remove each model's final FC layer
        num_features = self.resnets[0].fc.in_features
        for m in self.resnets:
            m.fc = nn.Identity()

        self.dropout = nn.Dropout(dropout_prob)
        # Final classifier combines all features
        self.fc = nn.Linear(num_features * self.num_curves, num_classes)

    def forward(self, x):
        """
        x: tensor of shape (batch_size, num_curves, 3, H, W)
        """
        feats = []
        for i in range(self.num_curves):
            feats.append(self.resnets[i](x[:, i]))
        combined = torch.cat(feats, dim=1)
        out = self.dropout(combined)
        return self.fc(out)
