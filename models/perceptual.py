import torch
import torch.nn as nn
from torchvision import models

class VGGPerceptual(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights='IMAGENET1K_V1').features
        self.slice = nn.Sequential(*list(vgg)[:16])
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.slice(x)
