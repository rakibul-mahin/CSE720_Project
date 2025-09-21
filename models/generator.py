import torch.nn as nn
from torchvision.models import mobilenet_v2
from .transformer import TransformerBottleneck, ColorTokenAttention

class ColorFormerUNet(nn.Module):
    def __init__(self, num_tokens=16, embed_dim=256):
        super().__init__()
        base = mobilenet_v2(weights='IMAGENET1K_V1').features
        # Add a 1->3 channel converter for L input
        self.input_conv = nn.Conv2d(1, 3, 1, bias=False)
        self.encoder = nn.Sequential(*list(base.children())[:-1])
        # Add dimension reduction from 320 to embed_dim
        self.dim_reduce = nn.Conv2d(320, embed_dim, 1)
        self.bottleneck = TransformerBottleneck(embed_dim, depth=2)
        self.color_attn = ColorTokenAttention(num_tokens, embed_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim,128,4,2,1), nn.ReLU(),
            nn.ConvTranspose2d(128,64,4,2,1), nn.ReLU(),
            nn.ConvTranspose2d(64,32,4,2,1), nn.ReLU(),
            nn.ConvTranspose2d(32,16,4,2,1), nn.ReLU(),
            nn.ConvTranspose2d(16,8,4,2,1), nn.ReLU(),
            nn.Conv2d(8,2,3,1,1), nn.Tanh()
        )

    def forward(self, L):
        # Convert 1-channel L to 3-channel input for MobileNetV2
        L_3ch = self.input_conv(L)
        feats = self.encoder(L_3ch)
        # Reduce dimensions from 1280 to embed_dim
        feats = self.dim_reduce(feats)
        feats = self.bottleneck(feats)
        feats = self.color_attn(feats)
        out_ab = self.decoder(feats)
        return out_ab

    def init_tokens(self, token_tensor):
        self.color_attn.init_tokens(token_tensor)

