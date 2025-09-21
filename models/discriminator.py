import torch.nn as nn
import torch.nn.utils.spectral_norm as spectral_norm

class PatchDiscriminator(nn.Module):
    def __init__(self, use_spectral=True):
        super().__init__()
        def block(in_c, out_c, norm=True):
            layers = [nn.Conv2d(in_c,out_c,4,2,1)]
            if use_spectral:
                layers[0] = spectral_norm(layers[0])
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        self.model = nn.Sequential(
            *block(3,64,False),
            *block(64,128),
            *block(128,256),
            nn.Conv2d(256,1,4,1,1)
        )

    def forward(self, x):
        return self.model(x)
