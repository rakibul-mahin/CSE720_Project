import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads=4, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim*mlp_ratio),
            nn.GELU(),
            nn.Linear(dim*mlp_ratio, dim),
        )

    def forward(self, x):
        h = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x

class TransformerBottleneck(nn.Module):
    def __init__(self, dim=256, depth=2):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(dim) for _ in range(depth)])

    def forward(self, x):
        B,C,H,W = x.shape
        x = x.flatten(2).permute(0,2,1)  # (B,HW,C)
        for blk in self.blocks:
            x = blk(x)
        x = x.permute(0,2,1).reshape(B,C,H,W)
        return x

class ColorTokenAttention(nn.Module):
    def __init__(self, num_tokens=16, dim=256):
        super().__init__()
        # Random init by default
        self.tokens = nn.Parameter(torch.randn(num_tokens, 2))  # 2D for ab channels
        # Project 2D tokens to dim dimensions
        self.token_proj = nn.Linear(2, dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)

    def init_tokens(self, token_tensor):
        with torch.no_grad():
            self.tokens.data = token_tensor.to(self.tokens.device)

    def forward(self, x):
        B,C,H,W = x.shape
        x_flat = x.flatten(2).permute(0,2,1)  # (B,HW,C)
        # Project 2D tokens to dim dimensions
        tokens = self.token_proj(self.tokens)  # (num_tokens, dim)
        tokens = tokens.unsqueeze(0).expand(B,-1,-1)  # (B, num_tokens, dim)
        # Cross attention: tokens attend to x_flat
        out,_ = self.cross_attn(tokens, x_flat, x_flat)
        # Average over tokens and reshape back
        out = out.mean(1).unsqueeze(-1).unsqueeze(-1).expand(B,C,H,W)
        return out
