import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_SIZE = 128

class ProgressiveUpsampler(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 16x16 -> 32 -> 64 -> MASK_SIZE(128)
        self.up1  = nn.Sequential(nn.ConvTranspose2d(dim, 128, 2, 2), nn.GroupNorm(16,128), nn.GELU())
        self.up2  = nn.Sequential(nn.ConvTranspose2d(128,  64, 2, 2), nn.GroupNorm( 8, 64), nn.GELU())
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        x = self.up1(x); x = self.up2(x)
        return self.head(F.interpolate(x, size=MASK_SIZE, mode="bilinear", align_corners=False))
