import torch
import torch.nn as nn

class FPNNeck(nn.Module):
    def __init__(self, in_dim, out_dim, grid, num_layers=4):
        super().__init__()
        self.grid    = grid
        self.lateral = nn.ModuleList([nn.Conv2d(in_dim, out_dim, 1) for _ in range(num_layers)])
        self.smooth  = nn.ModuleList([
            nn.Sequential(nn.Conv2d(out_dim, out_dim, 3, padding=1), nn.GELU())
            for _ in range(num_layers)
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(out_dim*num_layers, out_dim, 1),
            nn.GroupNorm(32, out_dim), nn.GELU(),
        )

    def forward(self, layer_feats):
        maps = []
        for feat, lat, smo in zip(layer_feats, self.lateral, self.smooth):
            B, N, C = feat.shape
            x = feat.transpose(1,2).reshape(B, C, self.grid, self.grid)
            maps.append(smo(lat(x)))
        return self.fuse(torch.cat(maps, dim=1))
