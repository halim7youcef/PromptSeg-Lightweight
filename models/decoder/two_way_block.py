import torch
import torch.nn as nn

class TwoWayBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(dim); self.n2 = nn.LayerNorm(dim); self.n3 = nn.LayerNorm(dim)
        self.n4 = nn.LayerNorm(dim); self.n5 = nn.LayerNorm(dim)
        self.sa  = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.t2i = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.i2t = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff_t = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim))
        self.ff_i = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim))

    def forward(self, tok, img):
        t   = self.n1(tok)
        tok = tok + self.sa(t, t, t)[0]
        tok = tok + self.t2i(self.n2(tok), img, img)[0]
        tok = tok + self.ff_t(self.n3(tok))
        img = img + self.i2t(self.n4(img), tok, tok)[0]
        img = img + self.ff_i(self.n5(img))
        return tok, img
