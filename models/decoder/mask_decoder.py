import torch
import torch.nn as nn
from models.decoder.two_way_block import TwoWayBlock
from models.decoder.upsampler import ProgressiveUpsampler

CLIP_EMB_DIM = 512

class MaskDecoder(nn.Module):
    def __init__(self, dim, heads, depth):
        super().__init__()
        self.mask_tok = nn.Embedding(1, dim)
        self.iou_tok  = nn.Embedding(1, dim)
        self.txt_proj = nn.Linear(CLIP_EMB_DIM, dim)
        self.layers   = nn.ModuleList([TwoWayBlock(dim, heads) for _ in range(depth)])
        self.dyn_proj = nn.Linear(dim, dim)
        self.upsample = ProgressiveUpsampler(dim)
        self.iou_head = nn.Sequential(nn.Linear(dim,128), nn.GELU(), nn.Linear(128,1), nn.Sigmoid())
        self.norm_img = nn.LayerNorm(dim)

    def forward(self, img_feats, txt_emb):
        B, C, G, _ = img_feats.shape
        img = self.norm_img(img_feats.flatten(2).transpose(1,2))
        tok = torch.cat([
            self.mask_tok.weight.unsqueeze(0).expand(B,-1,-1),
            self.iou_tok.weight.unsqueeze(0).expand(B,-1,-1),
            self.txt_proj(txt_emb).unsqueeze(1),
        ], dim=1)
        for layer in self.layers:
            tok, img = layer(tok, img)
        mask_t = tok[:,0]; iou_t = tok[:,1]
        feat   = img.transpose(1,2).reshape(B, C, G, G)
        feat   = feat + feat * self.dyn_proj(mask_t).view(B,C,1,1)
        return self.upsample(feat), self.iou_head(iou_t)
