import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

DINO_MODEL = "facebook/dinov2-base"
DINO_SIZE = 224

class DINOv2Backbone(nn.Module):
    def __init__(self, fpn_layers):
        super().__init__()
        self.fpn_layers = fpn_layers
        self.dino = AutoModel.from_pretrained(DINO_MODEL)
        for p in self.dino.parameters():
            p.requires_grad_(False)
            
    @torch.no_grad()
    def forward(self, x):
        pv  = F.interpolate(x, size=(DINO_SIZE, DINO_SIZE), mode="bilinear", align_corners=False)
        out = self.dino(pixel_values=pv, output_hidden_states=True)
        return [out.hidden_states[i+1][:, 1:, :] for i in self.fpn_layers]
