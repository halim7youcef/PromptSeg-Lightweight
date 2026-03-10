import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel

CLIP_MODEL = "openai/clip-vit-base-patch16"

class CLIPTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        clip = CLIPModel.from_pretrained(CLIP_MODEL)
        self.txt_model = clip.text_model
        self.txt_proj  = clip.text_projection
        for p in self.txt_model.parameters():
            p.requires_grad_(False)
        for p in self.txt_proj.parameters():
            p.requires_grad_(False)
            
    @torch.no_grad()
    def forward(self, input_ids, attn_mask):
        out = self.txt_model(input_ids=input_ids, attention_mask=attn_mask)
        return F.normalize(self.txt_proj(out.last_hidden_state[:,0,:]), dim=-1)
