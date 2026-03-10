import torch
import torch.nn as nn
from transformers import SamModel

from models.backbone.dino import DINOv2Backbone
from models.backbone.clip_text import CLIPTextEncoder
from models.neck.fpn import FPNNeck
from models.decoder.mask_decoder import MaskDecoder
from models.sam_transfer import transfer_sam_weights

DINO_DIM = 768
PATCH_GRID = 16
FPN_LAYERS = [3, 6, 9, 11]
DECODER_DIM = 256
NUM_HEADS = 8
DECODER_DEPTH = 3
SAM_MODEL = "facebook/sam-vit-base"

class PromptSegModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        print("⬇  Loading DINOv2-base ...")
        self.visual_encoder = DINOv2Backbone(FPN_LAYERS)
        
        print("⬇  Loading CLIP text encoder ...")
        self.text_encoder = CLIPTextEncoder()
        
        self.fpn = FPNNeck(DINO_DIM, DECODER_DIM, PATCH_GRID, num_layers=len(FPN_LAYERS))
        self.decoder = MaskDecoder(DECODER_DIM, NUM_HEADS, DECODER_DEPTH)
        
        print("⬇  Loading SAM-base for decoder init ...")
        sam = SamModel.from_pretrained(SAM_MODEL)
        n = transfer_sam_weights(self.decoder, sam.mask_decoder)
        print(f"   Total SAM params transferred: {n}")
        del sam
        torch.cuda.empty_cache()
        
    def forward(self, images, input_ids, attn_mask):
        vis_feats = self.visual_encoder(images)
        txt_emb   = self.text_encoder(input_ids, attn_mask)
        fpn_out   = self.fpn(vis_feats)
        return self.decoder(fpn_out, txt_emb)
