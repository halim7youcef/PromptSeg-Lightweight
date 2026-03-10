import torch
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt

def focal_loss(logits, targets, alpha=0.8, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (alpha * (1-torch.exp(-bce))**gamma * bce).mean()

def dice_loss(logits, targets, eps=1e-6):
    p = torch.sigmoid(logits).flatten(1); t = targets.flatten(1)
    return (1-(2*(p*t).sum(1)+eps)/(p.sum(1)+t.sum(1)+eps)).mean()

def boundary_loss(logits, targets):
    with torch.no_grad():
        t_np   = targets.squeeze(1).cpu().numpy()
        weight = np.zeros_like(t_np, dtype=np.float32)
        for i in range(t_np.shape[0]):
            m = (t_np[i]>0.5).astype(np.float32)
            dist = distance_transform_edt(m) + distance_transform_edt(1-m)
            weight[i] = np.exp(-dist/5.0)
        weight = torch.from_numpy(weight).unsqueeze(1).to(logits.device)
    return (weight * F.binary_cross_entropy_with_logits(logits, targets, reduction="none")).mean()

def seg_loss(logits, masks):
    m = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")
    return focal_loss(logits,m)*2.0 + dice_loss(logits,m) + boundary_loss(logits,m)*0.5
