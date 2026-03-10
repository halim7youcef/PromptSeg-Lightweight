import torch
import torch.nn.functional as F

def compute_iou_per_sample(logits, masks, thr=0.5):
    """
    Returns per-sample IoU tensor of shape (B,).
    Both logits and masks are expected to be on the same device.
    """
    probs = torch.sigmoid(F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False))
    pred = (probs > thr).float()
    target = (masks > 0.5).float()
    inter = (pred * target).sum((1,2,3))
    union = (pred + target).clamp(0,1).sum((1,2,3))
    iou = inter / union.clamp(min=1e-6)
    return iou

def compute_iou(logits, masks, thr=0.5):
    """
    Returns a scalar mean IoU (float) for logging/validation.
    """
    iou_per = compute_iou_per_sample(logits, masks, thr=thr)
    return float(iou_per.mean().item())
