import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from training.trainer import tokenize
from data.dataset import RefCOCOSegDataset
from pathlib import Path

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_DIR = Path("refcoco_segmentation_dataset")
IMG_SIZE = 512

def show_example(model, sample, iou_score):
    img = Image.open(DATASET_DIR / sample["image_path"]).convert("RGB")
    mask = Image.open(DATASET_DIR / sample["mask_path"]).convert("L")

    img_t = RefCOCOSegDataset._base_tf(img).unsqueeze(0).to(DEVICE)
    gt = RefCOCOSegDataset._mask_tf(mask).unsqueeze(0)
    gt = F.interpolate(gt.float(), size=(IMG_SIZE, IMG_SIZE), mode="nearest")[0,0]

    ids, attn = tokenize([sample["prompt"]])

    with torch.no_grad():
        logits, _ = model(img_t, ids, attn)

    pred = torch.sigmoid(
        F.interpolate(logits, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    )[0,0].cpu()

    pred_bin = (pred > 0.5).float()
    inv_m = torch.tensor([0.485,0.456,0.406]).view(3,1,1)
    inv_s = torch.tensor([0.229,0.224,0.225]).view(3,1,1)

    rgb = (img_t[0].cpu()*inv_s + inv_m).permute(1,2,0).clamp(0,1).numpy()
    overlay = rgb.copy()
    color = np.array([1.0, 0.2, 0.2])
    mask_np = pred_bin.numpy() > 0
    overlay[mask_np] = overlay[mask_np]*0.35 + color*0.65

    plt.figure(figsize=(9,3))

    plt.subplot(1,3,1)
    plt.imshow(rgb)
    plt.title("Image")
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.imshow(gt.numpy(), cmap="gray")
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.imshow(overlay)
    plt.title(f"Prediction (IoU={iou_score:.3f})")
    plt.axis("off")

    plt.suptitle(sample["prompt"], fontsize=11)
    plt.show()
