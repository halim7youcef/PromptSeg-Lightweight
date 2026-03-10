import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
from models.prompt_seg_model import PromptSegModel
from data.dataset import RefCOCOSegDataset
from training.trainer import tokenize
import json
from pathlib import Path

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 512
DATASET_DIR = Path("refcoco_segmentation_dataset")

def validate(model, val_set):
    model.eval()
    ious = []
    precisions = []
    recalls = []
    prompt_lengths = []
    records = []

    for s in tqdm(val_set.samples):
        img = Image.open(DATASET_DIR / s["image_path"]).convert("RGB")
        mask = Image.open(DATASET_DIR / s["mask_path"]).convert("L")
        img_t = RefCOCOSegDataset._base_tf(img).unsqueeze(0).to(DEVICE)
        gt = RefCOCOSegDataset._mask_tf(mask).unsqueeze(0)
        gt = F.interpolate(gt.float(), size=(IMG_SIZE, IMG_SIZE), mode="nearest")[0,0]
        ids, attn = tokenize([s["prompt"]])

        with torch.no_grad():
            logits, _ = model(img_t, ids, attn)

        pred = torch.sigmoid(
            F.interpolate(logits, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        )[0,0].cpu()

        pred_bin = (pred > 0.5).float()
        inter = (pred_bin * gt).sum()
        union = pred_bin.sum() + gt.sum() - inter
        iou = (inter / (union + 1e-6)).item()
        precision = (inter / (pred_bin.sum() + 1e-6)).item()
        recall = (inter / (gt.sum() + 1e-6)).item()

        ious.append(iou)
        precisions.append(precision)
        recalls.append(recall)
        prompt_lengths.append(len(s["prompt"].split()))
        records.append((iou, s))

    ious = np.array(ious)
    print("===== Dataset Benchmark =====")
    print(f"Samples evaluated: {len(ious)}")
    print(f"Mean IoU: {ious.mean():.4f}")
    print(f"Median IoU: {np.median(ious):.4f}")
    print(f"IoU@0.5: {(ious>0.5).mean()*100:.2f}%")
    print(f"Mean Precision: {np.mean(precisions):.4f}")
    print(f"Mean Recall: {np.mean(recalls):.4f}")

    return records, prompt_lengths, ious

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark PromptSeg model on the eval dataset.")
    parser.add_argument("--annotation_json", type=str,
                        default="refcoco_segmentation_dataset/annotations/refcoco_segmentation.json",
                        help="Path to annotations JSON")
    parser.add_argument("--data_dir", type=str,
                        default="refcoco_segmentation_dataset",
                        help="Root dataset directory")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (.pt). Omit to run with random weights.")
    args = parser.parse_args()

    from data.dataset import RefCOCOSegDataset
    val_set = RefCOCOSegDataset(annotation_json=args.annotation_json,
                                root_dir=args.data_dir, augment=False)

    model = PromptSegModel().to(DEVICE)
    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE, weights_only=True))
    else:
        print("Warning: no checkpoint provided — running with random weights.")

    records, prompt_lengths, ious = validate(model, val_set)
