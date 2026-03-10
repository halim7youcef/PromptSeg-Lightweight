import subprocess
import json, random
import numpy as np
from pathlib import Path
from datasets import load_dataset
from PIL import Image
from pycocotools import mask as coco_mask
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from augment import get_aug_pipeline

OUTPUT_DIR         = Path("refcoco_segmentation_dataset")
MIN_MASK_AREA_FRAC = 0.001
SAVE_CROPS         = True
IMG_SIZE           = (512, 512)
AUGMENT            = True
AUG_COPIES         = 2
SEED               = 42

random.seed(SEED)
np.random.seed(SEED)

def rle_to_mask(rle):
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode()
    return coco_mask.decode({"counts": counts, "size": list(rle["size"])}).astype(np.uint8) * 255

def mask_to_pil(mask_np, target_size):
    return Image.fromarray(mask_np).resize(target_size, Image.NEAREST)

aug_pipeline = get_aug_pipeline()

def save_pair(img_arr, mask_arr, sid, suffix=""):
    img_p  = OUTPUT_DIR / "images" / f"{sid}{suffix}.jpg"
    mask_p = OUTPUT_DIR / "masks"  / f"{sid}{suffix}.png"
    Image.fromarray(img_arr).save(img_p,  "JPEG", quality=90)
    Image.fromarray(mask_arr).save(mask_p, "PNG")

    crop_p = None
    if SAVE_CROPS:
        rows_, cols_ = np.any(mask_arr > 128, axis=1), np.any(mask_arr > 128, axis=0)
        if rows_.any() and cols_.any():
            y0, y1 = int(np.where(rows_)[0][0]),  int(np.where(rows_)[0][-1])
            x0, x1 = int(np.where(cols_)[0][0]),  int(np.where(cols_)[0][-1])
            if x1 > x0 and y1 > y0:
                crop_p = OUTPUT_DIR / "crops" / f"{sid}{suffix}.jpg"
                Image.fromarray(img_arr).crop((x0, y0, x1, y1)).save(crop_p, "JPEG", quality=85)

    return (str(img_p.relative_to(OUTPUT_DIR)),
            str(mask_p.relative_to(OUTPUT_DIR)),
            str(crop_p.relative_to(OUTPUT_DIR)) if crop_p else None)

def main():
    for d in ["images", "masks", "crops", "annotations"]:
        (OUTPUT_DIR / d).mkdir(parents=True, exist_ok=True)

    print("📡 Loading moondream/refcoco-m — full dataset ...")
    ds = load_dataset("moondream/refcoco-m", split="validation")
    print(f"✅ Loaded {len(ds)} image records")

    records = []
    skipped = {"bad_image": 0, "tiny_mask": 0, "no_sentences": 0, "bad_rle": 0}

    for row in tqdm(ds, desc="Images", unit="img", total=len(ds)):
        try:
            pil_img = row["image"].convert("RGB")
            orig_w, orig_h = pil_img.size
            assert orig_w > 0 and orig_h > 0
        except Exception:
            skipped["bad_image"] += 1
            continue

        img_resized = np.array(pil_img.resize(IMG_SIZE, Image.LANCZOS))
        image_id    = row["image_id"]

        for inst in row.get("samples", []):
            sentences = [s.strip().rstrip(".").lower() for s in inst.get("sentences", []) if s.strip()]
            if not sentences:
                skipped["no_sentences"] += 1
                continue

            try:
                mask_np = rle_to_mask(inst["mask"])
            except Exception:
                skipped["bad_rle"] += 1
                continue

            if mask_np.sum() / 255 / (orig_w * orig_h) < MIN_MASK_AREA_FRAC:
                skipped["tiny_mask"] += 1
                continue

            mask_resized = np.array(mask_to_pil(mask_np, IMG_SIZE))
            inst_id      = inst["id"]
            sid          = f"{image_id}_{inst_id}"

            bx, by, bw, bh = inst["bbox"]
            bbox_norm = {
                "x":      round(bx / orig_w, 6), "y":      round(by / orig_h, 6),
                "width":  round(bw / orig_w, 6), "height": round(bh / orig_h, 6),
            }
            base_rec = {
                "prompts":        sentences,
                "category":       inst.get("category", ""),
                "supercategory":  inst.get("supercategory", ""),
                "bbox_norm":      bbox_norm,
                "mask_area_frac": round(mask_np.sum() / 255 / (orig_w * orig_h), 6),
                "image_size":     {"width": IMG_SIZE[0], "height": IMG_SIZE[1]},
            }

            ip, mp, cp = save_pair(img_resized, mask_resized, sid)
            records.append({**base_rec, "sample_id": sid,
                            "image_path": ip, "mask_path": mp, "crop_path": cp})

            if AUGMENT:
                for aug_i in range(AUG_COPIES):
                    aug = aug_pipeline(image=img_resized, mask=mask_resized)
                    ai, am = aug["image"], aug["mask"]
                    if am.sum() / 255 / (IMG_SIZE[0] * IMG_SIZE[1]) < MIN_MASK_AREA_FRAC:
                        continue
                    suffix = f"_aug{aug_i}"
                    ip2, mp2, cp2 = save_pair(ai, am, sid, suffix)
                    records.append({**base_rec, "sample_id": sid + suffix,
                                    "image_path": ip2, "mask_path": mp2, "crop_path": cp2})

    out_json = OUTPUT_DIR / "annotations" / "refcoco_segmentation.json"
    with open(out_json, "w") as f:
        json.dump(records, f, indent=2)

    total_prompts = sum(len(r["prompts"]) for r in records)
    base_records  = [r for r in records if "aug" not in r["sample_id"]]
    aug_records   = [r for r in records if "aug"     in r["sample_id"]]

    print(f"\n✅ Done!")
    print(f"   Base instances  : {len(base_records):,}")
    print(f"   Augmented copies: {len(aug_records):,}")
    print(f"   Total records   : {len(records):,}")
    print(f"   Total prompts   : {total_prompts:,}")
    print(f"   Skipped         : {skipped}")
    print(f"   Annotation JSON : {out_json}")

if __name__ == "__main__":
    main()
