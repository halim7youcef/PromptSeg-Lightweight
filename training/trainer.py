import math
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from transformers import CLIPTokenizer
from training.losses import seg_loss
from training.metrics import compute_iou_per_sample, compute_iou

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_MODEL = "openai/clip-vit-base-patch16"
tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL)

def tokenize(prompts):
    t = tokenizer(list(prompts), padding=True, truncation=True, max_length=77, return_tensors="pt")
    return t["input_ids"].to(DEVICE), t["attention_mask"].to(DEVICE)

def train(model, train_loader, val_loader, epochs=20, warmup_epochs=2, lr=2e-4):
    optimizer = torch.optim.AdamW([
        {"params": model.fpn.parameters(),     "lr": lr * 0.5},
        {"params": model.decoder.parameters(), "lr": lr},
    ], weight_decay=1e-2, betas=(0.9, 0.999))

    total_steps  = epochs * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler    = torch.cuda.amp.GradScaler(enabled=(DEVICE=="cuda"))
    
    history  = {"train_loss":[], "val_loss":[], "val_iou":[], "val_iou_thresh":[]}
    best_iou = 0.0

    print(f"✅ Optimizer — {len(train_loader)} steps/epoch  epochs={epochs}")

    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Ep {epoch:>2}/{epochs} [train]", leave=False):
            imgs  = batch["image"].to(DEVICE, non_blocking=True)
            masks = batch["mask"].to(DEVICE,  non_blocking=True)
            ids, attn = tokenize(batch["prompt"])

            with torch.amp.autocast("cuda", enabled=(DEVICE=="cuda")):
                logits, iou_pred = model(imgs, ids, attn)
                loss_seg   = seg_loss(logits, masks)

                true_iou_per_sample = compute_iou_per_sample(logits.detach(), masks)
                loss_iou = F.mse_loss(iou_pred.squeeze(1), true_iou_per_sample)

                loss = loss_seg + 0.1 * loss_iou

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            scheduler.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = val_iou = 0.0; all_ious = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Ep {epoch:>2}/{epochs} [val]  ", leave=False):
                imgs  = batch["image"].to(DEVICE, non_blocking=True)
                masks = batch["mask"].to(DEVICE,  non_blocking=True)
                ids, attn = tokenize(batch["prompt"])
                with torch.amp.autocast("cuda", enabled=(DEVICE=="cuda")):
                    logits, _ = model(imgs, ids, attn)
                val_loss += seg_loss(logits, masks).item()
                iou = compute_iou(logits, masks)
                val_iou += iou; all_ious.append(iou)

        val_loss /= len(val_loader); val_iou /= len(val_loader)
        val_iou_thresh = float(np.mean([i > 0.5 for i in all_ious]))

        history["train_loss"].append(train_loss); history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou);       history["val_iou_thresh"].append(val_iou_thresh)

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), "prompt_seg_best.pt")

        print(f"Ep {epoch:>3}/{epochs}  train={train_loss:.4f}  val={val_loss:.4f}  "
              f"iou={val_iou:.4f}  iou@0.5={val_iou_thresh:.2%}  lr={scheduler.get_last_lr()[0]:.2e}")

    torch.save(model.state_dict(), "prompt_seg_final.pt")
    print(f"\n✅ Done — best val IoU: {best_iou:.4f}")
    return history
