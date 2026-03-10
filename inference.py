import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPTokenizer
from models.prompt_seg_model import PromptSegModel
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np

IMG_SIZE = 512

def main():
    parser = argparse.ArgumentParser(description="Run inference with PromptSeg model.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image.")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for segmentation.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (.pt).")
    parser.add_argument("--output", type=str, default="output.png", help="Path to save output prediction mask.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Initialize process components
    print("Initialize model...")
    model = PromptSegModel().to(device)

    if args.checkpoint:
        print(f"Loading checkpoint weights from {args.checkpoint}")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    else:
        print("Warning: No checkpoint provided, running with untrained random weights!")
        
    model.eval()
    
    print("Loading tokenizer...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")

    # 2. Add Inputs
    print(f"Loading input image: {args.image}")
    orig_image = Image.open(args.image).convert("RGB")
    
    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    # 3. Transform Text & Images
    img_tensor = transform(orig_image).unsqueeze(0).to(device)
    
    print(f"Prompt: '{args.prompt}'")
    t = tokenizer([args.prompt], padding=True, truncation=True, max_length=77, return_tensors="pt")
    input_ids = t["input_ids"].to(device)
    attention_mask = t["attention_mask"].to(device)

    # 4. Predict Segmentations
    print("Running inference...")
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda" if device=="cuda" else "cpu"):
            logits, iou_pred = model(img_tensor, input_ids, attention_mask)
            
            # Predict mask
            mask_prob = torch.sigmoid(logits)
            mask_prob = F.interpolate(mask_prob, size=(orig_image.height, orig_image.width), mode="bilinear", align_corners=False)
            mask_pred = (mask_prob > 0.5).squeeze().cpu().numpy()

    if iou_pred is not None:
        print(f"Predicted IoU Score: {iou_pred.item():.4f}")

    # 5. Visualize and Save
    print(f"Saving output visualization to {args.output}")
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(orig_image)
    plt.axis("off")
    
    plt.subplot(1, 3, 2)
    plt.title(f"Predicted Mask\nIoU: {iou_pred.item():.2f}" if iou_pred is not None else "Predicted Mask")
    plt.imshow(mask_pred, cmap="gray")
    plt.axis("off")
    
    plt.subplot(1, 3, 3)
    plt.title("Overlay")
    overlay = np.array(orig_image).copy()
    overlay[mask_pred > 0] = overlay[mask_pred > 0] * 0.5 + np.array([255, 0, 0]) * 0.5
    plt.imshow(overlay.astype(np.uint8))
    plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(args.output, bbox_inches='tight')
    plt.close()

    print("Inference finished successfully.")

if __name__ == "__main__":
    main()
