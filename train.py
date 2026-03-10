import os
import argparse
import torch
from torch.utils.data import DataLoader, random_split
from models.prompt_seg_model import PromptSegModel
from data.dataset import RefCOCOSegDataset
from training.trainer import train

def main():
    parser = argparse.ArgumentParser(description="Train PromptSeg Model")
    parser.add_argument("--data_dir", type=str, default="refcoco_segmentation_dataset", help="Path to the dataset directory")
    parser.add_argument("--annotation_json", type=str, default="refcoco_segmentation_dataset/annotations/refcoco_segmentation.json", help="Path to annotations JSON file")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--warmup_epochs", type=int, default=2, help="Warmup epochs")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation split ratio")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if not os.path.exists(args.annotation_json) or not os.path.exists(args.data_dir):
        print(f"Dataset not found at {args.data_dir} or {args.annotation_json}.")
        print("Please run `python data/download_dataset.py` to generate the dataset first.")
        return

    print("Loading dataset...")
    # Using augment=True for training could be beneficial, but dataset already has augmented copies
    dataset = RefCOCOSegDataset(annotation_json=args.annotation_json, root_dir=args.data_dir, augment=False)
    
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    print(f"Train size: {train_size}, Validation size: {val_size}")

    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4 if torch.cuda.is_available() else 0,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4 if torch.cuda.is_available() else 0,
        pin_memory=True if torch.cuda.is_available() else False
    )

    print("Initialize model...")
    model = PromptSegModel().to(device)

    print("Starting training...")
    history = train(
        model=model, 
        train_loader=train_loader, 
        val_loader=val_loader, 
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lr=args.lr
    )

    print("Training process completed.")
    print("Checkpoint models 'prompt_seg_best.pt' and 'prompt_seg_final.pt' have been saved by the trainer.")

if __name__ == "__main__":
    main()
