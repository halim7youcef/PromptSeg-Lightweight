import json
import random
import torch
from pathlib import Path
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image

IMG_SIZE = 512
MASK_SIZE = 128

class RefCOCOSegDataset(Dataset):
    _base_tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    _mask_tf = T.Compose([
        T.Resize((MASK_SIZE, MASK_SIZE), interpolation=T.InterpolationMode.NEAREST),
        T.ToTensor(),
    ])
    _aug = T.Compose([
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.08),
        T.RandomGrayscale(p=0.05),
    ])

    def __init__(self, annotation_json, root_dir, augment=False):
        with open(annotation_json) as f:
            data = json.load(f)
        self.root    = Path(root_dir)
        self.augment = augment
        self.samples = [
            {"image_path": e["image_path"], "mask_path": e["mask_path"], "prompt": p}
            for e in data for p in e["prompts"]
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s     = self.samples[idx]
        image = Image.open(self.root / s["image_path"]).convert("RGB")
        mask  = Image.open(self.root / s["mask_path"]).convert("L")
        if self.augment:
            if random.random() > 0.5:
                image = T.functional.hflip(image);  mask = T.functional.hflip(mask)
            if random.random() > 0.5:
                a = random.uniform(-15, 15)
                image = T.functional.rotate(image, a); mask = T.functional.rotate(mask, a)
            image = self._aug(image)
        return {"image": self._base_tf(image), "mask": self._mask_tf(mask), "prompt": s["prompt"]}
