import albumentations as A

def get_aug_pipeline():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=0.8),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10,
                        border_mode=0, p=0.5),
    ], additional_targets={"mask": "mask"})
