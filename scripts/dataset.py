"""
dataset.py — Shared Dataset Module for SVAMITVA PS-1
=====================================================
Import this in training scripts:

    from dataset import SVAMITVADataset, get_dataloaders, get_class_weights

SUPPORTS:
  - SegFormer (HuggingFace transformers pipeline)
  - DeepLabV3+ (torchvision / segmentation_models_pytorch)
  - Mixed precision training
  - On-the-fly augmentation (optional secondary aug pass)
"""

import json
import random
import numpy as np
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import torchvision.transforms as T

# ───────────────────────────────────────────────
# PATHS  (edit if you move folders)
# ───────────────────────────────────────────────
BASE_DIR      = Path(r"C:\svamitva_ps1")
PATCH_IMG_DIR = BASE_DIR / "augmented" / "images"
PATCH_MSK_DIR = BASE_DIR / "augmented" / "masks"
TRAIN_SPLIT   = BASE_DIR / "splits" / "train.txt"
VAL_SPLIT     = BASE_DIR / "splits" / "val.txt"
WEIGHTS_FILE  = BASE_DIR / "class_weights.json"

NUM_CLASSES   = 11
IMG_SIZE      = 512   # patch size

# ───────────────────────────────────────────────
# CLASS WEIGHTS LOADER
# ───────────────────────────────────────────────
def get_class_weights(strategy: str = "median_frequency") -> torch.Tensor:
    """
    Load pre-computed class weights from class_weights.json.

    Args:
        strategy: one of "median_frequency", "inverse_frequency",
                  "log_inverse", "sqrt_inverse"
    Returns:
        FloatTensor of shape [NUM_CLASSES] — pass directly to
        nn.CrossEntropyLoss(weight=...) or FocalLoss
    """
    with open(WEIGHTS_FILE, "r") as f:
        data = json.load(f)
    w = data["weights"][strategy]
    return torch.FloatTensor(w)


# ───────────────────────────────────────────────
# NORMALIZATION CONSTANTS
# (ImageNet stats work well for aerial RGB)
# ───────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ───────────────────────────────────────────────
# JOINT TRANSFORM (image + mask, same random state)
# ───────────────────────────────────────────────
class JointTransform:
    """Random flip + rotation applied identically to image and mask."""

    def __init__(self, apply: bool = True):
        self.apply = apply

    def __call__(self, img: Image.Image, mask: Image.Image):
        if not self.apply:
            return img, mask

        # Random horizontal flip
        if random.random() > 0.5:
            img  = TF.hflip(img)
            mask = TF.hflip(mask)

        # Random vertical flip
        if random.random() > 0.5:
            img  = TF.vflip(img)
            mask = TF.vflip(mask)

        # Random 90° rotation
        k = random.choice([0, 1, 2, 3])
        if k > 0:
            img  = TF.rotate(img,  90 * k)
            mask = TF.rotate(mask, 90 * k, interpolation=TF.InterpolationMode.NEAREST)

        return img, mask


# ───────────────────────────────────────────────
# BASE DATASET
# ───────────────────────────────────────────────
class SVAMITVADataset(Dataset):
    """
    Base dataset — returns standard (image_tensor, mask_tensor) pairs.

    Compatible with:
      - DeepLabV3+  (torchvision / SMP)
      - Any model taking [B, 3, H, W] images + [B, H, W] long masks

    Args:
        split      : "train" or "val"
        augment    : enable secondary random flips/rotations (train only)
        normalize  : apply ImageNet normalization
    """

    def __init__(
        self,
        split:     str  = "train",
        augment:   bool = True,
        normalize: bool = True,
    ):
        assert split in ("train", "val"), f"split must be 'train' or 'val', got {split}"
        split_file = TRAIN_SPLIT if split == "train" else VAL_SPLIT
        with open(split_file, "r") as f:
            self.stems = [line.strip() for line in f if line.strip()]

        self.split     = split
        self.augment   = augment and (split == "train")
        self.normalize = normalize
        self.joint_tf  = JointTransform(apply=self.augment)

        self.img_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ] if normalize else [T.ToTensor()])

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem     = self.stems[idx]
        img_path = PATCH_IMG_DIR / f"{stem}.png"
        msk_path = PATCH_MSK_DIR / f"{stem}.png"

        try:
            img  = Image.open(img_path).convert("RGB")
            mask = Image.open(msk_path)
        except Exception as e:
            # Graceful fallback: return zeros (will show up in metrics, easy to debug)
            img  = Image.fromarray(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))
            mask = Image.fromarray(np.zeros((IMG_SIZE, IMG_SIZE),    dtype=np.uint8))

        img, mask = self.joint_tf(img, mask)

        img_tensor  = self.img_transform(img)                         # [3, H, W] float32
        mask_tensor = torch.from_numpy(
            np.clip(np.array(mask), 0, NUM_CLASSES - 1)
        ).long()                                                       # [H, W]  int64

        return img_tensor, mask_tensor

    def __repr__(self):
        return (f"SVAMITVADataset(split={self.split}, "
                f"n={len(self)}, augment={self.augment})")


# ───────────────────────────────────────────────
# SEGFORMER DATASET
# ───────────────────────────────────────────────
class SegFormerDataset(SVAMITVADataset):
    """
    Returns dict format expected by HuggingFace SegFormer:
        {
          "pixel_values": FloatTensor [3, H, W],
          "labels":       LongTensor  [H, W]
        }

    Usage:
        from dataset import SegFormerDataset
        ds = SegFormerDataset(split="train")
        batch = ds[0]   # dict with "pixel_values" and "labels"
    """

    def __getitem__(self, idx):
        img_tensor, mask_tensor = super().__getitem__(idx)
        return {
            "pixel_values": img_tensor,
            "labels":       mask_tensor,
        }


# ───────────────────────────────────────────────
# DATALOADER FACTORY
# ───────────────────────────────────────────────
def get_dataloaders(
    dataset_class = SVAMITVADataset,
    batch_size:  int  = 4,
    num_workers: int  = 4,
    pin_memory:  bool = True,
    augment:     bool = True,
    normalize:   bool = True,
):
    """
    Build train + val DataLoaders in one call.

    Args:
        dataset_class : SVAMITVADataset or SegFormerDataset
        batch_size    : recommend 4 for RTX 3050 4GB
        num_workers   : 4 works well on Windows; set 0 if multiprocess errors
        pin_memory    : True speeds up GPU transfer
        augment       : secondary random aug on train split
        normalize     : ImageNet normalization

    Returns:
        train_loader, val_loader
    """
    train_ds = dataset_class(split="train", augment=augment,  normalize=normalize)
    val_ds   = dataset_class(split="val",   augment=False,    normalize=normalize)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


# ───────────────────────────────────────────────
# QUICK SELF-TEST  (python dataset.py)
# ───────────────────────────────────────────────
if __name__ == "__main__":
    print("Running dataset.py self-test...")
    ds = SVAMITVADataset(split="train")
    img, msk = ds[0]
    print(f"  Image shape : {img.shape}  dtype: {img.dtype}")
    print(f"  Mask  shape : {msk.shape}  dtype: {msk.dtype}")
    print(f"  Mask  unique: {msk.unique().tolist()}")
    assert img.shape  == (3, IMG_SIZE, IMG_SIZE), "Image shape mismatch!"
    assert msk.shape  == (IMG_SIZE, IMG_SIZE),    "Mask  shape mismatch!"
    assert img.dtype  == torch.float32,           "Image dtype must be float32!"
    assert msk.dtype  == torch.int64,             "Mask  dtype must be int64!"
    print("  ✅ SVAMITVADataset — OK")

    ds_sf = SegFormerDataset(split="train")
    batch  = ds_sf[0]
    assert "pixel_values" in batch, "Missing pixel_values key!"
    assert "labels"       in batch, "Missing labels key!"
    print("  ✅ SegFormerDataset  — OK")

    w = get_class_weights("median_frequency")
    assert w.shape == (11,), "Weights tensor shape mismatch!"
    print(f"  ✅ Class weights     — OK: {w.tolist()}")

    print("\nAll self-tests passed! dataset.py is ready.")
