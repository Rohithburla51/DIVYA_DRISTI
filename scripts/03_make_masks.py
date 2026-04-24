"""
03_make_masks.py — Phase 3: Class Weights + Dataset Classes
=============================================================
Project  : SVAMITVA PS-1 Feature Extraction
Hardware : RTX 3050 4GB | CUDA 12.1 | Python 3.10
Author   : svamitva pipeline

WHAT THIS SCRIPT DOES:
  Step 1 — Scan all training mask patches → count per-class pixel frequencies
  Step 2 — Compute 4 types of class weights (median-freq, inverse-freq, log, OHEM-ready)
  Step 3 — Save class_weights.json to C:\\svamitva_ps1\\
  Step 4 — Dataset integrity check (every image has a matching mask, no corruption)
  Step 5 — Build & export SVAMITVADataset (SegFormer) + DeepLabDataset classes
  Step 6 — Smoke test: load 3 random batches, verify shapes, print summary

OUTPUTS:
  C:\\svamitva_ps1\\class_weights.json     ← load in training scripts
  C:\\svamitva_ps1\\dataset_stats.json     ← full pixel statistics
  C:\\svamitva_ps1\\scripts\\dataset.py    ← importable Dataset module

USAGE:
  conda activate svamitva
  cd C:\\svamitva_ps1\\scripts
  python 03_make_masks.py
"""

import os
import sys
import json
import time
import random
import traceback
import numpy as np
from pathlib import Path
from collections import defaultdict

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
BASE_DIR      = Path(r"C:\svamitva_ps1")
PATCH_IMG_DIR = BASE_DIR / "augmented" / "images"
PATCH_MSK_DIR = BASE_DIR / "augmented" / "masks"
TRAIN_SPLIT   = BASE_DIR / "splits" / "train.txt"
VAL_SPLIT     = BASE_DIR / "splits" / "val.txt"
OUT_WEIGHTS   = BASE_DIR / "class_weights.json"
OUT_STATS     = BASE_DIR / "dataset_stats.json"
DATASET_OUT   = BASE_DIR / "scripts" / "dataset.py"

NUM_CLASSES   = 11   # 0=background … 10=boundary
CLASS_NAMES   = {
    0:  "background",
    1:  "building",
    2:  "road",
    3:  "waterbody",
    4:  "bridge",
    5:  "tree",
    6:  "vehicle",
    7:  "drain",
    8:  "open_land",
    9:  "structure",
    10: "boundary",
}

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def load_txt(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]

# ─────────────────────────────────────────────────────────────
# STEP 1 — PIXEL FREQUENCY COUNT (train split only)
# ─────────────────────────────────────────────────────────────
def step1_count_pixels():
    log("=" * 60)
    log("STEP 1 — Counting per-class pixel frequencies (train split)")
    log("=" * 60)

    try:
        from PIL import Image
    except ImportError:
        log("ERROR: Pillow not installed. Run: pip install Pillow")
        sys.exit(1)

    if not TRAIN_SPLIT.exists():
        log(f"ERROR: train.txt not found at {TRAIN_SPLIT}")
        sys.exit(1)

    stems = load_txt(TRAIN_SPLIT)
    log(f"  Training samples to scan: {len(stems)}")

    freq = np.zeros(NUM_CLASSES, dtype=np.int64)
    errors = []
    processed = 0
    REPORT_EVERY = 2000

    for i, stem in enumerate(stems):
        mask_path = PATCH_MSK_DIR / f"{stem}.png"

        if not mask_path.exists():
            errors.append(f"MISSING MASK: {mask_path}")
            continue

        try:
            mask = np.array(Image.open(mask_path))
            # Clamp any out-of-range values defensively
            mask = np.clip(mask, 0, NUM_CLASSES - 1)
            for c in range(NUM_CLASSES):
                freq[c] += int(np.sum(mask == c))
            processed += 1
        except Exception as e:
            errors.append(f"CORRUPT: {mask_path.name} → {e}")
            continue

        if (i + 1) % REPORT_EVERY == 0:
            log(f"  Scanned {i+1}/{len(stems)} masks...")

    log(f"  ✅ Processed: {processed} / {len(stems)}")
    if errors:
        log(f"  ⚠️  Errors encountered: {len(errors)}")
        for e in errors[:10]:
            log(f"     {e}")
        if len(errors) > 10:
            log(f"     ... and {len(errors) - 10} more")

    total_pixels = int(freq.sum())
    log(f"\n  Total pixels scanned: {total_pixels:,}")
    log("\n  Per-class pixel counts:")
    log(f"  {'Class':>4}  {'Name':<12}  {'Count':>14}  {'%':>8}")
    log("  " + "-" * 46)
    for c in range(NUM_CLASSES):
        pct = 100.0 * freq[c] / total_pixels if total_pixels > 0 else 0
        log(f"  {c:>4}  {CLASS_NAMES[c]:<12}  {freq[c]:>14,}  {pct:>7.4f}%")

    return freq, total_pixels, errors

# ─────────────────────────────────────────────────────────────
# STEP 2 — COMPUTE CLASS WEIGHTS (4 strategies)
# ─────────────────────────────────────────────────────────────
def step2_compute_weights(freq, total_pixels):
    log("\n" + "=" * 60)
    log("STEP 2 — Computing class weights")
    log("=" * 60)

    freq_arr = freq.astype(np.float64)
    present = freq_arr > 0
    weights = {}

    # --- Strategy A: Median Frequency Balancing (standard for seg) ---
    # w_c = median(f) / f_c   where f_c = freq_c / total
    freq_norm = np.where(present, freq_arr / total_pixels, 0.0)
    present_freqs = freq_norm[present]
    median_f = float(np.median(present_freqs)) if len(present_freqs) > 0 else 1.0
    median_freq_w = np.where(present, median_f / np.where(present, freq_norm, 1.0), 0.0)
    # Absent classes get weight 0 (no contribution to loss)
    weights["median_frequency"] = median_freq_w.tolist()

    # --- Strategy B: Inverse Frequency ---
    inv_freq_w = np.where(present, 1.0 / np.where(present, freq_norm, 1.0), 0.0)
    # Normalize so mean weight over present classes = 1
    present_inv = inv_freq_w[present]
    if len(present_inv) > 0:
        inv_freq_w = np.where(present, inv_freq_w / present_inv.mean(), 0.0)
    weights["inverse_frequency"] = inv_freq_w.tolist()

    # --- Strategy C: Log Inverse (softer, avoids extreme weights) ---
    log_inv_w = np.where(present, 1.0 / (np.log(1.02 + np.where(present, freq_norm, 0.0))), 0.0)
    present_log = log_inv_w[present]
    if len(present_log) > 0:
        log_inv_w = np.where(present, log_inv_w / present_log.mean(), 0.0)
    weights["log_inverse"] = log_inv_w.tolist()

    # --- Strategy D: Square Root Inverse (balanced middle ground) ---
    sqrt_inv_w = np.where(present, 1.0 / (np.sqrt(np.where(present, freq_norm, 1.0))), 0.0)
    present_sqrt = sqrt_inv_w[present]
    if len(present_sqrt) > 0:
        sqrt_inv_w = np.where(present, sqrt_inv_w / present_sqrt.mean(), 0.0)
    weights["sqrt_inverse"] = sqrt_inv_w.tolist()

    log("\n  Weight comparison table (per class):")
    log(f"  {'Class':>4}  {'Name':<12}  {'MedianFreq':>10}  {'InvFreq':>8}  {'LogInv':>8}  {'SqrtInv':>8}")
    log("  " + "-" * 62)
    for c in range(NUM_CLASSES):
        log(f"  {c:>4}  {CLASS_NAMES[c]:<12}  "
            f"{weights['median_frequency'][c]:>10.4f}  "
            f"{weights['inverse_frequency'][c]:>8.4f}  "
            f"{weights['log_inverse'][c]:>8.4f}  "
            f"{weights['sqrt_inverse'][c]:>8.4f}")

    log("\n  ✅ RECOMMENDED for training: median_frequency")
    log("     (industry standard for aerial/satellite segmentation)")
    log("     Fallback if loss explodes: log_inverse")

    return weights

# ─────────────────────────────────────────────────────────────
# STEP 3 — SAVE JSON OUTPUTS
# ─────────────────────────────────────────────────────────────
def step3_save_json(freq, total_pixels, weights):
    log("\n" + "=" * 60)
    log("STEP 3 — Saving class_weights.json + dataset_stats.json")
    log("=" * 60)

    # class_weights.json — concise, ready to load in training scripts
    weights_out = {
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "recommended": "median_frequency",
        "weights": weights,
        "note": "Load weights['median_frequency'] as torch.FloatTensor for CrossEntropyLoss"
    }
    with open(OUT_WEIGHTS, "w") as f:
        json.dump(weights_out, f, indent=2)
    log(f"  ✅ Saved: {OUT_WEIGHTS}")

    # dataset_stats.json — full stats
    stats_out = {
        "total_pixels_scanned": int(total_pixels),
        "per_class": {
            str(c): {
                "name": CLASS_NAMES[c],
                "pixel_count": int(freq[c]),
                "frequency_pct": round(100.0 * float(freq[c]) / total_pixels, 6) if total_pixels > 0 else 0,
            }
            for c in range(NUM_CLASSES)
        },
        "class_weights": weights
    }
    with open(OUT_STATS, "w") as f:
        json.dump(stats_out, f, indent=2)
    log(f"  ✅ Saved: {OUT_STATS}")

# ─────────────────────────────────────────────────────────────
# STEP 4 — DATASET INTEGRITY CHECK
# ─────────────────────────────────────────────────────────────
def step4_integrity_check():
    log("\n" + "=" * 60)
    log("STEP 4 — Dataset integrity check")
    log("=" * 60)

    for split_name, split_path in [("train", TRAIN_SPLIT), ("val", VAL_SPLIT)]:
        stems = load_txt(split_path)
        missing_img = []
        missing_msk = []
        size_mismatch = []
        corrupt = []

        try:
            from PIL import Image
        except ImportError:
            log("ERROR: Pillow not installed.")
            sys.exit(1)

        SAMPLE_CHECK = min(500, len(stems))
        sampled = random.sample(stems, SAMPLE_CHECK)

        for stem in sampled:
            img_path = PATCH_IMG_DIR / f"{stem}.png"
            msk_path = PATCH_MSK_DIR / f"{stem}.png"

            if not img_path.exists():
                missing_img.append(stem)
                continue
            if not msk_path.exists():
                missing_msk.append(stem)
                continue

            try:
                img = Image.open(img_path)
                msk = Image.open(msk_path)
                if img.size != msk.size:
                    size_mismatch.append(f"{stem}: img={img.size} msk={msk.size}")
            except Exception as e:
                corrupt.append(f"{stem}: {e}")

        total_issues = len(missing_img) + len(missing_msk) + len(size_mismatch) + len(corrupt)
        status = "✅ CLEAN" if total_issues == 0 else f"⚠️  {total_issues} ISSUES"
        log(f"  [{split_name.upper()}] {len(stems):,} samples — sampled {SAMPLE_CHECK} — {status}")

        if missing_img:
            log(f"    Missing images : {len(missing_img)}")
        if missing_msk:
            log(f"    Missing masks  : {len(missing_msk)}")
        if size_mismatch:
            log(f"    Size mismatch  : {len(size_mismatch)}")
            for s in size_mismatch[:3]:
                log(f"      {s}")
        if corrupt:
            log(f"    Corrupt files  : {len(corrupt)}")
            for s in corrupt[:3]:
                log(f"      {s}")

        if total_issues == 0:
            log(f"    All {SAMPLE_CHECK} sampled pairs: correct sizes, no corruption ✅")

# ─────────────────────────────────────────────────────────────
# STEP 5 — WRITE dataset.py MODULE
# ─────────────────────────────────────────────────────────────
DATASET_PY_CONTENT = '''"""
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
BASE_DIR      = Path(r"C:\\svamitva_ps1")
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

    print("\\nAll self-tests passed! dataset.py is ready.")
'''

def step5_write_dataset_module():
    log("\n" + "=" * 60)
    log("STEP 5 — Writing dataset.py module")
    log("=" * 60)

    try:
        DATASET_OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(DATASET_OUT, "w", encoding="utf-8") as f:
            f.write(DATASET_PY_CONTENT)
        log(f"  ✅ Saved: {DATASET_OUT}")
    except Exception as e:
        log(f"  ERROR writing dataset.py: {e}")
        traceback.print_exc()

# ─────────────────────────────────────────────────────────────
# STEP 6 — SMOKE TEST: Load 3 batches, check shapes
# ─────────────────────────────────────────────────────────────
def step6_smoke_test():
    log("\n" + "=" * 60)
    log("STEP 6 — Smoke test: loading batches from dataset.py")
    log("=" * 60)

    try:
        import importlib.util, sys as _sys
        spec = importlib.util.spec_from_file_location("dataset", DATASET_OUT)
        ds_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ds_mod)
    except Exception as e:
        log(f"  ERROR importing dataset.py: {e}")
        traceback.print_exc()
        return

    try:
        import torch
        train_loader, val_loader = ds_mod.get_dataloaders(
            dataset_class=ds_mod.SVAMITVADataset,
            batch_size=4,
            num_workers=0,       # 0 for smoke test (avoids Windows spawn issues)
            pin_memory=False,
            augment=True,
        )

        log(f"  Train batches : {len(train_loader):,}")
        log(f"  Val   batches : {len(val_loader):,}")

        log("\n  Testing 3 train batches...")
        for i, (imgs, masks) in enumerate(train_loader):
            if i >= 3:
                break
            assert imgs.shape  == (4, 3, 512, 512), f"Unexpected img shape: {imgs.shape}"
            assert masks.shape == (4, 512, 512),    f"Unexpected msk shape: {masks.shape}"
            assert imgs.dtype  == torch.float32,    f"Unexpected img dtype: {imgs.dtype}"
            assert masks.dtype == torch.int64,      f"Unexpected msk dtype: {masks.dtype}"
            classes_in_batch = masks.unique().tolist()
            log(f"  Batch {i+1}: imgs={list(imgs.shape)}  masks={list(masks.shape)}  "
                f"classes={classes_in_batch}  "
                f"img_range=[{imgs.min():.2f}, {imgs.max():.2f}]")

        log("\n  Testing 3 val batches...")
        for i, (imgs, masks) in enumerate(val_loader):
            if i >= 3:
                break
            log(f"  Batch {i+1}: imgs={list(imgs.shape)}  masks={list(masks.shape)}")

        log("\n  ✅ All smoke tests passed!")
        log("  ✅ dataset.py is ready for training scripts")

        # Load and display weights
        w = ds_mod.get_class_weights("median_frequency")
        log(f"\n  Class weights (median_frequency):")
        for c in range(11):
            log(f"    [{c}] {ds_mod.CLASS_NAMES.get(c, '?'):<12}  weight = {w[c]:.6f}")

    except Exception as e:
        log(f"  ERROR during smoke test: {e}")
        traceback.print_exc()

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    t_start = time.time()
    log("╔══════════════════════════════════════════════════════════╗")
    log("║   SVAMITVA PS-1 — Phase 3: Class Weights + Dataset       ║")
    log("╚══════════════════════════════════════════════════════════╝")
    log(f"  Base dir : {BASE_DIR}")
    log(f"  Img dir  : {PATCH_IMG_DIR}")
    log(f"  Mask dir : {PATCH_MSK_DIR}\n")

    # Validate critical paths before starting
    for p, label in [
        (PATCH_IMG_DIR, "augmented/images"),
        (PATCH_MSK_DIR, "augmented/masks"),
        (TRAIN_SPLIT,   "splits/train.txt"),
        (VAL_SPLIT,     "splits/val.txt"),
    ]:
        if not p.exists():
            log(f"  ❌ MISSING: {label} → {p}")
            log("  Run 02_preprocess.py first!")
            sys.exit(1)
        log(f"  ✅ Found: {label}")

    log("")
    freq, total_pixels, _ = step1_count_pixels()
    weights = step2_compute_weights(freq, total_pixels)
    step3_save_json(freq, total_pixels, weights)
    step4_integrity_check()
    step5_write_dataset_module()
    step6_smoke_test()

    elapsed = time.time() - t_start
    log("\n" + "═" * 60)
    log(f"  PHASE 3 COMPLETE in {elapsed/60:.1f}m {elapsed%60:.0f}s")
    log("═" * 60)
    log("")
    log("  FILES GENERATED:")
    log(f"    {OUT_WEIGHTS}")
    log(f"    {OUT_STATS}")
    log(f"    {DATASET_OUT}")
    log("")
    log("  NEXT STEPS:")
    log("    → Phase 4: python 04_train_segformer.py")
    log("    → Phase 5: python 05_train_deeplab.py")
    log("    → Use get_class_weights() in every training loss function")
    log("")
    log("  YOU ARE READY TO TRAIN. LET'S WIN THIS.")


if __name__ == "__main__":
    main()
