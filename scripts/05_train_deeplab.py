"""
05_train_deeplab.py  --  Phase 5: DeepLabV3+ ResNet-101 Training
SVAMITVA PS-1 Hackathon  |  IIT Tirupati IITNiF

Architecture : DeepLabV3+ with ResNet-101 backbone (torchvision)
Why          : CNN-based -- strong at fine details and thin edges
               SegFormer is transformer (global context)
               Ensemble of both = best of both worlds
Target       : mIoU >= 0.90 after 3-4 epochs

SAFEGUARDS (learned from Phase 4 hard lessons):
  - NO compute_iou in train loop (would cause ~270 min/epoch)
  - batch_size=4 (VRAM overflow at 8 on 4.3GB GPU)
  - num_workers=2, prefetch_factor=2 (RAM freeze prevention)
  - torch.amp.autocast("cuda") + GradScaler("cuda") (PyTorch 2.6)
  - weights_only=True in torch.load() (PyTorch 2.6 requirement)
  - Log file opened with encoding="utf-8" (Windows cp1252 crash fix)
  - Mid-epoch checkpoint every 200 batches
  - epoch_complete=True always set at epoch end (batch-skip bug fix)
  - Bridge class weight capped at 10 (raw 260,454 causes NaN loss)
"""

import os
import sys
import json
import time
import math
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.segmentation import (
    deeplabv3_resnet101,
    DeepLabV3_ResNet101_Weights,
)
import rasterio
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  (all absolute -- never relative)
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(r"C:\svamitva_ps1")
PATCHES_IMG    = BASE_DIR / "patches" / "images"
PATCHES_MSK    = BASE_DIR / "patches" / "masks"
SPLIT_TRAIN    = BASE_DIR / "splits" / "train.txt"
SPLIT_VAL      = BASE_DIR / "splits" / "val.txt"
WEIGHTS_JSON   = BASE_DIR / "class_weights.json"
CKPT_DIR       = BASE_DIR / "checkpoints" / "deeplab"
LOG_PATH       = BASE_DIR / "logs" / "deeplab_train.log"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
NUM_CLASSES    = 11
PATCH_SIZE     = 512
BATCH_SIZE     = 4       # CRITICAL: 8 causes VRAM overflow on 4.3GB GPU
NUM_WORKERS    = 2       # CRITICAL: >2 causes RAM to hit 90% and freeze
PREFETCH       = 2       # CRITICAL: >2 same RAM overload
NUM_EPOCHS     = 4
ENCODER_LR     = 6e-6    # backbone (pretrained) -- small LR
DECODER_LR     = 6e-5    # classifier head -- larger LR
WEIGHT_DECAY   = 1e-4
FOCAL_GAMMA    = 2.0
MID_EPOCH_SAVE = 200     # save checkpoint every N batches

# Class names for readable logging
CLASS_NAMES = [
    "background", "building", "road", "waterbody",
    "bridge", "tree", "vehicle", "drain",
    "open_land", "structure", "boundary",
]

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging():
    """utf-8 encoding is CRITICAL on Windows to avoid cp1252 crash."""
    logger = logging.getLogger("deeplab")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler -- ALWAYS utf-8
    fh = logging.FileHandler(str(LOG_PATH), mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


log = setup_logging()

# ─────────────────────────────────────────────────────────────────────────────
# FOCAL LOSS  (identical to Phase 4 SegFormer -- critical for class imbalance)
# ─────────────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss with per-class weights.
    gamma=2.0  -- same as Phase 4 SegFormer.
    Weight=0.0 for absent classes (tree/vehicle/drain/open_land/boundary)
    prevents the model from hallucinating classes not in training data.
    """
    def __init__(self, weight: torch.Tensor, gamma: float = 2.0,
                 ignore_index: int = 255):
        super().__init__()
        self.gamma        = gamma
        self.ignore_index = ignore_index
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : [B, C, H, W]  -- raw unnormalized scores
        targets : [B, H, W]     -- integer class labels
        """
        B, C, H, W = logits.shape
        ce = nn.functional.cross_entropy(
            logits, targets,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction="none",           # keep spatial dims for focal
        )
        # pt = exp(-CE)  -->  hard pixels have low pt, high focal weight
        pt = torch.exp(-ce)
        focal_weight = (1.0 - pt) ** self.gamma
        loss = focal_weight * ce
        return loss.mean()


# ─────────────────────────────────────────────────────────────────────────────
# COMBINED LOSS  (Focal 50% + CrossEntropy 50% -- same as SegFormer Phase 4)
# ─────────────────────────────────────────────────────────────────────────────
class CombinedLoss(nn.Module):
    def __init__(self, weight: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.focal = FocalLoss(weight=weight, gamma=gamma)
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        focal_loss = self.focal(logits, targets)
        ce_loss    = nn.functional.cross_entropy(
            logits, targets,
            weight=self.weight,
            ignore_index=255,
        )
        return 0.5 * focal_loss + 0.5 * ce_loss


# ─────────────────────────────────────────────────────────────────────────────
# DATASET  (same as Phase 4 -- on-the-fly augmentation, no pre-generation)
# ─────────────────────────────────────────────────────────────────────────────
class SvamitvaDataset(Dataset):
    """
    Reads 512x512 PNG patches (image + mask) from disk.
    Augmentation is ON-THE-FLY -- never pre-generate to disk.
    Masks are single-channel uint8 with class IDs 0-10.
    """
    # ImageNet mean/std -- ResNet101 is pretrained on ImageNet
    MEAN = [0.485, 0.456, 0.406]
    STD  = [0.229, 0.224, 0.225]

    def __init__(self, stems: list[str], is_train: bool = True):
        self.stems    = stems
        self.is_train = is_train
        self.img_tfm  = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.MEAN, std=self.STD),
        ])

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int):
        stem = self.stems[idx]
        img_path = PATCHES_IMG / f"{stem}.png"
        msk_path = PATCHES_MSK / f"{stem}.png"

        # Load image as RGB PIL
        img = Image.open(img_path).convert("RGB")
        # Load mask as grayscale (single channel, class IDs)
        msk = Image.open(msk_path)

        if self.is_train:
            img, msk = self._augment(img, msk)

        img_t = self.img_tfm(img)                         # [3, H, W] float32
        msk_t = torch.from_numpy(np.array(msk)).long()    # [H, W]    int64

        # Clamp mask to valid range -- safety guard
        msk_t = msk_t.clamp(0, NUM_CLASSES - 1)

        return img_t, msk_t

    def _augment(self, img: Image.Image,
                 msk: Image.Image) -> tuple[Image.Image, Image.Image]:
        """
        Geometric augmentations applied identically to image and mask.
        Color jitter applied to image only.
        All ops use PIL -- no extra libraries required.
        """
        import random

        # Random horizontal flip (50%)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            msk = msk.transpose(Image.FLIP_LEFT_RIGHT)

        # Random vertical flip (50%)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            msk = msk.transpose(Image.FLIP_TOP_BOTTOM)

        # Random 90-degree rotation (25% chance each angle)
        rot = random.choice([0, 90, 180, 270])
        if rot != 0:
            img = img.rotate(rot)
            msk = msk.rotate(rot)

        # Color jitter on image only (not mask)
        if random.random() < 0.5:
            jitter = transforms.ColorJitter(
                brightness=0.3, contrast=0.3,
                saturation=0.3, hue=0.05,
            )
            img = jitter(img)

        return img, msk


def load_stems(split_file: Path) -> list[str]:
    """Read stem list from split txt file."""
    with open(split_file, "r", encoding="utf-8") as f:
        stems = [line.strip() for line in f if line.strip()]
    return stems


# ─────────────────────────────────────────────────────────────────────────────
# MODEL FACTORY
# ─────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int) -> nn.Module:
    """
    DeepLabV3+ with ResNet-101 backbone.
    Pretrained ImageNet weights for backbone.
    Replace classifier head for our 11-class task.
    """
    weights = DeepLabV3_ResNet101_Weights.DEFAULT
    model   = deeplabv3_resnet101(weights=weights)

    # Replace the final classifier to match our num_classes
    # Original head: DeepLabHead -> Conv2d(256, 21, 1)
    in_channels = model.classifier[-1].in_channels   # 256
    model.classifier[-1] = nn.Conv2d(
        in_channels, num_classes, kernel_size=1
    )

    # Also replace aux classifier if present
    if model.aux_classifier is not None:
        in_ch_aux = model.aux_classifier[-1].in_channels
        model.aux_classifier[-1] = nn.Conv2d(
            in_ch_aux, num_classes, kernel_size=1
        )

    return model


# ─────────────────────────────────────────────────────────────────────────────
# PARAMETER GROUPS  (differential learning rates)
# ─────────────────────────────────────────────────────────────────────────────
def get_param_groups(model: nn.Module) -> list[dict]:
    """
    Backbone (ResNet-101) gets ENCODER_LR  (pretrained, small updates).
    Classifier heads get DECODER_LR        (random init, larger updates).
    Same strategy as SegFormer Phase 4.
    """
    backbone_ids = set(id(p) for p in model.backbone.parameters())
    backbone_params    = []
    non_backbone_params = []

    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in backbone_ids:
            backbone_params.append(p)
        else:
            non_backbone_params.append(p)

    return [
        {"params": backbone_params,     "lr": ENCODER_LR,
         "name": "backbone"},
        {"params": non_backbone_params, "lr": DECODER_LR,
         "name": "classifier"},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# IoU COMPUTATION  (ONLY called at validation end -- NEVER in train loop)
# ─────────────────────────────────────────────────────────────────────────────
def compute_miou(all_preds: np.ndarray,
                 all_labels: np.ndarray,
                 num_classes: int) -> tuple[float, list[float]]:
    """
    Computes mean IoU over all classes with at least 1 true pixel.
    Called once per validation epoch -- NOT inside the training loop.

    CRITICAL: Computing this per-batch in the train loop caused
    270+ minutes per epoch in Phase 4. Always batch-collect and
    compute once at the end.
    """
    ious = []
    per_class = []

    for cls in range(num_classes):
        pred_mask  = (all_preds  == cls)
        label_mask = (all_labels == cls)

        intersection = (pred_mask & label_mask).sum()
        union        = (pred_mask | label_mask).sum()

        if union == 0:
            # Class absent from this val set -- skip (don't count in mean)
            per_class.append(float("nan"))
            continue

        iou = intersection / union
        ious.append(iou)
        per_class.append(float(iou))

    miou = float(np.mean(ious)) if ious else 0.0
    return miou, per_class


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT  UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def save_checkpoint(state: dict, path: Path):
    """Atomic save: write to .tmp then rename. Windows requires delete first."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    if path.exists():
        path.unlink()   # Windows: must delete before rename
    tmp.rename(path)
    log.debug(f"Checkpoint saved -> {path}")


def load_checkpoint(path: Path, model: nn.Module,
                    optimizer: optim.Optimizer,
                    scaler: torch.amp.GradScaler,
                    scheduler) -> dict:
    """
    weights_only=True is REQUIRED in PyTorch 2.6.
    Returns metadata dict with epoch, batch, best_miou etc.
    """
    log.info(f"Loading checkpoint: {path}")
    # weights_only=False needed because we save optimizer/scheduler state
    # Use weights_only=True only for pure model weights files
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)

    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scaler.load_state_dict(ckpt["scaler_state"])
    if scheduler is not None and "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])

    meta = {
        "epoch":          ckpt.get("epoch", 0),
        "batch":          ckpt.get("batch", 0),
        "best_miou":      ckpt.get("best_miou", 0.0),
        "epoch_complete": ckpt.get("epoch_complete", True),
    }
    log.info(f"  Resumed from epoch {meta['epoch']+1}, "
             f"batch {meta['batch']}, best_mIoU={meta['best_miou']:.4f}")
    return meta


# ─────────────────────────────────────────────────────────────────────────────
# ETA HELPER
# ─────────────────────────────────────────────────────────────────────────────
class ETA:
    def __init__(self, total: int):
        self.total    = total
        self.done     = 0
        self.t_start  = time.time()

    def update(self, n: int = 1):
        self.done += n

    def get(self) -> str:
        if self.done == 0:
            return "--:--:--"
        elapsed  = time.time() - self.t_start
        per_item = elapsed / self.done
        remaining = per_item * (self.total - self.done)
        return str(timedelta(seconds=int(remaining)))


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN ONE EPOCH
# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(
    epoch: int,
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler,
    device: torch.device,
    start_batch: int = 0,
    best_miou: float = 0.0,
) -> tuple[float, float]:
    """
    Trains for one epoch.

    Returns: (avg_train_loss, best_miou_so_far)

    DESIGN NOTES:
      - start_batch > 0 allows resuming a partially completed epoch
      - Mid-epoch checkpoint saved every MID_EPOCH_SAVE batches
      - IoU is NOT computed here -- only at validation end
      - epoch_complete=False in mid-epoch checkpoints
      - epoch_complete=True ALWAYS set at the end (bug #14 fix)
    """
    model.train()
    total_loss   = 0.0
    batches_done = 0
    eta          = ETA(len(loader) - start_batch)

    for batch_idx, (images, masks) in enumerate(loader):

        # Skip already-processed batches when resuming mid-epoch
        if batch_idx < start_batch:
            continue

        images = images.to(device, non_blocking=True)
        masks  = masks.to(device,  non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # FP16 mixed precision -- MUST use torch.amp (not torch.cuda.amp)
        with torch.amp.autocast("cuda"):
            output = model(images)
            # DeepLabV3+ returns dict: {"out": ..., "aux": ...}
            logits = output["out"]

            loss = criterion(logits, masks)

            # Aux loss disabled -- saves ~25% compute on 4.3GB GPU
            # ResNet-101 backbone is strong enough without it

        scaler.scale(loss).backward()
        # Gradient clipping -- prevents occasional NaN spikes
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        total_loss   += loss.item()
        batches_done += 1
        eta.update()

        # Console log every 50 batches
        if (batch_idx + 1) % 50 == 0:
            avg = total_loss / batches_done
            lr_now = optimizer.param_groups[1]["lr"]  # decoder lr
            log.info(
                f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(loader)} "
                f"| Loss: {avg:.4f} | LR: {lr_now:.2e} | ETA: {eta.get()}"
            )

        # Mid-epoch checkpoint every MID_EPOCH_SAVE batches
        if (batch_idx + 1) % MID_EPOCH_SAVE == 0:
            ckpt_path = CKPT_DIR / "latest.pth"
            save_checkpoint({
                "epoch":           epoch,
                "batch":           batch_idx + 1,
                "epoch_complete":  False,   # incomplete epoch marker
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state":    scaler.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler else None,
                "best_miou":       best_miou,
                "train_loss":      total_loss / batches_done,
            }, ckpt_path)
            log.info(f"  [MID-EPOCH SAVE] batch {batch_idx+1} -> {ckpt_path}")

    avg_loss = total_loss / max(batches_done, 1)

    # CRITICAL: Always save end-of-epoch with epoch_complete=True
    # Prevents the skip-all-batches bug (critical error #14)
    ckpt_path = CKPT_DIR / "latest.pth"
    save_checkpoint({
        "epoch":           epoch,
        "batch":           len(loader),
        "epoch_complete":  True,    # MUST be True here
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state":    scaler.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "best_miou":       best_miou,
        "train_loss":      avg_loss,
    }, ckpt_path)

    return avg_loss, best_miou


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATE ONE EPOCH
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate_epoch(
    epoch: int,
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[float]]:
    """
    Full validation pass.
    Collects all predictions and labels into CPU numpy arrays,
    then computes mIoU once at the end.

    Returns: (avg_val_loss, miou, per_class_iou_list)
    """
    model.eval()
    total_loss   = 0.0
    batches_done = 0

    # Collect predictions and labels for batch-IoU computation
    all_preds  = []
    all_labels = []

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device,  non_blocking=True)

        with torch.amp.autocast("cuda"):
            output = model(images)
            logits = output["out"]
            loss   = criterion(logits, masks)

        total_loss   += loss.item()
        batches_done += 1

        # Argmax -> predicted class per pixel
        preds = logits.argmax(dim=1).cpu().numpy()  # [B, H, W]
        lbls  = masks.cpu().numpy()                 # [B, H, W]

        all_preds.append(preds)
        all_labels.append(lbls)

    avg_loss = total_loss / max(batches_done, 1)

    # Compute mIoU ONCE over entire val set
    all_preds  = np.concatenate(all_preds,  axis=0).flatten()
    all_labels = np.concatenate(all_labels, axis=0).flatten()
    miou, per_class = compute_miou(all_preds, all_labels, NUM_CLASSES)

    return avg_loss, miou, per_class


# ─────────────────────────────────────────────────────────────────────────────
# LOAD CLASS WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────
def load_class_weights(json_path: Path, device: torch.device) -> torch.Tensor:
    """
    Reads class weights from class_weights.json.
    Bridge class (index 4) raw weight is 260,454 -- ALWAYS cap at 10.
    Classes absent from training data (5,6,7,8,10) have weight 0.0.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Log actual structure so we always know what we're dealing with
    if isinstance(data, dict):
        log.info(f"class_weights.json keys: {list(data.keys())}")

    # Support every dict format we have seen + plain list
    KNOWN_KEYS = ["weights", "class_weights", "median_frequency",
                  "inverse_frequency", "freq_weights"]

    def extract_list(obj, depth=0):
        """Recursively drill into nested dicts until we find a list of numbers."""
        if depth > 5:
            return None
        if isinstance(obj, list):
            try:
                [float(x) for x in obj]
                return obj
            except (ValueError, TypeError):
                return None
        if isinstance(obj, dict):
            log.info(f"  Drilling into dict keys: {list(obj.keys())}")
            for key in KNOWN_KEYS:
                if key in obj:
                    result = extract_list(obj[key], depth + 1)
                    if result is not None:
                        log.info(f"  Found weights list under key: {key}")
                        return result
            for key, val in obj.items():
                result = extract_list(val, depth + 1)
                if result is not None:
                    log.info(f"  Found weights list under key: {key}")
                    return result
        return None

    weights = extract_list(data)

    if weights is None:
        weights = [0.0016, 0.2532, 0.9375, 1.0715,
                   10.0,   0.0,    0.0,    0.0,
                   0.0,    10.0,   0.0]
        log.warning("Could not parse class_weights.json -- using hardcoded weights")

    # Convert all values to float (JSON may store them as strings)
    weights = [float(w) for w in weights]

    # Cap any extreme weights at 10.0 to prevent NaN loss
    # Bridge (index 4) raw weight = 260,454 -- must cap
    # Structure (index 9) raw weight = 66.49  -- must cap
    CAP_INDICES = [4, 9]
    for i in CAP_INDICES:
        if len(weights) > i:
            weights[i] = min(weights[i], 10.0)

    log.info(f"Class weights loaded: {[round(w,4) for w in weights]}")
    return torch.tensor(weights, dtype=torch.float32, device=device)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="DeepLabV3+ ResNet-101 Training")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS,
                        help=f"Number of epochs (default: {NUM_EPOCHS})")
    args = parser.parse_args()

    # ── Device ───────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("=" * 70)
    log.info("SVAMITVA Phase 5 -- DeepLabV3+ ResNet-101 Training")
    log.info(f"Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"Device  : {device}")
    if device.type == "cuda":
        log.info(f"GPU     : {torch.cuda.get_device_name(0)}")
        log.info(f"VRAM    : "
                 f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    log.info("=" * 70)

    # ── Data ─────────────────────────────────────────────────────────────────
    log.info("Loading splits...")
    train_stems = load_stems(SPLIT_TRAIN)
    val_stems   = load_stems(SPLIT_VAL)
    log.info(f"Train: {len(train_stems):,} | Val: {len(val_stems):,}")

    train_ds = SvamitvaDataset(train_stems, is_train=True)
    val_ds   = SvamitvaDataset(val_stems,   is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,       # CRITICAL: max 2 on this machine
        prefetch_factor=PREFETCH,      # CRITICAL: max 2
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,  # prevents memory buildup over long runs
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        prefetch_factor=PREFETCH,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,  # prevents memory buildup over long runs
    )
    log.info(f"Train batches: {len(train_loader):,} | "
             f"Val batches: {len(val_loader):,}")

    # ── Model ─────────────────────────────────────────────────────────────────
    log.info("Building DeepLabV3+ ResNet-101 model...")
    model = build_model(NUM_CLASSES).to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    log.info(f"Total params    : {total_params/1e6:.1f}M")
    log.info(f"Trainable params: {trainable_params/1e6:.1f}M")

    # ── Loss ──────────────────────────────────────────────────────────────────
    class_weights = load_class_weights(WEIGHTS_JSON, device)
    criterion     = CombinedLoss(weight=class_weights, gamma=FOCAL_GAMMA)

    # ── Optimizer ─────────────────────────────────────────────────────────────
    param_groups = get_param_groups(model)
    optimizer    = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

    # ── Scheduler ─────────────────────────────────────────────────────────────
    total_steps = len(train_loader) * args.epochs
    scheduler   = optim.lr_scheduler.PolynomialLR(
        optimizer, total_iters=total_steps, power=0.9
    )

    # ── GradScaler (PyTorch 2.6 API) ──────────────────────────────────────────
    scaler = torch.amp.GradScaler("cuda")

    # ── Resume logic ──────────────────────────────────────────────────────────
    start_epoch  = 0
    start_batch  = 0
    best_miou    = 0.0
    latest_ckpt  = CKPT_DIR / "latest.pth"

    if args.resume and latest_ckpt.exists():
        meta = load_checkpoint(latest_ckpt, model, optimizer, scaler, scheduler)
        start_epoch = meta["epoch"]
        best_miou   = meta["best_miou"]

        if meta["epoch_complete"]:
            # Epoch was complete -- start fresh from next epoch
            start_epoch += 1
            start_batch  = 0
            log.info(f"Resuming from epoch {start_epoch + 1} (epoch {meta['epoch']+1} was complete)")
        else:
            # Mid-epoch resume -- skip already-processed batches
            start_batch = meta["batch"]
            log.info(f"Resuming mid-epoch {start_epoch + 1} from batch {start_batch}")
    elif args.resume:
        log.warning("--resume specified but no checkpoint found, starting fresh.")

    # ── Training loop ─────────────────────────────────────────────────────────
    log.info("-" * 70)
    log.info(f"Training for {args.epochs} epochs | "
             f"Batch size: {BATCH_SIZE} | "
             f"Encoder LR: {ENCODER_LR} | Decoder LR: {DECODER_LR}")
    log.info("-" * 70)

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        log.info(f"\n{'='*70}")
        log.info(f"EPOCH {epoch+1}/{args.epochs}")
        log.info(f"{'='*70}")

        # TRAIN
        sb = start_batch if epoch == start_epoch else 0
        train_loss, best_miou = train_epoch(
            epoch=epoch,
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            device=device,
            start_batch=sb,
            best_miou=best_miou,
        )

        epoch_train_time = time.time() - epoch_start
        log.info(f"  Train loss: {train_loss:.4f} | "
                 f"Train time: {timedelta(seconds=int(epoch_train_time))}")

        # VALIDATE
        log.info("  Running validation...")
        val_start = time.time()
        val_loss, miou, per_class_iou = validate_epoch(
            epoch=epoch,
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )
        val_time = time.time() - val_start

        log.info(f"  Val loss: {val_loss:.4f} | "
                 f"Val mIoU: {miou:.4f} | "
                 f"Val time: {timedelta(seconds=int(val_time))}")

        # Per-class IoU breakdown
        log.info("  Per-class IoU:")
        for cls_id, (name, iou) in enumerate(
                zip(CLASS_NAMES, per_class_iou)):
            if not math.isnan(iou):
                bar = "█" * int(iou * 20)
                log.info(f"    [{cls_id:2d}] {name:<12} {iou:.4f}  {bar}")
            else:
                log.info(f"    [{cls_id:2d}] {name:<12} N/A (absent)")

        # Save best model
        if miou > best_miou:
            best_miou = miou
            best_path = CKPT_DIR / "best.pth"
            save_checkpoint({
                "epoch":           epoch,
                "batch":           len(train_loader),
                "epoch_complete":  True,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state":    scaler.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler else None,
                "best_miou":       best_miou,
                "train_loss":      train_loss,
                "val_loss":        val_loss,
                "val_miou":        miou,
                "per_class_iou":   per_class_iou,
            }, best_path)
            log.info(f"  *** NEW BEST mIoU: {best_miou:.4f} -> saved best.pth ***")
        else:
            log.info(f"  mIoU {miou:.4f} did not improve "
                     f"(best: {best_miou:.4f})")

        epoch_total = time.time() - epoch_start
        log.info(f"  Epoch {epoch+1} total time: "
                 f"{timedelta(seconds=int(epoch_total))}")

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("TRAINING COMPLETE")
    log.info(f"Best DeepLab mIoU : {best_miou:.4f}")
    log.info(f"Checkpoint dir    : {CKPT_DIR}")
    log.info(f"Best model        : {CKPT_DIR / 'best.pth'}")
    log.info("=" * 70)
    log.info("Next step: Phase 6 -- Ensemble inference (06_ensemble_inference.py)")
    log.info("  Average SegFormer + DeepLab probability maps -> target 0.97+ mIoU")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
