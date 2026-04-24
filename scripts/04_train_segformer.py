"""
04_train_segformer.py — with mid-epoch checkpointing
=====================================================
Saves checkpoint every 200 batches — safe to stop anytime.
Resumes from exact batch position within an epoch.
"""

import sys, time, random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
import torchvision.transforms.functional as TF

BASE      = Path(r"C:\svamitva_ps1")
IMG_DIR   = BASE / "patches" / "images"
MSK_DIR   = BASE / "patches" / "masks"
TRAIN_TXT = BASE / "splits"  / "train.txt"
VAL_TXT   = BASE / "splits"  / "val.txt"
CKPT_DIR  = BASE / "checkpoints" / "segformer"
LOG_FILE  = BASE / "logs" / "segformer_train.log"

NUM_CLASSES   = 11
PATCH_SIZE    = 512
BATCH_SIZE    = 4
NUM_WORKERS   = 2
PREFETCH      = 2
LR            = 6e-5
EPOCHS        = 50
SAVE_EVERY    = 5        # save named checkpoint every N epochs
LOG_EVERY     = 50       # print loss every N batches
SAVE_BATCHES  = 200      # save latest.pth every N batches (mid-epoch)

CLASS_WEIGHTS = torch.FloatTensor([
    0.0016, 0.2532, 0.9375, 1.0715,
    10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0
])
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class SVAMITVADataset(Dataset):
    def __init__(self, split="train"):
        txt           = TRAIN_TXT if split == "train" else VAL_TXT
        self.stems    = [l.strip() for l in open(txt) if l.strip()]
        self.is_train = (split == "train")

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        try:
            img  = Image.open(IMG_DIR / f"{stem}.png").convert("RGB")
            mask = Image.open(MSK_DIR / f"{stem}.png")
        except Exception:
            img  = Image.fromarray(np.zeros((PATCH_SIZE, PATCH_SIZE, 3), np.uint8))
            mask = Image.fromarray(np.zeros((PATCH_SIZE, PATCH_SIZE),    np.uint8))

        if self.is_train:
            if random.random() > 0.5:
                img  = TF.hflip(img);  mask = TF.hflip(mask)
            if random.random() > 0.5:
                img  = TF.vflip(img);  mask = TF.vflip(mask)
            k = random.randint(0, 3)
            if k:
                img  = TF.rotate(img,  90 * k)
                mask = TF.rotate(mask, 90 * k,
                       interpolation=TF.InterpolationMode.NEAREST)
            if random.random() > 0.5:
                img = TF.adjust_brightness(img, random.uniform(0.8, 1.2))
            if random.random() > 0.5:
                img = TF.adjust_contrast(img,   random.uniform(0.8, 1.2))

        img_t  = TF.normalize(TF.to_tensor(img), MEAN, STD)
        mask_t = torch.from_numpy(
            np.clip(np.array(mask), 0, NUM_CLASSES - 1)
        ).long()
        return img_t, mask_t


class FocalLoss(nn.Module):
    def __init__(self, weight, gamma=2.0):
        super().__init__()
        self.weight = weight
        self.gamma  = gamma

    def forward(self, logits, targets):
        ce   = F.cross_entropy(logits, targets,
               weight=self.weight.to(logits.device),
               reduction="none")
        loss = ((1 - torch.exp(-ce)) ** self.gamma) * ce
        return loss.mean()


def compute_iou(preds, masks):
    ious = []
    for c in range(NUM_CLASSES):
        inter = ((preds == c) & (masks == c)).sum().item()
        union = ((preds == c) | (masks == c)).sum().item()
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def main():
    if not torch.cuda.is_available():
        log("ERROR: CUDA not available"); sys.exit(1)

    device = torch.device("cuda")
    log("="*55)
    log("SVAMITVA PS-1 -- SegFormer-B2")
    log("="*55)
    log(f"  GPU    : {torch.cuda.get_device_name(0)}")
    log(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    log(f"  Batch  : {BATCH_SIZE}  Workers: {NUM_WORKERS}")
    log(f"  Mid-epoch save every {SAVE_BATCHES} batches")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True
    torch.cuda.empty_cache()

    train_ds = SVAMITVADataset("train")
    val_ds   = SVAMITVADataset("val")
    log(f"  Train  : {len(train_ds):,}   Val: {len(val_ds):,}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, prefetch_factor=PREFETCH,
        pin_memory=True, drop_last=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, prefetch_factor=PREFETCH,
        pin_memory=True, persistent_workers=True,
    )
    log(f"  Batches: train={len(train_loader):,}  val={len(val_loader):,}")

    log("  Loading SegFormer-B2...")
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b2",
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True,
    ).to(device)
    log(f"  Ready  : {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

    criterion = FocalLoss(weight=CLASS_WEIGHTS, gamma=2.0)

    enc_p = [p for n,p in model.named_parameters() if "segformer.encoder" in n]
    dec_p = [p for n,p in model.named_parameters() if "segformer.encoder" not in n]
    optimizer = torch.optim.AdamW([
        {"params": enc_p, "lr": LR * 0.1},
        {"params": dec_p, "lr": LR},
    ], weight_decay=0.01)

    scheduler = torch.optim.lr_scheduler.PolynomialLR(
        optimizer, total_iters=EPOCHS * len(train_loader), power=0.9)
    scaler = torch.amp.GradScaler("cuda")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    start_epoch  = 0
    start_batch  = 0
    best_miou    = 0.0
    latest       = CKPT_DIR / "latest.pth"

    if latest.exists():
        log("  Resuming from latest.pth ...")
        ckpt = torch.load(latest, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        start_batch = ckpt.get("batch", -1) + 1
        best_miou   = ckpt.get("best_miou", 0.0)
        # If we saved at end of epoch, start_batch will be 0 next epoch
        if ckpt.get("epoch_complete", False):
            start_epoch += 1
            start_batch  = 0
        log(f"  Resumed epoch={start_epoch}  batch={start_batch}  best_miou={best_miou:.4f}")

    log("\n  Starting...\n")

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        t0    = time.time()
        tloss = nb = 0

        for i, (imgs, masks) in enumerate(train_loader):

            # Skip batches already done in this epoch (after resume)
            if epoch == start_epoch and i < start_batch:
                continue

            imgs  = imgs.to(device,  non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda"):
                out  = model(pixel_values=imgs, labels=masks)
                lup  = F.interpolate(out.logits,
                       size=(PATCH_SIZE, PATCH_SIZE),
                       mode="bilinear", align_corners=False)
                loss = 0.5 * out.loss + 0.5 * criterion(lup, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            tloss += loss.item()
            nb    += 1

            # ── LOG every N batches
            if (i + 1) % LOG_EVERY == 0:
                elapsed = max(time.time() - t0, 1)
                eta     = (len(train_loader) - i - 1) / ((i + 1) / elapsed) / 60
                log(f"  Ep {epoch+1}/{EPOCHS} "
                    f"[{i+1}/{len(train_loader)}] "
                    f"loss={tloss/nb:.4f}  "
                    f"ETA={eta:.1f}m")

            # ── MID-EPOCH SAVE every SAVE_BATCHES batches
            if (i + 1) % SAVE_BATCHES == 0:
                mid_ckpt = {
                    "epoch": epoch, "batch": i,
                    "epoch_complete": False,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler":    scaler.state_dict(),
                    "best_miou": best_miou,
                }
                torch.save(mid_ckpt, latest)
                log(f"  [MID-SAVE] ep={epoch+1} batch={i+1} -- safe to stop")

        # Reset start_batch after first epoch resumes
        start_batch = 0

        # ── VALIDATE
        model.eval()
        vloss = vmiou = nv = 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs  = imgs.to(device,  non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    out  = model(pixel_values=imgs, labels=masks)
                    lup  = F.interpolate(out.logits,
                           size=(PATCH_SIZE, PATCH_SIZE),
                           mode="bilinear", align_corners=False)
                    vloss += criterion(lup, masks).item()
                vmiou += compute_iou(lup.argmax(1), masks)
                nv    += 1

        vm      = vmiou / max(nv, 1)
        ep_time = (time.time() - t0) / 60

        log(f"\n  Epoch {epoch+1}/{EPOCHS} Summary")
        log(f"  Train loss : {tloss/max(nb,1):.4f}")
        log(f"  Val   loss : {vloss/max(nv,1):.4f}")
        log(f"  Val   mIoU : {vm:.4f}")
        log(f"  Time       : {ep_time:.1f}m")
        log(f"  VRAM       : {torch.cuda.memory_allocated()/1e9:.2f} GB")

        ckpt = {
            "epoch": epoch, "batch": len(train_loader)-1,
            "epoch_complete": True,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler":    scaler.state_dict(),
            "val_miou":  vm, "best_miou": best_miou,
        }
        torch.save(ckpt, latest)
        log(f"  Saved latest.pth  (safe to stop)")

        if vm > best_miou:
            best_miou = vm
            torch.save(ckpt, CKPT_DIR / "best.pth")
            log(f"  NEW BEST mIoU={best_miou:.4f}  saved best.pth")

        if (epoch + 1) % SAVE_EVERY == 0:
            torch.save(ckpt, CKPT_DIR / f"epoch_{epoch+1:03d}.pth")
            log(f"  Saved epoch_{epoch+1:03d}.pth")

        log("")

    log("="*55)
    log(f"  COMPLETE  Best mIoU={best_miou:.4f}")
    log(f"  Model: {CKPT_DIR}/best.pth")
    log("="*55)


if __name__ == "__main__":
    main()
