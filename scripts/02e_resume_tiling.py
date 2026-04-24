"""
02e_resume_tiling.py — Resume tiling from where 02d stopped
=============================================================
SAFE TO RUN AFTER STOPPING 02d mid-way.

HOW IT WORKS:
  - Checks which TIFs already have patches in patches\images\
  - Skips those TIFs entirely
  - Only tiles the remaining TIFs
  - Then re-augments and re-splits everything
  - Does NOT delete existing patches
  - Does NOT re-burn masks (keeps the good ones)

USAGE:
  conda activate svamitva
  python C:\\svamitva_ps1\\scripts\\02e_resume_tiling.py
"""

import sys, time, shutil, numpy as np
from pathlib import Path

# ── CONFIG ────────────────────────────────────────────────────
BASE       = Path(r"C:\svamitva_ps1")
MASK_DIR   = BASE / "masks"
PATCH_IMG  = BASE / "patches" / "images"
PATCH_MSK  = BASE / "patches" / "masks"
AUG_IMG    = BASE / "augmented" / "images"
AUG_MSK    = BASE / "augmented" / "masks"
SPLIT_DIR  = BASE / "splits"
PATCH_SIZE = 512
STRIDE     = 512

CG_TIF_DIRS = [BASE / "Training_dataSet_2", BASE / "Training_dataSet_3"]
PB_TIF_DIRS = [BASE / "PB_training_dataSet_shp_file"]
ALL_TIF_DIRS = CG_TIF_DIRS + PB_TIF_DIRS

CORRUPTED = {
    "KUTRU_451189_AAKLANKA_451163_ORTHO.tif",
    "SAMLUR_450163_SIYANAR_450164_KUTULNAR_450165_BINJAM_450166_JHODIYAWADAM_450167_ORTHO.tif",
    "PINDORI MAYA SINGH-TUGALWAL_28456_ortho.tif",
}

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ─────────────────────────────────────────────────────────────
# STEP 1 — CHECK WHAT'S ALREADY DONE
# ─────────────────────────────────────────────────────────────
def step1_check_progress():
    log("=" * 60)
    log("STEP 1 — Checking existing tiling progress")
    log("=" * 60)

    PATCH_IMG.mkdir(parents=True, exist_ok=True)
    PATCH_MSK.mkdir(parents=True, exist_ok=True)

    # Find all TIF stems that already have patches
    existing_patches = list(PATCH_IMG.glob("*.png"))
    log(f"  Existing patches found: {len(existing_patches):,}")

    # Extract which TIF stems are already tiled
    # Patch names look like: STEMNAME_r512_c1024_aug0.png
    # We look for stems matching mask TIF names
    mask_files = sorted(MASK_DIR.glob("*_mask.tif"))
    log(f"  Mask TIFs available: {len(mask_files)}")

    already_tiled = set()
    pending = []

    for mask_path in mask_files:
        stem = mask_path.stem.replace("_mask", "")
        # Check if any patch starts with this stem
        count = sum(1 for p in existing_patches if p.stem.startswith(stem))
        if count > 0:
            already_tiled.add(stem)
            log(f"  ✅ DONE    {stem}  ({count:,} patches)")
        else:
            pending.append(mask_path)
            log(f"  ⏳ PENDING {stem}")

    log(f"\n  Already tiled: {len(already_tiled)} TIFs")
    log(f"  Still pending: {len(pending)} TIFs")
    return already_tiled, pending

# ─────────────────────────────────────────────────────────────
# STEP 2 — TILE REMAINING TIFs
# ─────────────────────────────────────────────────────────────
def step2_tile_remaining(pending):
    log("\n" + "=" * 60)
    log("STEP 2 — Tiling remaining TIFs")
    log("=" * 60)

    if not pending:
        log("  Nothing to tile — all TIFs already done!")
        return 0

    try:
        import rasterio
        from rasterio.windows import Window
        from PIL import Image
    except ImportError as e:
        log(f"Missing: {e}"); sys.exit(1)

    new_patches = 0

    for mask_path in pending:
        stem = mask_path.stem.replace("_mask", "")

        # Find matching image TIF
        img_path = None
        for tdir in ALL_TIF_DIRS:
            c = tdir / (stem + ".tif")
            if c.exists():
                img_path = c
                break

        if img_path is None:
            log(f"  SKIP (no TIF found): {stem}")
            continue

        log(f"\n  Tiling: {stem}")
        patches = 0

        try:
            with rasterio.open(img_path) as isrc:
                w, h = isrc.width, isrc.height
            log(f"    TIF size: {w}×{h}")

            with rasterio.open(img_path) as isrc, \
                 rasterio.open(mask_path) as msrc:

                for row in range(0, h - PATCH_SIZE + 1, STRIDE):
                    for col in range(0, w - PATCH_SIZE + 1, STRIDE):
                        win = Window(col, row, PATCH_SIZE, PATCH_SIZE)
                        try:
                            img_data = isrc.read([1, 2, 3], window=win)
                            msk_data = msrc.read(1, window=win)
                        except Exception:
                            continue
                        if img_data.shape != (3, PATCH_SIZE, PATCH_SIZE):
                            continue

                        name    = f"{stem}_r{row}_c{col}"
                        img_arr = np.transpose(img_data, (1, 2, 0)).astype(np.uint8)
                        from PIL import Image as PILImage
                        PILImage.fromarray(img_arr).save(PATCH_IMG / f"{name}.png")
                        PILImage.fromarray(msk_data.astype(np.uint8)).save(
                            PATCH_MSK / f"{name}.png")
                        patches += 1

                    if patches % 5000 == 0 and patches > 0:
                        log(f"    {patches:,} patches...")

            log(f"  ✅ {patches:,} patches created for {stem}")
            new_patches += patches

        except Exception as e:
            log(f"  ERROR tiling {stem}: {e}")
            continue

    log(f"\n  New patches created: {new_patches:,}")
    return new_patches

# ─────────────────────────────────────────────────────────────
# STEP 3 — AUGMENT ALL PATCHES (including existing)
# ─────────────────────────────────────────────────────────────
def step3_augment():
    log("\n" + "=" * 60)
    log("STEP 3 — Augmenting ALL patches (4×)")
    log("=" * 60)

    from PIL import Image
    import random

    # Clear old augmented — rebuild fresh from all patches
    log("  Clearing old augmented folder...")
    if AUG_IMG.exists(): shutil.rmtree(AUG_IMG)
    if AUG_MSK.exists(): shutil.rmtree(AUG_MSK)
    AUG_IMG.mkdir(parents=True)
    AUG_MSK.mkdir(parents=True)

    stems = [f.stem for f in sorted(PATCH_IMG.glob("*.png"))]
    log(f"  Total raw patches to augment: {len(stems):,}")

    augmented = []
    for i, stem in enumerate(stems):
        try:
            img  = Image.open(PATCH_IMG / f"{stem}.png").convert("RGB")
            mask = Image.open(PATCH_MSK / f"{stem}.png")
        except Exception:
            continue

        for j, (ai, am) in enumerate([
            (img, mask),
            (img.transpose(Image.FLIP_LEFT_RIGHT),
             mask.transpose(Image.FLIP_LEFT_RIGHT)),
            (img.transpose(Image.FLIP_TOP_BOTTOM),
             mask.transpose(Image.FLIP_TOP_BOTTOM)),
            (img.rotate(90), mask.rotate(90)),
        ]):
            name = f"{stem}_aug{j}"
            ai.save(AUG_IMG / f"{name}.png")
            am.save(AUG_MSK / f"{name}.png")
            augmented.append(name)

        if (i + 1) % 5000 == 0:
            log(f"  Augmented {i+1:,}/{len(stems):,}...")

    random.shuffle(augmented)
    split = int(0.8 * len(augmented))
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    (SPLIT_DIR / "train.txt").write_text("\n".join(augmented[:split]))
    (SPLIT_DIR / "val.txt").write_text("\n".join(augmented[split:]))

    log(f"  ✅ Total augmented: {len(augmented):,}")
    log(f"  ✅ Train: {split:,}  Val: {len(augmented)-split:,}")
    return len(augmented)

# ─────────────────────────────────────────────────────────────
# STEP 4 — VERIFY
# ─────────────────────────────────────────────────────────────
def step4_verify():
    log("\n" + "=" * 60)
    log("STEP 4 — Final class verification")
    log("=" * 60)
    from PIL import Image

    files  = list(AUG_MSK.glob("*.png"))
    sample = files[:1000]
    all_classes = set()
    for f in sample:
        try:
            m = np.array(Image.open(f))
            all_classes.update(np.unique(m).tolist())
        except Exception:
            continue

    total_aug   = len(list(AUG_IMG.glob("*.png")))
    total_train = sum(1 for _ in open(SPLIT_DIR / "train.txt"))
    total_val   = sum(1 for _ in open(SPLIT_DIR / "val.txt"))

    log(f"  Sampled : {len(sample):,} masks")
    log(f"  Classes : {sorted(all_classes)}")
    log(f"  Augmented total : {total_aug:,}")
    log(f"  Train split     : {total_train:,}")
    log(f"  Val split       : {total_val:,}")

    if sorted(all_classes) == [0]:
        log("  ❌ STILL ONLY BACKGROUND — something went wrong")
    else:
        log(f"  ✅ SUCCESS — {len(all_classes)} classes present!")
        log("  ✅ Now run: python 03_make_masks.py")
        log("  ✅ Then:    python 04_train_segformer.py")

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    log("╔══════════════════════════════════════════════════════════╗")
    log("║  02e_resume_tiling.py — Safe Resume Script               ║")
    log("╚══════════════════════════════════════════════════════════╝")
    log("  Masks are kept. Only missing TIFs will be tiled.\n")

    already_tiled, pending = step1_check_progress()
    step2_tile_remaining(pending)
    step3_augment()
    step4_verify()

    elapsed = time.time() - t0
    log(f"\n  COMPLETE in {elapsed/60:.1f}m {elapsed%60:.0f}s")

if __name__ == "__main__":
    main()
