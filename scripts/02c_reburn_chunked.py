"""
02c_reburn_chunked.py — Windowed (chunked) mask burning for large TIFs
=======================================================================
FIXES FROM 02b:
  1. Processes TIFs in 4096x4096 chunks — never loads full TIF into RAM
  2. Correctly pairs CG TIFs → CG SHPs, PB TIFs → PB SHPs
  3. Skips known corrupted TIFs automatically

USAGE:
  conda activate svamitva
  python C:\\svamitva_ps1\\scripts\\02c_reburn_chunked.py
"""

import sys, time, shutil, numpy as np
from pathlib import Path

# ── CONFIG ────────────────────────────────────────────────────
BASE      = Path(r"C:\svamitva_ps1")
MASK_DIR  = BASE / "masks"
PATCH_IMG = BASE / "patches" / "images"
PATCH_MSK = BASE / "patches" / "masks"
AUG_IMG   = BASE / "augmented" / "images"
AUG_MSK   = BASE / "augmented" / "masks"
SPLIT_DIR = BASE / "splits"
CHUNK     = 4096      # pixels per chunk — fits in ~192MB RAM
PATCH_SIZE = 512
STRIDE     = 512

# Known corrupted TIFs — skip always
CORRUPTED = {
    "KUTRU_451189_AAKLANKA_451163_ORTHO.tif",
    "SAMLUR_450163_SIYANAR_450164_KUTULNAR_450165_BINJAM_450166_JHODIYAWADAM_450167_ORTHO.tif",
    "PINDORI MAYA SINGH-TUGALWAL_28456_ortho.tif",
}

# ── CG TIF DIRS + SHP DIR ────────────────────────────────────
CG_TIF_DIRS = [
    BASE / "Training_dataSet_2",
    BASE / "Training_dataSet_3",
]
CG_SHP_DIR = BASE / "reprojected_shp"

# ── PB TIF DIR + SHP DIR ─────────────────────────────────────
PB_TIF_DIRS = [
    BASE / "PB_training_dataSet_shp_file",
]
PB_SHP_DIR = BASE / "PB_training_dataSet_shp_file"

# ── CLASS ID MAP ─────────────────────────────────────────────
SHP_CLASS_MAP = [
    ("bridge",          4),
    ("water_body_line", 3),
    ("water_body",      3),
    ("waterbody",       3),
    ("road_centre",     2),
    ("road",            2),
    ("built_up",        1),
    ("building",        1),
    ("drain",           7),
    ("utility_poly",    9),
    ("utility",         9),
    ("tree",            5),
    ("vegetation",      5),
    ("vehicle",         6),
    ("open_land",       8),
    ("boundary",        10),
]

def shp_to_class_id(shp_path):
    name = shp_path.stem.lower()
    for keyword, cid in SHP_CLASS_MAP:
        if keyword in name:
            return cid
    return None

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ─────────────────────────────────────────────────────────────
# COLLECT SHP LAYERS
# ─────────────────────────────────────────────────────────────
def load_shp_layers(shp_dir):
    """Returns list of (GeoDataFrame, class_id, filename)"""
    try:
        import geopandas as gpd
    except ImportError:
        log("pip install geopandas"); sys.exit(1)

    layers = []
    if not shp_dir.exists():
        log(f"  SHP dir missing: {shp_dir}")
        return layers

    for f in sorted(shp_dir.glob("*.shp")):
        cid = shp_to_class_id(f)
        if cid is None:
            log(f"  SKIP (unknown): {f.name}")
            continue
        try:
            gdf = gpd.read_file(f)
            if len(gdf) == 0:
                log(f"  SKIP (empty): {f.name}")
                continue
            gdf = gdf[~gdf.geometry.isna()]
            gdf = gdf[~gdf.geometry.is_empty]
            if len(gdf) == 0:
                log(f"  SKIP (null geoms): {f.name}")
                continue
            layers.append((gdf, cid, f.name))
            log(f"  Loaded class={cid}  {f.name}  rows={len(gdf)}")
        except Exception as e:
            log(f"  ERROR loading {f.name}: {e}")
    return layers

# ─────────────────────────────────────────────────────────────
# BURN ONE TIF — CHUNKED WINDOWED APPROACH
# ─────────────────────────────────────────────────────────────
def burn_tif_chunked(tif_path, out_path, shp_layers):
    try:
        import rasterio
        from rasterio.features import rasterize
        from rasterio.windows import Window
        from shapely.geometry import box
    except ImportError as e:
        log(f"Missing: {e}"); sys.exit(1)

    with rasterio.open(tif_path) as src:
        profile = src.profile.copy()
        width   = src.width
        height  = src.height
        transform = src.transform
        crs     = src.crs
        bounds  = src.bounds

    log(f"  Size: {width}x{height}  CRS: {crs}")
    log(f"  Bounds: {bounds}")

    # Create output mask TIF (all zeros, uint8, single band)
    profile.update(count=1, dtype=np.uint8, compress="lzw",
                   driver="GTiff", photometric=None)
    # Remove any photometric interpretation keys that cause issues
    for k in ["photometric", "PHOTOMETRIC"]:
        profile.pop(k, None)

    total_feature_px = 0

    with rasterio.open(out_path, "w", **profile) as dst:
        # Process in CHUNK x CHUNK windows
        n_chunks_x = (width  + CHUNK - 1) // CHUNK
        n_chunks_y = (height + CHUNK - 1) // CHUNK
        total_chunks = n_chunks_x * n_chunks_y
        chunk_num = 0

        for row_start in range(0, height, CHUNK):
            for col_start in range(0, width, CHUNK):
                chunk_num += 1
                row_end = min(row_start + CHUNK, height)
                col_end = min(col_start + CHUNK, width)
                ch = row_end - row_start
                cw = col_end - col_start

                win = Window(col_start, row_start, cw, ch)
                win_transform = rasterio.windows.transform(win, transform)

                # Spatial bounds of this chunk
                from rasterio.windows import bounds as win_bounds
                wbounds = win_bounds(win, transform)
                chunk_box = box(wbounds.left, wbounds.bottom,
                                wbounds.right, wbounds.top)

                # Accumulate burned classes — background=0
                chunk_mask = np.zeros((ch, cw), dtype=np.uint8)

                for gdf, class_id, fname in shp_layers:
                    try:
                        # Reproject if needed
                        if gdf.crs and gdf.crs.to_epsg() != crs.to_epsg():
                            gdf = gdf.to_crs(crs)

                        # Filter to chunk bounds
                        clip = gdf[gdf.geometry.intersects(chunk_box)]
                        if len(clip) == 0:
                            continue

                        shapes = [(g, class_id) for g in clip.geometry
                                  if g is not None and not g.is_empty]
                        if not shapes:
                            continue

                        burned = rasterize(
                            shapes,
                            out_shape=(ch, cw),
                            transform=win_transform,
                            fill=0,
                            dtype=np.uint8,
                            all_touched=True,
                        )
                        # Higher priority classes overwrite lower
                        chunk_mask = np.where(burned > 0, burned, chunk_mask)

                    except Exception as e:
                        log(f"    chunk burn error ({fname}): {e}")
                        continue

                # Write chunk to output
                dst.write(chunk_mask, 1, window=win)
                total_feature_px += int(np.sum(chunk_mask > 0))

                if chunk_num % 20 == 0 or chunk_num == total_chunks:
                    log(f"    Chunk {chunk_num}/{total_chunks} "
                        f"({100*chunk_num//total_chunks}%)  "
                        f"feature_px_so_far={total_feature_px:,}")

    return total_feature_px

# ─────────────────────────────────────────────────────────────
# STEP 1 — BURN ALL TIFS
# ─────────────────────────────────────────────────────────────
def step1_burn():
    log("=" * 60)
    log("STEP 1 — Chunked mask burning (4096×4096 tiles)")
    log("=" * 60)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    # Build TIF → SHP mapping
    tif_groups = [
        (CG_TIF_DIRS, CG_SHP_DIR, "CG"),
        (PB_TIF_DIRS, PB_SHP_DIR, "PB"),
    ]

    all_results = []

    for tif_dirs, shp_dir, region in tif_groups:
        log(f"\n  === {region} Region ===")
        log(f"  Loading SHP layers from: {shp_dir}")
        shp_layers = load_shp_layers(shp_dir)

        if not shp_layers:
            log(f"  ⚠️  No valid SHP layers found for {region} — skipping")
            continue

        for tdir in tif_dirs:
            if not tdir.exists():
                continue
            for tif_path in sorted(tdir.glob("*.tif")):
                if tif_path.name in CORRUPTED:
                    log(f"\n  SKIP (corrupted): {tif_path.name}")
                    continue

                out_path = MASK_DIR / (tif_path.stem + "_mask.tif")
                if out_path.exists():
                    log(f"\n  SKIP (exists): {out_path.name}")
                    all_results.append((tif_path.name, True))
                    continue

                log(f"\n  Burning: {tif_path.name}")
                try:
                    feat_px = burn_tif_chunked(tif_path, out_path, shp_layers)
                    status = "✅" if feat_px > 0 else "⚠️  ZERO"
                    log(f"  {status}  Total feature pixels: {feat_px:,}")
                    all_results.append((tif_path.name, feat_px > 0))
                except Exception as e:
                    log(f"  ERROR: {e}")
                    all_results.append((tif_path.name, False))

    log("\n  === BURN SUMMARY ===")
    for name, ok in all_results:
        log(f"  {'✅' if ok else '❌'}  {name}")

    return all_results

# ─────────────────────────────────────────────────────────────
# STEP 2 — RETILE PATCHES
# ─────────────────────────────────────────────────────────────
def step2_retile():
    log("\n" + "=" * 60)
    log("STEP 2 — Retiling patches")
    log("=" * 60)
    try:
        import rasterio
        from rasterio.windows import Window
        from PIL import Image
    except ImportError as e:
        log(f"Missing: {e}"); sys.exit(1)

    for d in [PATCH_IMG, PATCH_MSK]:
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True)

    all_tif_dirs = CG_TIF_DIRS + PB_TIF_DIRS
    mask_files = sorted(MASK_DIR.glob("*_mask.tif"))
    log(f"  Mask TIFs found: {len(mask_files)}")

    total = 0
    for mask_path in mask_files:
        stem = mask_path.stem.replace("_mask", "")
        img_path = None
        for tdir in all_tif_dirs:
            c = tdir / (stem + ".tif")
            if c.exists():
                img_path = c; break

        if img_path is None:
            log(f"  SKIP: no TIF for {mask_path.name}")
            continue

        log(f"  Tiling: {stem}")
        try:
            with rasterio.open(img_path) as isrc:
                w, h = isrc.width, isrc.height

            with rasterio.open(mask_path) as msrc:
                pass  # just check it opens

            patches = 0
            with rasterio.open(img_path) as isrc, \
                 rasterio.open(mask_path) as msrc:

                for row in range(0, h - PATCH_SIZE + 1, STRIDE):
                    for col in range(0, w - PATCH_SIZE + 1, STRIDE):
                        win = Window(col, row, PATCH_SIZE, PATCH_SIZE)

                        try:
                            img_data  = isrc.read([1,2,3], window=win)
                            msk_data  = msrc.read(1,       window=win)
                        except Exception:
                            continue

                        if img_data.shape != (3, PATCH_SIZE, PATCH_SIZE):
                            continue

                        name = f"{stem}_r{row}_c{col}"
                        img_arr = np.transpose(img_data, (1,2,0)).astype(np.uint8)
                        Image.fromarray(img_arr).save(PATCH_IMG / f"{name}.png")
                        Image.fromarray(msk_data.astype(np.uint8)).save(
                            PATCH_MSK / f"{name}.png")
                        patches += 1

            unique = np.unique(msk_data).tolist()
            log(f"  ✅ {patches:,} patches | last tile classes={unique}")
            total += patches

        except Exception as e:
            log(f"  ERROR: {e}")

    log(f"\n  Total patches: {total:,}")
    return total

# ─────────────────────────────────────────────────────────────
# STEP 3 — AUGMENT + SPLIT
# ─────────────────────────────────────────────────────────────
def step3_augment():
    log("\n" + "=" * 60)
    log("STEP 3 — Augment + Split")
    log("=" * 60)
    from PIL import Image
    import random

    for d in [AUG_IMG, AUG_MSK]:
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True)

    stems = [f.stem for f in sorted(PATCH_IMG.glob("*.png"))]
    log(f"  Raw patches: {len(stems):,}")
    augmented = []

    for i, stem in enumerate(stems):
        try:
            img  = Image.open(PATCH_IMG / f"{stem}.png").convert("RGB")
            mask = Image.open(PATCH_MSK / f"{stem}.png")
        except Exception:
            continue

        for j, (ai, am) in enumerate([
            (img, mask),
            (img.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)),
            (img.transpose(Image.FLIP_TOP_BOTTOM), mask.transpose(Image.FLIP_TOP_BOTTOM)),
            (img.rotate(90), mask.rotate(90)),
        ]):
            name = f"{stem}_aug{j}"
            ai.save(AUG_IMG / f"{name}.png")
            am.save(AUG_MSK / f"{name}.png")
            augmented.append(name)

        if (i+1) % 2000 == 0:
            log(f"  Augmented {i+1}/{len(stems)}...")

    random.shuffle(augmented)
    split = int(0.8 * len(augmented))
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    (SPLIT_DIR/"train.txt").write_text("\n".join(augmented[:split]))
    (SPLIT_DIR/"val.txt").write_text("\n".join(augmented[split:]))
    log(f"  Train: {split:,}  Val: {len(augmented)-split:,}")
    return len(augmented)

# ─────────────────────────────────────────────────────────────
# STEP 4 — VERIFY
# ─────────────────────────────────────────────────────────────
def step4_verify():
    log("\n" + "=" * 60)
    log("STEP 4 — Final class verification")
    log("=" * 60)
    from PIL import Image

    files = list(AUG_MSK.glob("*.png"))
    sample = files[:1000]
    all_classes = set()
    for f in sample:
        try:
            m = np.array(Image.open(f))
            all_classes.update(np.unique(m).tolist())
        except Exception:
            continue

    log(f"  Sampled: {len(sample)} masks")
    log(f"  Classes found: {sorted(all_classes)}")

    if sorted(all_classes) == [0]:
        log("  ❌ STILL ONLY BACKGROUND")
        log("  → The SHP bounds do not overlap the TIF extents")
        log("  → Run the bounds check below and paste output:")
        log("")
        log("  import geopandas as gpd, rasterio")
        log("  from pathlib import Path")
        log("  # compare TIF bounds vs SHP bounds manually")
    else:
        log(f"  ✅ SUCCESS — {len(all_classes)} classes present in masks")
        log("  ✅ Rerun: python 03_make_masks.py")
        log("  ✅ Then:  python 04_train_segformer.py")

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    log("╔══════════════════════════════════════════════════════════╗")
    log("║  02c_reburn_chunked.py — Windowed Burn (4096 chunks)     ║")
    log("╚══════════════════════════════════════════════════════════╝")
    log(f"  Chunk size : {CHUNK}×{CHUNK} px (~192 MB/chunk)")
    log(f"  CG SHP dir : {CG_SHP_DIR}")
    log(f"  PB SHP dir : {PB_SHP_DIR}\n")

    # Clear broken masks
    log("  Clearing old masks...")
    for f in MASK_DIR.glob("*_mask.tif"):
        f.unlink()

    step1_burn()
    total = step2_retile()
    if total == 0:
        log("❌ No patches created — stopping"); sys.exit(1)
    step3_augment()
    step4_verify()

    elapsed = time.time() - t0
    log(f"\n  COMPLETE in {elapsed/60:.1f}m {elapsed%60:.0f}s")

if __name__ == "__main__":
    main()
