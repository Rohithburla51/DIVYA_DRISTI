"""
02d_reburn_final.py — Final fixed chunked mask burning
=======================================================
FIXES FROM 02c:
  1. PB SHP dir corrected → PB_training_dataSet_shp_file\shp-file\
  2. win_bounds tuple bug fixed (left/bottom/right/top unpacked correctly)
  3. PB SHPs auto-reprojected to match TIF CRS
  4. Railway mapped to road (class 2)

USAGE:
  conda activate svamitva
  python C:\\svamitva_ps1\\scripts\\02d_reburn_final.py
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
CHUNK      = 4096
PATCH_SIZE = 512
STRIDE     = 512

CORRUPTED = {
    "KUTRU_451189_AAKLANKA_451163_ORTHO.tif",
    "SAMLUR_450163_SIYANAR_450164_KUTULNAR_450165_BINJAM_450166_JHODIYAWADAM_450167_ORTHO.tif",
    "PINDORI MAYA SINGH-TUGALWAL_28456_ortho.tif",
}

CG_TIF_DIRS = [BASE / "Training_dataSet_2", BASE / "Training_dataSet_3"]
CG_SHP_DIR  = BASE / "reprojected_shp"

PB_TIF_DIRS = [BASE / "PB_training_dataSet_shp_file"]
PB_SHP_DIR  = BASE / "PB_training_dataSet_shp_file" / "shp-file"   # ← FIXED

SHP_CLASS_MAP = [
    ("bridge",          4),
    ("water_body_line", 3),
    ("water_body",      3),
    ("waterbody_point", 3),
    ("waterbody",       3),
    ("road_centre_line",2),
    ("road_centre",     2),
    ("road",            2),
    ("railway",         2),   # map railway → road class
    ("built_up_area",   1),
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
    name = shp_path.stem.lower().replace(" ", "_")
    for keyword, cid in SHP_CLASS_MAP:
        if keyword in name:
            return cid
    return None

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ─────────────────────────────────────────────────────────────
# LOAD SHP LAYERS
# ─────────────────────────────────────────────────────────────
def load_shp_layers(shp_dir, target_crs=None):
    try:
        import geopandas as gpd
    except ImportError:
        log("pip install geopandas"); sys.exit(1)

    layers = []
    if not shp_dir.exists():
        log(f"  ⚠️  SHP dir not found: {shp_dir}")
        return layers

    for f in sorted(shp_dir.glob("*.shp")):
        cid = shp_to_class_id(f)
        if cid is None:
            log(f"  SKIP (unknown class): {f.name}")
            continue
        try:
            gdf = gpd.read_file(f)
            if len(gdf) == 0:
                log(f"  SKIP (empty): {f.name}")
                continue
            gdf = gdf[~gdf.geometry.isna() & ~gdf.geometry.is_empty]
            if len(gdf) == 0:
                log(f"  SKIP (null geoms): {f.name}")
                continue
            # Reproject to target CRS if needed
            if target_crs and gdf.crs:
                import pyproj
                src_epsg = gdf.crs.to_epsg()
                tgt_epsg = target_crs.to_epsg() if hasattr(target_crs, 'to_epsg') else int(str(target_crs).split(':')[-1])
                if src_epsg != tgt_epsg:
                    gdf = gdf.to_crs(target_crs)
                    log(f"  Reprojected {f.name}: EPSG:{src_epsg} → EPSG:{tgt_epsg}")
            layers.append((gdf, cid, f.name))
            log(f"  ✅ class={cid}  {f.name}  rows={len(gdf)}  crs={gdf.crs}")
        except Exception as e:
            log(f"  ERROR loading {f.name}: {e}")
    return layers

# ─────────────────────────────────────────────────────────────
# BURN ONE TIF — CHUNKED
# ─────────────────────────────────────────────────────────────
def burn_tif_chunked(tif_path, out_path, shp_layers):
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window, bounds as window_bounds
    from shapely.geometry import box

    with rasterio.open(tif_path) as src:
        profile   = src.profile.copy()
        width     = src.width
        height    = src.height
        transform = src.transform
        crs       = src.crs
        tif_bounds = src.bounds

    log(f"  Size: {width}×{height}  CRS: {crs}")
    log(f"  Bounds: left={tif_bounds.left:.1f} bottom={tif_bounds.bottom:.1f} "
        f"right={tif_bounds.right:.1f} top={tif_bounds.top:.1f}")

    # Check if any SHP layer has overlap with this TIF
    tif_box = box(tif_bounds.left, tif_bounds.bottom,
                  tif_bounds.right, tif_bounds.top)
    overlapping = []
    for gdf, cid, fname in shp_layers:
        try:
            if gdf.crs and gdf.crs.to_epsg() != crs.to_epsg():
                gdf = gdf.to_crs(crs)
            clip = gdf[gdf.geometry.intersects(tif_box)]
            if len(clip) > 0:
                overlapping.append((clip, cid, fname))
                log(f"  → {fname}: {len(clip)} features overlap this TIF")
        except Exception as e:
            log(f"  → {fname}: overlap check error: {e}")

    if not overlapping:
        log(f"  ⚠️  NO SHP layers overlap this TIF — mask will be all zeros")
        log(f"  TIF bounds:  {tif_bounds.left:.0f},{tif_bounds.bottom:.0f} → {tif_bounds.right:.0f},{tif_bounds.top:.0f}")

    # Write output mask
    profile.update(count=1, dtype=np.uint8, compress="lzw", driver="GTiff")
    for k in ["photometric", "PHOTOMETRIC", "colorinterp"]:
        profile.pop(k, None)

    total_feature_px = 0

    with rasterio.open(out_path, "w", **profile) as dst:
        n_chunks_x = (width  + CHUNK - 1) // CHUNK
        n_chunks_y = (height + CHUNK - 1) // CHUNK
        total_chunks = n_chunks_x * n_chunks_y
        chunk_num = 0

        for row_start in range(0, height, CHUNK):
            for col_start in range(0, width, CHUNK):
                chunk_num += 1
                cw = min(CHUNK, width  - col_start)
                ch = min(CHUNK, height - row_start)

                win = Window(col_start, row_start, cw, ch)
                win_transform = rasterio.windows.transform(win, transform)

                # ── FIXED: window_bounds returns tuple (left,bottom,right,top)
                wb = window_bounds(win, transform)
                wleft, wbottom, wright, wtop = wb[0], wb[1], wb[2], wb[3]
                chunk_box = box(wleft, wbottom, wright, wtop)

                chunk_mask = np.zeros((ch, cw), dtype=np.uint8)

                for gdf_clip, class_id, fname in overlapping:
                    try:
                        sub = gdf_clip[gdf_clip.geometry.intersects(chunk_box)]
                        if len(sub) == 0:
                            continue
                        shapes = [(g, class_id) for g in sub.geometry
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
                        chunk_mask = np.where(burned > 0, burned, chunk_mask)
                    except Exception as e:
                        continue

                dst.write(chunk_mask, 1, window=win)
                total_feature_px += int(np.sum(chunk_mask > 0))

                if chunk_num % 50 == 0 or chunk_num == total_chunks:
                    pct = 100 * chunk_num // total_chunks
                    log(f"    [{pct:3d}%] chunk {chunk_num}/{total_chunks}  "
                        f"feature_px={total_feature_px:,}")

    return total_feature_px

# ─────────────────────────────────────────────────────────────
# STEP 1 — BURN ALL TIFS
# ─────────────────────────────────────────────────────────────
def step1_burn():
    log("=" * 60)
    log("STEP 1 — Burning masks (chunked 4096×4096)")
    log("=" * 60)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    import rasterio

    tif_groups = [
        (CG_TIF_DIRS, CG_SHP_DIR, "CG"),
        (PB_TIF_DIRS, PB_SHP_DIR, "PB"),
    ]

    results = []
    for tif_dirs, shp_dir, region in tif_groups:
        log(f"\n  ═══ {region} Region — SHP: {shp_dir}")

        # Get CRS from first valid TIF to pre-reproject SHPs
        target_crs = None
        for tdir in tif_dirs:
            if not tdir.exists(): continue
            for tf in tdir.glob("*.tif"):
                if tf.name in CORRUPTED: continue
                try:
                    with rasterio.open(tf) as s:
                        target_crs = s.crs
                    break
                except Exception:
                    continue
            if target_crs: break

        log(f"  Target CRS for reprojection: {target_crs}")
        shp_layers = load_shp_layers(shp_dir, target_crs)
        if not shp_layers:
            log(f"  ⚠️  No valid SHP layers for {region} — skipping")
            continue

        for tdir in tif_dirs:
            if not tdir.exists(): continue
            for tif_path in sorted(tdir.glob("*.tif")):
                if tif_path.name in CORRUPTED:
                    log(f"\n  SKIP (corrupted): {tif_path.name}")
                    continue
                out_path = MASK_DIR / (tif_path.stem + "_mask.tif")
                if out_path.exists():
                    log(f"\n  SKIP (exists): {out_path.name}")
                    results.append((tif_path.name, "skipped"))
                    continue
                log(f"\n  Burning [{region}]: {tif_path.name}")
                try:
                    feat_px = burn_tif_chunked(tif_path, out_path, shp_layers)
                    status = "✅ OK" if feat_px > 0 else "⚠️ ZERO"
                    log(f"  {status}  feature_pixels={feat_px:,}")
                    results.append((tif_path.name, feat_px))
                except Exception as e:
                    log(f"  ❌ ERROR: {e}")
                    results.append((tif_path.name, "error"))

    log("\n  ═══ BURN SUMMARY ═══")
    for name, result in results:
        if result == "skipped":
            log(f"  ⏭️   {name}")
        elif result == "error":
            log(f"  ❌  {name}")
        elif result == 0:
            log(f"  ⚠️   {name}  → ZERO features")
        else:
            log(f"  ✅  {name}  → {result:,} feature pixels")

# ─────────────────────────────────────────────────────────────
# STEP 2 — RETILE
# ─────────────────────────────────────────────────────────────
def step2_retile():
    log("\n" + "=" * 60)
    log("STEP 2 — Retiling patches (512×512)")
    log("=" * 60)
    import rasterio
    from rasterio.windows import Window
    from PIL import Image

    for d in [PATCH_IMG, PATCH_MSK]:
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True)

    all_tif_dirs = CG_TIF_DIRS + PB_TIF_DIRS
    mask_files = sorted(MASK_DIR.glob("*_mask.tif"))
    log(f"  Masks to tile: {len(mask_files)}")

    total = 0
    for mask_path in mask_files:
        stem = mask_path.stem.replace("_mask", "")
        img_path = None
        for tdir in all_tif_dirs:
            c = tdir / (stem + ".tif")
            if c.exists(): img_path = c; break
        if img_path is None:
            log(f"  SKIP (no TIF): {stem}")
            continue

        log(f"  Tiling: {stem}")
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
                            img_data = isrc.read([1,2,3], window=win)
                            msk_data = msrc.read(1, window=win)
                        except Exception:
                            continue
                        if img_data.shape != (3, PATCH_SIZE, PATCH_SIZE):
                            continue
                        name = f"{stem}_r{row}_c{col}"
                        arr  = np.transpose(img_data, (1,2,0)).astype(np.uint8)
                        Image.fromarray(arr).save(PATCH_IMG / f"{name}.png")
                        Image.fromarray(msk_data.astype(np.uint8)).save(
                            PATCH_MSK / f"{name}.png")
                        patches += 1

                    if patches % 5000 == 0 and patches > 0:
                        log(f"    {patches:,} patches so far...")

            log(f"  ✅ {patches:,} patches created")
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
    log("STEP 3 — Augment (4×) + Split 80/20")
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
            log(f"  {i+1}/{len(stems)} augmented...")

    random.shuffle(augmented)
    split = int(0.8 * len(augmented))
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    (SPLIT_DIR / "train.txt").write_text("\n".join(augmented[:split]))
    (SPLIT_DIR / "val.txt").write_text("\n".join(augmented[split:]))
    log(f"  ✅ Train: {split:,}  Val: {len(augmented)-split:,}")
    return len(augmented)

# ─────────────────────────────────────────────────────────────
# STEP 4 — VERIFY
# ─────────────────────────────────────────────────────────────
def step4_verify():
    log("\n" + "=" * 60)
    log("STEP 4 — Class verification")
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

    log(f"  Sampled: {len(sample)} masks")
    log(f"  Classes found: {sorted(all_classes)}")

    if sorted(all_classes) == [0]:
        log("  ❌ STILL ONLY BACKGROUND — SHP bounds don't overlap TIF extents")
        log("  Paste this output and we debug the bounds manually")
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
    log("║  02d_reburn_final.py — Fixed Chunked Burn                ║")
    log("╚══════════════════════════════════════════════════════════╝\n")

    log("  Clearing old masks...")
    for f in MASK_DIR.glob("*_mask.tif"):
        f.unlink()
        log(f"    Deleted: {f.name}")

    step1_burn()
    total = step2_retile()
    if total == 0:
        log("❌ No patches — stopping"); sys.exit(1)
    step3_augment()
    step4_verify()

    elapsed = time.time() - t0
    log(f"\n  COMPLETE in {elapsed/60:.1f}m {elapsed%60:.0f}s")

if __name__ == "__main__":
    main()
