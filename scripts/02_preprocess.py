# -*- coding: utf-8 -*-
"""
=============================================================================
SVAMITVA PS-1 | PHASE 2: PREPROCESSING PIPELINE (FIXED)
=============================================================================
FIXES:
  1. ASCII-only logging  (no emoji -> no cp1252 crash on Windows)
  2. Hardcoded SHP class mapping for your actual file names
  3. Chunked rasterization  (4096x4096 windows -> no OOM on 22 GB TIFs)
=============================================================================
"""

import os, gc, sys, glob, json, time, shutil, random, logging, warnings, traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize as rio_rasterize
from rasterio.windows import Window
import cv2
from tqdm import tqdm
import albumentations as A
from shapely.geometry import box

warnings.filterwarnings("ignore")

# ── Fix Windows console encoding ─────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR = Path(r"C:\svamitva_ps1")

CG_TIF_DIRS = [BASE_DIR / "Training_dataSet_2", BASE_DIR / "Training_dataSet_3"]
PB_TIF_DIR  = BASE_DIR / "PB_training_dataSet_shp_file"
CG_SHP_DIR  = BASE_DIR / "shp-file"
PB_SHP_DIR  = BASE_DIR / "PB_training_dataSet_shp_file"

REPROJ_DIR  = BASE_DIR / "reprojected_shp"
MASK_DIR    = BASE_DIR / "masks"
PATCH_IMG   = BASE_DIR / "patches" / "images"
PATCH_MASK  = BASE_DIR / "patches" / "masks"
AUG_IMG     = BASE_DIR / "augmented" / "images"
AUG_MASK    = BASE_DIR / "augmented" / "masks"
SPLIT_DIR   = BASE_DIR / "splits"
LOG_DIR     = BASE_DIR / "logs"

SRC_CRS = "EPSG:3857"
DST_CRS = "EPSG:32644"

TILE_SIZE    = 512
TILE_OVERLAP = 64
MIN_VALID    = 0.60
MIN_POS      = 0.02
AUG_MULTIPLIER = 3
TRAIN_RATIO  = 0.80
RANDOM_SEED  = 42
CHUNK_SIZE   = 4096   # Process mask in 4096x4096 windows to avoid OOM

# =============================================================================
# CLASS CONFIG — HARDCODED TO YOUR ACTUAL SHP FILE NAMES
# =============================================================================
# Keys = class name used internally
# "shp_keywords" = substrings to match in reprojected SHP filename (lowercase)
CLASS_CONFIG = {
    "building"  : {"id": 1,  "shp_keywords": ["built_up_area", "building", "house"]},
    "road"      : {"id": 2,  "shp_keywords": ["road", "road_centre"]},
    "waterbody" : {"id": 3,  "shp_keywords": ["water_body", "waterbody", "water_body_line", "waterbody_point"]},
    "bridge"    : {"id": 4,  "shp_keywords": ["bridge"]},
    "structure" : {"id": 5,  "shp_keywords": ["utility_poly", "utility"]},
}
NUM_CLASSES = len(CLASS_CONFIG)

# =============================================================================
# LOGGER
# =============================================================================
LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = LOG_DIR / f"02_preprocess_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)8s | %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# =============================================================================
# UTILITIES
# =============================================================================
def make_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

def timer(fn):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = fn(*args, **kwargs)
        log.info(f"  >> {fn.__name__} done in {time.time()-t0:.1f}s")
        return result
    return wrapper

def discover_tif_files():
    tifs = []
    seen = set()
    for d in CG_TIF_DIRS:
        for f in list(Path(d).glob("*.tif")) + list(Path(d).glob("*.TIF")):
            if f.name not in seen:
                tifs.append(f)
                seen.add(f.name)
    for f in list(Path(PB_TIF_DIR).glob("*.tif")) + list(Path(PB_TIF_DIR).glob("*.TIF")):
        if f.name not in seen:
            tifs.append(f)
            seen.add(f.name)
    log.info(f"  Total unique training TIFs: {len(tifs)}")
    for t in tifs:
        log.info(f"    {t.name}  ({t.stat().st_size/1e9:.2f} GB)")
    return tifs

def match_shp_to_classes(reproj_dir: Path) -> dict:
    """Match reprojected SHP files to CLASS_CONFIG using keyword matching."""
    shp_files = list(reproj_dir.glob("*.shp"))
    class_map = {k: [] for k in CLASS_CONFIG}

    for shp in shp_files:
        name_lower = shp.stem.lower()
        matched = False
        for cls, cfg in CLASS_CONFIG.items():
            for kw in cfg["shp_keywords"]:
                if kw in name_lower:
                    class_map[cls].append(shp)
                    log.info(f"  Matched: {shp.name} -> [{cls}]  (keyword: {kw})")
                    matched = True
                    break
            if matched:
                break
        if not matched:
            log.warning(f"  WARNING: No class match for {shp.name} -- SKIPPED")

    for cls, files in class_map.items():
        if not files:
            log.warning(f"  Class [{cls}]: no SHP found -- mask will be empty")
    return class_map

# =============================================================================
# STEP 1 -- REPROJECT SHP: EPSG:3857 -> EPSG:32644
# =============================================================================
@timer
def step1_reproject_shp():
    log.info("=" * 70)
    log.info("STEP 1 | Reprojecting SHP: EPSG:3857 -> EPSG:32644")
    log.info("=" * 70)
    make_dirs(REPROJ_DIR)

    shp_sources = []
    if CG_SHP_DIR.exists():
        shp_sources.append(("CG", CG_SHP_DIR))
    if PB_SHP_DIR.exists() and PB_SHP_DIR != CG_SHP_DIR:
        shp_sources.append(("PB", PB_SHP_DIR))

    manifest = {}

    for region, shp_dir in shp_sources:
        shp_files = list(shp_dir.glob("*.shp"))
        log.info(f"  [{region}] {len(shp_files)} SHP files in {shp_dir}")

        for shp_path in tqdm(shp_files, desc=f"  Reprojecting [{region}]"):
            out_name = f"{region}_{shp_path.stem}_32644.shp"
            out_path = REPROJ_DIR / out_name

            if out_path.exists():
                log.info(f"    SKIP (exists): {out_name}")
                manifest[str(shp_path)] = str(out_path)
                continue

            try:
                gdf = gpd.read_file(shp_path)
                log.info(f"    {shp_path.name}: {len(gdf)} features | CRS={gdf.crs}")

                if gdf.empty:
                    log.warning(f"    EMPTY: {shp_path.name} -- skipping")
                    continue

                if gdf.crs is None:
                    gdf = gdf.set_crs(SRC_CRS, allow_override=True)
                elif gdf.crs.to_epsg() == 32644:
                    gdf.to_file(out_path)
                    manifest[str(shp_path)] = str(out_path)
                    continue

                gdf_r = gdf.to_crs(DST_CRS)
                n_invalid = (~gdf_r.is_valid).sum()
                if n_invalid > 0:
                    log.warning(f"    Fixing {n_invalid} invalid geometries")
                    gdf_r["geometry"] = gdf_r["geometry"].buffer(0)

                gdf_r.to_file(out_path)
                manifest[str(shp_path)] = str(out_path)
                log.info(f"    OK: {out_name}  ({len(gdf_r)} features)")

            except Exception as e:
                log.error(f"    ERROR reprojecting {shp_path.name}: {e}")
                traceback.print_exc()

    with open(REPROJ_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    log.info(f"  Manifest saved.")

# =============================================================================
# STEP 2 -- RASTERIZE SHP -> MULTI-CLASS MASKS  (CHUNKED, MEMORY SAFE)
# =============================================================================
def get_tif_meta(tif_path):
    with rasterio.open(tif_path) as src:
        return {
            "crs": src.crs, "transform": src.transform,
            "width": src.width, "height": src.height,
            "bounds": src.bounds, "nodata": src.nodata,
        }

def rasterize_class_to_window(gdf, transform, win_height, win_width, win_transform, class_id):
    """Rasterize one class into a single window tile. Memory safe."""
    if gdf is None or gdf.empty:
        return np.zeros((win_height, win_width), dtype=np.uint8)

    shapes = [
        (geom, class_id)
        for geom in gdf.geometry
        if geom is not None and not geom.is_empty
    ]
    if not shapes:
        return np.zeros((win_height, win_width), dtype=np.uint8)

    burned = rio_rasterize(
        shapes,
        out_shape  = (win_height, win_width),
        transform  = win_transform,
        fill       = 0,
        dtype      = np.uint8,
        all_touched = True,
    )
    return burned


@timer
def step2_rasterize_masks():
    log.info("=" * 70)
    log.info("STEP 2 | Rasterizing SHP -> multi-class masks (CHUNKED)")
    log.info("=" * 70)
    make_dirs(MASK_DIR)

    tif_files = discover_tif_files()
    class_map = match_shp_to_classes(REPROJ_DIR)

    # Pre-load all GDFs
    log.info("  Loading GeoDataFrames...")
    class_gdfs = {}
    for cls, shp_list in class_map.items():
        frames = []
        for shp in shp_list:
            try:
                g = gpd.read_file(shp)
                if not g.empty:
                    frames.append(g)
            except Exception as e:
                log.error(f"  Error reading {shp}: {e}")
        if frames:
            merged = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=DST_CRS)
            class_gdfs[cls] = merged
            log.info(f"  Class [{cls}]: {len(merged)} features")
        else:
            class_gdfs[cls] = None
            log.warning(f"  Class [{cls}]: EMPTY")

    for tif_path in tqdm(tif_files, desc="  Making masks"):
        try:                                          # ← ADDED
            tif_name   = tif_path.stem
            out_path   = MASK_DIR / f"{tif_name}_multiclass.tif"

            if out_path.exists():
                log.info(f"  SKIP (exists): {out_path.name}")
                continue

            log.info(f"  Processing: {tif_path.name}")
            meta = get_tif_meta(tif_path)
            H, W = meta["height"], meta["width"]
            log.info(f"    Size: {W} x {H}  ({W*H/1e9:.2f} Gpx)")

            out_profile = {
                "driver": "GTiff", "dtype": "uint8",
                "width": W, "height": H, "count": 1,
                "crs": meta["crs"], "transform": meta["transform"],
                "compress": "lzw", "predictor": 2,
                "tiled": True, "blockxsize": 512, "blockysize": 512,
            }

            with rasterio.open(out_path, "w", **out_profile) as dst:
                y_starts = list(range(0, H, CHUNK_SIZE))
                x_starts = list(range(0, W, CHUNK_SIZE))
                n_chunks = len(y_starts) * len(x_starts)
                log.info(f"    Processing {n_chunks} chunks ({CHUNK_SIZE}x{CHUNK_SIZE})...")

                with tqdm(total=n_chunks, desc=f"    Chunks [{tif_name[:30]}]", leave=False) as pbar:
                    for y0 in y_starts:
                        for x0 in x_starts:
                            ch = min(CHUNK_SIZE, H - y0)
                            cw = min(CHUNK_SIZE, W - x0)

                            win = Window(x0, y0, cw, ch)
                            win_transform = rasterio.windows.transform(win, meta["transform"])

                            chunk_mask = np.zeros((ch, cw), dtype=np.uint8)

                            for cls, cfg in CLASS_CONFIG.items():
                                gdf = class_gdfs.get(cls)
                                if gdf is None:
                                    continue
                                class_id = cfg["id"]

                                chunk_bounds = rasterio.windows.bounds(win, meta["transform"])
                                chunk_box = box(*chunk_bounds)
                                gdf_clip = gdf[gdf.intersects(chunk_box)]

                                if gdf_clip.empty:
                                    continue

                                burned = rasterize_class_to_window(
                                    gdf_clip, meta["transform"],
                                    ch, cw, win_transform, class_id
                                )
                                chunk_mask[burned == class_id] = class_id

                            dst.write(chunk_mask, 1, window=win)
                            pbar.update(1)

                            del chunk_mask
                            gc.collect()

            log.info(f"    Sampling class distribution from mask...")
            class_counts = {i: 0 for i in range(NUM_CLASSES + 1)}
            sample_total = 0
            with rasterio.open(out_path) as src_check:
                for y0 in range(0, H, CHUNK_SIZE * 4):
                    for x0 in range(0, W, CHUNK_SIZE * 4):
                        ch = min(CHUNK_SIZE * 4, H - y0)
                        cw = min(CHUNK_SIZE * 4, W - x0)
                        sample = src_check.read(1, window=Window(x0, y0, cw, ch))
                        u, c = np.unique(sample, return_counts=True)
                        for ui, ci in zip(u, c):
                            class_counts[int(ui)] = class_counts.get(int(ui), 0) + ci
                        sample_total += ch * cw

            log.info(f"    Class distribution (sampled):")
            for cid, cnt in sorted(class_counts.items()):
                if cnt == 0:
                    continue
                pct = 100.0 * cnt / sample_total
                cname = "background" if cid == 0 else next(
                    (k for k, v in CLASS_CONFIG.items() if v["id"] == cid), f"class_{cid}"
                )
                log.info(f"      [{cid}] {cname:12s}: {cnt:>12,d} px  ({pct:.3f}%)")

            log.info(f"    OK: {out_path.name}")

        except Exception as e:                        # ← ADDED
            log.error(f"SKIPPING corrupted file: {tif_path.name} | {e}")
            continue                                  # ← ADDED
# =============================================================================
# STEP 3 -- TILE TIFs + MASKS -> 512x512 PATCHES
# =============================================================================
def tile_one_tif(tif_path, mask_path, stride):
    tif_name = tif_path.stem
    n_saved  = 0

    with rasterio.open(tif_path) as src_img, rasterio.open(mask_path) as src_mask:
        W, H = src_img.width, src_img.height
        y_starts = list(range(0, H - TILE_SIZE + 1, stride))
        x_starts = list(range(0, W - TILE_SIZE + 1, stride))
        if y_starts and y_starts[-1] + TILE_SIZE < H:
            y_starts.append(H - TILE_SIZE)
        if x_starts and x_starts[-1] + TILE_SIZE < W:
            x_starts.append(W - TILE_SIZE)

        for y0 in y_starts:
            for x0 in x_starts:
                win = Window(x0, y0, TILE_SIZE, TILE_SIZE)
                img  = src_img.read(window=win)     # (C, H, W)
                mask = src_mask.read(1, window=win)  # (H, W)

                # Skip mostly-NODATA tiles
                if src_img.nodata is not None:
                    valid_frac = np.mean(img[0] != src_img.nodata)
                else:
                    valid_frac = np.mean(img.sum(axis=0) > 0)
                if valid_frac < MIN_VALID:
                    continue

                # Skip mostly-background tiles (keep 10% for balance)
                fg_frac = np.mean(mask > 0)
                if fg_frac < MIN_POS and random.random() > 0.10:
                    continue

                # Convert to H,W,C uint8 RGB
                img = np.transpose(img, (1, 2, 0))
                if img.dtype != np.uint8:
                    img = np.clip(img, 0, 255).astype(np.uint8)
                if img.shape[2] >= 3:
                    img = img[:, :, :3]
                elif img.shape[2] == 1:
                    img = np.repeat(img, 3, axis=2)

                patch_id = f"{tif_name}_y{y0:05d}_x{x0:05d}"
                cv2.imwrite(str(PATCH_IMG  / f"{patch_id}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(PATCH_MASK / f"{patch_id}.png"), mask)
                n_saved += 1

    return n_saved


@timer
def step3_tile_patches():
    log.info("=" * 70)
    log.info("STEP 3 | Tiling TIFs + Masks -> 512x512 patches")
    log.info("=" * 70)
    make_dirs(PATCH_IMG, PATCH_MASK)

    stride    = TILE_SIZE - TILE_OVERLAP
    tif_files = discover_tif_files()
    mask_dict = {f.stem.replace("_multiclass", ""): f
                 for f in MASK_DIR.glob("*_multiclass.tif")}

    total = 0
    for tif_path in tqdm(tif_files, desc="  Tiling"):
        if tif_path.stem not in mask_dict:
            log.warning(f"  No mask for {tif_path.stem} -- skipping")
            continue
        try:
            n = tile_one_tif(tif_path, mask_dict[tif_path.stem], stride)
            total += n
            log.info(f"  {tif_path.name}: {n} patches")
        except Exception as e:
            log.error(f"  ERROR tiling {tif_path.name}: {e}")
            traceback.print_exc()

    log.info(f"  Total patches: {total:,d}")
    return total

# =============================================================================
# STEP 4 -- AUGMENTATION
# =============================================================================
def build_aug_pipeline():
    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.10,
                           rotate_limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.ElasticTransform(alpha=50, sigma=7, alpha_affine=5,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.2),
        A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.2),
        A.OneOf([
            A.RandomBrightnessContrast(0.2, 0.2, p=1),
            A.HueSaturationValue(10, 20, 15, p=1),
            A.CLAHE(clip_limit=3.0, p=1),
        ], p=0.7),
        A.OneOf([
            A.GaussNoise(var_limit=(5, 25), p=1),
            A.ISONoise(p=1),
        ], p=0.3),
        A.OneOf([
            A.Blur(blur_limit=3, p=1),
            A.GaussianBlur(blur_limit=3, p=1),
        ], p=0.2),
        A.RandomShadow(p=0.2),
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32,
                        min_holes=2, fill_value=0, mask_fill_value=0, p=0.2),
    ])


@timer
def step4_augment():
    log.info("=" * 70)
    log.info(f"STEP 4 | Augmenting (x{AUG_MULTIPLIER})")
    log.info("=" * 70)
    make_dirs(AUG_IMG, AUG_MASK)

    transform = build_aug_pipeline()
    img_paths = sorted(PATCH_IMG.glob("*.png"))
    log.info(f"  Input patches: {len(img_paths):,d}")

    # Copy originals
    log.info("  Copying originals...")
    for p in tqdm(img_paths, desc="  Copy originals"):
        mp = PATCH_MASK / p.name
        if mp.exists():
            shutil.copy2(p,  AUG_IMG  / p.name)
            shutil.copy2(mp, AUG_MASK / mp.name)

    # Augmented passes
    n_aug, n_fail = 0, 0
    for aug_i in range(AUG_MULTIPLIER):
        for p in tqdm(img_paths, desc=f"  Aug pass {aug_i+1}/{AUG_MULTIPLIER}"):
            mp = PATCH_MASK / p.name
            if not mp.exists():
                continue
            try:
                img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                msk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                out = transform(image=img, mask=msk)
                name = f"{p.stem}_aug{aug_i+1}.png"
                cv2.imwrite(str(AUG_IMG  / name), cv2.cvtColor(out["image"], cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(AUG_MASK / name), out["mask"])
                n_aug += 1
            except Exception as e:
                n_fail += 1

    total = len(img_paths) + n_aug
    log.info(f"  Done: {len(img_paths):,d} original + {n_aug:,d} augmented = {total:,d} total")
    if n_fail:
        log.warning(f"  {n_fail} augmentations failed")
    return total

# =============================================================================
# STEP 5 -- TRAIN/VAL SPLIT (80/20 stratified)
# =============================================================================
def dominant_class(mask_path):
    msk = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if msk is None:
        return 0
    fg = msk[msk > 0]
    if len(fg) == 0:
        return 0
    vals, cnts = np.unique(fg, return_counts=True)
    return int(vals[np.argmax(cnts)])


@timer
def step5_split():
    log.info("=" * 70)
    log.info(f"STEP 5 | Train/Val split ({int(TRAIN_RATIO*100)}/{int((1-TRAIN_RATIO)*100)})")
    log.info("=" * 70)
    make_dirs(SPLIT_DIR)

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    all_imgs = sorted(AUG_IMG.glob("*.png"))
    log.info(f"  Total samples: {len(all_imgs):,d}")

    buckets = {}
    for p in tqdm(all_imgs, desc="  Scanning"):
        sig = dominant_class(AUG_MASK / p.name)
        buckets.setdefault(sig, []).append(p.stem)

    train_list, val_list = [], []
    for sig, stems in buckets.items():
        random.shuffle(stems)
        n_tr = max(1, int(len(stems) * TRAIN_RATIO))
        train_list.extend(stems[:n_tr])
        val_list.extend(stems[n_tr:])

    random.shuffle(train_list)
    random.shuffle(val_list)

    (SPLIT_DIR / "train.txt").write_text("\n".join(train_list), encoding="utf-8")
    (SPLIT_DIR / "val.txt").write_text("\n".join(val_list), encoding="utf-8")

    total = len(train_list) + len(val_list)
    log.info(f"  Train: {len(train_list):,d} ({100*len(train_list)/total:.1f}%)")
    log.info(f"  Val  : {len(val_list):,d} ({100*len(val_list)/total:.1f}%)")

    with open(SPLIT_DIR / "split_stats.json", "w") as f:
        json.dump({"train": len(train_list), "val": len(val_list),
                   "buckets": {str(k): len(v) for k, v in buckets.items()}}, f, indent=2)

# =============================================================================
# SANITY CHECK
# =============================================================================
def sanity_check():
    log.info("=" * 70)
    log.info("FINAL SANITY CHECK")
    log.info("=" * 70)

    checks = {
        "Reprojected SHPs" : list(REPROJ_DIR.glob("*.shp")),
        "Mask TIFs"        : list(MASK_DIR.glob("*_multiclass.tif")),
        "Image patches"    : list(PATCH_IMG.glob("*.png")),
        "Mask patches"     : list(PATCH_MASK.glob("*.png")),
        "Aug images"       : list(AUG_IMG.glob("*.png")),
        "Aug masks"        : list(AUG_MASK.glob("*.png")),
    }

    for name, files in checks.items():
        status = "OK" if files else "MISSING"
        log.info(f"  [{status}] {name}: {len(files):,d} files")

    img_stems  = {p.stem for p in PATCH_IMG.glob("*.png")}
    mask_stems = {p.stem for p in PATCH_MASK.glob("*.png")}
    orphans    = len(img_stems.symmetric_difference(mask_stems))
    log.info(f"  Patch alignment: {orphans} orphans (should be 0)")

    tf = SPLIT_DIR / "train.txt"
    vf = SPLIT_DIR / "val.txt"
    if tf.exists() and vf.exists():
        nt = len(tf.read_text(encoding="utf-8").strip().splitlines())
        nv = len(vf.read_text(encoding="utf-8").strip().splitlines())
        log.info(f"  Split: train={nt:,d}  val={nv:,d}")
    else:
        log.warning("  Split files missing!")

    log.info("  Phase 2 complete -- ready for Phase 3 training.")

# =============================================================================
# MAIN
# =============================================================================
def main():
    t0 = time.time()
    log.info("=" * 70)
    log.info("SVAMITVA PS-1 | PHASE 2: PREPROCESSING (FIXED)")
    log.info("RTX 3050 4GB | Chunked Rasterization | ASCII Logging")
    log.info("=" * 70)
    log.info(f"  Base dir : {BASE_DIR}")
    log.info(f"  Log file : {log_file}")

    for step_fn in [step1_reproject_shp, step2_rasterize_masks,
                    step3_tile_patches, step4_augment, step5_split]:
        try:
            step_fn()
        except Exception as e:
            log.error(f"FAILED at {step_fn.__name__}: {e}")
            traceback.print_exc()
            sys.exit(1)

    sanity_check()
    m, s = divmod(int(time.time() - t0), 60)
    log.info(f"  Total time: {m}m {s}s")
    log.info("  -> Ready for Phase 3: 03_make_masks.py")


if __name__ == "__main__":
    main()