"""
07_export_outputs.py  --  Phase 7 : SVAMITVA PS-1  (v2 - clean rewrite)
=========================================================================
Runs SegFormer (nvidia/mit-b2) inference on every raw TIF orthophoto.
Writes predictions chunk-by-chunk -- never allocates full-TIF RAM.

Outputs per TIF:
  1. outputs/predictions/<stem>_pred.tif   -- uint8 prediction raster
  2. outputs/cog/<stem>_cog.tif            -- Cloud Optimized GeoTIFF
  3. outputs/gpkg/<stem>.gpkg              -- GeoPackage, one layer per class
"""

import os, sys, time, logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from rasterio.windows import Window
from rasterio.features import shapes as rio_shapes
from rasterio.enums import Resampling
import geopandas as gpd
from shapely.geometry import shape
from transformers import SegformerForSemanticSegmentation

# ── CONFIG ────────────────────────────────────────────────────────────────────
CHECKPOINT  = Path(r"C:\svamitva_ps1\checkpoints\segformer\best.pth")
OUTPUT_DIR  = Path(r"C:\svamitva_ps1\outputs")
LOG_PATH    = Path(r"C:\svamitva_ps1\logs\phase7_export.log")

# Folders containing raw TIF orthophotos to process
INPUT_DIRS  = [
    Path(r"C:\svamitva_ps1\live-demo"),
    Path(r"C:\svamitva_ps1\PB_live_demo_2"),
    Path(r"C:\svamitva_ps1\PB_live_demo_3"),
]

CHUNK_SIZE  = 4096    # windowed read size -- never load full TIF into RAM
PATCH_SIZE  = 512     # SegFormer input (same as training)
OVERLAP     = 64      # overlap between patches to smooth edge artifacts
STRIDE      = PATCH_SIZE - OVERLAP   # 448
BATCH_SIZE  = 4       # keeps VRAM under 4.3 GB
NUM_CLASSES = 11
MODEL_ID    = "nvidia/mit-b2"

CLASS_NAMES = [
    "background", "building", "road", "waterbody", "bridge",
    "tree", "vehicle", "drain", "open_land", "structure", "boundary",
]

# classes to vectorize into GPKG (skip absent/background)
EXPORT_CLASSES = [1, 2, 3, 4, 9]

# ImageNet normalisation (same as training)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CORRUPT_FILES = {
    "KUTRU_451189_AAKLANKA_451163_ORTHO.tif",
    "SAMLUR_450163_SIYANAR_450164_KUTULNAR_450165_BINJAM_450166_JHODIYAWADAM_450167_ORTHO.tif",
    "PINDORI MAYA SINGH-TUGALWAL_28456_ortho.tif",
}

# ── LOGGING ───────────────────────────────────────────────────────────────────
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── DEVICE ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Device: {device}")
if device.type == "cuda":
    log.info(f"GPU   : {torch.cuda.get_device_name(0)}")


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────────────────────────────────────
def load_model():
    log.info(f"Loading checkpoint: {CHECKPOINT}")
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)

    # checkpoint is full training state -- model weights are under "model" key
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        log.info("  Extracted weights from 'model' key")
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        log.info("  Extracted weights from 'model_state_dict' key")
    else:
        state = ckpt
        log.info("  Using checkpoint directly as state_dict")

    model = SegformerForSemanticSegmentation.from_pretrained(
        MODEL_ID,
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    log.info(f"  Missing keys: {len(missing)}  Unexpected: {len(unexpected)}")
    model.to(device).eval()
    log.info("Model ready.")
    return model


# ─────────────────────────────────────────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def to_uint8(data):
    """Stretch any dtype to uint8 using 2–98th percentile."""
    p2, p98 = float(np.percentile(data, 2)), float(np.percentile(data, 98))
    rng = max(p98 - p2, 1e-6)
    return np.clip((data.astype(np.float32) - p2) / rng * 255.0, 0, 255).astype(np.uint8)


def normalize_patch(patch_hwc):
    """HxWx3 uint8  ->  3xHxW float32 ImageNet-normalised."""
    x = patch_hwc.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)


# ─────────────────────────────────────────────────────────────────────────────
#  SLIDING WINDOW POSITIONS
# ─────────────────────────────────────────────────────────────────────────────
def sliding_window_positions(H, W):
    """Return list of (y0, x0, y1, x1) covering HxW with STRIDE and OVERLAP."""
    def axis_positions(length):
        positions = []
        p = 0
        while p < length:
            p1 = min(p + PATCH_SIZE, length)
            p0 = max(p1 - PATCH_SIZE, 0)
            positions.append((p0, p1))
            if p1 == length:
                break
            p += STRIDE
        return positions

    ys = axis_positions(H)
    xs = axis_positions(W)
    return [(y0, x0, y1, x1) for (y0, y1) in ys for (x0, x1) in xs]


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICT ONE CHUNK  (HxWx3 uint8  ->  HxW uint8 class map)
# ─────────────────────────────────────────────────────────────────────────────
def predict_chunk(model, chunk_rgb):
    H, W = chunk_rgb.shape[:2]
    acc   = np.zeros((NUM_CLASSES, H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)

    positions = sliding_window_positions(H, W)

    for bs in range(0, len(positions), BATCH_SIZE):
        batch_pos = positions[bs : bs + BATCH_SIZE]
        tensors = []
        for (y0, x0, y1, x1) in batch_pos:
            patch = chunk_rgb[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            if ph < PATCH_SIZE or pw < PATCH_SIZE:
                canvas = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
                canvas[:ph, :pw] = patch
                patch = canvas
            tensors.append(normalize_patch(patch))

        tensor = torch.from_numpy(np.stack(tensors)).to(device)

        with torch.amp.autocast("cuda"), torch.no_grad():
            logits = model(pixel_values=tensor).logits          # B,C,128,128
            logits = F.interpolate(
                logits, size=(PATCH_SIZE, PATCH_SIZE),
                mode="bilinear", align_corners=False,
            )                                                    # B,C,512,512
            probs = torch.softmax(logits, dim=1).cpu().numpy()  # B,C,512,512

        for j, (y0, x0, y1, x1) in enumerate(batch_pos):
            ph, pw = y1 - y0, x1 - x0
            acc[:, y0:y1, x0:x1] += probs[j, :, :ph, :pw]
            count[y0:y1, x0:x1]  += 1.0

    count = np.maximum(count, 1.0)
    return np.argmax(acc / count[np.newaxis], axis=0).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
#  INFERENCE  ->  PREDICTION RASTER  (chunked, never full-TIF RAM)
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(model, tif_path, pred_path):
    with rasterio.open(tif_path) as src:
        full_h  = src.height
        full_w  = src.width
        profile = src.profile.copy()
        src_crs = src.crs

    log.info(f"  size=({full_w}x{full_h})  crs={src_crs}")

    out_profile = profile.copy()
    out_profile.update(
        count=1, dtype="uint8",
        compress="deflate",
        tiled=True, blockxsize=256, blockysize=256,
        interleave="band", nodata=255,
    )
    out_profile.pop("photometric", None)
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    y_starts = list(range(0, full_h, CHUNK_SIZE))
    x_starts = list(range(0, full_w, CHUNK_SIZE))
    total    = len(y_starts) * len(x_starts)
    log.info(f"  Chunks: {total}  ({len(x_starts)} cols x {len(y_starts)} rows)")

    t0   = time.time()
    done = 0

    with rasterio.open(tif_path) as src, \
         rasterio.open(pred_path, "w", **out_profile) as dst:

        for y0 in y_starts:
            for x0 in x_starts:
                y1 = min(y0 + CHUNK_SIZE, full_h)
                x1 = min(x0 + CHUNK_SIZE, full_w)
                win = Window(col_off=x0, row_off=y0, width=x1-x0, height=y1-y0)

                data = src.read(window=win)
                rgb  = data[:3] if data.shape[0] >= 3 else np.concatenate([data[0:1]]*3, axis=0)
                if rgb.dtype != np.uint8:
                    rgb = to_uint8(rgb)

                pred = predict_chunk(model, rgb.transpose(1, 2, 0))
                dst.write(pred[np.newaxis, :, :], window=win)

                done += 1
                if done % 3 == 0 or done == total:
                    pct     = done / total * 100
                    elapsed = time.time() - t0
                    eta     = (elapsed / done) * (total - done)
                    log.info(f"    chunk [{done}/{total}] {pct:.1f}%  {elapsed:.0f}s elapsed  ETA {eta:.0f}s")

    log.info(f"  Pred raster: {pred_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICTION RASTER  ->  COG
# ─────────────────────────────────────────────────────────────────────────────
def build_cog(pred_path, cog_path):
    log.info("  Building COG ...")
    cog_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(pred_path, "r+") as ds:
        ds.build_overviews([2, 4, 8, 16, 32], Resampling.nearest)
        ds.update_tags(ns="rio_overview", resampling="nearest")

    with rasterio.open(pred_path) as src:
        prof = src.profile.copy()
        prof.update(
            driver="GTiff", tiled=True,
            blockxsize=512, blockysize=512,
            compress="deflate", interleave="band",
            copy_src_overviews=True,
        )
        prof.pop("photometric", None)
        with rasterio.open(cog_path, "w", **prof) as dst:
            dst.write(src.read(1), 1)

    log.info(f"  COG: {cog_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICTION RASTER  ->  GEOPACKAGE
# ─────────────────────────────────────────────────────────────────────────────
def vectorize_to_gpkg(pred_path, gpkg_path):
    log.info(f"  Vectorizing classes {EXPORT_CLASSES} ...")
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    if gpkg_path.exists():
        gpkg_path.unlink()

    with rasterio.open(pred_path) as src:
        pred = src.read(1)
        tf   = src.transform
        crs  = src.crs

    total = 0
    for cls_id in EXPORT_CLASSES:
        cls_name = CLASS_NAMES[cls_id]
        mask = (pred == cls_id).astype(np.uint8)
        if mask.sum() == 0:
            log.info(f"    [{cls_id:2d}] {cls_name:<12}: 0 px -- skipped")
            continue

        geoms = [shape(g) for g, v in rio_shapes(mask, mask=mask, transform=tf) if v == 1]
        if not geoms:
            continue

        gdf = gpd.GeoDataFrame(
            {
                "class_id":   [cls_id]   * len(geoms),
                "class_name": [cls_name] * len(geoms),
                "area_m2":    [g.area    for g in geoms],
            },
            geometry=geoms, crs=crs,
        )

        min_area = 4.0 * (tf.a ** 2)
        gdf = gdf[gdf["area_m2"] >= min_area].reset_index(drop=True)

        if len(gdf) == 0:
            log.info(f"    [{cls_id:2d}] {cls_name:<12}: all polys below min area")
            continue

        gdf.to_file(gpkg_path, layer=cls_name, driver="GPKG")
        total += len(gdf)
        log.info(f"    [{cls_id:2d}] {cls_name:<12}: {len(gdf):6d} polygons")

    log.info(f"  GPKG: {gpkg_path}  (total: {total} polygons)")


# ─────────────────────────────────────────────────────────────────────────────
#  PROCESS ONE TIF
# ─────────────────────────────────────────────────────────────────────────────
def process_tif(model, tif_path):
    stem      = tif_path.stem
    pred_path = OUTPUT_DIR / "predictions" / f"{stem}_pred.tif"
    cog_path  = OUTPUT_DIR / "cog"         / f"{stem}_cog.tif"
    gpkg_path = OUTPUT_DIR / "gpkg"        / f"{stem}.gpkg"

    # resume: skip if outputs exist
    if cog_path.exists() and gpkg_path.exists():
        log.info("  Already done -- skipping.")
        return

    t = time.time()

    if not pred_path.exists():
        run_inference(model, tif_path, pred_path)
    else:
        log.info(f"  Reusing existing pred raster.")

    if not cog_path.exists():
        build_cog(pred_path, cog_path)

    if not gpkg_path.exists():
        vectorize_to_gpkg(pred_path, gpkg_path)

    log.info(f"  Done in {time.time()-t:.1f}s")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t_start = time.time()
    log.info("=" * 65)
    log.info("SVAMITVA PS-1  --  Phase 7: Export Outputs  (v2)")
    log.info(f"Device     : {device}")
    log.info(f"Checkpoint : {CHECKPOINT}")
    log.info(f"Output dir : {OUTPUT_DIR}")
    log.info("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # collect TIFs from all input dirs, skip corrupt files
    tif_files = sorted({
        p
        for d in INPUT_DIRS if d.exists()
        for p in d.rglob("*")
        if p.suffix.lower() == ".tif" and p.name not in CORRUPT_FILES
    })

    if not tif_files:
        log.error(f"No TIF files found. Check INPUT_DIRS paths:")
        for d in INPUT_DIRS:
            log.error(f"  {d}  exists={d.exists()}")
        sys.exit(1)

    log.info(f"TIFs to process: {len(tif_files)}")
    for p in tif_files:
        log.info(f"  {p}")

    model = load_model()

    ok, failed = 0, []
    for i, tif_path in enumerate(tif_files, 1):
        log.info(f"\n[{i}/{len(tif_files)}]  {tif_path.name}")
        try:
            process_tif(model, tif_path)
            ok += 1
        except Exception as e:
            log.error(f"  FAILED: {e}", exc_info=True)
            failed.append(tif_path.name)

    elapsed = time.time() - t_start
    log.info("\n" + "=" * 65)
    log.info("PHASE 7 COMPLETE")
    log.info(f"Processed : {ok}/{len(tif_files)}")
    log.info(f"Failed    : {failed}")
    log.info(f"Time      : {elapsed/3600:.2f}h  ({elapsed:.0f}s)")
    log.info(f"COG files : {OUTPUT_DIR / 'cog'}")
    log.info(f"GPKG files: {OUTPUT_DIR / 'gpkg'}")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
