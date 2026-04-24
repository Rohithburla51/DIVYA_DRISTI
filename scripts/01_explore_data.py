"""
=============================================================
SVAMITVA PS-1 | Phase 1 | Script 01 — Data Exploration
=============================================================
Run: python 01_explore_data.py
Output: Prints full report + saves logs/data_report.txt
=============================================================
"""

from pathlib import Path
from datetime import datetime

# ── Try importing heavy libs gracefully ──────────────────────
try:
    import rasterio
    RASTERIO_OK = True
except ImportError:
    RASTERIO_OK = False
    print("[WARN] rasterio not installed — TIF details will be skipped")

try:
    import geopandas as gpd
    GEOPANDAS_OK = True
except ImportError:
    GEOPANDAS_OK = False
    print("[WARN] geopandas not installed — SHP details will be skipped")

try:
    import torch
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    print("[WARN] torch not installed — GPU check will be skipped")

# ══════════════════════════════════════════════════════════════
# YOUR ACTUAL FOLDER STRUCTURE (confirmed from File Explorer)
# ══════════════════════════════════════════════════════════════
ROOT = Path(r"C:\svamitva_ps1")

TRAINING_FOLDERS = {
    "CG_images_set2"  : ROOT / "Training_dataSet_2",
    "CG_images_set3"  : ROOT / "Training_dataSet_3",
    "CG_shp_labels"   : ROOT / "shp-file",
    "PB_training"     : ROOT / "PB_training_dataSet_shp_file",
}

TEST_FOLDERS = {
    "CG_live_demo"    : ROOT / "live-demo",        # CG test data
    "PB_live_demo_2"  : ROOT / "PB_live_demo_2",   # PB test data
    "PB_live_demo_3"  : ROOT / "PB_live_demo_3",   # PB test data
}

LOG_PATH = ROOT / "logs" / "data_report.txt"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

lines = []

def log(msg=""):
    print(msg)
    lines.append(str(msg))

def section(title):
    bar = "═" * 64
    log(f"\n{bar}")
    log(f"  {title}")
    log(bar)

# ══════════════════════════════════════════════════════════════
def check_gpu():
    section("GPU / CUDA CHECK")
    if not TORCH_OK:
        log("  PyTorch not installed yet.")
        return
    log(f"  PyTorch version  : {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    log(f"  CUDA available   : {cuda_ok}")
    if cuda_ok:
        log(f"  Device name      : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"  VRAM (GB)        : {vram:.2f}")
        log("  ✅ GPU ready for training!")
    else:
        log("  ⚠️  CUDA not detected — check PyTorch CUDA install")

# ══════════════════════════════════════════════════════════════
def scan_folder(name, folder: Path):
    section(f"FOLDER: {name}")
    if not folder.exists():
        log(f"  ❌ NOT FOUND: {folder}")
        return {}

    all_files = list(folder.rglob("*.*"))
    ext_map = {}
    for f in all_files:
        ext = f.suffix.lower()
        ext_map.setdefault(ext, []).append(f)

    log(f"  Path             : {folder}")
    log(f"  Total files      : {len(all_files)}")
    log(f"  File types found :")
    for ext, flist in sorted(ext_map.items()):
        total_size = sum(f.stat().st_size for f in flist) / 1e6
        log(f"    {ext:12s}  count={len(flist):3d}  size={total_size:10.1f} MB")

    return ext_map

# ══════════════════════════════════════════════════════════════
def inspect_tifs(name, ext_map):
    if not RASTERIO_OK:
        return
    tifs = ext_map.get(".tif", []) + ext_map.get(".tiff", [])
    if not tifs:
        return

    log(f"\n  ── TIF Details ({name}) ──────────────────────────────")
    for tif in tifs[:3]:
        size_gb = tif.stat().st_size / 1e9
        log(f"\n  File       : {tif.name}  ({size_gb:.2f} GB)")
        try:
            with rasterio.open(tif) as src:
                log(f"    CRS            : {src.crs}")
                log(f"    Width × Height : {src.width} × {src.height} pixels")
                log(f"    Bands          : {src.count}")
                log(f"    Data type      : {src.dtypes[0]}")
                log(f"    Resolution     : {src.res[0]:.6f} units/pixel")
                b = src.bounds
                log(f"    Bounds         : ({b.left:.4f}, {b.bottom:.4f}) → ({b.right:.4f}, {b.top:.4f})")
                log(f"    NoData value   : {src.nodata}")
                tiles_w = src.width  // 512
                tiles_h = src.height // 512
                log(f"    Tiles @ 512px  : ~{tiles_w * tiles_h} tiles ({tiles_w} × {tiles_h} grid)")
        except Exception as e:
            log(f"    [ERROR reading TIF] {e}")

    if len(tifs) > 3:
        log(f"\n  ... +{len(tifs)-3} more TIF files (showing first 3 only)")

# ══════════════════════════════════════════════════════════════
def inspect_shps(name, ext_map):
    if not GEOPANDAS_OK:
        return
    shps = ext_map.get(".shp", [])
    if not shps:
        return

    log(f"\n  ── SHP Layer Details ({name}) ────────────────────────")
    for shp in shps:
        log(f"\n  Layer      : {shp.name}")
        try:
            gdf = gpd.read_file(shp)
            log(f"    CRS            : {gdf.crs}")
            log(f"    Geometry type  : {gdf.geom_type.unique().tolist()}")
            log(f"    Feature count  : {len(gdf)}")
            log(f"    Columns        : {list(gdf.columns)}")
            if len(gdf) > 0:
                log(f"    Bounds         : {[round(x, 4) for x in gdf.total_bounds.tolist()]}")
            preview = gdf.drop(columns="geometry", errors="ignore").head(2)
            log(f"    Sample data    :")
            for _, row in preview.iterrows():
                log(f"      {dict(row)}")
        except Exception as e:
            log(f"    [ERROR reading SHP] {e}")

# ══════════════════════════════════════════════════════════════
def check_crs_compatibility(train_maps, shp_maps):
    section("CRS COMPATIBILITY CHECK (Images vs Labels)")
    if not RASTERIO_OK or not GEOPANDAS_OK:
        log("  Skipped — rasterio or geopandas not installed")
        return

    tif_crs = set()
    for name, ext_map in train_maps.items():
        for tif in (ext_map.get(".tif", []) + ext_map.get(".tiff", []))[:1]:
            try:
                with rasterio.open(tif) as src:
                    tif_crs.add(str(src.crs))
            except:
                pass

    shp_crs = set()
    for name, ext_map in shp_maps.items():
        for shp in ext_map.get(".shp", [])[:1]:
            try:
                gdf = gpd.read_file(shp)
                shp_crs.add(str(gdf.crs))
            except:
                pass

    log(f"  Image (TIF) CRS  : {tif_crs  if tif_crs  else 'None detected'}")
    log(f"  Label (SHP) CRS  : {shp_crs  if shp_crs  else 'None detected'}")

    if tif_crs and shp_crs:
        if tif_crs == shp_crs:
            log("  ✅ CRS MATCH — images and labels are compatible!")
        else:
            log("  ⚠️  CRS MISMATCH — Phase 2 will reproject labels to match images automatically")

# ══════════════════════════════════════════════════════════════
def final_summary(train_maps, test_maps):
    section("FINAL SUMMARY")

    total_tifs    = 0
    total_shps    = 0
    total_tif_gb  = 0

    log("  TRAINING DATA:")
    for name, ext_map in train_maps.items():
        tifs = ext_map.get(".tif", []) + ext_map.get(".tiff", [])
        shps = ext_map.get(".shp", [])
        gb   = sum(f.stat().st_size for f in tifs) / 1e9
        total_tifs   += len(tifs)
        total_shps   += len(shps)
        total_tif_gb += gb
        log(f"    {name:25s}  TIFs={len(tifs)}  SHPs={len(shps)}  ({gb:.2f} GB)")

    log("\n  TEST DATA:")
    for name, ext_map in test_maps.items():
        tifs = ext_map.get(".tif", []) + ext_map.get(".tiff", [])
        gb   = sum(f.stat().st_size for f in tifs) / 1e9
        total_tifs   += len(tifs)
        total_tif_gb += gb
        log(f"    {name:25s}  TIFs={len(tifs)}  ({gb:.2f} GB)")

    log(f"\n  ── TOTALS ────────────────────────────────────────────")
    log(f"  Total TIF files  : {total_tifs}")
    log(f"  Total SHP layers : {total_shps}")
    log(f"  Total TIF size   : {total_tif_gb:.2f} GB")

    log("""
  ── WHAT HAPPENS IN PHASE 2 ───────────────────────────────
  1. SHP labels  →  rasterized mask images (per class)
  2. Large TIFs  →  512×512 tiles
  3. Each tile   →  matched with its label mask
  4. Augmentation (flip, rotate, color jitter, etc.)
  5. Train / Validation split (80/20)
  6. Ready to feed into SegFormer-B5 + DeepLabV3+
  ─────────────────────────────────────────────────────────
    """)

# ══════════════════════════════════════════════════════════════
def main():
    log("=" * 64)
    log("  SVAMITVA PS-1 | Data Exploration Report")
    log(f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 64)

    # Show everything in root
    section("FULL DIRECTORY SCAN — C:\\svamitva_ps1")
    for item in sorted(ROOT.iterdir()):
        if item.is_dir():
            try:
                count = len(list(item.rglob("*.*")))
            except:
                count = 0
            log(f"  📁 {item.name:45s} ({count} files)")

    # GPU check
    check_gpu()

    # Scan all folders
    train_ext_maps = {}
    for name, folder in TRAINING_FOLDERS.items():
        train_ext_maps[name] = scan_folder(name, folder)

    test_ext_maps = {}
    for name, folder in TEST_FOLDERS.items():
        test_ext_maps[name] = scan_folder(name, folder)

    # Detailed TIF info
    for name, ext_map in {**train_ext_maps, **test_ext_maps}.items():
        inspect_tifs(name, ext_map)

    # Detailed SHP info
    for name, ext_map in train_ext_maps.items():
        inspect_shps(name, ext_map)

    # CRS check
    img_maps = {k: v for k, v in train_ext_maps.items() if "img" in k or "set" in k}
    shp_maps = {k: v for k, v in train_ext_maps.items() if "shp" in k or "training" in k}
    check_crs_compatibility(img_maps, shp_maps)

    # Summary
    final_summary(train_ext_maps, test_ext_maps)

    # Save log
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    log(f"  ✅ Full report saved → {LOG_PATH}")
    log("=" * 64)

if __name__ == "__main__":
    main()
